"""Unified controlled read-only Python/MuJoCo diagnostic probe for Pass 1 and Pass 2.

Executes short, AST-validated, restricted-builtin Python snippets inside an isolated
child subprocess (`python -B -I`) over a private copy of the MuJoCo model/data and
read-only scene metadata. Never mutates parent simulator state or execution head.
"""
from __future__ import annotations

import ast
import builtins as _builtins
import copy
import difflib
import gzip
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time
import types
from typing import Any
import zlib

DEFAULT_TIMEOUT_S = 6.0
MAX_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_BYTES = 16384
MAX_OUTPUT_BYTES_CAP = 65536
DEFAULT_MAX_SIM_STEPS = 250
MAX_SIM_STEPS_CAP = 4000
MAX_ROLLOUT_CANDIDATE_STEPS = 1000
MAX_CANDIDATES_PER_BATCH = 16
MAX_CANDIDATES_BATCH_STEPS = 8000
MAX_CODE_CHARS = 32768
MAX_TRACE_ROWS = 5000
MAX_EMITTED_CANDIDATES = 4
MAX_EMITTED_OBJECT_CANDIDATES = 4

ALLOWED_IMPORTS = frozenset({
    'math',
    'statistics',
    'json',
    'itertools',
    'collections',
    'functools',
    'numpy',
    'scipy',
    'scipy.spatial',
    'scipy.spatial.transform',
    'scipy.optimize',
    'scipy.linalg',
    'scipy.interpolate',
    'mujoco',
})

FORBIDDEN_DUNDERS = frozenset({
    '__subclasses__',
    '__globals__',
    '__builtins__',
    '__class__',
    '__bases__',
    '__mro__',
    '__import__',
    '__loader__',
    '__spec__',
    '__dict__',
    '__code__',
    '__closure__',
    '__getattribute__',
    '__setattr__',
    '__delattr__',
    '__reduce__',
    '__reduce_ex__',
    '__self__',
    '__func__',
    '__wrapped__',
    '__traceback__',
    '__file__',
    '__cached__',
    '__package__',
    '__path__',
    '__init_subclass__',
    '__orig_bases__',
    '__getstate__',
    '__setstate__',
})

FORBIDDEN_FRAME_ATTRS = frozenset({
    'tb_frame',
    'f_globals',
    'f_builtins',
    'f_locals',
    'f_back',
    'f_code',
    'gi_frame',
    'gi_code',
    'cr_frame',
    'cr_code',
    'ag_frame',
    'ag_code',
})

FORBIDDEN_IO_ATTRS = frozenset({
    'from_xml_path',
    'from_binary_path',
    'mj_saveModel',
    'mj_saveLastXML',
    'mj_printModel',
    'mj_printData',
    'tofile',
    'fromfile',
    'savetxt',
    'savez',
    'savez_compressed',
    'memmap',
})

FORBIDDEN_NAMES = frozenset({
    'open',
    'eval',
    'exec',
    'compile',
    '__import__',
    'input',
    'breakpoint',
    'globals',
    'locals',
    'vars',
    'getattr',
    'setattr',
    'delattr',
    'memoryview',
})

FORBIDDEN_FROM_IMPORT_NAMES = frozenset({
    'os',
    'sys',
    'subprocess',
    'shutil',
    'pathlib',
    'io',
    'builtins',
    'importlib',
    'ctypes',
    'socket',
    'pickle',
    'signal',
    'threading',
    'multiprocessing',
    'posix',
    'nt',
    'tempfile',
    'glob',
    'inspect',
    'traceback',
    'gc',
    'codecs',
    'operator',
    'marshal',
    'types',
})

_HULL_PALETTE = (
    (0.90, 0.24, 0.22, 0.45),
    (0.14, 0.56, 0.92, 0.45),
    (0.18, 0.74, 0.36, 0.45),
    (0.96, 0.72, 0.12, 0.45),
    (0.68, 0.30, 0.86, 0.45),
    (0.08, 0.76, 0.78, 0.45),
    (0.96, 0.48, 0.14, 0.45),
    (0.56, 0.78, 0.18, 0.45),
)

_ENV_PASSTHROUGH = (
    'PATH',
    'MUJOCO_GL',
    'PYOPENGL_PLATFORM',
    'CUDA_VISIBLE_DEVICES',
    'NVIDIA_VISIBLE_DEVICES',
    'LD_LIBRARY_PATH',
    'DYLD_LIBRARY_PATH',
    'EGL_VENDOR_LIBRARY_FILENAMES',
    '__EGL_VENDOR_LIBRARY_FILENAMES',
    'XDG_RUNTIME_DIR',
    'DISPLAY',
)


def validate_probe_code(code: str) -> ast.Module:
    """Strictly validate read-only probe Python code via AST allow/denylists."""
    if not isinstance(code, str):
        raise ValueError('Probe code must be a string')
    if not code.strip():
        raise ValueError('Probe code must be non-empty')
    if len(code) > MAX_CODE_CHARS:
        raise ValueError(f'Probe code exceeds maximum length ({MAX_CODE_CHARS} chars)')
    try:
        tree = ast.parse(code, filename='<readonly_probe>', mode='exec')
    except SyntaxError as exc:
        raise ValueError(f'Syntax error in probe code (line {exc.lineno}): {exc.msg}') from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise ValueError(
                        f'Disallowed import {alias.name!r}; allowed modules: {sorted(ALLOWED_IMPORTS)}'
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ValueError('Relative imports are forbidden in read-only probe')
            if node.module not in ALLOWED_IMPORTS:
                raise ValueError(
                    f'Disallowed import from {node.module!r}; allowed modules: {sorted(ALLOWED_IMPORTS)}'
                )
            for alias in node.names:
                if alias.name == '*':
                    raise ValueError('Wildcard imports are forbidden in read-only probe')
                if (
                    alias.name.startswith('_')
                    or alias.name in FORBIDDEN_FROM_IMPORT_NAMES
                    or alias.name in FORBIDDEN_NAMES
                ):
                    raise ValueError(
                        f'Disallowed imported symbol {alias.name!r} from {node.module!r}'
                    )
        elif isinstance(node, ast.Attribute):
            if (
                node.attr in FORBIDDEN_DUNDERS
                or node.attr in FORBIDDEN_FRAME_ATTRS
                or node.attr in FORBIDDEN_IO_ATTRS
            ):
                raise ValueError(f'Forbidden attribute access: {node.attr!r}')
            if node.attr.startswith('__') and node.attr.endswith('__') and node.attr != '__version__':
                raise ValueError(f'Forbidden dunder attribute access: {node.attr!r}')
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
                raise ValueError(f'Forbidden call to {node.func.id!r}')
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id in FORBIDDEN_DUNDERS:
                raise ValueError(f'Forbidden identifier {node.id!r}')
    return tree


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode('utf-8', errors='replace')
    if len(encoded) <= max_bytes:
        return text, False
    cut = encoded[:max_bytes]
    while cut:
        try:
            return cut.decode('utf-8'), True
        except UnicodeDecodeError:
            cut = cut[:-1]
    return '', True


class _BoundedWriter(io.TextIOBase):
    """Memory-bounded stdout collector enforcing exact UTF-8 byte truncation."""

    def __init__(self, max_bytes: int):
        self._max_bytes = int(max_bytes)
        self._buf = bytearray()
        self._truncated = False

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        if not s:
            return 0
        raw = s.encode('utf-8', errors='replace')
        if self._truncated:
            return len(s)
        remaining = self._max_bytes - len(self._buf)
        if len(raw) <= remaining:
            self._buf.extend(raw)
        else:
            if remaining > 0:
                self._buf.extend(raw[:remaining])
            self._truncated = True
        return len(s)

    def flush(self) -> None:
        pass

    def finalize(self) -> tuple[str, bool]:
        data = bytes(self._buf)
        while data:
            try:
                return data.decode('utf-8'), self._truncated
            except UnicodeDecodeError:
                data = data[:-1]
                self._truncated = True
        return '', self._truncated


def _make_safe_import():
    real_import = _builtins.__import__

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        # Static AST validation already restricts user-written imports strictly to ALLOWED_IMPORTS.
        # Allow runtime internal lazy-submodules of already-allowed numerical libraries (e.g. NumPy 2.x numpy._core._methods).
        is_allowed_internal = (
            isinstance(name, str)
            and level == 0
            and (name.startswith('numpy.') or name.startswith('scipy.'))
            and not any(tok in FORBIDDEN_FROM_IMPORT_NAMES for tok in name.split('.'))
        )
        if level != 0 or not isinstance(name, str) or (name not in ALLOWED_IMPORTS and not is_allowed_internal):
            raise ImportError(f'Disallowed import: {name!r}')
        clean_from = ()
        if fromlist:
            clean_from = tuple(fromlist)
            if not is_allowed_internal:
                for item in clean_from:
                    if (
                        not isinstance(item, str)
                        or item == '*'
                        or item.startswith('_')
                        or item in FORBIDDEN_FROM_IMPORT_NAMES
                        or item in FORBIDDEN_NAMES
                    ):
                        raise ImportError(f'Disallowed symbol import: {item!r} from {name!r}')
        module = real_import(name, globals, locals, clean_from, 0)
        if clean_from and not is_allowed_internal:
            for item in clean_from:
                obj = _builtins.getattr(module, item, None)
                if isinstance(obj, types.ModuleType) and obj.__name__ not in ALLOWED_IMPORTS:
                    raise ImportError(f'Disallowed imported module: {obj.__name__!r}')
        return module

    return _safe_import


def _make_safe_builtins(writer: _BoundedWriter) -> dict:
    def _safe_print(*args, sep=' ', end='\n', file=None, flush=False):
        if file is not None and file is not sys.stdout:
            raise ValueError('Custom print file target is forbidden in read-only probe')
        text = str(sep).join(str(a) for a in args) + str(end)
        writer.write(text)

    return {
        'abs': _builtins.abs,
        'all': _builtins.all,
        'any': _builtins.any,
        'bool': _builtins.bool,
        'dict': _builtins.dict,
        'enumerate': _builtins.enumerate,
        'float': _builtins.float,
        'int': _builtins.int,
        'len': _builtins.len,
        'list': _builtins.list,
        'map': _builtins.map,
        'max': _builtins.max,
        'min': _builtins.min,
        'pow': _builtins.pow,
        'print': _safe_print,
        'range': _builtins.range,
        'reversed': _builtins.reversed,
        'round': _builtins.round,
        'set': _builtins.set,
        'slice': _builtins.slice,
        'sorted': _builtins.sorted,
        'str': _builtins.str,
        'sum': _builtins.sum,
        'tuple': _builtins.tuple,
        'zip': _builtins.zip,
        'isinstance': _builtins.isinstance,
        'type': _builtins.type,
        'repr': _builtins.repr,
        'format': _builtins.format,
        'divmod': _builtins.divmod,
        'filter': _builtins.filter,
        'Exception': _builtins.Exception,
        'ValueError': _builtins.ValueError,
        'KeyError': _builtins.KeyError,
        'IndexError': _builtins.IndexError,
        'TypeError': _builtins.TypeError,
        'RuntimeError': _builtins.RuntimeError,
        'ZeroDivisionError': _builtins.ZeroDivisionError,
        'AttributeError': _builtins.AttributeError,
        'AssertionError': _builtins.AssertionError,
        'StopIteration': _builtins.StopIteration,
        'frozenset': _builtins.frozenset,
        'iter': _builtins.iter,
        'next': _builtins.next,
        'complex': _builtins.complex,
        'issubclass': _builtins.issubclass,
        '__import__': _make_safe_import(),
    }


def _write_png(path: Path, rgb) -> None:
    """Save an (H, W, 3) uint8 RGB array as PNG (Pillow preferred, stdlib zlib fallback)."""
    try:
        from PIL import Image
        Image.fromarray(rgb).save(path, format='PNG')
        return
    except Exception:
        pass
    h, w, _ = rgb.shape
    raw_rows = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', crc)

    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', ihdr) + _chunk(b'IDAT', zlib.compress(raw_rows, 6)) + _chunk(b'IEND', b'')
    path.write_bytes(png)


def _geom_name(model, gid: int) -> str:
    name = model.geom(int(gid)).name
    return name if name else f'geom_{int(gid)}'


def _body_descendants(model, root_id: int) -> set[int]:
    selected = {int(root_id)}
    for b in range(int(root_id) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in selected:
            selected.add(b)
    return selected


def _body_tree_geoms(model, root_id: int) -> list[int]:
    bodies = _body_descendants(model, root_id)
    colliding = [
        g for g in range(int(model.ngeom))
        if int(model.geom_bodyid[g]) in bodies and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
    ]
    if colliding:
        return colliding
    return [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in bodies]


def _set_free_pose(mujoco, np, model, data, jnt_id: int, pose) -> None:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f'Expected (4,4) pose matrix, got {pose.shape}')
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3], dtype=np.float64).reshape(9))
    adr = int(model.jnt_qposadr[int(jnt_id)])
    data.qpos[adr:adr + 3] = pose[:3, 3]
    data.qpos[adr + 3:adr + 7] = quat


_KNOWN_HAND_REGIONS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm')


def _infer_region_from_name(name: str) -> str | None:
    low = (name or '').lower()
    for reg in _KNOWN_HAND_REGIONS:
        if f'_{reg}_' in low or low.startswith(f'{reg}_') or f'_{reg}' in low or reg in low:
            return reg
    return None


def _build_hand_models(mujoco, np, model, hand_meta_map: dict, hand_regions_map: dict | None = None) -> dict:
    """Build structured, embodiment-agnostic hand kinematics & collision summaries from MjModel."""
    out = {}
    regions_src = hand_regions_map if isinstance(hand_regions_map, dict) else {}
    for side, meta in hand_meta_map.items():
        fj_name = meta.get('free_joint')
        fj_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fj_name)) if fj_name else -1
        root_name = meta.get('root_body')
        root_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)) if root_name else -1
        if root_bid < 0 and fj_id >= 0:
            root_bid = int(model.jnt_bodyid[fj_id])
        mb_name = meta.get('mocap_body')
        mb_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mb_name)) if mb_name else -1
        mocap_id = int(model.body_mocapid[mb_bid]) if mb_bid >= 0 else -1

        jnames = list(meta.get('joint_names') or ())
        anames = list(meta.get('actuator_names') or ())
        jids, qadrs, dadrs, aids, limits = [], [], [], [], []
        for idx, jn in enumerate(jnames):
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
            aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, anames[idx])) if idx < len(anames) else -1
            jids.append(jid)
            qadrs.append(int(model.jnt_qposadr[jid]) if jid >= 0 else -1)
            dadrs.append(int(model.jnt_dofadr[jid]) if jid >= 0 else -1)
            aids.append(aid)
            lo, hi = -math.pi, math.pi
            if jid >= 0 and bool(model.jnt_limited[jid]):
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            if aid >= 0 and bool(model.actuator_ctrllimited[aid]):
                c_lo, c_hi = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
                lo = max(lo, c_lo)
                hi = min(hi, c_hi)
            if hi < lo:
                mid = 0.5 * (lo + hi)
                lo, hi = mid, mid
            limits.append([round(lo, 6), round(hi, 6)])

        all_geoms = _body_tree_geoms(model, root_bid) if root_bid >= 0 else []
        explicit_regs = regions_src.get(side) if isinstance(regions_src.get(side), dict) else None
        regions = {}
        if explicit_regs:
            for rname, rinfo in explicit_regs.items():
                gids = [int(g) for g in (rinfo.get('geom_ids') or ()) if 0 <= int(g) < int(model.ngeom)]
                pids = [int(g) for g in (rinfo.get('pad_geom_ids') or ()) if 0 <= int(g) < int(model.ngeom)]
                prim_ids = [int(g) for g in (rinfo.get('primary_geom_ids') or ()) if 0 <= int(g) < int(model.ngeom)]
                if not pids and rname == 'palm':
                    pids = list(prim_ids or gids)
                r_jidx = [i for i, jn in enumerate(jnames) if _infer_region_from_name(jn) == rname]
                regions[rname] = {
                    'geom_ids': gids,
                    'geom_names': [_geom_name(model, g) for g in gids],
                    'pad_geom_ids': pids or list(gids),
                    'pad_geom_names': [_geom_name(model, g) for g in (pids or gids)],
                    'primary_geom_ids': prim_ids or list(pids or gids),
                    'joint_indices': r_jidx,
                    'joint_names': [jnames[i] for i in r_jidx],
                    'joint_qpos_adrs': [qadrs[i] for i in r_jidx],
                    'joint_dof_adrs': [dadrs[i] for i in r_jidx],
                }
        else:
            grouped: dict[str, list[int]] = {}
            for g in all_geoms:
                gname = _geom_name(model, g)
                bname = model.body(int(model.geom_bodyid[g])).name or ''
                reg = _infer_region_from_name(gname) or _infer_region_from_name(bname)
                if reg is not None:
                    grouped.setdefault(reg, []).append(g)
            for rname, gids in grouped.items():
                pids = [
                    g for g in gids
                    if any(tok in _geom_name(model, g).lower() for tok in ('tip', 'distal', 'pad', 'dp'))
                ]
                if not pids:
                    pids = [gids[-1]] if rname != 'palm' else list(gids)
                r_jidx = [i for i, jn in enumerate(jnames) if _infer_region_from_name(jn) == rname]
                regions[rname] = {
                    'geom_ids': gids,
                    'geom_names': [_geom_name(model, g) for g in gids],
                    'pad_geom_ids': pids,
                    'pad_geom_names': [_geom_name(model, g) for g in pids],
                    'primary_geom_ids': list(pids),
                    'joint_indices': r_jidx,
                    'joint_names': [jnames[i] for i in r_jidx],
                    'joint_qpos_adrs': [qadrs[i] for i in r_jidx],
                    'joint_dof_adrs': [dadrs[i] for i in r_jidx],
                }

        out[side] = {
            'side': side,
            'free_joint': fj_name,
            'free_joint_id': fj_id,
            'free_qpos_adr': int(model.jnt_qposadr[fj_id]) if fj_id >= 0 else -1,
            'free_dof_adr': int(model.jnt_dofadr[fj_id]) if fj_id >= 0 else -1,
            'root_body': root_name,
            'root_body_id': root_bid,
            'mocap_body': mb_name,
            'mocap_id': mocap_id,
            'joint_names': jnames,
            'joint_ids': jids,
            'joint_qpos_adrs': qadrs,
            'joint_dof_adrs': dadrs,
            'joint_limits': np.asarray(limits, dtype=np.float64) if limits else np.empty((0, 2), dtype=np.float64),
            'actuator_names': anames,
            'actuator_ids': aids,
            'all_geom_ids': all_geoms,
            'all_geom_names': [_geom_name(model, g) for g in all_geoms],
            'regions': regions,
        }
    return out


HAND_MODEL_SUMMARY_SCHEMA = 'hand_model_summary_card.v1'


def _mj_enum_name_map(enum_cls: Any, prefix: str) -> dict[int, str]:
    """Dynamically map MuJoCo enum integers to lowercase names across MuJoCo 3.x and 4.x."""
    mapping: dict[int, str] = {}
    if enum_cls is None:
        return mapping
    for attr in dir(enum_cls):
        if not attr.startswith(prefix):
            continue
        try:
            val = int(getattr(enum_cls, attr))
        except Exception:
            continue
        mapping[val] = attr[len(prefix):].lower()
    return mapping


def _joint_unit_for_type(joint_type: str) -> str:
    if joint_type == 'hinge':
        return 'rad'
    if joint_type == 'slide':
        return 'm'
    return 'unknown'


def _body_path_to_ancestor(model: Any, body_id: int, ancestor_id: int) -> list[int]:
    """Return body chain `[ancestor_id, ..., body_id]` if ancestor_id is an ancestor of body_id, else `[body_id]`."""
    bid = int(body_id)
    anc = int(ancestor_id)
    if bid < 0 or anc < 0:
        return [bid] if bid >= 0 else []
    chain: list[int] = []
    cur = bid
    seen: set[int] = set()
    while cur >= 0 and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        if cur == anc:
            chain.reverse()
            return chain
        parent = int(model.body_parentid[cur])
        if parent == cur:
            break
        cur = parent
    return [bid]


def _lowest_common_ancestor_body(model: Any, body_ids: list[int]) -> int:
    """Return the lowest common ancestor body ID of a non-empty list of body IDs."""
    if not body_ids:
        return 0
    paths: list[list[int]] = []
    for bid in body_ids:
        chain: list[int] = []
        cur = int(bid)
        seen: set[int] = set()
        while cur >= 0 and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            parent = int(model.body_parentid[cur])
            if parent == cur:
                break
            cur = parent
        chain.reverse()
        paths.append(chain)
    lca = 0
    for level in zip(*paths):
        if len(set(level)) == 1:
            lca = int(level[0])
        else:
            break
    return lca


def _infer_actuator_input_kind_and_unit(
    mujoco: Any,
    model: Any,
    aid: int,
    *,
    trntype: str,
    gaintype: str,
    biastype: str,
    jnt_type_map: dict[int, str],
    tendon_info_map: dict[int, dict[str, Any]],
) -> tuple[str, str]:
    """Deduce actuator input kind & physical unit from MuJoCo gain/bias/transmission; mark 'unknown' if ambiguous."""
    gear = model.actuator_gear[aid]
    g0 = float(model.actuator_gainprm[aid, 0])
    b0 = float(model.actuator_biasprm[aid, 0])
    b1 = float(model.actuator_biasprm[aid, 1])
    b2 = float(model.actuator_biasprm[aid, 2])
    gear0 = float(gear[0])
    unit_gear = bool(
        math.isclose(abs(gear0), 1.0, rel_tol=1e-6, abs_tol=1e-6)
        and all(abs(float(gear[k])) <= 1e-9 for k in range(1, len(gear)))
    )

    def _target_space_kind() -> str:
        tid0 = int(model.actuator_trnid[aid, 0])
        if trntype in ('joint', 'jointinparent') and 0 <= tid0 < int(model.njnt):
            return jnt_type_map.get(int(model.jnt_type[tid0]), 'unknown')
        if trntype == 'tendon' and tid0 in tendon_info_map:
            tinfo = tendon_info_map[tid0]
            if tinfo.get('kind') == 'spatial':
                return 'spatial_tendon'
            jtypes = tinfo.get('joint_types') or ()
            if jtypes and all(jt == 'hinge' for jt in jtypes):
                return 'hinge_tendon'
            if jtypes and all(jt == 'slide' for jt in jtypes):
                return 'slide_tendon'
        return 'unknown'

    if gaintype in ('muscle', 'dcmotor', 'pid', 'so3') or biastype in ('muscle', 'dcmotor', 'so3'):
        kind = gaintype if gaintype in ('muscle', 'dcmotor', 'pid') else 'unknown'
        return kind, 'unknown'
    if gaintype in ('user', 'affine') or biastype == 'user':
        return 'unknown', 'unknown'

    # Position servo: gainprm[0] = kp > 0, biasprm = [0, -kp, -kv, ...].
    if (
        gaintype == 'fixed'
        and biastype == 'affine'
        and g0 > 0.0
        and b1 < 0.0
        and abs(b0) <= 1e-9
        and math.isclose(g0, -b1, rel_tol=1e-4, abs_tol=1e-9)
    ):
        space = _target_space_kind()
        if unit_gear:
            if space in ('hinge', 'hinge_tendon'):
                return 'position', 'rad'
            if space in ('slide', 'slide_tendon', 'spatial_tendon'):
                return 'position', 'm'
        return 'position', 'unknown'

    # Velocity servo: gainprm[0] = kv > 0, biasprm = [0, 0, -kv, ...].
    if (
        gaintype == 'fixed'
        and biastype == 'affine'
        and g0 > 0.0
        and abs(b0) <= 1e-9
        and abs(b1) <= 1e-9
        and b2 < 0.0
        and math.isclose(g0, -b2, rel_tol=1e-4, abs_tol=1e-9)
    ):
        space = _target_space_kind()
        if unit_gear:
            if space in ('hinge', 'hinge_tendon'):
                return 'velocity', 'rad/s'
            if space in ('slide', 'slide_tendon', 'spatial_tendon'):
                return 'velocity', 'm/s'
        return 'velocity', 'unknown'

    # Direct motor / force-torque actuator: gaintype == 'fixed' and biastype == 'none'.
    if gaintype == 'fixed' and biastype == 'none':
        space = _target_space_kind()
        unit_gain = math.isclose(g0, 1.0, rel_tol=1e-6, abs_tol=1e-9)
        if space in ('hinge', 'hinge_tendon'):
            return 'torque', ('N*m' if (unit_gear and unit_gain) else 'unknown')
        if space in ('slide', 'slide_tendon', 'spatial_tendon'):
            return 'force', ('N' if (unit_gear and unit_gain) else 'unknown')
        return 'force_or_torque', 'unknown'

    return 'unknown', 'unknown'


def _summarize_friction_triplets(np: Any, model: Any, geom_ids: list[int]) -> dict[str, Any]:
    """Summarize MuJoCo geom_friction [slide, torsion, roll] min/median/max over geom_ids."""
    if not geom_ids:
        return {'geom_count': 0, 'slide': None, 'torsion': None, 'roll': None}
    arr = np.asarray([model.geom_friction[int(g)] for g in geom_ids], dtype=np.float64).reshape(-1, 3)
    out: dict[str, Any] = {'geom_count': int(len(geom_ids))}
    for idx, label in ((0, 'slide'), (1, 'torsion'), (2, 'roll')):
        col = arr[:, idx]
        out[label] = {
            'min': round(float(np.min(col)), 6),
            'median': round(float(np.median(col)), 6),
            'max': round(float(np.max(col)), 6),
        }
    return out


def _summarize_solref_solimp(np: Any, model: Any, geom_ids: list[int]) -> dict[str, Any]:
    """Summarize MuJoCo contact solver parameters (geom_solref, geom_solimp) over geom_ids."""
    if not geom_ids:
        return {
            'scope': 'simulated_mujoco_parameters',
            'geom_count': 0,
            'solref_min': None,
            'solref_median': None,
            'solref_max': None,
            'solimp_min': None,
            'solimp_median': None,
            'solimp_max': None,
            'unique_solref': [],
            'unique_solimp': [],
        }
    sr = np.asarray([model.geom_solref[int(g)] for g in geom_ids], dtype=np.float64).reshape(-1, 2)
    si = np.asarray([model.geom_solimp[int(g)] for g in geom_ids], dtype=np.float64).reshape(-1, 5)
    uniq_sr: list[list[float]] = []
    seen_sr: set[tuple[float, ...]] = set()
    for row in sr:
        key = tuple(round(float(v), 6) for v in row)
        if key not in seen_sr:
            seen_sr.add(key)
            uniq_sr.append(list(key))
    uniq_si: list[list[float]] = []
    seen_si: set[tuple[float, ...]] = set()
    for row in si:
        key = tuple(round(float(v), 6) for v in row)
        if key not in seen_si:
            seen_si.add(key)
            uniq_si.append(list(key))
    return {
        'scope': 'simulated_mujoco_parameters',
        'geom_count': int(len(geom_ids)),
        'solref_min': [round(float(v), 6) for v in np.min(sr, axis=0)],
        'solref_median': [round(float(v), 6) for v in np.median(sr, axis=0)],
        'solref_max': [round(float(v), 6) for v in np.max(sr, axis=0)],
        'solimp_min': [round(float(v), 6) for v in np.min(si, axis=0)],
        'solimp_median': [round(float(v), 6) for v in np.median(si, axis=0)],
        'solimp_max': [round(float(v), 6) for v in np.max(si, axis=0)],
        'unique_solref': uniq_sr,
        'unique_solimp': uniq_si,
    }


def build_hand_model_summary_card(
    mujoco: Any,
    np: Any,
    model: Any,
    hand_models_map: dict[str, Any],
    *,
    hand_meta_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a purely model-derived, read-only summary card of hand kinematics, actuation, coupling, and sim friction."""
    jnt_type_map = _mj_enum_name_map(getattr(mujoco, 'mjtJoint', None), 'mjJNT_')
    trn_type_map = _mj_enum_name_map(getattr(mujoco, 'mjtTrn', None), 'mjTRN_')
    gain_type_map = _mj_enum_name_map(getattr(mujoco, 'mjtGain', None), 'mjGAIN_')
    bias_type_map = _mj_enum_name_map(getattr(mujoco, 'mjtBias', None), 'mjBIAS_')
    eq_type_map = _mj_enum_name_map(getattr(mujoco, 'mjtEq', None), 'mjEQ_')

    wrap_joint = int(mujoco.mjtWrap.mjWRAP_JOINT)
    wrap_site = int(mujoco.mjtWrap.mjWRAP_SITE)
    wrap_sphere = int(mujoco.mjtWrap.mjWRAP_SPHERE)
    wrap_cylinder = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
    jnt_free = int(mujoco.mjtJoint.mjJNT_FREE)
    eq_joint = int(mujoco.mjtEq.mjEQ_JOINT)
    eq_tendon = int(mujoco.mjtEq.mjEQ_TENDON)
    has_eq_active0 = hasattr(model, 'eq_active0')

    hands_out: dict[str, Any] = {}
    meta_src = hand_meta_map if isinstance(hand_meta_map, dict) else {}

    for side, hm in (hand_models_map or {}).items():
        side_str = str(side)
        meta = meta_src.get(side_str) if isinstance(meta_src.get(side_str), dict) else {}
        root_bid = int(hm.get('root_body_id', -1))
        free_jid = int(hm.get('free_joint_id', -1))

        listed_jids = [int(j) for j in (hm.get('joint_ids') or ()) if 0 <= int(j) < int(model.njnt)]
        for jn in (meta.get('joint_names') or ()):
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(jn)))
            if jid >= 0 and jid not in listed_jids:
                listed_jids.append(jid)

        hand_geom_ids = [int(g) for g in (hm.get('all_geom_ids') or ()) if 0 <= int(g) < int(model.ngeom)]
        if root_bid >= 0:
            hand_bodies = _body_descendants(model, root_bid)
            if not hand_geom_ids:
                hand_geom_ids = _body_tree_geoms(model, root_bid)
        else:
            hand_bodies = (
                {int(model.jnt_bodyid[j]) for j in listed_jids}
                | {int(model.geom_bodyid[g]) for g in hand_geom_ids}
            )
        hand_geom_set = set(hand_geom_ids)
        hand_site_set = {
            s for s in range(int(model.nsite))
            if int(model.site_bodyid[s]) in hand_bodies
        }

        # Collect all hand joints: listed joints first, then any additional non-free subtree joints (e.g. passive).
        hand_jids: list[int] = list(listed_jids)
        hand_jids_seen = set(hand_jids)
        for jid in range(int(model.njnt)):
            if jid in hand_jids_seen or jid == free_jid:
                continue
            if int(model.jnt_bodyid[jid]) in hand_bodies and int(model.jnt_type[jid]) != jnt_free:
                hand_jids.append(jid)
                hand_jids_seen.add(jid)
        hand_all_jids = set(hand_jids) | ({free_jid} if free_jid >= 0 else set())

        # 1. Scan tendons referencing this hand's joints, sites, or geoms.
        tendons_out: list[dict[str, Any]] = []
        hand_tendon_ids: set[int] = set()
        tendon_meta_for_act: dict[int, dict[str, Any]] = {}
        n_tendon = int(getattr(model, 'ntendon', 0))
        for tid in range(n_tendon):
            adr = int(model.tendon_adr[tid])
            num = int(model.tendon_num[tid])
            touches_hand = False
            is_fixed = False
            fixed_jids: list[int] = []
            fixed_coefs: dict[str, float] = {}
            spatial_bodies: list[int] = []
            for w in range(adr, adr + num):
                wtype = int(model.wrap_type[w])
                wobj = int(model.wrap_objid[w])
                if wtype == wrap_joint:
                    is_fixed = True
                    if 0 <= wobj < int(model.njnt):
                        if wobj in hand_all_jids:
                            touches_hand = True
                        if wobj not in fixed_jids:
                            fixed_jids.append(wobj)
                        jname = model.joint(wobj).name or f'joint_{wobj}'
                        fixed_coefs[jname] = round(float(model.wrap_prm[w]), 6)
                elif wtype == wrap_site:
                    if wobj in hand_site_set:
                        touches_hand = True
                        spatial_bodies.append(int(model.site_bodyid[wobj]))
                elif wtype in (wrap_sphere, wrap_cylinder):
                    if wobj in hand_geom_set or (
                        0 <= wobj < int(model.ngeom) and int(model.geom_bodyid[wobj]) in hand_bodies
                    ):
                        touches_hand = True
                        spatial_bodies.append(int(model.geom_bodyid[wobj]))
            if not touches_hand:
                continue
            hand_tendon_ids.add(tid)
            coupled_jids: list[int] = []
            if is_fixed:
                coupled_jids = [j for j in fixed_jids if j in hand_all_jids]
            elif spatial_bodies:
                uniq_bodies = list(dict.fromkeys(spatial_bodies))
                lca = _lowest_common_ancestor_body(model, uniq_bodies) if len(uniq_bodies) >= 2 else (
                    root_bid if root_bid >= 0 else 0
                )
                seen_cj: set[int] = set()
                for b in uniq_bodies:
                    for cb in _body_path_to_ancestor(model, b, lca):
                        if cb == lca or cb not in hand_bodies:
                            continue
                        j_adr = int(model.body_jntadr[cb])
                        j_num = int(model.body_jntnum[cb])
                        for j in range(j_adr, j_adr + j_num):
                            if j in hand_jids_seen and j not in seen_cj:
                                seen_cj.add(j)
                                coupled_jids.append(j)
            coupled_joint_names = [model.joint(j).name or f'joint_{j}' for j in coupled_jids]
            coupled_jtypes = [jnt_type_map.get(int(model.jnt_type[j]), 'unknown') for j in coupled_jids]
            t_kind = 'fixed' if is_fixed else 'spatial'
            t_lim = bool(model.tendon_limited[tid])
            t_rng = (
                [round(float(model.tendon_range[tid, 0]), 6), round(float(model.tendon_range[tid, 1]), 6)]
                if t_lim
                else None
            )
            t_stiff_arr = getattr(model, 'tendon_stiffness', None)
            t_damp_arr = getattr(model, 'tendon_damping', None)
            t_stiff = round(float(t_stiff_arr[tid]), 6) if t_stiff_arr is not None else 0.0
            t_damp = round(float(t_damp_arr[tid]), 6) if t_damp_arr is not None else 0.0
            t_entry: dict[str, Any] = {
                'name': model.tendon(tid).name or f'tendon_{tid}',
                'tendon_id': int(tid),
                'kind': t_kind,
                'limited': t_lim,
                'range': t_rng,
                'stiffness': t_stiff,
                'damping': t_damp,
                'coupled_joints': coupled_joint_names,
                'wrap_count': int(num),
            }
            if fixed_coefs:
                t_entry['joint_coefs'] = fixed_coefs
            tendons_out.append(t_entry)
            tendon_meta_for_act[tid] = {'kind': t_kind, 'joint_types': coupled_jtypes}

        # 2. Scan equality couplings (mjEQ_JOINT / mjEQ_TENDON) involving this hand's joints or tendons.
        equality_out: list[dict[str, Any]] = []
        for eqid in range(int(getattr(model, 'neq', 0))):
            etype_int = int(model.eq_type[eqid])
            if etype_int not in (eq_joint, eq_tendon):
                continue
            o1 = int(model.eq_obj1id[eqid])
            o2 = int(model.eq_obj2id[eqid])
            if etype_int == eq_joint:
                if o1 not in hand_all_jids and o2 not in hand_all_jids:
                    continue
                obj1_name = (model.joint(o1).name or f'joint_{o1}') if 0 <= o1 < int(model.njnt) else None
                obj2_name = (model.joint(o2).name or f'joint_{o2}') if 0 <= o2 < int(model.njnt) else None
            else:
                if o1 not in hand_tendon_ids and o2 not in hand_tendon_ids:
                    continue
                obj1_name = (model.tendon(o1).name or f'tendon_{o1}') if 0 <= o1 < n_tendon else None
                obj2_name = (model.tendon(o2).name or f'tendon_{o2}') if 0 <= o2 < n_tendon else None
            eq_name = model.equality(eqid).name if hasattr(model, 'equality') else ''
            polycoef = [round(float(v), 6) for v in model.eq_data[eqid, :5]]
            equality_out.append({
                'name': eq_name or f'eq_{eqid}',
                'type': eq_type_map.get(etype_int, 'unknown'),
                'obj1': obj1_name,
                'obj2': obj2_name,
                'polycoef': polycoef,
                'active0': bool(model.eq_active0[eqid]) if has_eq_active0 else True,
            })

        # 3. Scan actuators targeting this hand's joints, tendons, sites, or bodies.
        listed_aids = [int(a) for a in (hm.get('actuator_ids') or ()) if 0 <= int(a) < int(model.nu)]
        for an in (meta.get('actuator_names') or ()):
            aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(an)))
            if aid >= 0 and aid not in listed_aids:
                listed_aids.append(aid)
        hand_aids: list[int] = list(listed_aids)
        hand_aids_seen = set(hand_aids)
        for aid in range(int(model.nu)):
            if aid in hand_aids_seen:
                continue
            trntype = trn_type_map.get(int(model.actuator_trntype[aid]), 'unknown')
            tid0 = int(model.actuator_trnid[aid, 0])
            tid1 = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
            belongs = False
            if trntype in ('joint', 'jointinparent') and tid0 in hand_all_jids:
                belongs = True
            elif trntype == 'tendon' and tid0 in hand_tendon_ids:
                belongs = True
            elif trntype == 'site' and tid0 in hand_site_set:
                belongs = True
            elif trntype == 'body' and tid0 in hand_bodies:
                belongs = True
            elif trntype == 'slidercrank' and (tid0 in hand_site_set or tid1 in hand_site_set):
                belongs = True
            if belongs:
                hand_aids.append(aid)
                hand_aids_seen.add(aid)

        actuators_out: list[dict[str, Any]] = []
        non_unit_gear_actuators: list[dict[str, Any]] = []
        directly_actuated_jids: set[int] = set()
        pos_ctrl_bounds_by_jid: dict[int, list[tuple[float, float]]] = {}

        for aid in hand_aids:
            trntype = trn_type_map.get(int(model.actuator_trntype[aid]), 'unknown')
            gaintype = gain_type_map.get(int(model.actuator_gaintype[aid]), 'unknown')
            biastype = bias_type_map.get(int(model.actuator_biastype[aid]), 'unknown')
            tid0 = int(model.actuator_trnid[aid, 0])
            target_name: str | None = None
            if trntype in ('joint', 'jointinparent') and 0 <= tid0 < int(model.njnt):
                target_name = model.joint(tid0).name or f'joint_{tid0}'
                directly_actuated_jids.add(tid0)
            elif trntype == 'tendon' and 0 <= tid0 < n_tendon:
                target_name = model.tendon(tid0).name or f'tendon_{tid0}'
            elif trntype == 'site' and 0 <= tid0 < int(model.nsite):
                target_name = model.site(tid0).name or f'site_{tid0}'
            elif trntype == 'body' and 0 <= tid0 < int(model.nbody):
                target_name = model.body(tid0).name or f'body_{tid0}'
            elif trntype == 'slidercrank' and 0 <= tid0 < int(model.nsite):
                target_name = model.site(tid0).name or f'site_{tid0}'

            ctrllim = bool(model.actuator_ctrllimited[aid])
            ctrlrng = (
                [round(float(model.actuator_ctrlrange[aid, 0]), 6), round(float(model.actuator_ctrlrange[aid, 1]), 6)]
                if ctrllim
                else None
            )
            forcelim = bool(model.actuator_forcelimited[aid])
            forcerng = (
                [round(float(model.actuator_forcerange[aid, 0]), 6), round(float(model.actuator_forcerange[aid, 1]), 6)]
                if forcelim
                else None
            )
            gear_list = [round(float(v), 6) for v in model.actuator_gear[aid]]
            input_kind, input_unit = _infer_actuator_input_kind_and_unit(
                mujoco,
                model,
                aid,
                trntype=trntype,
                gaintype=gaintype,
                biastype=biastype,
                jnt_type_map=jnt_type_map,
                tendon_info_map=tendon_meta_for_act,
            )
            aname = model.actuator(aid).name or f'actuator_{aid}'
            act_entry = {
                'name': aname,
                'actuator_id': int(aid),
                'trntype': trntype,
                'target_name': target_name,
                'ctrllimited': ctrllim,
                'ctrlrange': ctrlrng,
                'forcelimited': forcelim,
                'forcerange': forcerng,
                'gear': gear_list,
                'gaintype': gaintype,
                'biastype': biastype,
                'input_kind': input_kind,
                'input_unit': input_unit,
            }
            actuators_out.append(act_entry)

            is_unit_gear = bool(
                math.isclose(float(model.actuator_gear[aid, 0]), 1.0, rel_tol=1e-6, abs_tol=1e-6)
                and all(abs(float(model.actuator_gear[aid, k])) <= 1e-9 for k in range(1, len(gear_list)))
            )
            if not is_unit_gear:
                non_unit_gear_actuators.append({
                    'name': aname,
                    'trntype': trntype,
                    'target_name': target_name,
                    'gear': gear_list,
                })

            if (
                trntype in ('joint', 'jointinparent')
                and input_kind == 'position'
                and ctrllim
                and 0 <= tid0 < int(model.njnt)
                and abs(float(model.actuator_gear[aid, 0])) > 1e-12
            ):
                g_scale = float(model.actuator_gear[aid, 0])
                q_c0 = float(model.actuator_ctrlrange[aid, 0]) / g_scale
                q_c1 = float(model.actuator_ctrlrange[aid, 1]) / g_scale
                pos_ctrl_bounds_by_jid.setdefault(tid0, []).append((min(q_c0, q_c1), max(q_c0, q_c1)))

        # 4. Build per-joint range & dynamics records.
        joint_ranges_out: list[dict[str, Any]] = []
        underactuated_joints: list[str] = []
        for jid in hand_jids:
            jname = model.joint(jid).name or f'joint_{jid}'
            jtype = jnt_type_map.get(int(model.jnt_type[jid]), 'unknown')
            unit = _joint_unit_for_type(jtype)
            jlim = bool(model.jnt_limited[jid])
            jrng = (
                [round(float(model.jnt_range[jid, 0]), 6), round(float(model.jnt_range[jid, 1]), 6)]
                if jlim
                else None
            )
            eff_lo: float | None = float(model.jnt_range[jid, 0]) if jlim else None
            eff_hi: float | None = float(model.jnt_range[jid, 1]) if jlim else None
            for c_lo, c_hi in pos_ctrl_bounds_by_jid.get(jid, ()):
                eff_lo = c_lo if eff_lo is None else max(eff_lo, c_lo)
                eff_hi = c_hi if eff_hi is None else min(eff_hi, c_hi)
            if eff_lo is not None and eff_hi is not None:
                if eff_hi < eff_lo:
                    mid = 0.5 * (eff_lo + eff_hi)
                    eff_lo, eff_hi = mid, mid
                eff_rng: list[float] | None = [round(eff_lo, 6), round(eff_hi, 6)]
            else:
                eff_rng = None

            dadr = int(model.jnt_dofadr[jid])
            ndof = 1 if jtype in ('hinge', 'slide') else (3 if jtype == 'ball' else (6 if jtype == 'free' else 0))
            if dadr >= 0 and ndof == 1:
                damp_val: float | list[float] | None = round(float(model.dof_damping[dadr]), 6)
                arm_val: float | list[float] | None = round(float(model.dof_armature[dadr]), 6)
            elif dadr >= 0 and ndof > 1:
                damp_val = [round(float(model.dof_damping[dadr + k]), 6) for k in range(ndof)]
                arm_val = [round(float(model.dof_armature[dadr + k]), 6) for k in range(ndof)]
            else:
                damp_val = None
                arm_val = None

            joint_ranges_out.append({
                'name': jname,
                'joint_id': int(jid),
                'joint_type': jtype,
                'unit': unit,
                'jnt_limited': jlim,
                'jnt_range': jrng,
                'effective_range': eff_rng,
                'dof_damping': damp_val,
                'dof_armature': arm_val,
            })
            if jid not in directly_actuated_jids:
                underactuated_joints.append(jname)

        # 5. Simulated friction & contact solver parameters across collision geoms and explicit <pair> overrides.
        col_geoms = [
            g for g in hand_geom_ids
            if int(model.geom_contype[g]) or int(model.geom_conaffinity[g])
        ]
        col_geom_set = set(col_geoms)
        per_region_friction: dict[str, Any] = {}
        for rname, rinfo in (hm.get('regions') or {}).items():
            r_col = [int(g) for g in (rinfo.get('geom_ids') or ()) if int(g) in col_geom_set]
            per_region_friction[str(rname)] = _summarize_friction_triplets(np, model, r_col)

        pair_overrides: list[dict[str, Any]] = []
        for pid in range(int(getattr(model, 'npair', 0))):
            g1 = int(model.pair_geom1[pid])
            g2 = int(model.pair_geom2[pid])
            if g1 not in hand_geom_set and g2 not in hand_geom_set:
                continue
            pair_overrides.append({
                'pair_id': int(pid),
                'geom1': _geom_name(model, g1),
                'geom2': _geom_name(model, g2),
                'friction': [round(float(v), 6) for v in model.pair_friction[pid]],
                'solref': [round(float(v), 6) for v in model.pair_solref[pid]],
                'solimp': [round(float(v), 6) for v in model.pair_solimp[pid]],
            })

        hands_out[side_str] = {
            'side': side_str,
            'joint_ranges': joint_ranges_out,
            'actuators': actuators_out,
            'transmission_coupling': {
                'has_tendons': bool(tendons_out),
                'has_equality_coupling': bool(equality_out),
                'tendons': tendons_out,
                'equality_couplings': equality_out,
                'non_unit_gear_actuators': non_unit_gear_actuators,
                'underactuated_joints': underactuated_joints,
            },
            'simulated_friction': {
                'scope': 'simulated_mujoco_parameters',
                'overall': _summarize_friction_triplets(np, model, col_geoms),
                'per_region': per_region_friction,
                'explicit_pair_overrides': pair_overrides,
                'solref_solimp_summary': _summarize_solref_solimp(np, model, col_geoms),
            },
            'real_world_compliance': 'unknown',
            'real_world_friction_calibrated': 'unknown',
        }

    return {
        'schema': HAND_MODEL_SUMMARY_SCHEMA,
        'status': 'ok',
        'scope': 'simulated_mujoco_parameters',
        'real_world_compliance': 'unknown',
        'real_world_friction_calibrated': 'unknown',
        'hands': hands_out,
    }


def _interp_se3(np, poses: 'np.ndarray', times: 'np.ndarray', t_query: float) -> 'np.ndarray':
    """Interpolate SE(3) track at t_query using linear translation + shortest-arc SLERP."""
    from scipy.spatial.transform import Rotation

    if len(times) == 1 or t_query <= float(times[0]):
        return np.asarray(poses[0], dtype=np.float64).copy()
    if t_query >= float(times[-1]):
        return np.asarray(poses[-1], dtype=np.float64).copy()
    hi = int(np.searchsorted(times, t_query, side='right'))
    hi = max(1, min(hi, len(times) - 1))
    lo = hi - 1
    dt = float(times[hi] - times[lo])
    alpha = 0.0 if dt <= 1e-12 else float((t_query - times[lo]) / dt)
    T0 = np.asarray(poses[lo], dtype=np.float64)
    T1 = np.asarray(poses[hi], dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    rel_rv = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()
    out[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec(alpha * rel_rv).as_matrix()
    return out


def _sample_retained(controls, frames, times, hand_meta, source_frames, outside):
    """Interpolate the parent commands at source timestamps for read-only comparison."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    ids = np.asarray(source_frames)
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu' or outside not in ('error', 'hold'):
        raise ValueError('Expected source frame IDs and outside="error" or "hold"')
    index = {frame: i for i, frame in enumerate(frames)}
    if times is None or any(f not in index for f in ids):
        raise ValueError('Unbound source frame or timestamp')
    query = np.asarray(times)[[index[f] for f in ids]]
    # There are N+1 state boundaries. Command i is applied at boundary i.
    t = controls['reference_time_s'][:-1]
    if not len(t) or not np.isfinite(query).all() or not np.all(np.diff(t) > 0):
        raise ValueError('Ambiguous reference times. Inspect ctx.retained_controls using actual_time_s')
    held = ids[(query < t[0]) | (query > t[-1])].tolist()
    if held and outside == 'error':
        raise ValueError(f'Frame {held[0]} outside retained command starts [{t[0]}, {t[-1]}]')
    wrists, q = {}, {}
    for i, side in enumerate(controls['hand_order']):
        poses = np.tile(np.eye(4), (len(t), 1, 1))
        poses[:, :3, 3] = controls['wrist_position_world_m'][:, i]
        quat = controls['wrist_quaternion_wxyz'][:, i]
        poses[:, :3, :3] = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        wrists[side] = np.stack([_interp_se3(np, poses, t, ts) for ts in query])
        channels = [controls['actuator_names'].index(name) for name in hand_meta[side]['actuator_names']]
        q[side] = np.column_stack([np.interp(query, t, controls['actuator_target'][:, j]) for j in channels])
    return dict(status='reference_only', parent_compiled_digest=controls['parent_compiled_digest'],
                source_frames=ids.tolist(), time_s=query, held_frames=held, hand_wrists=wrists, hand_q=q)


def _se3_velocity(np, poses: 'np.ndarray', times: 'np.ndarray', idx: int) -> tuple['np.ndarray', 'np.ndarray']:
    """Finite-difference world linear & angular velocity at index idx."""
    from scipy.spatial.transform import Rotation

    n = len(times)
    if n <= 1:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    i0 = max(0, idx - 1)
    i1 = min(n - 1, idx + 1)
    dt = float(times[i1] - times[i0])
    if dt <= 1e-9:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    T0 = np.asarray(poses[i0], dtype=np.float64)
    T1 = np.asarray(poses[i1], dtype=np.float64)
    v = (T1[:3, 3] - T0[:3, 3]) / dt
    # World-frame angular velocity: R1 = exp(w * dt) @ R0
    w = Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec() / dt
    return v, w


def _resolve_hand_wrist_drive(mujoco, model, root_body_id: int, free_joint_id: int) -> tuple[list[int], int, int]:
    """Resolve either 6-DoF site+refsite wrist actuators or a unique active weld equality."""
    if root_body_id < 0 or free_joint_id < 0:
        return [], -1, -1
    first = int(model.body_jntadr[root_body_id])
    count = int(model.body_jntnum[root_body_id])
    if count != 1 or int(model.jnt_type[first]) != int(mujoco.mjtJoint.mjJNT_FREE):
        return [], -1, -1
    free_dof = int(model.jnt_dofadr[first])
    wrist_aids = []
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_SITE):
            continue
        sid = int(model.actuator_trnid[aid, 0])
        rid = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
        if sid < 0 or rid < 0:
            continue
        if int(model.site_bodyid[sid]) != root_body_id:
            continue
        if int(model.body_mocapid[int(model.site_bodyid[rid])]) < 0:
            continue
        wrist_aids.append(int(aid))
    if len(wrist_aids) == 6:
        return wrist_aids, -1, free_dof
    eqs = [
        i for i in range(int(model.neq))
        if int(model.eq_type[i]) == int(mujoco.mjtEq.mjEQ_WELD)
        and root_body_id in (int(model.eq_obj1id[i]), int(model.eq_obj2id[i]))
    ]
    if len(eqs) != 1:
        return [], -1, -1
    return [], int(eqs[0]), free_dof


def _measure_wrist_weld_wrench(
    mujoco,
    np,
    model,
    data,
    root_body_id: int,
    eqid: int,
    free_dof_adr: int,
    gen_buf: 'np.ndarray',
    jacp_buf: 'np.ndarray',
    jacr_buf: 'np.ndarray',
    wrist_aids: list[int] | None = None,
) -> tuple[float | None, float | None]:
    """Compute world-frame wrist force/torque norm from 6-DoF site drive or weld reaction."""
    if wrist_aids and len(wrist_aids) == 6:
        body_pos = np.asarray(data.xpos[int(root_body_id)], dtype=np.float64)
        force = np.zeros(3, dtype=np.float64)
        torque = np.zeros(3, dtype=np.float64)
        for aid in wrist_aids:
            a = int(aid)
            sid = int(model.actuator_trnid[a, 0])
            rid = int(model.actuator_trnid[a, 1]) if model.actuator_trnid.shape[1] > 1 else -1
            ref_idx = rid if rid >= 0 else sid
            rot_ref = np.asarray(data.site_xmat[ref_idx], dtype=np.float64).reshape(3, 3)
            fa = float(data.actuator_force[a])
            gear = np.asarray(model.actuator_gear[a], dtype=np.float64)
            f_w = fa * (rot_ref @ gear[:3])
            t_w = fa * (rot_ref @ gear[3:]) + np.cross(np.asarray(data.site_xpos[sid], dtype=np.float64) - body_pos, f_w)
            force += f_w
            torque += t_w
        if not (bool(np.isfinite(force).all()) and bool(np.isfinite(torque).all())):
            return None, None
        return float(np.linalg.norm(force)), float(np.linalg.norm(torque))
    if eqid < 0 or free_dof_adr < 0 or int(data.nefc) <= 0:
        return None, None
    efc_type = np.asarray(data.efc_type)
    efc_id = np.asarray(data.efc_id)
    rows = (efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (efc_id == eqid)
    if not bool(rows.any()):
        return None, None
    lam = np.where(rows, np.asarray(data.efc_force, dtype=np.float64), 0.0)
    gen_buf[:] = 0.0
    mujoco.mj_mulJacTVec(model, data, gen_buf, lam)
    jacp_buf[:] = 0.0
    jacr_buf[:] = 0.0
    mujoco.mj_jacBody(model, data, jacp_buf, jacr_buf, root_body_id)
    jacobian = np.concatenate(
        (jacp_buf[:, free_dof_adr:free_dof_adr + 6], jacr_buf[:, free_dof_adr:free_dof_adr + 6]),
        axis=0,
    )
    try:
        wrench = np.linalg.solve(jacobian.T, gen_buf[free_dof_adr:free_dof_adr + 6])
    except np.linalg.LinAlgError:
        return None, None
    if not bool(np.isfinite(wrench).all()):
        return None, None
    return float(np.linalg.norm(wrench[:3])), float(np.linalg.norm(wrench[3:]))


def _normalize_coupling_policy(policy) -> tuple[dict | None, dict | None]:
    """Extract (preview_cfg, classification_cfg) from a full coupling_policy or preview cfg dict."""
    if not isinstance(policy, dict):
        return None, None
    if isinstance(policy.get('preview'), dict):
        preview_cfg = dict(policy['preview'])
        class_cfg = dict(policy.get('classification') or {})
    elif 'position_kp_n_m' in policy:
        preview_cfg = dict(policy)
        class_cfg = {}
    else:
        return None, None
    required = (
        'position_kp_n_m', 'position_kd_n_s_m',
        'rotation_kp_nm_rad', 'rotation_kd_nm_s_rad',
        'max_force_n', 'max_torque_nm',
        'position_error_limit_m', 'rotation_error_limit_rad',
        'gravity_compensation',
    )
    if not all(k in preview_cfg for k in required):
        return None, None
    class_cfg.setdefault('contact_force_n', 0.05)
    return preview_cfg, class_cfg


def _decode_str_array(val) -> list[str] | None:
    if val is None:
        return None
    if isinstance(val, dict):
        return [str(k) for k in val.keys()]
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    try:
        import numpy as np
        arr = np.asarray(val).reshape(-1)
        return [str(x) for x in arr.tolist()]
    except Exception:
        return None


_VALID_SINGLE_ROLLOUT_MODES = ('kinematic_object_pd', 'unaided_object_pd', 'privileged_object_pd')
_VALID_INIT_FROM = ('auto', 'real_checkpoint', 'rehearsal_state', 'reference_pose', 'unaided_prefix_replay', 'formal_reset')
VALID_INIT_STATE_ORIGINS = (
    'pass2_real_checkpoint',
    'unaided_prefix_replay',
    'rehearsal_state_npz',
    'reference_pose_reset',
    'formal_reset',
    'unknown',
)
BASELINE_PRIOR_EDITS_WARNING = 'baseline_includes_prior_edits_use_original_unedited_for_clean_control'


def compute_hand_tracks_sha256(hand_wrists: dict | None, hand_q: dict | None) -> str | None:
    """Compute a deterministic 64-hex SHA-256 digest over sorted hands' wrist + q arrays."""
    import numpy as np

    w_map = hand_wrists if isinstance(hand_wrists, dict) else {}
    q_map = hand_q if isinstance(hand_q, dict) else {}
    sides = sorted(set(map(str, w_map.keys())) | set(map(str, q_map.keys())))
    if not sides:
        return None
    hasher = hashlib.sha256()
    for side in sides:
        hasher.update(f'hand:{side}\n'.encode('utf-8'))
        if side in w_map and w_map[side] is not None:
            w = np.ascontiguousarray(np.asarray(w_map[side], dtype=np.float64) + 0.0)
            hasher.update(f'wrist:{w.shape}\n'.encode('utf-8'))
            hasher.update(w.tobytes())
        else:
            hasher.update(b'wrist:none\n')
        if side in q_map and q_map[side] is not None:
            q = np.ascontiguousarray(np.asarray(q_map[side], dtype=np.float64) + 0.0)
            hasher.update(f'q:{q.shape}\n'.encode('utf-8'))
            hasher.update(q.tobytes())
        else:
            hasher.update(b'q:none\n')
    return hasher.hexdigest()


def _classify_init_state_provenance(
    init_source: str | None,
    *,
    init_state_kind: str | None = None,
    init_velocity: str | None = None,
    last_rehearsal_meta: dict | None = None,
    prefix_used_edited_track: bool = False,
) -> tuple[str, list[str]]:
    """Map rollout init_source to canonical init_state_origin + honest evidence_limitations."""
    meta = last_rehearsal_meta if isinstance(last_rehearsal_meta, dict) else {}
    limitations: list[str] = []
    if init_source == 'real_checkpoint':
        origin = 'pass2_real_checkpoint'
    elif init_source == 'unaided_prefix_replay':
        origin = 'unaided_prefix_replay'
        if prefix_used_edited_track:
            limitations.append('unaided_prefix_replayed_with_prior_edits')
    elif init_source == 'formal_reset':
        origin = 'formal_reset'
    elif init_source == 'rehearsal_state':
        if (
            meta.get('init_state_origin') == 'unaided_prefix_replay'
            or (
                meta.get('rollout_mode') == 'unaided'
                and meta.get('privileged_rehearsal_ran') is False
            )
        ):
            origin = 'unaided_prefix_replay'
        else:
            origin = 'rehearsal_state_npz'
            if meta.get('privileged_rehearsal_ran') is not False:
                limitations.append('initialized_from_rehearsal_state_npz_may_include_prior_privileged_assistance')
            if init_state_kind == 'reconstructed':
                limitations.append('rehearsal_state_reconstructed_from_logged_poses_not_raw_qpos_qvel')
    elif init_source == 'reference_pose':
        origin = 'reference_pose_reset'
        limitations.append('initialized_from_reference_pose_reset_not_unaided_prefix')
        if init_velocity == 'zero':
            limitations.append('zero_initial_velocities_at_reference_pose_reset')
    else:
        origin = 'unknown'
        limitations.append('init_state_origin_unverified')
        if init_source == 'current_data_state':
            limitations.append('initialized_from_current_data_state_not_unaided_prefix')
    return origin, limitations


def _run_unaided_prefix_to_fork(
    *,
    model,
    base_qpos,
    base_ctrl,
    base_mocap_pos,
    base_mocap_quat,
    formal_reset_state=None,
    entities: list[str],
    entity_bodies_map: dict[str, str],
    hand_models_map: dict[str, dict],
    source_times_s,
    prefix_hand_wrists: dict,
    prefix_hand_q: dict,
    fork_i0: int,
    start_native_step: int | None,
    remaining_step_budget: int,
    prefix_used_edited_track: bool = False,
) -> tuple[dict | None, dict | None, int]:
    """Step an isolated MjData from t=0 formal_reset to fork_i0 with 100% zero object external forces."""
    import mujoco
    import numpy as np
    from library.coupling_modes import build_native_clock
    from library.model import PoseSampler, pose_quaternion
    from library.physical_probe_base import (
        check_step_health,
        collect_object_body_ids,
        restore_probe_state,
        snapshot_warnings,
        strip_object_external_forces,
    )

    dt = float(model.opt.timestep)
    if not (math.isfinite(dt) and dt > 0.0):
        return None, {'status': 'unmeasured', 'reason': 'Invalid model timestep'}, 0

    times_all = np.asarray(source_times_s, dtype=np.float64).reshape(-1)
    source_t, actual_t, native_times, total_native_steps = build_native_clock(times_all, dt)
    t_fork_rel = float(source_t[fork_i0])
    if start_native_step is not None:
        ti_fork = int(start_native_step)
    else:
        ti_fork = int(np.argmin(np.abs(native_times - t_fork_rel)))
    if not (0 <= ti_fork <= total_native_steps):
        return None, {
            'status': 'unmeasured',
            'reason': f'Requested fork native step {ti_fork} out of range [0, {total_native_steps}]',
        }, 0
    if ti_fork > int(remaining_step_budget):
        return None, {
            'status': 'unmeasured',
            'reason': (
                f'Unaided prefix replay requires {ti_fork} steps, exceeding remaining '
                f'probe step budget ({int(remaining_step_budget)})'
            ),
        }, 0

    free_root_bids = []
    for ent in entities:
        body_name = entity_bodies_map.get(ent)
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)) if body_name else -1
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent))
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent}'))
        if bid < 0:
            continue
        is_free = int(model.body_jntnum[bid]) > 0 and int(model.jnt_type[int(model.body_jntadr[bid])]) == int(mujoco.mjtJoint.mjJNT_FREE)
        if is_free:
            free_root_bids.append(bid)
    all_obj_body_ids = collect_object_body_ids(model, free_root_bids)
    hand_order = list(hand_models_map.keys())

    d_pre = mujoco.MjData(model)
    d_pre.qpos[:] = base_qpos
    d_pre.qvel[:] = 0.0
    if int(model.nu) > 0:
        d_pre.ctrl[:] = base_ctrl
    if int(model.nmocap) > 0 and len(base_mocap_pos):
        d_pre.mocap_pos[:] = base_mocap_pos
        d_pre.mocap_quat[:] = base_mocap_quat
    if formal_reset_state is None:
        return None, dict(status='unmeasured', reason='Missing formal reset integration state'), 0
    mujoco.mj_setState(model, d_pre, formal_reset_state, mujoco.mjtState.mjSTATE_INTEGRATION)
    if abs(d_pre.time) > 1e-9:
        return None, dict(status='unmeasured', reason='Prefix requires a t=0 formal reset'), 0

    if ti_fork == 0:
        snapshot = {
            'integration_state': formal_reset_state.copy(),
            'qpos': d_pre.qpos.copy(),
            'qvel': d_pre.qvel.copy(),
            'qacc_warmstart': d_pre.qacc_warmstart.copy(),
            'act': d_pre.act.copy() if int(model.na) > 0 else np.zeros(0, dtype=np.float64),
            'ctrl': d_pre.ctrl.copy() if int(model.nu) > 0 else np.zeros(0, dtype=np.float64),
            'mocap_pos': d_pre.mocap_pos.copy() if int(model.nmocap) > 0 else np.zeros((0, 3), dtype=np.float64),
            'mocap_quat': d_pre.mocap_quat.copy() if int(model.nmocap) > 0 else np.zeros((0, 4), dtype=np.float64),
            'time_s': 0.0,
        }
        return {
            'snapshot': snapshot,
            'init_source': 'formal_reset',
            'init_state_kind': 'formal_reset_t0',
            'init_step': 0,
            'init_time_s': float(native_times[0]),
            'init_dt_err_ms': 0.0,
            'init_frame_dt_err_ms': abs(float(native_times[0]) - t_fork_rel) * 1000.0,
            'init_note': 'Initialized directly from formal_reset at t=0.0000s (native_step=0, 0 unaided prefix steps required).',
            'aligned_native_clock': True,
            'prefix_used_edited_track': False,
            'prefix_steps_run': 0,
        }, None, 0

    hand_samplers = {side: PoseSampler(source_t, prefix_hand_wrists[side]) for side in hand_order}
    prefix_times = native_times[:ti_fork + 1]
    q_prefix_by_hand = {
        side: np.stack(
            [np.interp(prefix_times, source_t, prefix_hand_q[side][:, c]) for c in range(len(hand_models_map[side]['actuator_ids']))],
            axis=-1,
        )
        if len(hand_models_map[side]['actuator_ids']) else np.zeros((len(prefix_times), 0), dtype=np.float64)
        for side in hand_order
    }

    steps_run = 0
    for ti in range(ti_fork):
        t_cur = float(prefix_times[ti])
        strip_object_external_forces(model, d_pre, all_obj_body_ids)
        for side in hand_order:
            hm = hand_models_map[side]
            wt = hand_samplers[side].at(t_cur)
            d_pre.mocap_pos[hm['mocap_id']] = wt[:3, 3]
            d_pre.mocap_quat[hm['mocap_id']] = pose_quaternion(wt, native=True)
            qt = q_prefix_by_hand[side][ti]
            for col, aid in enumerate(hm['actuator_ids']):
                d_pre.ctrl[aid] = float(qt[col])
        w_step = snapshot_warnings(d_pre)
        mujoco.mj_step(model, d_pre)
        steps_run += 1
        step_health = check_step_health(model, d_pre, w_step, float((ti + 1) * dt))
        if not step_health['ok']:
            return None, {
                'status': step_health['status'],
                'reason': f'Unaided prefix replay halted at native_step={ti} ({step_health["status"]})',
            }, steps_run

    t_fork_exact = float(native_times[ti_fork])
    fork_state = np.empty_like(formal_reset_state)
    mujoco.mj_getState(model, d_pre, fork_state, mujoco.mjtState.mjSTATE_INTEGRATION)
    snapshot = {
        'integration_state': fork_state,
        'qpos': d_pre.qpos.copy(),
        'qvel': d_pre.qvel.copy(),
        'qacc_warmstart': d_pre.qacc_warmstart.copy(),
        'act': d_pre.act.copy() if int(model.na) > 0 else np.zeros(0, dtype=np.float64),
        'ctrl': d_pre.ctrl.copy() if int(model.nu) > 0 else np.zeros(0, dtype=np.float64),
        'mocap_pos': d_pre.mocap_pos.copy() if int(model.nmocap) > 0 else np.zeros((0, 3), dtype=np.float64),
        'mocap_quat': d_pre.mocap_quat.copy() if int(model.nmocap) > 0 else np.zeros((0, 4), dtype=np.float64),
        'time_s': float(d_pre.time),
    }
    frame_dt_err_ms = abs(t_fork_exact - t_fork_rel) * 1000.0
    note = (
        f'Initialized from {steps_run}-step unaided prefix replay (zero external object forces) '
        f'from t=0.0000s to t={t_fork_exact:.4f}s (native_step={ti_fork}, |dt_frame|={frame_dt_err_ms:.2f} ms).'
    )
    return {
        'snapshot': snapshot,
        'init_source': 'unaided_prefix_replay',
        'init_state_kind': 'unaided_prefix_qpos_qvel',
        'init_step': int(ti_fork),
        'init_time_s': t_fork_exact,
        'init_dt_err_ms': 0.0,
        'init_frame_dt_err_ms': float(frame_dt_err_ms),
        'init_note': note,
        'aligned_native_clock': True,
        'prefix_used_edited_track': bool(prefix_used_edited_track),
        'prefix_steps_run': int(steps_run),
    }, None, steps_run


def _unmeasured_rollout_result(mode: str, reason: str, *, status: str = 'unmeasured', **extra) -> dict:
    """Structured non-ok rollout return dict with safe empty containers so callers never crash on missing keys."""
    out = {
        'status': status,
        'mode': mode,
        'reason': reason,
        'unmeasured_reason': reason,
        'init_state_origin': 'unknown',
        'evidence_limitations': ['init_state_origin_unverified'],
        'steps_run': 0,
        'halted_on_exceed': False,
        'first_exceed': None,
        'object_motion': {},
        'hand_tracking': {},
        'contact_load_summary': {},
        'hand_env_contacts': [],
        'hand_object_contacts': [],
    }
    out.update(extra)
    return out


def _resolve_rollout_modes(mode: str, modes) -> tuple[tuple[str, ...], bool]:
    """Validate single or multi-mode rollout specification (supports 'dual_privileged_and_unaided' alias)."""
    if modes is not None:
        if isinstance(modes, str) or not isinstance(modes, (list, tuple)) or not modes:
            raise ValueError('modes must be a non-empty list/tuple of rollout mode names')
        resolved = []
        for m in modes:
            if m not in _VALID_SINGLE_ROLLOUT_MODES:
                raise ValueError(
                    f'Unsupported mode {m!r} in modes; expected subset of {_VALID_SINGLE_ROLLOUT_MODES}'
                )
            if m not in resolved:
                resolved.append(m)
        return tuple(resolved), True
    if mode == 'dual_privileged_and_unaided':
        return ('privileged_object_pd', 'unaided_object_pd'), True
    if mode not in _VALID_SINGLE_ROLLOUT_MODES:
        raise ValueError(
            'mode must be "kinematic_object_pd", "unaided_object_pd", "privileged_object_pd", '
            'or "dual_privileged_and_unaided"'
        )
    return (mode,), False


def _integration_state_sha256(model, data) -> str:
    """Compute full 64-hex SHA-256 over MuJoCo mjSTATE_INTEGRATION matching bimanual.state_hash."""
    import mujoco
    import numpy as np

    buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION), dtype=np.float64)
    mujoco.mj_getState(model, data, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    return hashlib.sha256(buf.astype('<f8', copy=False).tobytes()).hexdigest()


def _prepare_real_checkpoint_init(
    *,
    model,
    real_checkpoint_state: dict | None,
    source_t,
    native_times,
    i0: int,
    start_native_step: int | None,
    model_sha256: str | None = None,
) -> tuple[dict | None, str | None]:
    """Validate and materialize a trusted Pass-2 real committed END checkpoint for Stage 3 rollout."""
    import mujoco
    import numpy as np

    if not isinstance(real_checkpoint_state, dict):
        return None, 'No real_checkpoint_state was provided to probe context'

    exp_model_sha = real_checkpoint_state.get('compiled_model_sha256') or real_checkpoint_state.get('model_sha256')
    if exp_model_sha and model_sha256 and str(exp_model_sha) != str(model_sha256):
        return None, (
            f'real_checkpoint compiled_model_sha256 ({exp_model_sha}) differs from '
            f'active Stage 3 model_sha256 ({model_sha256})'
        )

    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    expected_state_size = int(mujoco.mj_stateSize(model, state_spec))
    d_tmp = mujoco.MjData(model)
    mujoco.mj_resetData(model, d_tmp)

    raw_integ = real_checkpoint_state.get('integration_state')
    if raw_integ is None:
        return None, 'real_checkpoint requires hash-bound integration_state'
    integ_arr = np.asarray(raw_integ, dtype=np.float64).reshape(-1)
    if integ_arr.shape != (expected_state_size,) or not np.isfinite(integ_arr).all():
        return None, f'real_checkpoint integration_state has invalid shape/values, expected ({expected_state_size},)'
    mujoco.mj_setState(model, d_tmp, integ_arr, state_spec)
    raw_ctrl = real_checkpoint_state.get('prev_ctrl')
    if raw_ctrl is not None and not np.array_equal(d_tmp.ctrl, np.asarray(raw_ctrl, dtype=np.float64)):
        return None, 'real_checkpoint previous control differs from integration_state'

    actual_sha = _integration_state_sha256(model, d_tmp)
    exp_sha = real_checkpoint_state.get('state_sha256')
    if exp_sha is not None:
        exp_sha = str(exp_sha).strip()
    if exp_sha and actual_sha != exp_sha:
        return None, (
            f'real_checkpoint integration_state SHA-256 mismatch: restored {actual_sha} != declared {exp_sha}'
        )
    if not exp_sha:
        return None, 'real_checkpoint requires hash-bound integration_state'
    sha_verified = actual_sha == exp_sha

    ref_time_s = real_checkpoint_state.get('reference_time_s')
    act_time_s = real_checkpoint_state.get('actual_time_s')
    real_ckpt_native_step = real_checkpoint_state.get('native_step')
    if (not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
                for x in (ref_time_s, act_time_s))
            or type(real_ckpt_native_step) is not int or real_ckpt_native_step < 0
            or abs(d_tmp.time - act_time_s) > 1e-7
            or abs(real_ckpt_native_step * model.opt.timestep - act_time_s) > 1e-7):
        return None, 'real_checkpoint actual clock differs from integration state or native_step'
    t0_rel = float(source_t[i0])
    if start_native_step is not None and start_native_step != real_ckpt_native_step:
        return None, 'real_checkpoint requested native_step differs from executed END'
    if (ref_time_s < t0_rel - 1e-9 or ref_time_s > float(source_t[-1]) + 1e-9
            or (i0 + 1 < len(source_t) and ref_time_s >= float(source_t[i0 + 1]) - 1e-9)):
        return None, 'real_checkpoint reference clock outside requested source interval'
    ti_ckpt = int(np.argmin(np.abs(native_times - ref_time_s)))
    aligned_clock = bool(abs(float(native_times[ti_ckpt]) - ref_time_s) <= 1e-9)
    init_dt_err_ms = abs(float(native_times[ti_ckpt]) - ref_time_s) * 1000.0
    init_frame_dt_err_ms = abs(ref_time_s - t0_rel) * 1000.0

    snapshot = {
        'qpos': d_tmp.qpos.copy(),
        'qvel': d_tmp.qvel.copy(),
        'qacc_warmstart': d_tmp.qacc_warmstart.copy(),
        'act': d_tmp.act.copy() if int(model.na) > 0 else np.zeros(0, dtype=np.float64),
        'ctrl': d_tmp.ctrl.copy() if int(model.nu) > 0 else np.zeros(0, dtype=np.float64),
        'mocap_pos': d_tmp.mocap_pos.copy() if int(model.nmocap) > 0 else np.zeros((0, 3), dtype=np.float64),
        'mocap_quat': d_tmp.mocap_quat.copy() if int(model.nmocap) > 0 else np.zeros((0, 4), dtype=np.float64),
        'time_s': float(act_time_s),
        'integration_state': integ_arr.copy(),
    }
    return {
        'snapshot': snapshot,
        'init_source': 'real_checkpoint',
        'init_state_kind': 'pass2_committed_end',
        'init_step': int(ti_ckpt) if aligned_clock else None,
        'real_checkpoint_native_step': real_ckpt_native_step,
        'init_time_s': float(ref_time_s),
        'actual_time_s': float(act_time_s),
        'reference_time_s': float(ref_time_s),
        'state_sha256': actual_sha,
        'expected_state_sha256': exp_sha,
        'state_sha256_verified': sha_verified,
        'init_dt_err_ms': float(init_dt_err_ms),
        'init_frame_dt_err_ms': float(init_frame_dt_err_ms),
        'init_note': (
            f'Initialized directly from trusted Pass-2 real committed END checkpoint '
            f'(state_sha256={actual_sha[:16]}..., ref_step={ti_ckpt if aligned_clock else "unaligned"}, '
            f'exec_native_step={real_ckpt_native_step}, ref_t={ref_time_s:.4f}s, actual_t={act_time_s:.4f}s).'
        ),
        'aligned_native_clock': bool(aligned_clock),
        'prefix_used_edited_track': False,
    }, None


def _execute_local_rollout(
    *,
    model,
    base_qpos,
    base_ctrl,
    base_mocap_pos,
    base_mocap_quat,
    formal_reset_state=None,
    entities: list[str],
    entity_bodies_map: dict[str, str],
    hand_models_map: dict[str, dict],
    geom_to_hand_region: dict[int, tuple[str, str]],
    source_frames: list[int],
    source_times_s,
    poses_src: dict,
    eff_wrists: dict,
    eff_q: dict,
    init_hand_wrists: dict | None = None,
    init_hand_q: dict | None = None,
    last_rehearsal: dict | None,
    last_rehearsal_meta: dict | None,
    semantic_spec: dict | None,
    policy: dict | None,
    i0: int,
    i1: int,
    mode: str,
    init_velocity: str,
    init_from: str,
    max_steps: int | None,
    start_native_step: int | None,
    end_native_step: int | None,
    stop_on_exceed: bool,
    remaining_step_budget: int,
    state_ref: str | None = None,
    candidate_ref: str | None = None,
    model_sha256: str | None = None,
    precomputed_init_state: dict | None = None,
    real_checkpoint_state: dict | None = None,
) -> tuple[dict, int]:
    """Run one isolated MuJoCo local rollout (shared by ctx.rollout_window and ctx.rollout_candidates)."""
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from library.coupling_modes import (
        NEAR_INTERACTION_DISTANCE_M,
        NearGeometry,
        PreviewActuation,
        build_native_clock,
        compute_privileged_object_wrench,
        evaluate_object_tracking_step,
        interaction_masks,
        pose7,
        resolve_preview_tracking_bounds,
        scripted_assistance,
        velocity,
    )
    from library.model import PoseSampler, body_pose, pose_quaternion
    from library.phase_interactions import active_phases, compile_phases
    from library.physical_probe_base import (
        check_step_health,
        collect_object_body_ids,
        make_evidence_binding,
        restore_probe_state,
        separate_measured_missing,
        snapshot_warnings,
        strip_object_external_forces,
    )

    dt = float(model.opt.timestep)
    if not (math.isfinite(dt) and dt > 0.0):
        return _unmeasured_rollout_result(mode, 'Invalid model timestep'), 0

    times_all = np.asarray(source_times_s, dtype=np.float64).reshape(-1)
    source_t, actual_t, native_times, total_native_steps = build_native_clock(times_all, dt)
    t0_rel = float(source_t[i0])
    t1_rel = float(source_t[i1])

    preview_cfg, class_cfg = _normalize_coupling_policy(policy)
    if mode == 'privileged_object_pd' and preview_cfg is None:
        return _unmeasured_rollout_result(
            mode,
            'privileged_object_pd requires explicit coupling_policy (bound from deployment, rehearsal metadata, or policy= argument)',
        ), 0

    free_obj_info = {}
    free_obj_body_ids = {}
    free_obj_geoms = {}
    static_geom_to_ent = {}
    obj_geom_to_ent = {}
    for ent in entities:
        body_name = entity_bodies_map.get(ent)
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)) if body_name else -1
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent))
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent}'))
        if bid < 0:
            continue
        egeoms = _body_tree_geoms(model, bid)
        is_free = int(model.body_jntnum[bid]) > 0 and int(model.jnt_type[int(model.body_jntadr[bid])]) == int(mujoco.mjtJoint.mjJNT_FREE)
        if is_free:
            jid = int(model.body_jntadr[bid])
            free_obj_info[ent] = (bid, jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]))
            free_obj_body_ids[ent] = collect_object_body_ids(model, [bid])
            free_obj_geoms[ent] = np.asarray(egeoms, dtype=int)
            for g in egeoms:
                obj_geom_to_ent[int(g)] = ent
        else:
            for g in egeoms:
                static_geom_to_ent[int(g)] = ent

    # Include unassigned static colliding geoms (e.g., worldbody rgb_source_support) as 'environment'.
    _known_hand_geoms = set(int(g) for hm in hand_models_map.values() for g in hm.get('all_geom_ids', ()))
    for _g in range(int(model.ngeom)):
        if (
            (int(model.geom_contype[_g]) or int(model.geom_conaffinity[_g]))
            and _g not in _known_hand_geoms
            and _g not in obj_geom_to_ent
            and _g not in static_geom_to_ent
        ):
            static_geom_to_ent[_g] = 'environment'

    free_ent_order = list(free_obj_info.keys())
    all_obj_body_ids = collect_object_body_ids(model, [info[0] for info in free_obj_info.values()])
    hand_order = list(hand_models_map.keys())
    n_free = len(free_ent_order)
    n_hands = len(hand_order)

    d_sim = mujoco.MjData(model)
    d_sim.qpos[:] = base_qpos
    d_sim.qvel[:] = 0.0
    d_sim.ctrl[:] = base_ctrl
    if len(base_mocap_pos):
        d_sim.mocap_pos[:] = base_mocap_pos
        d_sim.mocap_quat[:] = base_mocap_quat

    quat_buf = np.empty(4, dtype=np.float64)
    last_rehearsal_meta_map = dict(last_rehearsal_meta) if isinstance(last_rehearsal_meta, dict) else {}

    def _try_init_rehearsal_state():
        reh = last_rehearsal
        if not isinstance(reh, dict):
            return False, None, None, None, None, None, None, False, None, None

        # Path A: direct full MuJoCo qpos/qvel (+ optional qacc_warmstart/act/excursion) state trajectory.
        if 'qpos' in reh and 'qvel' in reh:
            t_raw = reh.get('state_time_s')
            if t_raw is None:
                t_raw = reh.get('reference_time_s')
            if t_raw is None:
                t_raw = reh.get('t')
            if t_raw is not None:
                reh_t = np.asarray(t_raw, dtype=np.float64).reshape(-1)
                qpos_arr = np.asarray(reh['qpos'], dtype=np.float64)
                qvel_arr = np.asarray(reh['qvel'], dtype=np.float64)
                if (
                    len(reh_t) > 0 and bool(np.isfinite(reh_t).all())
                    and qpos_arr.ndim == 2 and qvel_arr.ndim == 2
                    and qpos_arr.shape[1] == int(model.nq) and qvel_arr.shape[1] == int(model.nv)
                ):
                    if start_native_step is not None:
                        ti = int(start_native_step)
                        if not (0 <= ti < len(reh_t) and ti < len(qpos_arr) and ti < len(qvel_arr)):
                            ti = -1
                        t_req = float(reh_t[ti]) if ti >= 0 else t0_rel
                    else:
                        n_avail = min(len(reh_t), len(qpos_arr), len(qvel_arr))
                        ti = int(np.argmin(np.abs(reh_t[:n_avail] - t0_rel))) if n_avail > 0 else -1
                        t_req = t0_rel
                    if (
                        ti >= 0
                        and ti < len(qpos_arr) and ti < len(qvel_arr)
                        and abs(float(reh_t[ti]) - t_req) <= max(0.02, 2.0 * dt)
                        and bool(np.isfinite(qpos_arr[ti]).all()) and bool(np.isfinite(qvel_arr[ti]).all())
                    ):
                        d_sim.qpos[:] = qpos_arr[ti]
                        d_sim.qvel[:] = qvel_arr[ti]
                        if 'qacc_warmstart' in reh:
                            qws = np.asarray(reh['qacc_warmstart'], dtype=np.float64)
                            if qws.ndim == 2 and ti < len(qws) and qws.shape[1] == int(model.nv) and bool(np.isfinite(qws[ti]).all()):
                                d_sim.qacc_warmstart[:] = qws[ti]
                        if int(model.na) > 0 and 'act' in reh:
                            act_arr = np.asarray(reh['act'], dtype=np.float64)
                            if act_arr.ndim == 2 and ti < len(act_arr) and act_arr.shape[1] == int(model.na) and bool(np.isfinite(act_arr[ti]).all()):
                                d_sim.act[:] = act_arr[ti]
                        if 'native_time_s' in reh:
                            nt_arr = np.asarray(reh['native_time_s'], dtype=np.float64).reshape(-1)
                            if ti < len(nt_arr) and math.isfinite(float(nt_arr[ti])):
                                d_sim.time = float(nt_arr[ti])
                            else:
                                d_sim.time = float(reh_t[ti])
                        else:
                            d_sim.time = float(reh_t[ti])

                        # Restore per-entity excursion counters if saved.
                        restored_streak = np.zeros(n_free, dtype=np.int64)
                        restored_steps = np.zeros(n_free, dtype=np.int64)
                        reh_ents = _decode_str_array(reh.get('entities')) or _decode_str_array(last_rehearsal_meta_map.get('entities'))
                        if reh_ents and 'excursion_streak' in reh and 'excursion_steps' in reh:
                            es_arr = np.asarray(reh['excursion_streak'], dtype=np.int64)
                            et_arr = np.asarray(reh['excursion_steps'], dtype=np.int64)
                            if es_arr.ndim == 2 and et_arr.ndim == 2 and ti < len(es_arr) and ti < len(et_arr) and es_arr.shape[1] == len(reh_ents):
                                for oi, ent in enumerate(free_ent_order):
                                    if ent in reh_ents:
                                        src_oi = reh_ents.index(ent)
                                        restored_streak[oi] = int(es_arr[ti, src_oi])
                                        restored_steps[oi] = int(et_arr[ti, src_oi])

                        aligned_native = bool(
                            ti < len(native_times)
                            and abs(float(reh_t[ti]) - float(native_times[ti])) <= 1e-6
                        )
                        t_start_exact = float(native_times[ti]) if aligned_native else float(reh_t[ti])
                        dt_err_ms = abs(float(reh_t[ti]) - t_start_exact) * 1000.0
                        frame_dt_err_ms = abs(float(reh_t[ti]) - t_req) * 1000.0
                        note = (
                            f'Initialized from exact state-matched rehearsal trajectory qpos/qvel at '
                            f't={t_start_exact:.4f}s (native_step={ti}, |dt_state|={dt_err_ms:.3f} ms, '
                            f'|dt_frame|={frame_dt_err_ms:.2f} ms).'
                        )
                        return (
                            True, 'qpos_qvel', ti, t_start_exact, dt_err_ms, frame_dt_err_ms,
                            note, aligned_native, restored_streak, restored_steps,
                        )

        # Path B: reconstructed from recorded actual_body_pose + linear/angular velocities + hand actual state.
        t_raw = reh.get('reference_time_s')
        if t_raw is None:
            t_raw = reh.get('t')
        if t_raw is None:
            return False, None, None, None, None, None, None, False, None, None
        reh_t = np.asarray(t_raw, dtype=np.float64).reshape(-1)
        if len(reh_t) == 0 or not bool(np.isfinite(reh_t).all()):
            return False, None, None, None, None, None, None, False, None, None
        if start_native_step is not None:
            ti = int(start_native_step)
            if not (0 <= ti < len(reh_t)):
                return False, None, None, None, None, None, None, False, None, None
            t_req = float(reh_t[ti])
        else:
            ti = int(np.argmin(np.abs(reh_t - t0_rel)))
            t_req = t0_rel
        frame_dt_err = abs(float(reh_t[ti]) - t_req)
        if frame_dt_err > max(0.02, 2.0 * dt):
            return False, None, None, None, None, None, None, False, None, None

        cap_ents = _decode_str_array(last_rehearsal_meta_map.get('capture_entities')) or _decode_str_array(reh.get('capture_entities'))
        reh_hands = _decode_str_array(last_rehearsal_meta_map.get('hands')) or _decode_str_array(reh.get('hands'))
        if (
            isinstance(cap_ents, list) and cap_ents
            and 'actual_body_pose' in reh
            and 'actual_wrist_root_pose' in reh
            and 'q_actual' in reh
            and isinstance(reh_hands, list) and reh_hands
        ):
            bp = np.asarray(reh['actual_body_pose'], dtype=np.float64)
            wp = np.asarray(reh['actual_wrist_root_pose'], dtype=np.float64)
            qa = np.asarray(reh['q_actual'], dtype=np.float64)
            lv = np.asarray(reh['linear_velocity_world'], dtype=np.float64) if 'linear_velocity_world' in reh else None
            av = np.asarray(reh['angular_velocity_world'], dtype=np.float64) if 'angular_velocity_world' in reh else None
            expected_j = sum(len(hand_models_map[s]['joint_qpos_adrs']) for s in reh_hands if s in hand_models_map)
            if (
                bp.ndim == 3 and bp.shape[1] == len(cap_ents) and bp.shape[2] == 7 and ti < len(bp)
                and wp.ndim == 3 and wp.shape[1] == len(reh_hands) and wp.shape[2] == 7 and ti < len(wp)
                and qa.ndim == 2 and qa.shape[1] == expected_j and ti < len(qa)
                and all(ent in cap_ents for ent in free_obj_info)
                and all(s in reh_hands for s in hand_models_map)
            ):
                valid_quats = True
                for ent in free_obj_info:
                    ci = cap_ents.index(ent)
                    if not bool(np.isfinite(bp[ti, ci]).all()) or float(np.linalg.norm(bp[ti, ci, 3:7])) < 0.5:
                        valid_quats = False
                        break
                if valid_quats:
                    for side in hand_models_map:
                        hi = reh_hands.index(side)
                        if not bool(np.isfinite(wp[ti, hi]).all()) or float(np.linalg.norm(wp[ti, hi, 3:7])) < 0.5:
                            valid_quats = False
                            break
                if valid_quats:
                    rmat_buf = np.empty(9, dtype=np.float64)
                    for ent, (bid, jid, qadr, dadr) in free_obj_info.items():
                        ci = cap_ents.index(ent)
                        p7 = bp[ti, ci].copy()
                        p7[3:7] /= float(np.linalg.norm(p7[3:7]))
                        d_sim.qpos[qadr:qadr + 7] = p7
                        if lv is not None and ti < len(lv) and bool(np.isfinite(lv[ti, ci]).all()):
                            d_sim.qvel[dadr:dadr + 3] = lv[ti, ci]
                        if av is not None and ti < len(av) and bool(np.isfinite(av[ti, ci]).all()):
                            mujoco.mju_quat2Mat(rmat_buf, p7[3:7])
                            d_sim.qvel[dadr + 3:dadr + 6] = rmat_buf.reshape(3, 3).T @ av[ti, ci]
                    j_off = 0
                    i_lo_r, i_hi_r = max(0, ti - 1), min(len(reh_t) - 1, ti + 1)
                    dt_r = float(reh_t[i_hi_r] - reh_t[i_lo_r])
                    for hi, side in enumerate(reh_hands):
                        if side not in hand_models_map:
                            continue
                        hm = hand_models_map[side]
                        nj = len(hm['joint_qpos_adrs'])
                        p7 = wp[ti, hi].copy()
                        p7[3:7] /= float(np.linalg.norm(p7[3:7]))
                        d_sim.qpos[hm['free_qpos_adr']:hm['free_qpos_adr'] + 7] = p7
                        h_cap_key = f'hand:{side}'
                        if h_cap_key in cap_ents and lv is not None and av is not None and ti < len(lv):
                            hci = cap_ents.index(h_cap_key)
                            dadr = hm['free_dof_adr']
                            d_sim.qvel[dadr:dadr + 3] = lv[ti, hci]
                            mujoco.mju_quat2Mat(rmat_buf, p7[3:7])
                            d_sim.qvel[dadr + 3:dadr + 6] = rmat_buf.reshape(3, 3).T @ av[ti, hci]
                        q_slice = qa[ti, j_off:j_off + nj]
                        dq_slice = (qa[i_hi_r, j_off:j_off + nj] - qa[i_lo_r, j_off:j_off + nj]) / dt_r if dt_r > 1e-9 else np.zeros(nj)
                        j_off += nj
                        for col, (qadr, dadr) in enumerate(zip(hm['joint_qpos_adrs'], hm['joint_dof_adrs'])):
                            d_sim.qpos[qadr] = float(q_slice[col])
                            d_sim.qvel[dadr] = float(dq_slice[col])
                    aligned_native = bool(
                        ti < len(native_times)
                        and abs(float(reh_t[ti]) - float(native_times[ti])) <= 1e-6
                    )
                    t_start_exact = float(native_times[ti]) if aligned_native else float(reh_t[ti])
                    if 'native_time_s' in reh:
                        nt_arr = np.asarray(reh['native_time_s'], dtype=np.float64).reshape(-1)
                        d_sim.time = float(nt_arr[ti]) if (ti < len(nt_arr) and math.isfinite(float(nt_arr[ti]))) else (
                            float(actual_t[ti]) if (aligned_native and ti < len(actual_t)) else float(reh_t[ti])
                        )
                    else:
                        d_sim.time = float(actual_t[ti]) if (aligned_native and ti < len(actual_t)) else float(reh_t[ti])
                    dt_err_ms = abs(float(reh_t[ti]) - t_start_exact) * 1000.0
                    frame_dt_err_ms = frame_dt_err * 1000.0
                    note = (
                        f'Initialized from reconstructed state-matched rehearsal trajectory at '
                        f't={t_start_exact:.4f}s (native_step={ti}, |dt_state|={dt_err_ms:.3f} ms, '
                        f'|dt_frame|={frame_dt_err_ms:.2f} ms).'
                    )
                    return (
                        True, 'reconstructed', ti, t_start_exact, dt_err_ms, frame_dt_err_ms,
                        note, aligned_native, np.zeros(n_free, dtype=np.int64), np.zeros(n_free, dtype=np.int64),
                    )
        return False, None, None, None, None, None, None, False, None, None

    init_source = 'reference_pose'
    init_state_kind = 'reference_pose'
    init_step = None
    init_time_s = t0_rel
    init_dt_err_ms = 0.0
    init_frame_dt_err_ms = 0.0
    init_note = ''
    aligned_native_clock = False
    prefix_used_edited_track = False
    prefix_steps_executed = 0
    excursion_streak = np.zeros(n_free, dtype=np.int64)
    excursion_steps = np.zeros(n_free, dtype=np.int64)
    real_ckpt_integration_state = None
    real_ckpt_meta = None

    def _apply_snapshot_dict(src_state: dict) -> None:
        nonlocal init_source, init_state_kind, init_step, init_time_s
        nonlocal init_dt_err_ms, init_frame_dt_err_ms, init_note, aligned_native_clock
        nonlocal prefix_used_edited_track, real_ckpt_integration_state, real_ckpt_meta
        snap = src_state['snapshot']
        if snap.get('integration_state') is not None:
            real_ckpt_integration_state = np.asarray(snap['integration_state'], dtype=np.float64).copy()
            mujoco.mj_resetData(model, d_sim)
            mujoco.mj_setState(model, d_sim, real_ckpt_integration_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        else:
            d_sim.qpos[:] = snap['qpos']
            d_sim.qvel[:] = snap['qvel']
            if 'qacc_warmstart' in snap and len(snap['qacc_warmstart']) == int(model.nv):
                d_sim.qacc_warmstart[:] = snap['qacc_warmstart']
            if int(model.na) > 0 and 'act' in snap and len(snap['act']) == int(model.na):
                d_sim.act[:] = snap['act']
            if int(model.nmocap) > 0 and 'mocap_pos' in snap and len(snap['mocap_pos']) == int(model.nmocap):
                d_sim.mocap_pos[:] = snap['mocap_pos']
                d_sim.mocap_quat[:] = snap['mocap_quat']
            d_sim.time = float(snap['time_s'])
        if int(model.nu) > 0 and 'ctrl' in snap and len(snap['ctrl']) == int(model.nu):
            d_sim.ctrl[:] = snap['ctrl']
        init_source = str(src_state.get('init_source') or 'unaided_prefix_replay')
        init_state_kind = str(src_state.get('init_state_kind') or 'unaided_prefix_qpos_qvel')
        init_step = src_state.get('init_step')
        init_time_s = float(src_state.get('init_time_s', t0_rel))
        init_dt_err_ms = float(src_state.get('init_dt_err_ms', 0.0))
        init_frame_dt_err_ms = float(src_state.get('init_frame_dt_err_ms', 0.0))
        init_note = str(src_state.get('init_note') or '')
        aligned_native_clock = bool(src_state.get('aligned_native_clock', True))
        prefix_used_edited_track = bool(src_state.get('prefix_used_edited_track', False))
        if init_source == 'real_checkpoint':
            real_ckpt_meta = {
                'state_sha256': src_state.get('state_sha256'),
                'expected_state_sha256': src_state.get('expected_state_sha256'),
                'state_sha256_verified': src_state.get('state_sha256_verified'),
                'actual_time_s': src_state.get('actual_time_s'),
                'reference_time_s': src_state.get('reference_time_s'),
            }

    if (init_from == 'auto' and i0 == 0 and isinstance(real_checkpoint_state, dict)
            and real_checkpoint_state.get('is_formal_reset') is True):
        init_from = 'formal_reset'
    if isinstance(precomputed_init_state, dict) and isinstance(precomputed_init_state.get('snapshot'), dict):
        _apply_snapshot_dict(precomputed_init_state)
    elif init_from == 'real_checkpoint':
        ckpt_init, ckpt_err = _prepare_real_checkpoint_init(
            model=model,
            real_checkpoint_state=real_checkpoint_state,
            source_t=source_t,
            native_times=native_times,
            i0=i0,
            start_native_step=start_native_step,
            model_sha256=model_sha256,
        )
        if ckpt_err is not None or ckpt_init is None:
            return _unmeasured_rollout_result(
                mode,
                str(ckpt_err or 'real_checkpoint initialization failed'),
                init_source='real_checkpoint',
                init_state_kind='unavailable',
                init_state_origin='unknown',
                evidence_limitations=['init_state_origin_unverified'],
                init_step=None,
                init_time_s=None,
                init_dt_err_ms=None,
                init_note=str(ckpt_err or 'real_checkpoint initialization failed'),
            ), 0
        _apply_snapshot_dict(ckpt_init)
    elif init_from == 'formal_reset':
        if i0 != 0 or start_native_step not in (None, 0):
            return _unmeasured_rollout_result(
                mode,
                'init_from="formal_reset" requires start_frame at index 0 (t=0); use init_from="unaided_prefix_replay" to reach later frames without assistance',
                init_source='formal_reset',
                init_state_kind='unavailable',
                init_state_origin='unknown',
                evidence_limitations=['init_state_origin_unverified'],
                init_step=None,
                init_time_s=None,
                init_dt_err_ms=None,
                init_note='Requested formal_reset initialization at a non-zero frame; refusing to silently teleport.',
            ), 0
        if formal_reset_state is None:
            return _unmeasured_rollout_result(mode, 'Missing formal reset integration state'), 0
        real_ckpt_integration_state = formal_reset_state
        mujoco.mj_setState(model, d_sim, formal_reset_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        if abs(d_sim.time) > 1e-9:
            return _unmeasured_rollout_result(mode, 'Formal reset must be at t=0'), 0
        init_source = 'formal_reset'
        init_state_kind = 'formal_reset_t0'
        init_step = 0
        init_time_s = float(native_times[0])
        init_dt_err_ms = 0.0
        init_frame_dt_err_ms = abs(float(native_times[0]) - t0_rel) * 1000.0
        init_note = 'Initialized directly from formal_reset at t=0.0000s (native_step=0).'
        aligned_native_clock = True
    elif init_from == 'unaided_prefix_replay':
        pre_state, pre_err, pre_used = _run_unaided_prefix_to_fork(
            model=model,
            base_qpos=base_qpos, formal_reset_state=formal_reset_state,
            base_ctrl=base_ctrl,
            base_mocap_pos=base_mocap_pos,
            base_mocap_quat=base_mocap_quat,
            entities=entities,
            entity_bodies_map=entity_bodies_map,
            hand_models_map=hand_models_map,
            source_times_s=source_times_s,
            prefix_hand_wrists=init_hand_wrists if init_hand_wrists is not None else eff_wrists,
            prefix_hand_q=init_hand_q if init_hand_q is not None else eff_q,
            fork_i0=i0,
            start_native_step=start_native_step,
            remaining_step_budget=remaining_step_budget,
        )
        prefix_steps_executed = int(pre_used)
        if pre_err is not None or pre_state is None:
            return _unmeasured_rollout_result(
                mode,
                str((pre_err or {}).get('reason') or 'Unaided prefix replay failed'),
                status=str((pre_err or {}).get('status') or 'unmeasured'),
                init_source='unaided_prefix_replay',
                init_state_kind='unavailable',
                init_state_origin='unknown',
                evidence_limitations=['init_state_origin_unverified'],
                init_step=None,
                init_time_s=None,
                init_dt_err_ms=None,
                init_note=str((pre_err or {}).get('reason') or 'Unaided prefix replay failed'),
            ), prefix_steps_executed
        _apply_snapshot_dict(pre_state)
        remaining_step_budget = max(0, int(remaining_step_budget) - prefix_steps_executed)
    elif init_from in ('auto', 'rehearsal_state'):
        used_auto_real_ckpt = False
        if init_from == 'auto' and isinstance(real_checkpoint_state, dict):
            ckpt_ref_raw = real_checkpoint_state.get('reference_time_s')
            if (ckpt_ref_raw is not None and t0_rel - 1e-9 <= float(ckpt_ref_raw)
                    and (i0 + 1 == len(source_t) or float(ckpt_ref_raw) < float(source_t[i0 + 1]) - 1e-9)):
                ckpt_init, ckpt_err = _prepare_real_checkpoint_init(
                    model=model,
                    real_checkpoint_state=real_checkpoint_state,
                    source_t=source_t,
                    native_times=native_times,
                    i0=i0,
                    start_native_step=start_native_step,
                    model_sha256=model_sha256,
                )
                if ckpt_err is not None or ckpt_init is None:
                    # Fail-closed: NEVER silently downgrade a corrupt/mismatched real_checkpoint to synthetic reference_pose!
                    return _unmeasured_rollout_result(
                        mode,
                        ckpt_err or 'real_checkpoint initialization failed under init_from="auto"',
                        status='unmeasured',
                        init_source='real_checkpoint',
                        init_state_kind='invalid',
                        init_state_origin='pass2_real_checkpoint',
                        evidence_limitations=['real_checkpoint_validation_failed'],
                        init_step=None,
                        init_time_s=None,
                        init_dt_err_ms=None,
                        init_note='Aligned real_checkpoint failed validation under init_from="auto"; refusing silent fallback.',
                    ), 0
                _apply_snapshot_dict(ckpt_init)
                used_auto_real_ckpt = True
        if not used_auto_real_ckpt:
            (
                ok_reh, reh_kind, reh_step, reh_time_s, reh_dt_err_ms, reh_frame_dt_err_ms,
                reh_note, reh_aligned, r_streak, r_steps,
            ) = _try_init_rehearsal_state()
            if ok_reh:
                init_source = 'rehearsal_state'
                init_state_kind = reh_kind
                init_step = int(reh_step)
                init_time_s = float(reh_time_s)
                init_dt_err_ms = float(reh_dt_err_ms)
                init_frame_dt_err_ms = float(reh_frame_dt_err_ms)
                init_note = str(reh_note)
                aligned_native_clock = bool(reh_aligned)
                if r_streak is not None:
                    excursion_streak[:] = r_streak
                if r_steps is not None:
                    excursion_steps[:] = r_steps
            elif init_from == 'rehearsal_state':
                return _unmeasured_rollout_result(
                    mode,
                    'No state-matched rehearsal state available at start_frame',
                    init_source='rehearsal_state',
                    init_state_kind='unavailable',
                    init_state_origin='unknown',
                    evidence_limitations=['init_state_origin_unverified'],
                    init_step=None,
                    init_time_s=None,
                    init_dt_err_ms=None,
                    init_note='Requested rehearsal_state initialization, but no state-matched rehearsal trajectory covers start_frame.',
                ), 0

    if init_source == 'reference_pose':
        src_hand_w = init_hand_wrists if init_hand_wrists is not None else eff_wrists
        src_hand_q = init_hand_q if init_hand_q is not None else eff_q
        for ent, (bid, jid, qadr, dadr) in free_obj_info.items():
            track = poses_src.get(ent)
            if track is not None and i0 < len(track):
                _set_free_pose(mujoco, np, model, d_sim, jid, track[i0])
                if init_velocity == 'finite_diff':
                    v, w = _se3_velocity(np, track, source_t, i0)
                    d_sim.qvel[dadr:dadr + 3] = v
                    d_sim.qvel[dadr + 3:dadr + 6] = track[i0, :3, :3].T @ w
        for side, hm in hand_models_map.items():
            w_track_init = src_hand_w.get(side, eff_wrists[side])
            q_track_init = src_hand_q.get(side, eff_q[side])
            w0 = w_track_init[i0]
            _set_free_pose(mujoco, np, model, d_sim, hm['free_joint_id'], w0)
            mujoco.mju_mat2Quat(quat_buf, np.ascontiguousarray(w0[:3, :3], dtype=np.float64).reshape(9))
            d_sim.mocap_pos[hm['mocap_id']] = w0[:3, 3]
            d_sim.mocap_quat[hm['mocap_id']] = quat_buf
            if init_velocity == 'finite_diff':
                v, w = _se3_velocity(np, w_track_init, source_t, i0)
                dadr = hm['free_dof_adr']
                d_sim.qvel[dadr:dadr + 3] = v
                d_sim.qvel[dadr + 3:dadr + 6] = w0[:3, :3].T @ w
                i_lo, i_hi = max(0, i0 - 1), min(len(source_t) - 1, i0 + 1)
                dt_fd = float(source_t[i_hi] - source_t[i_lo])
                dq0 = (q_track_init[i_hi] - q_track_init[i_lo]) / dt_fd if dt_fd > 1e-9 else np.zeros(len(hm['joint_qpos_adrs']))
            else:
                dq0 = np.zeros(len(hm['joint_qpos_adrs']))
            q0 = q_track_init[i0]
            for col, (qadr, dadr, aid) in enumerate(zip(hm['joint_qpos_adrs'], hm['joint_dof_adrs'], hm['actuator_ids'])):
                d_sim.qpos[qadr] = float(q0[col])
                d_sim.qvel[dadr] = float(dq0[col])
                d_sim.ctrl[aid] = float(q0[col])
        vel_desc = 'zero initial velocities' if init_velocity == 'zero' else 'finite-difference reference velocities'
        init_origin_note = 'frozen shared baseline reference poses' if init_hand_wrists is not None else 'kinematic reference poses'
        init_note = (
            f'Initialized from {init_origin_note} with {vel_desc} '
            '(synthetic local-window start; not a continuation of a recorded rehearsal state).'
        )

    # Always synchronize d_sim.time (fixing Path B / reference_pose) and compute pre-step-0 state fingerprint.
    init_sim_time_s = (
        float(d_sim.time)
        if init_source in ('real_checkpoint', 'rehearsal_state', 'unaided_prefix_replay', 'formal_reset')
        else float(init_time_s)
    )
    init_state_sha256 = restore_probe_state(model, d_sim, time_s=init_sim_time_s)
    if real_ckpt_integration_state is not None:
        mujoco.mj_setState(model, d_sim, real_ckpt_integration_state, mujoco.mjtState.mjSTATE_INTEGRATION)
    integration_state_sha256 = _integration_state_sha256(model, d_sim)
    init_state_origin, evidence_limitations = _classify_init_state_provenance(
        init_source,
        init_state_kind=init_state_kind,
        init_velocity=init_velocity,
        last_rehearsal_meta=last_rehearsal_meta_map,
        prefix_used_edited_track=prefix_used_edited_track,
    )
    if init_source == 'real_checkpoint' and isinstance(real_ckpt_meta, dict) and real_ckpt_meta.get('state_sha256_verified') is False:
        evidence_limitations.append('real_checkpoint_state_sha256_mismatch_or_partial')

    # Build exact step clock & check step budget before stepping.
    if aligned_native_clock and init_step is not None:
        ti_start = int(init_step)
        if end_native_step is not None:
            ti_end = min(total_native_steps, max(ti_start + 1, int(end_native_step)))
        else:
            ti_end = int(np.argmin(np.abs(native_times - t1_rel)))
            if float(native_times[ti_end]) < t1_rel - 1e-9 and ti_end < total_native_steps:
                ti_end += 1
            ti_end = max(ti_start + 1, min(total_native_steps, ti_end))
        n_steps = ti_end - ti_start
        if max_steps is not None:
            n_steps = min(n_steps, max(1, int(max_steps)))
            ti_end = ti_start + n_steps
        step_times = native_times[ti_start:ti_end + 1]
        step_native_indices = list(range(ti_start, ti_end + 1))
        native_step_range = [int(ti_start), int(ti_end)]
    else:
        ti_start = None
        ti_end = None
        t_start_run = float(init_time_s)
        n_steps = max(1, int(round((t1_rel - t_start_run) / dt)))
        if max_steps is not None:
            n_steps = min(n_steps, max(1, int(max_steps)))
        step_times = np.minimum(t_start_run + np.arange(n_steps + 1, dtype=np.float64) * dt, source_t[-1])
        step_native_indices = [None] * len(step_times)
        native_step_range = None

    if n_steps > remaining_step_budget:
        return _unmeasured_rollout_result(
            mode,
            f'Window requires {n_steps} steps, exceeding remaining probe step budget ({remaining_step_budget})',
            init_source=init_source,
            init_state_kind=init_state_kind,
            init_state_origin=init_state_origin,
            evidence_limitations=list(evidence_limitations),
            init_step=init_step,
            init_time_s=round(float(init_time_s), 6),
            init_dt_err_ms=round(float(init_dt_err_ms), 4),
            init_note=init_note,
        ), prefix_steps_executed

    n_eval = len(step_times)
    hand_samplers = {side: PoseSampler(source_t, eff_wrists[side]) for side in hand_order}
    q_ref_by_hand = {
        side: np.stack(
            [np.interp(step_times, source_t, eff_q[side][:, c]) for c in range(len(hand_models_map[side]['actuator_ids']))],
            axis=-1,
        )
        if len(hand_models_map[side]['actuator_ids']) else np.zeros((n_eval, 0), dtype=np.float64)
        for side in hand_order
    }

    # Build canonical reference object poses & velocities on the exact same native clock slice.
    obj_samplers = {
        ent: PoseSampler(source_t, poses_src[ent])
        for ent in free_ent_order
        if ent in poses_src and len(poses_src[ent]) == len(source_t)
    }
    has_prev_sample = bool(aligned_native_clock and ti_start is not None and ti_start > 0)
    vel_times = native_times[ti_start - 1:ti_end + 1] if has_prev_sample else step_times
    obj_target_mats = {}
    obj_target_v = {}
    obj_target_w = {}
    for ent, sampler in obj_samplers.items():
        mats_full = np.stack([sampler.at(float(t_val)) for t_val in vel_times], axis=0)
        if len(vel_times) >= 2:
            t7_full = pose7(mats_full)[:, None, :]
            tv_full, tw_full = velocity(t7_full, vel_times)
            tv_full = tv_full[:, 0, :]
            tw_full = tw_full[:, 0, :]
        else:
            tv_full = np.zeros((len(vel_times), 3), dtype=np.float64)
            tw_full = np.zeros((len(vel_times), 3), dtype=np.float64)
        if has_prev_sample:
            obj_target_mats[ent] = mats_full[1:]
            obj_target_v[ent] = tv_full[1:]
            obj_target_w[ent] = tw_full[1:]
        else:
            obj_target_mats[ent] = mats_full
            obj_target_v[ent] = tv_full
            obj_target_w[ent] = tw_full

    # Build phase masks (declared, stationary, ballistic) & privileged assistance helpers.
    declared_mask = np.ones((n_eval, n_hands, n_free), dtype=bool)
    stationary_mask = np.zeros((n_eval, n_free), dtype=bool)
    ballistic_mask = np.zeros((n_eval, n_free), dtype=bool)
    semantic_phases_bound = False
    if isinstance(semantic_spec, dict) and isinstance(semantic_spec.get('entities'), dict) and source_frames:
        sem_ents = semantic_spec['entities']
        usable_ents = {
            ent: sem_ents[ent]
            for ent in free_ent_order
            if ent in sem_ents and isinstance(sem_ents[ent], dict) and sem_ents[ent].get('phases')
        }
        if usable_ents:
            try:
                phase_contract = compile_phases({'entities': usable_ents}, source_frames, source_t)
                decl_sub, _ = interaction_masks(phase_contract, step_times, hand_order, free_ent_order)
                declared_mask[:] = decl_sub
                for oi, ent in enumerate(free_ent_order):
                    if ent in phase_contract['entities']:
                        for ph, active in active_phases(phase_contract, ent, step_times):
                            ballistic_mask[active, oi] = bool(ph['ballistic'])
                            stationary_mask[active, oi] = bool(ph['stationary'])
                semantic_phases_bound = True
            except Exception:
                semantic_phases_bound = False

    tracking_bounds = resolve_preview_tracking_bounds(preview_cfg, len(native_times)) if preview_cfg is not None else None
    near_band = float(preview_cfg.get('near_interaction_distance_m', NEAR_INTERACTION_DISTANCE_M)) if preview_cfg is not None else NEAR_INTERACTION_DISTANCE_M

    # Build geom arrays matching coupling_modes.py for PreviewActuation & NearGeometry.
    geom_hand_arr = np.full(int(model.ngeom), -1, dtype=np.int32)
    geom_entity_arr = np.full(int(model.ngeom), -1, dtype=np.int32)
    geom_region_arr = np.full(int(model.ngeom), -1, dtype=np.int32)
    for hi, side in enumerate(hand_order):
        for g in hand_models_map[side]['all_geom_ids']:
            geom_hand_arr[int(g)] = hi
    free_objects_slot = {}
    for oi, ent in enumerate(free_ent_order):
        for g in free_obj_geoms[ent]:
            geom_entity_arr[int(g)] = oi
        free_objects_slot[oi] = oi
    hand_geoms_list = [np.asarray(hand_models_map[side]['all_geom_ids'], dtype=int) for side in hand_order]
    free_bool = np.ones(n_free, dtype=bool)
    if mode == 'privileged_object_pd':
        evidence = PreviewActuation(
            model, geom_entity_arr, geom_hand_arr, free_objects_slot,
            float(class_cfg['contact_force_n']), near_band,
        )
        near_geom = NearGeometry(model, geom_entity_arr, geom_hand_arr, geom_region_arr, list(range(n_free)))
    else:
        evidence = None
        near_geom = None

    # Pre-resolve 6-DoF wrist drives or wrist weld equalities for exact wrist reaction force tracking.
    hand_weld_info = {
        side: _resolve_hand_wrist_drive(mujoco, model, hm['root_body_id'], hm['free_joint_id'])
        for side, hm in hand_models_map.items()
    }
    gen_buf = np.zeros(int(model.nv), dtype=np.float64)
    w_jacp_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    w_jacr_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    pd_scalar = np.zeros(6, dtype=np.float64)
    pd_jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    pd_jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
    pd_inv_mass = np.empty_like(pd_jacr)
    measured_direct = np.zeros(n_free, dtype=bool)
    actuated = np.zeros(n_free, dtype=bool)

    env_rec: dict[tuple, dict] = {}
    obj_rec: dict[tuple, dict] = {}
    trk_rec = {
        s: dict(
            wrist_err_peak_m=0.0, wrist_dz_min_m=0.0, joint_err_peak_rad=0.0,
            worst_joint='', sat_hits=0, sat_total=0,
            wrist_force_peak_n=0.0, wrist_torque_peak_nm=0.0, wrist_force_valid=False,
        )
        for s in hand_order
    }
    hand_env_peak = {s: 0.0 for s in hand_order}
    hand_obj_peak = {s: 0.0 for s in hand_order}
    hand_by_obj_peak = {s: {ent: 0.0 for ent in free_ent_order} for s in hand_order}

    obj_stats = {
        ent: dict(
            p0_act=None,
            p0_ref=obj_target_mats[ent][0, :3, 3].copy() if ent in obj_target_mats else None,
            max_pos_err=0.0, end_pos_err=0.0, peak_pos_t=float(step_times[0]),
            max_rot_err=0.0, end_rot_err=0.0, peak_rot_t=float(step_times[0]),
            peak_total_force=0.0, peak_hand_force=0.0, peak_static_force=0.0, peak_obj_force=0.0,
            by_hand_peak={s: 0.0 for s in hand_order},
            peak_assist_force=0.0, peak_assist_torque=0.0,
            first_exceed=None,
            last_pos=None,
            last_ref_pos=None,
        )
        for ent in free_ent_order
    }

    cf = np.zeros(6, dtype=np.float64)
    grav_v = np.asarray(model.opt.gravity, dtype=np.float64)
    gn = float(np.linalg.norm(grav_v))
    up_vec = (-grav_v / gn) if gn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    steps_executed = 0
    valid_prefix_steps = 0
    last_eval_idx = 0
    halted_early = False
    health_status = 'ok'
    health_failed_step: int | None = None
    probe_warnings: dict[str, int] = {}
    clock_drift_max_s = 0.0
    stripped_force_peak_n = 0.0
    expected_sim_times = init_sim_time_s + np.arange(n_eval, dtype=np.float64) * dt

    for s_idx in range(n_eval):
        t_cur = float(step_times[s_idx])
        nat_ti = step_native_indices[s_idx]
        last_eval_idx = s_idx

        strip_info = strip_object_external_forces(model, d_sim, all_obj_body_ids)
        stripped_force_peak_n = max(stripped_force_peak_n, strip_info['max_stripped_force_n'])

        w_refs = {}
        q_refs = {}
        for side in hand_order:
            hm = hand_models_map[side]
            wt = hand_samplers[side].at(t_cur)
            w_refs[side] = wt
            d_sim.mocap_pos[hm['mocap_id']] = wt[:3, 3]
            d_sim.mocap_quat[hm['mocap_id']] = pose_quaternion(wt, native=True)
            qt = q_ref_by_hand[side][s_idx]
            q_refs[side] = qt
            for col, aid in enumerate(hm['actuator_ids']):
                d_sim.ctrl[aid] = float(qt[col])

        if mode == 'kinematic_object_pd':
            for ent, (bid, jid, qadr, dadr) in free_obj_info.items():
                if ent in obj_target_mats:
                    _set_free_pose(mujoco, np, model, d_sim, jid, obj_target_mats[ent][s_idx])
                    d_sim.qvel[dadr:dadr + 6] = 0.0

        w_fwd = snapshot_warnings(d_sim)
        mujoco.mj_forward(model, d_sim)
        fwd_health = check_step_health(model, d_sim, w_fwd, float(expected_sim_times[s_idx]))
        if math.isfinite(fwd_health['clock_drift_s']):
            clock_drift_max_s = max(clock_drift_max_s, fwd_health['clock_drift_s'])
        else:
            clock_drift_max_s = float('inf')
        if not fwd_health['ok']:
            for wk, wv in fwd_health['warnings_triggered'].items():
                probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
            health_status = fwd_health['status']
            health_failed_step = int(s_idx)
            break

        if s_idx == 0:
            for ent, (bid, _, _, _) in free_obj_info.items():
                obj_stats[ent]['p0_act'] = np.asarray(d_sim.xpos[bid], dtype=np.float64).copy()

        # Privileged assistance decision + tracking gate evaluation (exact coupling_modes.py order!).
        direct_loads = None
        if mode == 'privileged_object_pd':
            direct_loads = evidence.update(d_sim, measured_direct)
            nearby = np.zeros((n_hands, n_free), dtype=bool)
            for hi in range(n_hands):
                hgeoms = hand_geoms_list[hi]
                if not len(hgeoms):
                    continue
                for oi, ent in enumerate(free_ent_order):
                    ogeoms = free_obj_geoms[ent]
                    if not len(ogeoms):
                        continue
                    witness = near_geom.closest(d_sim, hgeoms, ogeoms, near_band)
                    if witness is not None and witness[0] <= near_band:
                        nearby[hi, oi] = True
            actuated[:] = scripted_assistance(
                free_bool, declared_mask[s_idx], nearby, direct_loads,
                stationary=stationary_mask[s_idx], ballistic=ballistic_mask[s_idx],
            )
        else:
            actuated[:] = False

        if mode in ('privileged_object_pd', 'unaided_object_pd'):
            exceed_triggered = False
            for oi, ent in enumerate(free_ent_order):
                bid = free_obj_info[ent][0]
                current = body_pose(d_sim, bid)
                st = obj_stats[ent]
                st['last_pos'] = current[:3, 3].copy()
                if ent not in obj_target_mats:
                    continue
                t_mat = obj_target_mats[ent][s_idx]
                st['last_ref_pos'] = t_mat[:3, 3].copy()
                error = t_mat[:3, 3] - current[:3, 3]
                angle = Rotation.from_matrix(t_mat[:3, :3] @ current[:3, :3].T).as_rotvec()
                pos_err = float(np.linalg.norm(error))
                rot_err = float(np.linalg.norm(angle))
                st['end_pos_err'] = pos_err
                st['end_rot_err'] = rot_err
                if pos_err >= st['max_pos_err']:
                    st['max_pos_err'] = pos_err
                    st['peak_pos_t'] = t_cur
                if rot_err >= st['max_rot_err']:
                    st['max_rot_err'] = rot_err
                    st['peak_rot_t'] = t_cur

                if tracking_bounds is not None:
                    pos_lim, rot_lim, exc_reason = evaluate_object_tracking_step(
                        pos_err,
                        rot_err,
                        is_stationary=bool(stationary_mask[s_idx, oi]),
                        bounds=tracking_bounds,
                        dt=dt,
                        excursion_streak=excursion_streak,
                        excursion_steps=excursion_steps,
                        oi=oi,
                    )
                    if exc_reason is not None:
                        if st['first_exceed'] is None:
                            nearest_sf = (
                                int(source_frames[int(np.argmin(np.abs(source_t - t_cur)))])
                                if source_frames else None
                            )
                            st['first_exceed'] = {
                                'native_step': int(nat_ti) if nat_ti is not None else int(s_idx),
                                'time_s': round(t_cur, 6),
                                'source_frame': nearest_sf,
                                'reason': exc_reason,
                                'pos_err_mm': round(pos_err * 1000.0, 4),
                                'rot_err_rad': round(rot_err, 6),
                                'pos_limit_mm': round(pos_lim * 1000.0, 4),
                                'rot_limit_rad': round(rot_lim, 6),
                                'stationary': bool(stationary_mask[s_idx, oi]),
                                'actuated': bool(actuated[oi]),
                                'direct_hand_load_n': (
                                    {hand_order[hi]: round(float(direct_loads[hi, oi]), 6) for hi in range(n_hands)}
                                    if direct_loads is not None else None
                                ),
                            }
                        if stop_on_exceed:
                            exceed_triggered = True
                            break

                if mode == 'privileged_object_pd' and actuated[oi]:
                    force, torque, finite_ok = compute_privileged_object_wrench(
                        model, d_sim, bid, free_obj_body_ids[ent], error, angle,
                        obj_target_v[ent][s_idx], obj_target_w[ent][s_idx],
                        cfg=preview_cfg, dt=dt,
                        scalar=pd_scalar, jacp=pd_jacp, jacr=pd_jacr, inverse_mass=pd_inv_mass,
                    )
                    if not finite_ok:
                        if st['first_exceed'] is None:
                            st['first_exceed'] = {
                                'native_step': int(nat_ti) if nat_ti is not None else int(s_idx),
                                'time_s': round(t_cur, 6),
                                'source_frame': (
                                    int(source_frames[int(np.argmin(np.abs(source_t - t_cur)))])
                                    if source_frames else None
                                ),
                                'reason': 'nonfinite_privileged_assistance',
                                'pos_err_mm': round(pos_err * 1000.0, 4),
                                'rot_err_rad': round(rot_err, 6),
                                'stationary': bool(stationary_mask[s_idx, oi]),
                                'actuated': True,
                            }
                        if stop_on_exceed:
                            exceed_triggered = True
                            break
                        continue
                    d_sim.xfrc_applied[bid, :3] = force
                    d_sim.xfrc_applied[bid, 3:] = torque
                    st['peak_assist_force'] = max(st['peak_assist_force'], float(np.linalg.norm(force)))
                    st['peak_assist_torque'] = max(st['peak_assist_torque'], float(np.linalg.norm(torque)))

            if exceed_triggered:
                halted_early = True
                break

            if mode == 'privileged_object_pd':
                w_pfwd = snapshot_warnings(d_sim)
                mujoco.mj_forward(model, d_sim)
                pfwd_health = check_step_health(model, d_sim, w_pfwd, float(expected_sim_times[s_idx]))
                if not pfwd_health['ok']:
                    for wk, wv in pfwd_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    health_status = pfwd_health['status']
                    health_failed_step = int(s_idx)
                    break

        # Measure hand tracking, actuator saturation & wrist weld wrench.
        cur_wrist_err = {}
        cur_reg_qerr = {}
        for side in hand_order:
            hm = hand_models_map[side]
            w_act = np.asarray(d_sim.xpos[hm['root_body_id']], dtype=np.float64)
            w_ref = w_refs[side][:3, 3]
            werr = float(np.linalg.norm(w_act - w_ref))
            wdz = float(np.dot(w_act - w_ref, up_vec))
            cur_wrist_err[side] = werr
            tr = trk_rec[side]
            tr['wrist_err_peak_m'] = max(tr['wrist_err_peak_m'], werr)
            tr['wrist_dz_min_m'] = min(tr['wrist_dz_min_m'], wdz)
            q_act = np.array([float(d_sim.qpos[adr]) for adr in hm['joint_qpos_adrs']])
            dq_abs = np.abs(q_act - q_refs[side])
            if len(dq_abs):
                mi = int(np.argmax(dq_abs))
                if float(dq_abs[mi]) > tr['joint_err_peak_rad']:
                    tr['joint_err_peak_rad'] = float(dq_abs[mi])
                    tr['worst_joint'] = hm['joint_names'][mi]
            for rname, rinfo in hm['regions'].items():
                rj = rinfo['joint_indices']
                cur_reg_qerr[(side, rname)] = float(dq_abs[rj].max()) if rj else 0.0
            for aid in hm['actuator_ids']:
                if bool(model.actuator_forcelimited[aid]):
                    fl, fh = float(model.actuator_forcerange[aid, 0]), float(model.actuator_forcerange[aid, 1])
                    span = max(abs(fl), abs(fh), 1e-6)
                    tr['sat_total'] += 1
                    if abs(float(d_sim.actuator_force[aid])) >= 0.95 * span:
                        tr['sat_hits'] += 1
            wrist_aids, eqid, free_dof = hand_weld_info[side]
            wf_n, wt_nm = _measure_wrist_weld_wrench(
                mujoco, np, model, d_sim, hm['root_body_id'], eqid, free_dof, gen_buf, w_jacp_buf, w_jacr_buf,
                wrist_aids=wrist_aids,
            )
            if wf_n is not None:
                tr['wrist_force_valid'] = True
                tr['wrist_force_peak_n'] = max(tr['wrist_force_peak_n'], wf_n)
                tr['wrist_torque_peak_nm'] = max(tr['wrist_torque_peak_nm'], float(wt_nm or 0.0))

        # Measure contacts per geom / region / object.
        step_env_f: dict[tuple, float] = {}
        step_env_d: dict[tuple, float] = {}
        step_obj_f: dict[tuple, float] = {}
        step_obj_d: dict[tuple, float] = {}
        step_hand_env_sum = {s: 0.0 for s in hand_order}
        step_hand_obj_sum = {s: 0.0 for s in hand_order}
        step_hand_by_obj = {s: {ent: 0.0 for ent in free_ent_order} for s in hand_order}
        step_obj_total = {ent: 0.0 for ent in free_ent_order}
        step_obj_hand = {ent: 0.0 for ent in free_ent_order}
        step_obj_static = {ent: 0.0 for ent in free_ent_order}
        step_obj_other_obj = {ent: 0.0 for ent in free_ent_order}

        for ci in range(int(d_sim.ncon)):
            con = d_sim.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            fn = 0.0
            if int(con.efc_address) >= 0:
                cf[:] = 0.0
                mujoco.mj_contactForce(model, d_sim, ci, cf)
                fn = max(0.0, float(cf[0]))
            for ga, gb in ((g1, g2), (g2, g1)):
                hr = geom_to_hand_region.get(ga)
                if hr is not None:
                    h_side, r_name = hr
                    if gb in static_geom_to_ent:
                        key = (h_side, r_name, _geom_name(model, ga), static_geom_to_ent[gb])
                        step_env_f[key] = step_env_f.get(key, 0.0) + fn
                        step_env_d[key] = min(step_env_d.get(key, math.inf), float(con.dist))
                        step_hand_env_sum[h_side] += fn
                    elif gb in obj_geom_to_ent:
                        o_name = obj_geom_to_ent[gb]
                        key = (h_side, o_name, r_name)
                        step_obj_f[key] = step_obj_f.get(key, 0.0) + fn
                        step_obj_d[key] = min(step_obj_d.get(key, math.inf), float(con.dist))
                        step_hand_obj_sum[h_side] += fn
                        step_hand_by_obj[h_side][o_name] += fn
                if ga in obj_geom_to_ent:
                    o_a = obj_geom_to_ent[ga]
                    if gb in obj_geom_to_ent and obj_geom_to_ent[gb] == o_a:
                        continue
                    step_obj_total[o_a] += fn
                    if gb in geom_to_hand_region:
                        step_obj_hand[o_a] += fn
                    elif gb in static_geom_to_ent:
                        step_obj_static[o_a] += fn
                    elif gb in obj_geom_to_ent:
                        step_obj_other_obj[o_a] += fn
                    else:
                        step_obj_static[o_a] += fn

        for s in hand_order:
            hand_env_peak[s] = max(hand_env_peak[s], step_hand_env_sum[s])
            hand_obj_peak[s] = max(hand_obj_peak[s], step_hand_obj_sum[s])
            for ent in free_ent_order:
                hand_by_obj_peak[s][ent] = max(hand_by_obj_peak[s][ent], step_hand_by_obj[s][ent])
        for ent in free_ent_order:
            st = obj_stats[ent]
            st['peak_total_force'] = max(st['peak_total_force'], step_obj_total[ent])
            st['peak_hand_force'] = max(st['peak_hand_force'], step_obj_hand[ent])
            st['peak_static_force'] = max(st['peak_static_force'], step_obj_static[ent])
            st['peak_obj_force'] = max(st['peak_obj_force'], step_obj_other_obj[ent])
            for s in hand_order:
                st['by_hand_peak'][s] = max(st['by_hand_peak'][s], step_hand_by_obj[s][ent])

        for key, fn in step_env_f.items():
            h_side, r_name, _, _ = key
            row = env_rec.setdefault(key, dict(forces=[], min_dist=math.inf, times=[], w_errs=[], q_errs=[]))
            row['forces'].append(fn)
            row['min_dist'] = min(row['min_dist'], step_env_d[key])
            row['times'].append(t_cur)
            row['w_errs'].append(cur_wrist_err.get(h_side, 0.0))
            row['q_errs'].append(cur_reg_qerr.get((h_side, r_name), 0.0))
        for key, fn in step_obj_f.items():
            row = obj_rec.setdefault(key, dict(forces=[], min_dist=math.inf))
            row['forces'].append(fn)
            row['min_dist'] = min(row['min_dist'], step_obj_d[key])

        if s_idx < n_eval - 1:
            w_step = snapshot_warnings(d_sim)
            mujoco.mj_step(model, d_sim)
            steps_executed += 1
            step_health = check_step_health(model, d_sim, w_step, float(expected_sim_times[s_idx + 1]))
            if math.isfinite(step_health['clock_drift_s']):
                clock_drift_max_s = max(clock_drift_max_s, step_health['clock_drift_s'])
            else:
                clock_drift_max_s = float('inf')
            if not step_health['ok']:
                for wk, wv in step_health['warnings_triggered'].items():
                    probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                health_status = step_health['status']
                health_failed_step = int(s_idx)
                break
            valid_prefix_steps += 1

    eval_count = max(1, last_eval_idx + 1)
    hand_env_contacts = []
    for (h_side, r_name, g_name, e_name), row in env_rec.items():
        f_arr = np.asarray(row['forces'], dtype=np.float64)
        pos = f_arr[f_arr > 0.05]
        if len(pos) == 0 and row['min_dist'] >= 0.0:
            continue
        pk_idx = int(np.argmax(f_arr))
        hand_env_contacts.append({
            'hand': h_side,
            'region': r_name,
            'geom': g_name,
            'env_entity': e_name,
            'peak_force_n': round(float(f_arr[pk_idx]), 3),
            'median_force_n': round(float(np.median(pos)), 3) if len(pos) else 0.0,
            'active_duration_s': round(float(len(pos) * dt), 4),
            'peak_time_s': round(float(row['times'][pk_idx]), 4),
            'min_signed_gap_mm': round(float(row['min_dist']) * 1000.0, 2),
            'coincident_wrist_err_mm': round(float(max(row['w_errs'])) * 1000.0, 2),
            'coincident_region_joint_err_deg': round(math.degrees(float(max(row['q_errs']))), 2),
        })
    hand_env_contacts.sort(key=lambda r: -r['peak_force_n'])

    hand_object_contacts = []
    for (h_side, o_name, r_name), row in obj_rec.items():
        f_arr = np.asarray(row['forces'], dtype=np.float64)
        pos_cnt = int(np.sum(f_arr > 0.05))
        hand_object_contacts.append({
            'hand': h_side,
            'entity': o_name,
            'region': r_name,
            'peak_force_n': round(float(f_arr.max(initial=0.0)), 3),
            'positive_force_coverage': round(float(pos_cnt / eval_count), 4),
            'min_signed_gap_mm': round(float(row['min_dist']) * 1000.0, 2),
        })
    hand_object_contacts.sort(key=lambda r: (r['hand'], r['entity'], -r['peak_force_n']))

    hand_tracking = {}
    for side, tr in trk_rec.items():
        hand_tracking[side] = {
            'wrist_err_peak_mm': round(tr['wrist_err_peak_m'] * 1000.0, 2),
            'wrist_dz_min_mm': round(tr['wrist_dz_min_m'] * 1000.0, 2),
            'joint_err_peak_deg': round(math.degrees(tr['joint_err_peak_rad']), 2),
            'worst_joint': tr['worst_joint'],
            'actuator_saturation_fraction': round(tr['sat_hits'] / max(1, tr['sat_total']), 4) if tr['sat_total'] else 0.0,
            'wrist_force_peak_n': round(tr['wrist_force_peak_n'], 3) if tr['wrist_force_valid'] else None,
            'wrist_torque_peak_nm': round(tr['wrist_torque_peak_nm'], 4) if tr['wrist_force_valid'] else None,
        }

    contact_load_summary = {
        'by_hand': {
            s: {
                'env_peak_force_n': round(hand_env_peak[s], 3),
                'object_peak_force_n': round(hand_obj_peak[s], 3),
                'by_object': {ent: round(hand_by_obj_peak[s][ent], 3) for ent in free_ent_order},
            }
            for s in hand_order
        },
        'by_object': {
            ent: {
                'peak_total_force_n': round(obj_stats[ent]['peak_total_force'], 3),
                'peak_hand_force_n': round(obj_stats[ent]['peak_hand_force'], 3),
                'peak_static_force_n': round(obj_stats[ent]['peak_static_force'], 3),
                'peak_object_force_n': round(obj_stats[ent]['peak_obj_force'], 3),
                'by_hand': {s: round(obj_stats[ent]['by_hand_peak'][s], 3) for s in hand_order},
            }
            for ent in free_ent_order
        },
    }

    out_native_range = (
        [int(ti_start), int(step_native_indices[last_eval_idx])]
        if (ti_start is not None and step_native_indices[last_eval_idx] is not None)
        else native_step_range
    )
    resolved_model_sha = (
        model_sha256
        or last_rehearsal_meta_map.get('compiled_model_sha256')
        or last_rehearsal_meta_map.get('model_sha256')
    )
    resolved_state_ref = state_ref or last_rehearsal_meta_map.get('state_ref')

    channel_map: dict[str, tuple[Any, str | None]] = {}
    for side in hand_order:
        tr = trk_rec[side]
        channel_map[f'hand:{side}:wrist_err_peak_mm'] = (round(tr['wrist_err_peak_m'] * 1000.0, 2), None)
        channel_map[f'hand:{side}:joint_err_peak_deg'] = (round(math.degrees(tr['joint_err_peak_rad']), 2), None)
        channel_map[f'hand:{side}:wrist_force_peak_n'] = (
            (round(tr['wrist_force_peak_n'], 3), None)
            if tr['wrist_force_valid']
            else (None, 'no_unique_wrist_drive_or_weld')
        )
        channel_map[f'hand:{side}:wrist_torque_peak_nm'] = (
            (round(tr['wrist_torque_peak_nm'], 4), None)
            if tr['wrist_force_valid']
            else (None, 'no_unique_wrist_drive_or_weld')
        )
    for ent in free_ent_order:
        st = obj_stats[ent]
        has_ref = st['p0_ref'] is not None and st['last_ref_pos'] is not None
        if mode in ('unaided_object_pd', 'privileged_object_pd'):
            channel_map[f'entity:{ent}:max_pos_err_m'] = (
                (round(st['max_pos_err'], 6), None) if has_ref else (None, 'missing_reference_object_track')
            )
            channel_map[f'entity:{ent}:max_rot_err_rad'] = (
                (round(st['max_rot_err'], 6), None) if has_ref else (None, 'missing_reference_object_track')
            )
            channel_map[f'entity:{ent}:peak_hand_contact_force_n'] = (round(st['peak_hand_force'], 4), None)
            channel_map[f'entity:{ent}:peak_static_support_force_n'] = (round(st['peak_static_force'], 4), None)
        else:
            channel_map[f'entity:{ent}:max_pos_err_m'] = (None, 'kinematic_object_mode')
            channel_map[f'entity:{ent}:max_rot_err_rad'] = (None, 'kinematic_object_mode')
    mm_split = separate_measured_missing(channel_map)

    health_doc = {
        'status': health_status,
        'valid_prefix_steps': int(valid_prefix_steps),
        'attempted_steps': int(steps_executed),
        'failed_step': health_failed_step,
        'warnings_triggered': probe_warnings,
        'clock_drift_s': round(clock_drift_max_s, 9) if math.isfinite(clock_drift_max_s) else None,
        'stripped_force_peak_n': round(stripped_force_peak_n, 4) if math.isfinite(stripped_force_peak_n) else None,
    }
    evidence_binding = make_evidence_binding(
        state_ref=resolved_state_ref,
        candidate_ref=candidate_ref,
        model_sha256=resolved_model_sha,
        init_state_sha256=init_state_sha256,
        init_source=init_source,
        native_dt=dt,
        native_step_range=out_native_range,
        warnings_count=sum(probe_warnings.values()),
        object_forces_stripped=(mode != 'privileged_object_pd'),
    )

    out = {
        'status': health_status,
        'mode': mode,
        'init_source': init_source,
        'init_state_kind': init_state_kind,
        'init_state_origin': init_state_origin,
        'evidence_limitations': list(evidence_limitations),
        'init_state_sha256': init_state_sha256,
        'state_sha256': integration_state_sha256,
        'init_step': init_step,
        'init_time_s': round(float(init_time_s), 6),
        'init_dt_err_ms': round(float(init_dt_err_ms), 4),
        'init_frame_dt_err_ms': round(float(init_frame_dt_err_ms), 4),
        'init_note': init_note,
        'init_velocity': init_velocity,
        'frames': [
            int(source_frames[i0]) if source_frames else i0,
            int(source_frames[i1]) if source_frames else i1,
        ],
        'native_step_range': out_native_range,
        't_start_s': round(float(step_times[0]), 6),
        't_end_s': round(float(step_times[last_eval_idx]), 6),
        'steps_run': int(steps_executed),
        'halted_on_exceed': bool(halted_early),
        'hand_env_contacts': hand_env_contacts[:12],
        'hand_object_contacts': hand_object_contacts[:16],
        'hand_tracking': hand_tracking,
        'contact_load_summary': contact_load_summary,
        'health': health_doc,
        'measured': mm_split['measured'],
        'missing': mm_split['missing'],
        'evidence_binding': evidence_binding,
    }
    if mode == 'privileged_object_pd':
        out['semantic_phases_bound'] = bool(semantic_phases_bound)
    if isinstance(real_ckpt_meta, dict):
        out['real_checkpoint_state_sha256'] = integration_state_sha256
        out['real_checkpoint_expected_state_sha256'] = real_ckpt_meta.get('expected_state_sha256')
        out['real_checkpoint_state_sha256_verified'] = real_ckpt_meta.get('state_sha256_verified')
        out['real_checkpoint_actual_time_s'] = real_ckpt_meta.get('actual_time_s')
        out['real_checkpoint_reference_time_s'] = real_ckpt_meta.get('reference_time_s')

    if mode in ('unaided_object_pd', 'privileged_object_pd'):
        obj_motion = {}
        earliest_exceed = None
        for ent in free_ent_order:
            st = obj_stats[ent]
            p0_a = st['p0_act'] if st['p0_act'] is not None else np.zeros(3)
            p_end = st['last_pos'] if st['last_pos'] is not None else p0_a
            entry = {
                'actual_lift_mm': round(float(np.dot(p_end - p0_a, up_vec)) * 1000.0, 2),
                'peak_contact_force_n': round(st['peak_total_force'], 3),
                'peak_hand_contact_force_n': round(st['peak_hand_force'], 3),
                'peak_static_support_force_n': round(st['peak_static_force'], 3),
                'peak_assistance_force_n': round(st['peak_assist_force'], 3),
                'peak_assistance_torque_nm': round(st['peak_assist_torque'], 4),
                'first_exceed': st['first_exceed'],
            }
            if st['p0_ref'] is not None and st['last_ref_pos'] is not None:
                entry['ref_lift_mm'] = round(float(np.dot(st['last_ref_pos'] - st['p0_ref'], up_vec)) * 1000.0, 2)
                entry['max_pos_err_mm'] = round(st['max_pos_err'] * 1000.0, 3)
                entry['end_pos_err_mm'] = round(st['end_pos_err'] * 1000.0, 3)
                entry['peak_pos_time_s'] = round(st['peak_pos_t'], 5)
                entry['max_rot_err_rad'] = round(st['max_rot_err'], 5)
                entry['end_rot_err_rad'] = round(st['end_rot_err'], 5)
                entry['peak_rot_time_s'] = round(st['peak_rot_t'], 5)
            obj_motion[ent] = entry
            if st['first_exceed'] is not None:
                cand_exc = {'entity': ent, **st['first_exceed']}
                if earliest_exceed is None or cand_exc['native_step'] < earliest_exceed['native_step']:
                    earliest_exceed = cand_exc
        out['object_motion'] = obj_motion
        out['first_exceed'] = earliest_exceed

    return out, steps_executed + prefix_steps_executed


_FORK_ROLLOUT_SHARED: dict | None = None


def _fork_rollout_worker(task: tuple[int, str, int, int | None, dict, dict, str | None]) -> tuple[int, str, dict, int, float]:
    """Fork-inherited worker for parallel CPU candidate rollouts (zero MjModel re-load, exception-isolated)."""
    idx, mode_name, i1_val, mode_end_native_step, eff_wrists, eff_q, cand_ref = task
    shared = _FORK_ROLLOUT_SHARED
    assert shared is not None, 'Missing fork rollout shared context'
    t0 = time.monotonic()
    try:
        kw = dict(shared, mode=mode_name, i1=int(i1_val), end_native_step=mode_end_native_step, candidate_ref=cand_ref)
        res, used = _execute_local_rollout(
            eff_wrists=eff_wrists,
            eff_q=eff_q,
            **kw,
        )
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
        res = _unmeasured_rollout_result(mode_name, err, status='error')
        used = 0
    return idx, mode_name, res, int(used), float(time.monotonic() - t0)


def _build_rehearsal_failure_index(
    last_rehearsal: dict | None,
    last_rehearsal_meta: dict | None,
    semantic_spec: dict | None,
    source_frames: list[int],
    source_times_s: Any,
) -> dict[str, Any]:
    """Build a lightweight read-only shortcut index mapping flagged/failed rehearsal phases & probes
    to exact snapshot steps, times, errors, decoupled shadow flags, and declared load groups.
    """
    import numpy as np

    reh = last_rehearsal if isinstance(last_rehearsal, dict) else {}
    meta = last_rehearsal_meta if isinstance(last_rehearsal_meta, dict) else {}
    spec = semantic_spec if isinstance(semantic_spec, dict) else {}

    # Support actual rehearsal NPZ time keys (state_time_s / reference_time_s) plus legacy (time_s / t).
    reh_times = np.empty(0, dtype=np.float64)
    for t_key in ('state_time_s', 'reference_time_s', 'time_s', 't'):
        if t_key in reh and reh[t_key] is not None:
            cand_t = np.asarray(reh[t_key], dtype=np.float64).reshape(-1)
            if len(cand_t) > 0 and bool(np.isfinite(cand_t).all()):
                reh_times = cand_t
                break

    src_times = np.asarray(source_times_s, dtype=np.float64).reshape(-1) if source_times_s is not None else np.empty(0, dtype=np.float64)
    if len(src_times) > 0 and len(reh_times) > 0 and abs(float(src_times[0])) > 1e-6 and abs(float(reh_times[0])) <= 1e-6:
        src_times_rel = src_times - src_times[0]
    else:
        src_times_rel = src_times

    def _nearest_step_and_frame(t_val: float | None) -> tuple[int | None, int | None]:
        if t_val is None or not math.isfinite(float(t_val)):
            return None, None
        step_i = int(np.argmin(np.abs(reh_times - float(t_val)))) if len(reh_times) else None
        frame_i = (
            int(source_frames[int(np.argmin(np.abs(src_times_rel - float(t_val))))])
            if len(src_times_rel) and len(source_frames)
            else None
        )
        return step_i, frame_i

    # Index declared load groups by entity from actual semantic_spec['entities'][ent]['phases']
    # as well as legacy spec['phases'] fallback.
    load_groups_by_ent: dict[str, list[dict[str, Any]]] = {}
    spec_entities = spec.get('entities')
    if isinstance(spec_entities, dict):
        for ent_key, ent_val in spec_entities.items():
            ent_name = str(ent_key or '')
            if not ent_name:
                continue
            phases = (
                ent_val.get('phases')
                if isinstance(ent_val, dict)
                else (ent_val if isinstance(ent_val, (list, tuple)) else ())
            )
            for ph in (phases or ()):
                if not isinstance(ph, dict):
                    continue
                for hi in (ph.get('hand_interactions') or ()):
                    if not isinstance(hi, dict):
                        continue
                    lgs = hi.get('load_groups')
                    if lgs:
                        entry: dict[str, Any] = {
                            'hand': hi.get('hand'),
                            'role': hi.get('role'),
                            'load_groups': [list(g) if isinstance(g, (list, tuple)) else [g] for g in lgs],
                        }
                        if ph.get('source_frames'):
                            entry['source_frames'] = list(ph['source_frames'])
                        if ph.get('reference_times_s'):
                            entry['reference_times_s'] = list(ph['reference_times_s'])
                        load_groups_by_ent.setdefault(ent_name, []).append(entry)
                for lg in (ph.get('load_groups') or ()):
                    if isinstance(lg, dict):
                        load_groups_by_ent.setdefault(ent_name, []).append(dict(lg))
                    elif isinstance(lg, (list, tuple)):
                        load_groups_by_ent.setdefault(ent_name, []).append({'regions': list(lg)})
    for ph in (spec.get('phases') or ()):
        if not isinstance(ph, dict):
            continue
        ent = str(ph.get('entity') or '')
        if not ent:
            continue
        for lg in (ph.get('load_groups') or ()):
            if isinstance(lg, dict):
                load_groups_by_ent.setdefault(ent, []).append(dict(lg))

    items: list[dict[str, Any]] = []
    seen_exact: set[tuple[str, str, float | None]] = set()
    seen_probe_family: set[tuple[str, str, float | None]] = set()

    _STAGE_TO_FAMILY = {
        'unaided_liftoff_probe': 'liftoff',
        'unaided_supported_contact_probe': 'supported_contact',
        'unaided_release_stability_probe': 'release',
    }

    def _extract_pos_err_m(row: dict[str, Any]) -> float | None:
        for k in ('unaided_max_pos_error_m', 'unaided_end_pos_error_m', 'position_error_m'):
            if row.get(k) is not None:
                return float(row[k])
        for k in ('unaided_max_pos_err_mm', 'unaided_end_pos_err_mm'):
            if row.get(k) is not None:
                return round(float(row[k]) / 1000.0, 6)
        return None

    def _extract_pos_limit_m(row: dict[str, Any]) -> float | None:
        for k in ('unaided_pos_error_limit_m', 'position_error_limit_m'):
            if row.get(k) is not None:
                return float(row[k])
        if row.get('unaided_pos_err_limit_mm') is not None:
            return round(float(row['unaided_pos_err_limit_mm']) / 1000.0, 6)
        return None

    def _extract_rot_err_rad(row: dict[str, Any]) -> float | None:
        for k in (
            'unaided_max_rot_error_rad',
            'unaided_max_rot_err_rad',
            'unaided_end_rot_error_rad',
            'unaided_end_rot_err_rad',
            'rotation_error_rad',
        ):
            if row.get(k) is not None:
                return float(row[k])
        return None

    def _collect_probe_list(rows: Any, probe_kind: str) -> None:
        if not isinstance(rows, (list, tuple)):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            passed = row.get('passed')
            shadow_ok = row.get('shadow_decoupled_passed')
            failed_rot_only = (passed is True) and (shadow_ok is False)
            unhealthy = row.get('probe_health_status') not in (None, 'ok')
            is_failure_list = probe_kind in ('rehearsal_failure', 'tracking_failure')
            should_include = (
                is_failure_list
                or passed is False
                or failed_rot_only
                or row.get('failed_rotation_standalone') is True
                or row.get('all_declared_load_groups_zero') is True
                or row.get('zero_load_no_separation') is True
                or unhealthy
            )
            if not should_include:
                continue
            t_ref = row.get(
                'onset_time_s',
                row.get(
                    'release_time_s',
                    row.get(
                        'reference_time_s',
                        row.get('probe_start_s', row.get('time_s')),
                    ),
                ),
            )
            t_key_round = round(float(t_ref), 4) if (t_ref is not None and math.isfinite(float(t_ref))) else None
            ent = str(row.get('entity') or '')
            if not ent and isinstance(row.get('entities'), (list, tuple)) and row['entities']:
                ent = str(row['entities'][0])

            # Avoid duplicating a probe already captured in its structured feasibility list.
            if probe_kind == 'rehearsal_failure':
                fam = _STAGE_TO_FAMILY.get(str(row.get('stage') or ''))
                if fam and (fam, ent, t_key_round) in seen_probe_family:
                    continue

            exact_key = (probe_kind, ent, t_key_round)
            if exact_key in seen_exact:
                continue
            seen_exact.add(exact_key)
            if probe_kind in ('liftoff', 'supported_contact', 'release'):
                seen_probe_family.add((probe_kind, ent, t_key_round))

            snap_step, snap_frame = _nearest_step_and_frame(t_ref)
            if snap_step is None and isinstance(row.get('native_step'), int):
                snap_step = int(row['native_step'])
            hands_val = row.get('hands') if row.get('hands') is not None else row.get('prev_hands')
            items.append({
                'kind': probe_kind,
                'entity': ent,
                'hands': list(hands_val or ()),
                'time_s': float(t_ref) if t_ref is not None else None,
                'probe_start_s': row.get('probe_start_s'),
                'probe_end_s': row.get('probe_end_s'),
                'snapshot_step': snap_step,
                'source_frame': row.get('source_frame', snap_frame),
                'passed': False if (passed is None and is_failure_list) else passed,
                'blocks_publish': row.get('blocks_publish'),
                'shadow_decoupled_passed': shadow_ok,
                'failed_translation': row.get('failed_translation'),
                'failed_rotation_standalone': row.get('failed_rotation_standalone'),
                'failed_contact': row.get('failed_contact'),
                'max_pos_error_m': _extract_pos_err_m(row),
                'pos_error_limit_m': _extract_pos_limit_m(row),
                'max_rot_error_rad': _extract_rot_err_rad(row),
                'rot_error_limit_rad': row.get('unaided_rot_error_limit_rad', row.get('rotation_error_limit_rad')),
                'contact_fraction': row.get('unaided_hand_contact_fraction'),
                'reason': row.get('reason'),
                'stage': row.get('stage'),
                'probe_health_status': row.get('probe_health_status'),
                'warnings_triggered': row.get('warnings_triggered'),
                'declared_load_groups': load_groups_by_ent.get(ent, []),
            })

    # Inspect canonical COUPLING_CONTRACT / FAILURE reference_contact_review containers AND legacy wrappers.
    containers: list[dict[str, Any]] = []
    if meta:
        containers.append(meta)
        if isinstance(meta.get('reference_contact_review'), dict):
            containers.append(meta['reference_contact_review'])
        if isinstance(meta.get('rehearsal'), dict):
            containers.append(meta['rehearsal'])
            if isinstance(meta['rehearsal'].get('reference_contact_review'), dict):
                containers.append(meta['rehearsal']['reference_contact_review'])

    probe_key_specs = (
        ('liftoff_feasibility', 'liftoff'),
        ('liftoff_probes', 'liftoff'),
        ('unaided_liftoff_probes', 'liftoff'),
        ('supported_contact_feasibility', 'supported_contact'),
        ('supported_contact_probes', 'supported_contact'),
        ('unaided_supported_contact_probes', 'supported_contact'),
        ('release_stability_feasibility', 'release'),
        ('release_probes', 'release'),
        ('unaided_release_probes', 'release'),
        ('failures', 'rehearsal_failure'),
    )
    for key, pkind in probe_key_specs:
        for container in containers:
            _collect_probe_list(container.get(key), pkind)

    for container in containers:
        tf = container.get('tracking_failure')
        if isinstance(tf, dict):
            _collect_probe_list([tf], 'tracking_failure')

    # Sort chronologically by time_s (None last).
    items.sort(key=lambda r: (1 if r['time_s'] is None else 0, float(r['time_s'] or 0.0)))
    return {
        'available': bool(reh or meta),
        'rehearsal_steps': int(len(reh_times)),
        'flagged_count': len(items),
        'first_flagged': items[0] if items else None,
        'items': items,
    }


class SceneProbeContext:
    """White-box MuJoCo/scene inspection & synthesis context injected as `ctx`.

    Supports exact geometry/contact/Jacobian inspection, single-frame & multi-frame
    window hand IK (`ctx.solve_hand_ik`, `ctx.solve_hand_window_ik`), mode-explicit local
    rollouts, and white-box unaided hypothesis probing via `ctx.run_physical_probe(...)`.
    """

    def __init__(
        self,
        *,
        model,
        data,
        entities: list[str],
        hands: list[str],
        source_frames: list[int],
        source_times_s,
        raw_poses: dict,
        authored_poses: dict,
        semantic_spec: dict | None,
        last_rehearsal: dict | None,
        last_rehearsal_meta: dict | None = None,
        coupling_policy: dict | None = None,
        compiled_candidates: dict | None = None,
        reference: dict | None,
        trace: list | None,
        audit: dict | None,
        entity_bodies: dict[str, str],
        hand_meta: dict[str, dict],
        hand_regions: dict[str, dict] | None,
        hand_wrists: dict,
        hand_q: dict,
        original_unedited_hand_wrists: dict | None = None,
        original_unedited_hand_q: dict | None = None,
        video_hand_wrists: dict | None = None,
        video_hand_q: dict | None = None,
        hand_confidence: dict | None = None,
        adjacent_hand_body_pairs: list | None = None,
        entity_vertices: dict | None = None,
        max_sim_steps: int,
        closeup_dir: Path,
        runtime_state: dict,
        allow_candidate_emit: bool = False,
        candidate_emit_path: Path | None = None,
        max_emitted_candidates: int = 1,
        can_emit_object_candidate: bool = False,
        object_emit_dir: Path | None = None,
        max_emitted_object_candidates: int = MAX_EMITTED_OBJECT_CANDIDATES,
        state_ref: str | None = None,
        model_sha256: str | None = None,
        skill_library_root: str | Path | None = None,
        skill_library_subdir: str = 'pass1_skills',
        exclude_video_id: str | None = None,
        skill_sandbox_globals_factory=None,
        real_checkpoint_state: dict | None = None,
    ):
        import mujoco
        import numpy as np

        self.model = model
        self.data = data
        self.entities = list(entities)
        self.hands = list(hands)
        self.source_frames = list(source_frames)
        self.source_times_s = source_times_s
        self.raw_poses = raw_poses
        self.authored_poses = authored_poses
        self.semantic_spec = semantic_spec
        self.last_rehearsal = last_rehearsal
        self.last_rehearsal_meta = last_rehearsal_meta
        self.last_rehearsal_failures = _build_rehearsal_failure_index(
            last_rehearsal, last_rehearsal_meta, semantic_spec, self.source_frames, source_times_s
        )
        self.coupling_policy = coupling_policy
        # Freeze the entire entry state before set_frame or user code can move the probe.
        formal_reset_state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, formal_reset_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        self._real_checkpoint_state = real_checkpoint_state
        self.real_end_context = (
            {
                k: real_checkpoint_state[k]
                for k in (
                    'state_sha256',
                    'actual_time_s',
                    'reference_time_s',
                    'native_step',
                    'compiled_model_sha256',
                    'committed_end_observation',
                    'continuation',
                )
                if k in real_checkpoint_state
            }
            if isinstance(real_checkpoint_state, dict)
            else None
        )
        def reference_data(field, prefix):
            meta = (real_checkpoint_state or {}).get(field)
            if not meta or meta['status'] != 'reference_only':
                return None
            result = dict(meta)
            for name, value in real_checkpoint_state.items():
                if not name.startswith(prefix) or not isinstance(value, np.ndarray):
                    continue
                key = name[len(prefix):]
                dtype = {'source_frames': np.int64, 'control_valid': bool}.get(key, np.float64)
                a = np.asarray(value, dtype=dtype)
                a.setflags(write=False)
                result[key] = a
            return result
        self.previous_window = reference_data('previous_window', 'previous_')
        self.retained_controls = reference_data('retained_controls', 'retained_')
        self.reference = reference
        self.trace = trace
        self.audit = audit

        # Immutable private state held in method closures so user code cannot tamper with caps/paths.
        entity_bodies_map = dict(entity_bodies)
        rubbing_body_pairs = {
            tuple(sorted((int(pair[0]), int(pair[1]))))
            for pair in (adjacent_hand_body_pairs or ())
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }
        entity_vertices_map = {
            str(k): np.asarray(v, dtype=np.float64)
            for k, v in (entity_vertices or {}).items()
            if v is not None
        }
        hand_meta_map = {k: dict(v) for k, v in hand_meta.items()}
        hand_wrists_map = {k: np.asarray(v, dtype=np.float64).copy() for k, v in hand_wrists.items()}
        hand_q_map = {k: np.asarray(v, dtype=np.float64).copy() for k, v in hand_q.items()}
        original_unedited_hand_wrists_map = {
            str(k): np.asarray(v, dtype=np.float64).copy()
            for k, v in (original_unedited_hand_wrists or {}).items()
            if v is not None
        }
        original_unedited_hand_q_map = {
            str(k): np.asarray(v, dtype=np.float64).copy()
            for k, v in (original_unedited_hand_q or {}).items()
            if v is not None
        }
        for _s, _arr in original_unedited_hand_wrists_map.items():
            if _s in hand_wrists_map and _arr.shape != hand_wrists_map[_s].shape:
                raise ValueError(
                    f'original_unedited_hand_wrists[{_s!r}] shape {_arr.shape} differs from hand_wrists {_s!r} shape {hand_wrists_map[_s].shape}'
                )
        for _s, _arr in original_unedited_hand_q_map.items():
            if _s in hand_q_map and _arr.shape != hand_q_map[_s].shape:
                raise ValueError(
                    f'original_unedited_hand_q[{_s!r}] shape {_arr.shape} differs from hand_q {_s!r} shape {hand_q_map[_s].shape}'
                )
        required_hand_sides = set(hand_wrists_map.keys()) | set(hand_q_map.keys())
        original_unedited_available = bool(
            required_hand_sides
            and all(s in original_unedited_hand_wrists_map and s in original_unedited_hand_q_map for s in required_hand_sides)
        )
        baseline_sha256 = compute_hand_tracks_sha256(hand_wrists_map, hand_q_map)
        original_unedited_baseline_sha256 = (
            compute_hand_tracks_sha256(
                {s: original_unedited_hand_wrists_map[s] for s in sorted(required_hand_sides)},
                {s: original_unedited_hand_q_map[s] for s in sorted(required_hand_sides)},
            )
            if original_unedited_available
            else None
        )
        baseline_matches_original_unedited: bool | None = (
            bool(baseline_sha256 == original_unedited_baseline_sha256)
            if (baseline_sha256 is not None and original_unedited_baseline_sha256 is not None)
            else None
        )
        active_edits_present_in_baseline: bool | None = (
            (not baseline_matches_original_unedited)
            if baseline_matches_original_unedited is not None
            else None
        )
        step_cap = int(max_sim_steps)
        closeup_root = Path(closeup_dir)
        state_box = runtime_state
        can_emit_candidate = bool(allow_candidate_emit)
        emit_npz_path = Path(candidate_emit_path) if candidate_emit_path is not None else None
        emit_cap = min(max(int(max_emitted_candidates), 1), MAX_EMITTED_CANDIDATES)
        can_emit_obj_candidate = bool(can_emit_object_candidate)
        obj_emit_root = Path(object_emit_dir) if object_emit_dir is not None else None
        obj_emit_cap = min(max(int(max_emitted_object_candidates), 1), MAX_EMITTED_OBJECT_CANDIDATES)
        last_rehearsal_meta_map = dict(last_rehearsal_meta) if isinstance(last_rehearsal_meta, dict) else {}
        bound_state_ref = state_ref or last_rehearsal_meta_map.get('state_ref')
        bound_model_sha256 = (
            model_sha256
            or last_rehearsal_meta_map.get('compiled_model_sha256')
            or last_rehearsal_meta_map.get('model_sha256')
        )
        self.state_ref = bound_state_ref
        self.model_sha256 = bound_model_sha256

        def _record_skill_access(ev: dict) -> None:
            if not isinstance(ev, dict):
                return
            state_box.setdefault('accessed_skills', []).append({
                'event_type': ev.get('event_type'),
                'skill_id': ev.get('skill_id'),
                'skill_name': ev.get('skill_name'),
                'skill_version': ev.get('skill_version'),
                'kind': ev.get('kind'),
                'effective_maturity': ev.get('effective_maturity'),
            })

        def _default_skill_sandbox_globals() -> dict:
            g = {
                'np': np,
                'mujoco': mujoco,
                'math': math,
                'json': json,
            }
            try:
                from scipy.spatial.transform import Rotation as _Rotation
                g['Rotation'] = _Rotation
            except Exception:
                pass
            return g

        eff_skill_factory = (
            skill_sandbox_globals_factory
            if callable(skill_sandbox_globals_factory)
            else _default_skill_sandbox_globals
        )

        class _EmptySkillAccessor:
            def search(self, query: str = '', *, mechanism_tags=None, kind=None, maturity=None, max_items: int = 8):
                return []

            def get_card(self, skill_id: str):
                raise KeyError(f'Unknown skill_id {skill_id!r}; available skills: []')

            def load(self, skill_id: str):
                raise KeyError(f'Unknown skill_id {skill_id!r}; available skills: []')

            load_skill = load

            def help(self) -> str:
                return (
                    'ctx.skills — White-box Skill Library (read-only, empty):\n'
                    '  ctx.skills.search(query="", *, mechanism_tags=None, kind=None, maturity=None, max_items=8)\n'
                    '  ctx.skills.get_card(skill_id)\n'
                    '  ctx.skills.load(skill_id) -> sk.run(ctx, binding)'
                )

        if skill_library_root is None:
            try:
                WorkbenchSkillAccessor = None  # skill_library stripped per SPEC §3.3
                self.skills = None if WorkbenchSkillAccessor is None else WorkbenchSkillAccessor(
                    None,
                    subdir=skill_library_subdir or 'pass1_skills',
                    sandbox_globals_factory=eff_skill_factory,
                    compile_filename='<pass1_skill>',
                    on_access=_record_skill_access,
                    exclude_video_id=exclude_video_id,
                )
            except Exception:
                self.skills = _EmptySkillAccessor()
        else:
            try:
                WorkbenchSkillAccessor = None  # skill_library stripped per SPEC §3.3
            except ImportError:
                harness_src = Path(__file__).resolve().parents[2] / 'harness' / 'src'
                if harness_src.is_dir() and str(harness_src) not in sys.path:
                    sys.path.insert(0, str(harness_src))
                WorkbenchSkillAccessor = None  # skill_library stripped per SPEC §3.3
            self.skills = None if WorkbenchSkillAccessor is None else WorkbenchSkillAccessor(
                skill_library_root,
                subdir=skill_library_subdir or 'pass1_skills',
                sandbox_globals_factory=eff_skill_factory,
                compile_filename='<pass1_skill>',
                on_access=_record_skill_access,
                exclude_video_id=exclude_video_id,
            )
        bound_coupling_policy = coupling_policy if isinstance(coupling_policy, dict) else None
        compiled_candidates_map = {}
        if isinstance(compiled_candidates, dict):
            for cref, crow in compiled_candidates.items():
                if not isinstance(crow, dict):
                    continue
                compiled_candidates_map[str(cref)] = {
                    'candidate_ref': str(crow.get('candidate_ref') or cref),
                    'label': str(crow.get('label') or cref),
                    'hand': crow.get('hand'),
                    'frames': list(crow['frames']) if isinstance(crow.get('frames'), (list, tuple)) else None,
                    'blend_frames': int(crow.get('blend_frames') or 0),
                    'base_state_ref': crow.get('base_state_ref'),
                    'modified_hands': list(crow.get('modified_hands') or ()),
                    'modified_frames': (
                        list(crow['modified_frames'])
                        if isinstance(crow.get('modified_frames'), (list, tuple)) and len(crow['modified_frames']) == 2
                        else None
                    ),
                    'hand_wrists': {
                        str(s): np.asarray(arr, dtype=np.float64).copy()
                        for s, arr in (crow.get('hand_wrists') or {}).items()
                    },
                    'hand_q': {
                        str(s): np.asarray(arr, dtype=np.float64).copy()
                        for s, arr in (crow.get('hand_q') or {}).items()
                    },
                }
        self.compiled_candidates = {
            cref: {
                **{k: v for k, v in crow.items() if k not in ('hand_wrists', 'hand_q')},
                'hand_wrists': {s: arr.copy() for s, arr in crow['hand_wrists'].items()},
                'hand_q': {s: arr.copy() for s, arr in crow['hand_q'].items()},
            }
            for cref, crow in compiled_candidates_map.items()
        }

        # Structured embodiment-agnostic hand kinematics/collision models and read-only trajectory views.
        hand_models_map = _build_hand_models(mujoco, np, model, hand_meta_map, hand_regions)
        self.hand_models = hand_models_map
        self.hand_wrists = {k: v.copy() for k, v in hand_wrists_map.items()}
        self.hand_q = {k: v.copy() for k, v in hand_q_map.items()}
        self.original_unedited_hand_wrists = (
            {k: v.copy() for k, v in original_unedited_hand_wrists_map.items()}
            if original_unedited_available
            else {}
        )
        self.original_unedited_hand_q = (
            {k: v.copy() for k, v in original_unedited_hand_q_map.items()}
            if original_unedited_available
            else {}
        )
        self.baseline_sha256 = baseline_sha256
        self.original_unedited_baseline_sha256 = original_unedited_baseline_sha256
        self.baseline_matches_original_unedited = baseline_matches_original_unedited
        self.active_edits_present_in_baseline = active_edits_present_in_baseline
        self.video_hand_wrists = {
            k: np.asarray(v, dtype=np.float64).copy()
            for k, v in (video_hand_wrists or {}).items()
        }
        self.video_hand_q = {
            k: np.asarray(v, dtype=np.float64).copy()
            for k, v in (video_hand_q or {}).items()
        }
        self.hand_confidence = {
            k: np.asarray(v, dtype=np.float64).copy()
            for k, v in (hand_confidence or {}).items()
        }

        geom_to_hand_region: dict[int, tuple[str, str]] = {}
        for side, hm in hand_models_map.items():
            for g in hm['all_geom_ids']:
                geom_to_hand_region[int(g)] = (side, 'other')
            for rname, rinfo in hm['regions'].items():
                for g in rinfo['geom_ids']:
                    geom_to_hand_region[int(g)] = (side, rname)

        entity_geoms: dict[str, list[int]] = {}
        for name, body_name in entity_bodies_map.items():
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
            if bid >= 0:
                geoms = _body_tree_geoms(model, bid)
                if geoms:
                    entity_geoms[name] = geoms
                    if name.startswith('hand_'):
                        entity_geoms.setdefault(name.removeprefix('hand_'), geoms)
        for side, meta in hand_meta_map.items():
            root_body = meta.get('root_body')
            if root_body:
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body))
                if bid >= 0:
                    geoms = _body_tree_geoms(model, bid)
                    if geoms:
                        entity_geoms.setdefault(side, geoms)
                        entity_geoms.setdefault(f'hand_{side}', geoms)

        def _resolve_geoms(target) -> list[int]:
            if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
                gid = int(target)
                if not (0 <= gid < int(model.ngeom)):
                    raise ValueError(f'Geom id {gid} out of range [0, {int(model.ngeom)})')
                return [gid]
            if isinstance(target, (list, tuple, set)):
                out = []
                for item in target:
                    out.extend(_resolve_geoms(item))
                seen = []
                for g in out:
                    if g not in seen:
                        seen.append(g)
                if not seen:
                    raise KeyError(f'Empty geom selector: {target!r}')
                return seen
            if not isinstance(target, str) or not target:
                raise TypeError(f'Geom/entity selector must be str, int, or sequence; got {type(target).__name__}')

            gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, target))
            if gid >= 0:
                return [gid]
            if target in entity_geoms:
                return list(entity_geoms[target])
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target))
            if bid >= 0:
                geoms = _body_tree_geoms(model, bid)
                if geoms:
                    return geoms
            rgb_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{target}'))
            if rgb_bid >= 0:
                geoms = _body_tree_geoms(model, rgb_bid)
                if geoms:
                    return geoms

            prefixes = (target, f'rgb_entity_{target}')
            colliding = []
            all_matched = []
            for g in range(int(model.ngeom)):
                gname = model.geom(g).name or ''
                if any(gname.startswith(p) for p in prefixes):
                    all_matched.append(g)
                    if int(model.geom_contype[g]) or int(model.geom_conaffinity[g]):
                        colliding.append(g)
            if colliding:
                return colliding
            if all_matched:
                return all_matched
            raise KeyError(f'Unknown geom, body, entity, or prefix: {target!r}')

        def _format_sig(fn) -> str:
            sig = inspect.signature(fn)
            sig_clean = sig.replace(
                parameters=[p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()],
                return_annotation=inspect.Signature.empty,
            )
            return str(sig_clean)

        def _return_type_str(fn) -> str:
            ann = inspect.signature(fn).return_annotation
            if ann is inspect.Signature.empty:
                return ''
            if isinstance(ann, str):
                return ann
            return getattr(ann, '__name__', str(ann))

        method_registry: dict[str, Any] = {}

        _ATTR_DOCS: dict[str, str] = {
            'model': 'ctx.model (MjModel): Private isolated MuJoCo model copy.',
            'data': 'ctx.data (MjData): Private isolated MuJoCo data copy.',
            'entities': 'ctx.entities (list[str]): Scene entity IDs (free & static).',
            'hands': 'ctx.hands (list[str]): Participating hand sides (e.g. ["left", "right"]).',
            'hand_models': 'ctx.hand_models (dict): Per-hand regions, geom_ids, pad_geom_ids, joint_names, joint_qpos_adrs, joint_dof_adrs, joint_limits, free_joint_id, mocap_id.',
            'hand_wrists': 'ctx.hand_wrists (dict[str, ndarray]): Current committed hand wrist tracks (T, 4, 4) SE(3).',
            'hand_q': 'ctx.hand_q (dict[str, ndarray]): Current committed hand joint tracks (T, nj) in rad.',
            'original_unedited_hand_wrists': 'ctx.original_unedited_hand_wrists (dict[str, ndarray]): Frozen pre-edit Stage 2 hand wrist tracks (T, 4, 4) before Stage 3 hand_edits.',
            'original_unedited_hand_q': 'ctx.original_unedited_hand_q (dict[str, ndarray]): Frozen pre-edit Stage 2 hand joint tracks (T, nj) before Stage 3 hand_edits.',
            'baseline_sha256': 'ctx.baseline_sha256 (str | None): SHA-256 digest of current merged hand_wrists/hand_q.',
            'original_unedited_baseline_sha256': 'ctx.original_unedited_baseline_sha256 (str | None): SHA-256 digest of frozen pre-edit hand tracks (None if unbound).',
            'video_hand_wrists': 'ctx.video_hand_wrists (dict[str, ndarray]): Frozen raw RGB video wrist baseline tracks (T, 4, 4).',
            'video_hand_q': 'ctx.video_hand_q (dict[str, ndarray]): Frozen raw RGB video joint baseline tracks (T, nj).',
            'hand_confidence': 'ctx.hand_confidence (dict[str, ndarray]): Per-frame video hand confidence (T,).',
            'source_frames': 'ctx.source_frames (list[int]): Source clip frame IDs of length T.',
            'source_times_s': 'ctx.source_times_s (ndarray): Source frame timestamps in seconds (T,).',
            'raw_poses': 'ctx.raw_poses (dict[str, ndarray]): Raw object pose tracks (T, 4, 4) SE(3).',
            'authored_poses': 'ctx.authored_poses (dict[str, ndarray]): Current authored object pose tracks (T, 4, 4) SE(3).',
            'semantic_spec': 'ctx.semantic_spec (dict | None): Pass 1 semantic interaction spec.',
            'last_rehearsal': 'ctx.last_rehearsal (dict | None): State-matched rehearsal NPZ arrays.',
            'last_rehearsal_meta': 'ctx.last_rehearsal_meta (dict | None): Rehearsal contract/failure JSON metadata.',
            'last_rehearsal_failures': 'ctx.last_rehearsal_failures (dict): Pre-indexed flagged/failed rehearsal probes.',
            'reference': 'ctx.reference (dict | None): Pass 2 reference tracks (t, q_nominal, object_poses).',
            'trace': 'ctx.trace (list | None): Pass 2 unassisted trace rows.',
            'real_end_context': (
                'ctx.real_end_context (dict | None) describes the bound execution origin. '
                'Available fields can include native_step, actual_time_s, reference_time_s, '
                'state_sha256, compiled_model_sha256, committed_end_observation and continuation '
                '(retained parent horizon only, no new execution or admission).'
            ),
            'previous_window': (
                'ctx.previous_window (dict | None) contains the prior draft on common source_frames only. '
                'time_s is reference time, wrist[N,H,4,4] follows hands, q[N,J] follows joint_names. '
                'Read-only comparison data includes verification_status and draft_sha256. '
                'Any reuse needs new checks from the current END.'
            ),
            'retained_controls': (
                'ctx.retained_controls (dict | None) exposes the unexecuted parent commands from this END. '
                'N steps of wrist_position_world_m and wrist_quaternion_wxyz follow hand_order. '
                'actuator_target follows actuator_names. actual_time_s and reference_time_s have N+1 boundaries. '
                'Read-only reference. Any new draft needs fresh validation.'
            ),
            'audit': 'ctx.audit (dict | None): Pass 2 audit dictionary.',
            'compiled_candidates': 'ctx.compiled_candidates (dict): Compiled Pass 1 hand candidates keyed by candidate_ref.',
            'skills': (
                'ctx.skills (WorkbenchSkillAccessor, read-only): White-box Pass 1 skill library.\n'
                '  ctx.skills.search(query="", *, mechanism_tags=None, kind=None, maturity=None, max_items=8) -> list[AttrDict]\n'
                '  ctx.skills.get_card(skill_id) -> AttrDict (metadata + .source, no execution)\n'
                '  sk = ctx.skills.load(skill_id) -> LoadedSkill; call sk.run(ctx, binding, **overrides) or sk.with_overrides(...)\n'
                '  ctx.skills.help() -> detailed skill library reference'
            ),
        }

        def _method_doc_catalog() -> dict[str, dict[str, str]]:
            batch_cap = max(step_cap, MAX_CANDIDATES_BATCH_STEPS)
            return {
                'help': {
                    'brief': 'Print & return compact overview (name=None) or detailed help for one method',
                    'summary': 'Inspect auto-generated exact signatures, parameter docs, return schemas, and runnable snippets.',
                    'params': '  name (str | callable | None): Method/attribute name (e.g. "grasp_wrench", "ctx.solve_hand_window_ik") or None for overview.',
                    'returns': '  str: Formatted help text (also printed to stdout). Never raises on unknown names.',
                    'example': (
                        "  ctx.help()\n"
                        "  ctx.help('grasp_wrench')\n"
                        "  ctx.help('solve_hand_window_ik')"
                    ),
                },
                'sample_retained': {
                    'brief': 'Sample the parent controls at source frame IDs for comparison',
                    'summary': 'Linear position and named joint interpolation, shortest-arc SLERP, reference command start times. Repeated times are ambiguous. No edits or acceptance.',
                    'params': '  source_frames is a sequence of source IDs. outside="error" rejects out-of-range times. Explicit "hold" uses the nearest endpoint and reports held_frames.',
                    'returns': '  dict with hand_wrists and hand_q by hand in requested order, source_frames, time_s, held_frames and parent_compiled_digest.',
                    'example': "  print(ctx.sample_retained([ctx.source_frames[i]])['hand_q'])",
                },
                'set_frame': {
                    'brief': 'Kinematically pose scene at source frame/index + mj_forward',
                    'summary': 'Pose all free objects and hands in ctx.data to the specified source frame ID (or 0-based index), zero qvel, and run mj_forward.',
                    'params': '  frame_idx (int): Source frame ID (from ctx.source_frames) or integer track index.',
                    'returns': '  int: Resolved 0-based trajectory array index.',
                    'example': (
                        "  i = ctx.set_frame(24)\n"
                        "  print(i, ctx.contacts())"
                    ),
                },
                'geom_distance': {
                    'brief': 'Exact mj_geomDistance -> (dist_m, geom_a, geom_b)',
                    'summary': 'Compute exact minimum signed distance in meters between any two geoms, bodies, entities, or lists of geoms at current ctx.data.',
                    'params': (
                        '  geom_a, geom_b (str | int | list): Geom name/ID, body/entity name, or list.\n'
                        '  distmax (float): Search cutoff in meters (default: 10.0).'
                    ),
                    'returns': '  tuple[float, str, str]: (min_signed_dist_m, geom_a_name, geom_b_name). Negative means penetration.',
                    'example': (
                        "  ctx.set_frame(10)\n"
                        "  d_m, ga, gb = ctx.geom_distance('right', 'worktop')\n"
                        "  print(round(d_m * 1000, 2), ga, gb)"
                    ),
                },
                'region_distance': {
                    'brief': 'Closest hand-region distance & target->hand normal',
                    'summary': 'Compute exact closest signed distance, witness points, and unit normal from target to a specific hand region at current ctx.data.',
                    'params': (
                        '  hand (str): Hand side ("left" or "right").\n'
                        '  region (str): Region name (e.g. "thumb", "index", "middle", "ring", "pinky", "palm").\n'
                        '  target (str | int | list): Target entity/body/geom selector.\n'
                        '  pad_only (bool): If True, restrict to fingertip pad geoms (default: False).\n'
                        '  distmax (float): Search cutoff in meters (default: 0.25).'
                    ),
                    'returns': '  dict: {hand, region, dist_m, dist_mm, hand_geom, hand_geom_id, target_geom, target_geom_id, point_hand_world, point_target_world, normal_target_to_hand}',
                    'example': (
                        "  ctx.set_frame(20)\n"
                        "  rd = ctx.region_distance('right', 'thumb', 'tool', pad_only=True)\n"
                        "  print(rd['dist_mm'], rd['normal_target_to_hand'])"
                    ),
                },
                'jac_geom': {
                    'brief': 'Analytical (J_pos, J_rot) MuJoCo Jacobians',
                    'summary': 'Compute exact 3xN translational and rotational MuJoCo Jacobians for a geom or a 3D world point on a body.',
                    'params': (
                        '  geom_or_point (str | int | array[3]): Single geom selector, or world 3D point when body is given.\n'
                        '  * (keyword-only):\n'
                        '  body (str | int | None): Body name/ID when geom_or_point is a 3D world point.\n'
                        '  dof_adrs (list[int] | None): Optional column subset of velocity DOF indices.'
                    ),
                    'returns': '  tuple[ndarray, ndarray]: (J_pos, J_rot), each shape (3, nv) or (3, len(dof_adrs)).',
                    'example': (
                        "  hm = ctx.hand_models['right']\n"
                        "  Jp, Jr = ctx.jac_geom(hm['regions']['thumb']['pad_geom_ids'][0], dof_adrs=hm['joint_dof_adrs'])\n"
                        "  print(Jp.shape)"
                    ),
                },
                'contacts': {
                    'brief': 'Active contacts list at current ctx.data',
                    'summary': 'Return active MuJoCo contacts (optionally filtered to those involving entity/geom).',
                    'params': '  entity (str | int | list | None): Optional entity/body/geom filter (None = all contacts).',
                    'returns': '  list[dict]: [{geom1, geom2, dist_mm, normal_force_n, pos_world}, ...]',
                    'example': (
                        "  ctx.set_frame(24)\n"
                        "  for c in ctx.contacts('tool'):\n"
                        "      print(c['geom1'], c['geom2'], c['dist_mm'])"
                    ),
                },
                'grasp_wrench': {
                    'brief': 'Factual CoM, lever arm, contact span, gravity torque & support load',
                    'summary': 'Report factual static-snapshot CoM, active hand/support contact points, lever arms, contact span, gravity torque, and support load at current ctx.data.',
                    'params': (
                        '  entity (str): Target entity name (e.g. "tool", "box").\n'
                        '  * (keyword-only):\n'
                        '  hands (list[str] | None): Restrict hand contacts to these hands (default: all hands).\n'
                        '  mu_default (float): Fallback friction coefficient when contact friction is 0 (default: 0.8).'
                    ),
                    'returns': (
                        '  dict: {entity, mass_kg, weight_n, com_world, support_load_n, support_load_fraction, '
                        'support_contacts, hand_contact_count, active_hand_regions, total_hand_normal_force_n, '
                        'contact_centroid_world, contact_centroid_lever_arm_mm, contact_span_mm, '
                        'required_gravity_torque_nm, hand_contacts, conditional_note}'
                    ),
                    'example': (
                        "  ctx.set_frame(24)\n"
                        "  gw = ctx.grasp_wrench('tool', hands=['right'])\n"
                        "  print(gw['weight_n'], gw['contact_span_mm'], gw['active_hand_regions'])"
                    ),
                },
                'solve_hand_ik': {
                    'brief': 'White-box single-frame LM hand IK (no side effects)',
                    'summary': 'Single-frame Levenberg-Marquardt hand IK sharing the exact MuJoCo Jacobian + mj_integratePos kernel with propose_hand_pose. Does not mutate ctx.data.',
                    'params': (
                        '  hand (str): "left" or "right".\n'
                        '  entity (str): Target entity name.\n'
                        '  target_specs (list[dict]): List of target dicts ({region|regions, target_point_local_m|target_point_world_m|local_box_m, target_normal_local|target_normal_world, target_gap_m}).\n'
                        '  * (keyword-only):\n'
                        '  frame_idx (int | None): Optional frame to evaluate at (defaults to current ctx.data).\n'
                        '  init_wrist, init_q, ref_wrist, ref_q, prev_wrist, prev_q: Optional initial/anchor poses.\n'
                        '  lock_wrist (bool): Lock 6-DoF wrist if True (default: False).\n'
                        '  target_gap_m (float): Default pad surface gap in m (default: -0.0008).\n'
                        '  worktop_clearance_m (float): Static support clearance in m (default: 0.004).\n'
                        '  max_iters (int): Max LM iterations <= 80 (default: 35).'
                    ),
                    'returns': (
                        '  dict: {wrist_pose (4,4), q_command (nj,), converged, stop_reason, iterations, residual_norm, '
                        'per_region_gap_mm, min_static_clearance_mm, min_self_clearance_mm, max_object_penetration_mm, '
                        'wrist_delta_mm, wrist_rot_delta_deg, max_joint_delta_deg, ...}'
                    ),
                    'example': (
                        "  sol = ctx.solve_hand_ik('right', 'tool', [{'region': 'thumb', 'target_gap_m': -0.0008}], frame_idx=24)\n"
                        "  print(sol['converged'], sol['per_region_gap_mm'], sol['min_static_clearance_mm'])"
                    ),
                },
                'solve_hand_window_ik': {
                    'brief': 'Multi-frame masked LM + PCHIP + avoid_entities window IK (0 outside-window delta)',
                    'summary': (
                        'White-box multi-frame LM hand IK with DOF masking (wrist_mode & movable_groups), '
                        'multi-object avoid_entities repulsion, PCHIP + collision infill, and 0.0 outside-window delta (no side effects).'
                    ),
                    'params': (
                        '  hand ("left"|"right"), entity (str), frames ((s,e) or list), targets (dict|list[{region|regions, target_entity?, target_gap_m?, weight?, pad_only?, local_point|world_point?, local_normal|world_normal?, local_box_m?}]; values may be scalar/vec3, list, or fn(frame,frac)).\n'
                        '  * wrist_mode: "full" | "translate_only" (0 rot delta) | "lock" (0 wrist delta).\n'
                        '  * movable_groups: regions/joints allowed to move (None=all; locked move 0.0 rad).\n'
                        '  * avoid_entities: entities to repel from (None->worktop/static; e.g. ["worktop","other"]).\n'
                        '  * Clearances/weights: worktop_clearance_m=0.004, avoid_clearance_m=0.004, avoid_weight=20.0, target_gap_m=-0.0008.\n'
                        '  * Solver: step_stride=2, blend_frames=0, max_iters=40, base_wrists/base_q, reg_ref/reg_prev=1.0, collision_infill_threshold_m=-0.001.'
                    ),
                    'returns': (
                        '  dict: {wrist_poses (T,4,4), q_command (T,nj), window_frames, solved_frames, infilled_frames, '
                        'outside_window_max_delta (0.0), converged_fraction, worst_frame, avoid_entities, '
                        'avoid_entity_min_clearance_mm:{ent:mm}, avoid_entity_clearances, frame_metrics, warnings}'
                    ),
                    'example': (
                        "  sol = ctx.solve_hand_window_ik('right', 'obj_a', (20, 40),\n"
                        "      [{'region': 'thumb', 'target_gap_m': -0.0008}, {'region': 'index', 'target_gap_m': -0.0008}],\n"
                        "      wrist_mode='translate_only', avoid_entities=['worktop', 'obj_b'], avoid_clearance_m=0.004)\n"
                        "  print(sol['converged_fraction'], sol['avoid_entity_min_clearance_mm'])"
                    ),
                },
                'rollout_window': {
                    'brief': f'Mode-explicit local MuJoCo PD rollout (budget: {step_cap} steps)',
                    'summary': 'Run an isolated local MuJoCo PD dynamic rollout over [start_frame, end_frame] in kinematic, unaided, privileged, or dual mode.',
                    'params': (
                        '  start_frame, end_frame (int): Window frame IDs (start < end).\n'
                        '  * (keyword-only):\n'
                        '  mode (str): "kinematic_object_pd" | "unaided_object_pd" | "privileged_object_pd" | "dual_privileged_and_unaided".\n'
                        '  modes (list[str] | None): Optional explicit multi-mode list.\n'
                        '  hand_overrides (dict | None): {hand: {wrist_poses, q_commands, start_frame, end_frame, blend_frames}}.\n'
                        '  init_velocity ("finite_diff"|"zero"), init_from ("auto"|"rehearsal_state"|"reference_pose"|"unaided_prefix_replay"|"formal_reset"), max_steps, policy, stop_on_exceed.'
                    ),
                    'returns': '  dict: {status, mode, init_source, init_state_origin, evidence_limitations, steps_run, object_motion, hand_tracking, contact_load_summary, hand_env_contacts, hand_object_contacts, health, measured, missing, evidence_binding}',
                    'example': (
                        "  rw = ctx.rollout_window(20, 35, mode='unaided_object_pd')\n"
                        "  print(rw['status'], rw['init_state_origin'], rw.get('object_motion'))"
                    ),
                },
                'rollout_candidates': {
                    'brief': f'Same-start parallel multi-candidate rollout + comparison_rows (<=8 workers, cap: {batch_cap} steps)',
                    'summary': 'Compare up to 16 candidates ("original_unedited", "baseline", candidate_ref, or raw hand_overrides) from cryptographically verified identical initial state.',
                    'params': (
                        '  candidates (list[str | dict]): "original_unedited" (frozen pre-edit control), "baseline" (current draft), candidate_ref, or dicts {label, source?, hand_overrides|hand|wrist_poses|q_commands}.\n'
                        '  * (keyword-only):\n'
                        '  end_frame (int, required), start_frame (int | None), mode ("privileged_object_pd"|"unaided_object_pd"|"dual_privileged_and_unaided"), modes, unaided_end_frame, init_from ("auto"|"unaided_prefix_replay"|"rehearsal_state"|"reference_pose"|"formal_reset"), auto_fork_before_edits, workers (1..8), policy, stop_on_exceed.'
                    ),
                    'returns': (
                        '  dict: {status, same_start_verified, init_state_sha256, init_source, init_state_origin, evidence_limitations, '
                        'baseline_sha256, original_unedited_baseline_sha256, baseline_matches_original_unedited, active_edits_present_in_baseline, warning, '
                        'fork_start_frame, fork_end_frame, comparison_rows:[{label, candidate_ref, status, init_source, reason (if unmeasured), privileged_first_failure, unaided_first_failure, entity_peaks}], candidates:[...]}'
                    ),
                    'example': (
                        "  rc = ctx.rollout_candidates(['original_unedited', {'label': 'ik', 'hand': 'right', 'wrist_poses': sol['wrist_poses'], 'q_commands': sol['q_command']}],\n"
                        "      start_frame=20, end_frame=35, mode='unaided_object_pd', init_from='unaided_prefix_replay', workers=2)\n"
                        "  for row in rc['comparison_rows']: print(row)"
                    ),
                },
                'run_physical_probe': {
                    'brief': 'Unaided native-clock hypothesis probe + per-source contact wrenches/torques',
                    'summary': (
                        'Restore state at start_time_s (rehearsal NPZ or reference fallback), surgically strip object external forces, '
                        'apply optional wrist/joint deltas, step unaided on native clock, and measure object drift + per-source/per-finger contact wrenches & torques.'
                    ),
                    'params': (
                        '  * (all keyword-only):\n'
                        '  start_time_s (float, required): Probe start time in seconds.\n'
                        '  duration_s (float): Probe duration in seconds (default: 0.25).\n'
                        '  entity (str | None): Target object to analyze (default: all free objects).\n'
                        '  hands (list[str] | None): Subset of hands to inspect.\n'
                        '  wrist_deltas (dict | None): {hand: [dx,dy,dz] | [dx,dy,dz,rx,ry,rz] | {pos, rotvec, frame}}.\n'
                        '  joint_deltas (dict | None): {joint_name: delta_rad}.\n'
                        '  torque_origin (str): "com" or "root" (default: "com").\n'
                        '  measure_wrenches (bool): Compute per-source contact wrenches/torques (default: True).\n'
                        '  candidate_ref (str | None): Optional compiled candidate_ref overlay.'
                    ),
                    'returns': '  dict: {status, init_source, init_step, init_state_sha256, t_start_s, t_end_s, measured, missing, entities, health, evidence_binding, steps_remaining}',
                    'example': (
                        "  rp = ctx.run_physical_probe(start_time_s=0.4, duration_s=0.12, entity='tool',\n"
                        "      wrist_deltas={'right': [0.0, 0.0, 0.005]}, torque_origin='com')\n"
                        "  print(rp['status'], rp['measured'].get('max_pos_err_m'), rp['measured'].get('dominant_torque_source'))"
                    ),
                },
                'step': {
                    'brief': f'Step private sim by n steps (budget: {step_cap} steps)',
                    'summary': 'Advance ctx.data by n MuJoCo steps using current controls/mocap.',
                    'params': '  n (int): Non-negative number of steps to advance (default: 1).',
                    'returns': '  int: Cumulative simulation steps used so far in this probe call.',
                    'example': (
                        "  ctx.set_frame(10)\n"
                        "  used = ctx.step(5)\n"
                        "  print(used, ctx.contacts())"
                    ),
                },
                'render_closeup': {
                    'brief': 'Render <=1 closeup PNG (focus: [x,y,z] or body/geom/entity)',
                    'summary': 'Render an offscreen RGB closeup centered on focus (at most 1 closeup per probe call).',
                    'params': (
                        '  focus (str | array[3]): Entity/body/geom name or [x, y, z] world lookat point.\n'
                        '  azimuth, elevation, distance (float): Free camera spherical pose.\n'
                        '  show_hulls (bool): Overlay collision hulls (default: True).\n'
                        '  width, height (int): Image dimensions in [64, 1024] (default: 512).'
                    ),
                    'returns': '  str: Output PNG filename ("closeup.png").',
                    'example': (
                        "  ctx.set_frame(24)\n"
                        "  print(ctx.render_closeup('tool', azimuth=45, elevation=-20, distance=0.25))"
                    ),
                },
                'emit_hand_candidate': {
                    'brief': f'Emit <= {emit_cap} dense hand candidate(s) (accepts window or full-clip arrays)',
                    'summary': (
                        f'Emit up to {emit_cap} independent dense hand candidate(s) in synthesize_hand_candidate_python. '
                        'Accepts either window-length (n_win, ...) OR full-clip (T, ...) arrays (e.g. directly from ctx.solve_hand_window_ik).'
                    ),
                    'params': (
                        '  hand (str): "left" or "right".\n'
                        '  start_frame, end_frame (int): Inclusive source frame bounds.\n'
                        '  * (keyword-only):\n'
                        '  wrist_poses (ndarray | None): Valid SE(3) shape (n_win, 4, 4) or (T, 4, 4).\n'
                        '  q_commands (ndarray | None): Joint targets shape (n_win, nj) or (T, nj).\n'
                        '  reference_entity (str | None), blend_frames (int | None), replace_overlapping (bool), label (str), note (str).'
                    ),
                    'returns': '  dict: {label, index, hand, frames, has_wrist_poses, has_q_commands, reference_entity, blend_frames, replace_overlapping, note}',
                    'example': (
                        "  sol = ctx.solve_hand_window_ik('right', 'tool', (20, 40), [{'region': 'thumb'}])\n"
                        "  meta = ctx.emit_hand_candidate('right', 20, 40, wrist_poses=sol['wrist_poses'], q_commands=sol['q_command'], blend_frames=0, label='ik_v1')\n"
                        "  print(meta)"
                    ),
                },
                'emit_object_candidate': {
                    'brief': f'Emit <= {obj_emit_cap} dense SE(3) object candidate(s)',
                    'summary': f'Emit up to {obj_emit_cap} dense SE(3) object pose candidate(s) in Stage 2 inspect_scene_python.',
                    'params': (
                        '  entity (str): Scene object entity name.\n'
                        '  start_frame, end_frame (int): Inclusive source frame bounds.\n'
                        '  poses_se3 (ndarray): Valid SE(3) shape (n_win, 4, 4).\n'
                        '  * (keyword-only):\n'
                        '  blend_frames (int | None), frame ("world"|"object_local"), mode ("append"|"replace_entity"), label (str), note (str).'
                    ),
                    'returns': '  dict: {label, index, entity, frames, blend_frames, frame, mode, note}',
                    'example': (
                        "  poses = ctx.authored_poses['tool'][10:21].copy()\n"
                        "  poses[:, 2, 3] += 0.005\n"
                        "  print(ctx.emit_object_candidate('tool', 10, 20, poses, label='lift_5mm'))"
                    ),
                },
                'hand_model_summary': {
                    'brief': 'Cached read-only hand model summary card (joints, actuators, coupling, sim friction)',
                    'summary': (
                        'Build once per scene and return a read-only copy of the hand model summary card '
                        'reflecting live MjModel joint ranges, actuators, transmission couplings, and simulated friction.'
                    ),
                    'params': '  (no parameters)',
                    'returns': (
                        '  dict: {schema, status, scope, real_world_compliance, real_world_friction_calibrated, '
                        'hands:{side:{joint_ranges, actuators, transmission_coupling, simulated_friction, ...}}}'
                    ),
                    'example': (
                        "  card = ctx.hand_model_summary()\n"
                        "  print(card['schema'], list(card['hands'].keys()))"
                    ),
                },
            }

        def _help(name=None) -> str:
            """Return & print compact overview (name=None) or auto-generated exact help for one ctx method."""
            docs = _method_doc_catalog()
            conditional_methods = {
                'emit_hand_candidate': (
                    _emit_hand_candidate,
                    'ctx.emit_hand_candidate(...) is only callable inside synthesize_hand_candidate_python (not read-only inspect_scene_python).',
                ),
                'emit_object_candidate': (
                    _emit_object_candidate,
                    'ctx.emit_object_candidate(...) is only callable inside Stage 2 inspect_scene_python.',
                ),
            }
            help_aliases = {
                'emit_candidate': 'emit_hand_candidate',
                'emit_hand': 'emit_hand_candidate',
                'emit_object': 'emit_object_candidate',
            }

            def _render_method_help(m_name: str, fn, *, extra_note: str | None = None) -> str:
                sig_str = _format_sig(fn)
                ret_str = _return_type_str(fn)
                ret_suffix = f' -> {ret_str}' if ret_str else ''
                entry = docs.get(m_name, {})
                parts = [f'ctx.{m_name}{sig_str}{ret_suffix}']
                if extra_note:
                    parts.append(f'Note: {extra_note}')
                if entry.get('summary'):
                    parts.append(f"Summary: {entry['summary']}")
                if entry.get('params'):
                    parts.append('Parameters:\n' + entry['params'])
                if entry.get('returns'):
                    parts.append('Returns:\n' + entry['returns'])
                if entry.get('example'):
                    parts.append('Example:\n' + entry['example'])
                return '\n'.join(parts)

            if isinstance(name, str) and name == 'members':
                text = ' '.join('ctx.' + key for key in sorted(_ATTR_DOCS.keys() | method_registry.keys()))
                print(text)
                return text

            # 1. Compact overview with exact auto-generated signatures from live bound functions.
            if name is None or (isinstance(name, str) and not name.strip()):
                lines = [
                    'SceneProbeContext (isolated MuJoCo copy; call ctx.help("<method>") for params, return schema & snippet):',
                    '  Data: ' + ', '.join('ctx.' + key for key in _ATTR_DOCS),
                    '  ctx.help("members") lists the public names available in this probe.',
                    '  Skills (read-only): ctx.skills.search(...), ctx.skills.get_card(skill_id), ctx.skills.load(skill_id) -> sk.run(ctx, binding)',
                    '  Methods (exact live signatures; `*` = keyword-only after):',
                ]
                for m_name, fn in method_registry.items():
                    sig_str = _format_sig(fn)
                    brief = docs.get(m_name, {}).get('brief', '')
                    if brief:
                        lines.append(f'    ctx.{m_name}{sig_str}  -- {brief}')
                    else:
                        lines.append(f'    ctx.{m_name}{sig_str}')
                if not can_emit_candidate:
                    lines.append(
                        '  Note: ctx.emit_hand_candidate(...) is bound only in synthesize_hand_candidate_python '
                        '(call ctx.help("emit_hand_candidate") for its signature).'
                    )
                lines.append('  Pre-injected globals: ctx, np, mujoco, math, json')
                lines.append(
                    '  Allowed imports: ' + ', '.join(sorted(ALLOWED_IMPORTS))
                )
                text = '\n'.join(lines)
                print(text)
                return text

            # 2. Per-method / per-attribute lookup (supports callable, "grasp_wrench", "ctx.grasp_wrench", etc.).
            resolved_name = None
            alias_note = None
            if callable(name):
                for m_name, fn in method_registry.items():
                    if fn is name:
                        resolved_name = m_name
                        break
                raw_query = getattr(name, '__name__', repr(name))
            else:
                raw_query = str(name).strip()
                norm = raw_query
                if norm.startswith('ctx.'):
                    norm = norm[4:]
                if norm.endswith('()'):
                    norm = norm[:-2]
                norm = norm.strip()
                norm_low = norm.lower()
                if norm in method_registry:
                    resolved_name = norm
                else:
                    lower_map = {k.lower(): k for k in method_registry}
                    if norm_low in lower_map:
                        resolved_name = lower_map[norm_low]
                    elif norm_low in help_aliases:
                        target_m = help_aliases[norm_low]
                        alias_note = f'Use ctx.{target_m}(...) (there is no bare {norm!r} helper).'
                        if target_m in method_registry:
                            resolved_name = target_m
                        elif target_m in conditional_methods:
                            cond_fn, cond_note = conditional_methods[target_m]
                            text = _render_method_help(target_m, cond_fn, extra_note=f'{alias_note} {cond_note}')
                            print(text)
                            return text
                    elif norm_low in conditional_methods:
                        cond_fn, cond_note = conditional_methods[norm_low]
                        text = _render_method_help(norm_low, cond_fn, extra_note=cond_note)
                        print(text)
                        return text
                    elif norm in _ATTR_DOCS:
                        text = _ATTR_DOCS[norm]
                        print(text)
                        return text
                    else:
                        attr_lower = {k.lower(): k for k in _ATTR_DOCS}
                        if norm_low in attr_lower:
                            text = _ATTR_DOCS[attr_lower[norm_low]]
                            print(text)
                            return text

            if resolved_name is not None:
                text = _render_method_help(resolved_name, method_registry[resolved_name], extra_note=alias_note)
                print(text)
                return text

            # 3. Unknown topic -> friendly close-match suggestions + full available method list (never raises).
            all_methods = sorted(method_registry.keys())
            all_topics = sorted(set(all_methods) | set(_ATTR_DOCS.keys()) | set(conditional_methods.keys()))
            q_clean = raw_query.removeprefix('ctx.').removesuffix('()').strip().lower()
            close = difflib.get_close_matches(q_clean, all_topics, n=5, cutoff=0.4)
            if not close and q_clean:
                close = [t for t in all_topics if q_clean in t.lower()][:5]
            msg_lines = [f'Unknown ctx method/attribute: {raw_query!r}']
            if close:
                msg_lines.append('Close matches: ' + ', '.join(close))
            msg_lines.append('Available methods: ' + ', '.join(all_methods))
            if not can_emit_candidate and 'emit' in q_clean:
                msg_lines.append(
                    'Hint: candidate emission uses ctx.emit_hand_candidate(...) inside synthesize_hand_candidate_python.'
                )
            msg_lines.append('Tip: call ctx.help() for the compact overview, or ctx.help("<method>") for exact usage.')
            text = '\n'.join(msg_lines)
            print(text)
            return text

        def _sample_at_frames(source_frames, *, outside='error'):
            return _sample_retained(self.retained_controls, self.source_frames, self.source_times_s,
                                    hand_meta_map, source_frames, outside)

        def _set_frame(frame_idx: int) -> int:
            if not isinstance(frame_idx, (int, np.integer)) or isinstance(frame_idx, bool):
                raise TypeError(f'frame_idx must be an integer, got {type(frame_idx).__name__}')
            fi = int(frame_idx)
            poses_src = self.authored_poses
            if not poses_src and isinstance(self.reference, dict):
                poses_src = self.reference.get('object_poses') or {}

            lengths = [len(arr) for arr in poses_src.values() if hasattr(arr, '__len__')]
            lengths.extend(len(arr) for arr in hand_wrists_map.values() if hasattr(arr, '__len__'))
            if self.source_frames:
                lengths.append(len(self.source_frames))
            if not lengths:
                raise RuntimeError('No trajectory frames available in probe context')
            total = min(lengths)

            if self.source_frames and fi in self.source_frames:
                idx = self.source_frames.index(fi)
            elif -total <= fi < total:
                idx = fi if fi >= 0 else total + fi
            else:
                raise IndexError(f'frame_idx {fi} out of range (0..{total - 1})')

            for ent, track in poses_src.items():
                if idx >= len(track):
                    continue
                body_name = entity_bodies_map.get(ent)
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)) if body_name else -1
                if bid < 0:
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent))
                if bid < 0:
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent}'))
                if bid < 0 or int(model.body_jntnum[bid]) <= 0:
                    continue
                jid = int(model.body_jntadr[bid])
                if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    _set_free_pose(mujoco, np, model, data, jid, track[idx])

            for side, meta in hand_meta_map.items():
                wrists = hand_wrists_map.get(side)
                if wrists is not None and idx < len(wrists):
                    pose = np.asarray(wrists[idx], dtype=np.float64)
                    fj = meta.get('free_joint')
                    if fj:
                        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fj))
                        if jid >= 0:
                            _set_free_pose(mujoco, np, model, data, jid, pose)
                    mb = meta.get('mocap_body')
                    if mb:
                        mbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mb))
                        if mbid >= 0 and int(model.body_mocapid[mbid]) >= 0:
                            mid = int(model.body_mocapid[mbid])
                            quat = np.empty(4, dtype=np.float64)
                            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3], dtype=np.float64).reshape(9))
                            data.mocap_pos[mid] = pose[:3, 3]
                            data.mocap_quat[mid] = quat
                q_track = hand_q_map.get(side)
                if q_track is not None and idx < len(q_track):
                    q_row = np.asarray(q_track[idx], dtype=np.float64)
                    jnames = meta.get('joint_names') or ()
                    anames = meta.get('actuator_names') or ()
                    for col, jname in enumerate(jnames):
                        if col >= len(q_row):
                            break
                        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname))
                        if jid >= 0:
                            data.qpos[int(model.jnt_qposadr[jid])] = float(q_row[col])
                        if col < len(anames):
                            aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, anames[col]))
                            if aid >= 0:
                                data.ctrl[aid] = float(q_row[col])

            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            return idx

        def _geom_distance(geom_a, geom_b, distmax: float = 10.0) -> tuple[float, str, str]:
            geoms_a = _resolve_geoms(geom_a)
            geoms_b = _resolve_geoms(geom_b)
            max_d = float(distmax)
            if not math.isfinite(max_d) or max_d <= 0.0:
                raise ValueError('distmax must be a positive finite number')
            skip_self = len(geoms_a) > 1 or len(geoms_b) > 1
            best_dist = math.inf
            best_pair = None
            fromto = np.zeros(6, dtype=np.float64)
            for ga in geoms_a:
                for gb in geoms_b:
                    if skip_self and ga == gb:
                        continue
                    d = float(mujoco.mj_geomDistance(model, data, ga, gb, max_d, fromto))
                    if d < best_dist:
                        best_dist = d
                        best_pair = (ga, gb)
            if best_pair is None:
                raise ValueError('No distinct geom pairs found between inputs')
            return (float(best_dist), _geom_name(model, best_pair[0]), _geom_name(model, best_pair[1]))

        def _contacts(entity=None) -> list[dict]:
            allowed_geoms = set(_resolve_geoms(entity)) if entity is not None else None
            rows = []
            cf = np.zeros(6, dtype=np.float64)
            for i in range(int(data.ncon)):
                con = data.contact[i]
                g1, g2 = int(con.geom1), int(con.geom2)
                if allowed_geoms is not None and g1 not in allowed_geoms and g2 not in allowed_geoms:
                    continue
                if int(con.efc_address) >= 0:
                    cf[:] = 0.0
                    mujoco.mj_contactForce(model, data, i, cf)
                    normal_n = float(cf[0])
                else:
                    normal_n = 0.0
                rows.append({
                    'geom1': _geom_name(model, g1),
                    'geom2': _geom_name(model, g2),
                    'dist_mm': round(float(con.dist) * 1000.0, 4),
                    'normal_force_n': round(normal_n, 4),
                    'pos_world': [round(float(v), 6) for v in con.pos],
                })
            return rows

        def _step(n: int = 1) -> int:
            if not isinstance(n, (int, np.integer)) or isinstance(n, bool):
                raise TypeError(f'step(n) requires an integer, got {type(n).__name__}')
            count = int(n)
            if count < 0:
                raise ValueError('step(n) requires n >= 0')
            win_used = int(state_box.get('window_steps_used', 0))
            if win_used + count > step_cap:
                raise RuntimeError(f'Step budget ({step_cap}) exceeded in read-only probe')
            if count > 0:
                mujoco.mj_step(model, data, count)
                state_box['window_steps_used'] = win_used + count
                state_box['steps_used'] += count
            return int(state_box['steps_used'])

        def _resolve_focus(focus):
            if isinstance(focus, str):
                if focus in entity_bodies_map:
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity_bodies_map[focus]))
                    if bid >= 0:
                        return np.asarray(data.xpos[bid], dtype=np.float64).copy()
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, focus))
                if bid >= 0:
                    return np.asarray(data.xpos[bid], dtype=np.float64).copy()
                gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, focus))
                if gid >= 0:
                    return np.asarray(data.geom_xpos[gid], dtype=np.float64).copy()
                geoms = _resolve_geoms(focus)
                return np.mean(np.asarray([data.geom_xpos[g] for g in geoms], dtype=np.float64), axis=0)
            arr = np.asarray(focus, dtype=np.float64)
            if arr.shape != (3,) or not bool(np.isfinite(arr).all()):
                raise ValueError('focus must be a 3D world point [x, y, z] or a body/geom/entity name')
            return arr.copy()

        def _render_closeup(
            focus,
            azimuth: float = 45.0,
            elevation: float = -20.0,
            distance: float = 0.28,
            show_hulls: bool = True,
            width: int = 512,
            height: int = 512,
        ) -> str:
            if state_box['closeup_path'] is not None:
                raise RuntimeError('At most 1 closeup PNG may be rendered per read-only probe call')
            w = max(64, min(int(width), 1024))
            h = max(64, min(int(height), 1024))
            az = float(azimuth)
            el = float(elevation)
            dist = float(distance)
            if not (math.isfinite(az) and math.isfinite(el) and math.isfinite(dist) and dist > 0.0):
                raise ValueError('azimuth, elevation, and positive distance must be finite numbers')
            lookat = _resolve_focus(focus)

            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            cam.lookat[:] = lookat
            cam.azimuth = az
            cam.elevation = el
            cam.distance = dist

            opt = mujoco.MjvOption()
            mujoco.mjv_defaultOption(opt)

            saved_rgba = model.geom_rgba.copy()
            saved_group = model.geom_group.copy()
            saved_offw = int(model.vis.global_.offwidth)
            saved_offh = int(model.vis.global_.offheight)
            try:
                model.vis.global_.offwidth = max(saved_offw, w)
                model.vis.global_.offheight = max(saved_offh, h)
                if show_hulls:
                    opt.geomgroup[:] = 1
                    for g in range(int(model.ngeom)):
                        is_col = bool(int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
                        if is_col and (int(model.geom_group[g]) == 3 or float(model.geom_rgba[g, 3]) < 0.05):
                            color = _HULL_PALETTE[(int(model.geom_bodyid[g]) + g) % len(_HULL_PALETTE)]
                            model.geom_rgba[g] = color
                else:
                    opt.geomgroup[3] = 0
                with mujoco.Renderer(model, height=h, width=w) as renderer:
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    rgb = renderer.render()
            finally:
                model.geom_rgba[:] = saved_rgba
                model.geom_group[:] = saved_group
                model.vis.global_.offwidth = saved_offw
                model.vis.global_.offheight = saved_offh

            closeup_root.mkdir(parents=True, exist_ok=True)
            out_path = closeup_root / 'closeup.png'
            _write_png(out_path, rgb)
            state_box['closeup_path'] = str(out_path)
            return out_path.name

        def _jac_geom(geom_or_point, *, body=None, dof_adrs=None):
            jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
            jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
            if body is not None:
                pt = np.asarray(geom_or_point, dtype=np.float64).reshape(3)
                if not bool(np.isfinite(pt).all()):
                    raise ValueError('Point coordinates must be finite')
                if isinstance(body, (int, np.integer)) and not isinstance(body, bool):
                    bid = int(body)
                else:
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(body)))
                if not (0 <= bid < int(model.nbody)):
                    raise KeyError(f'Unknown body: {body!r}')
                mujoco.mj_jac(model, data, jacp, jacr, pt, bid)
            else:
                geoms = _resolve_geoms(geom_or_point)
                if len(geoms) != 1:
                    raise ValueError(f'jac_geom requires a single geom (got {len(geoms)} for {geom_or_point!r})')
                mujoco.mj_jacGeom(model, data, jacp, jacr, int(geoms[0]))
            if dof_adrs is not None:
                cols = [int(c) for c in dof_adrs]
                return jacp[:, cols].copy(), jacr[:, cols].copy()
            return jacp, jacr

        def _region_distance(hand: str, region: str, target, pad_only: bool = False, distmax: float = 0.25) -> dict:
            if hand not in hand_models_map:
                raise KeyError(f'Unknown hand {hand!r}; available: {sorted(hand_models_map)}')
            regs = hand_models_map[hand]['regions']
            if region not in regs:
                raise KeyError(f'Unknown region {region!r} for hand {hand!r}; available: {sorted(regs)}')
            geoms_a = regs[region]['pad_geom_ids'] if pad_only else regs[region]['geom_ids']
            if not geoms_a:
                raise ValueError(f'Region {hand}.{region} has no collision geoms')
            geoms_b = _resolve_geoms(target)
            max_d = float(distmax)
            if not math.isfinite(max_d) or max_d <= 0.0:
                raise ValueError('distmax must be positive and finite')
            best_dist = math.inf
            best = None
            ft = np.zeros(6, dtype=np.float64)
            for ga in geoms_a:
                for gb in geoms_b:
                    if ga == gb:
                        continue
                    ft[:] = 0.0
                    d = float(mujoco.mj_geomDistance(model, data, int(ga), int(gb), max_d, ft))
                    if d < best_dist:
                        best_dist = d
                        best = (int(ga), int(gb), ft.copy())
            if best is None:
                raise ValueError('No distinct geom pairs found for region_distance')
            ga, gb, bft = best
            pt_h = bft[:3].copy()
            pt_t = bft[3:6].copy()
            vec = pt_h - pt_t
            vn = float(np.linalg.norm(vec))
            if vn > 1e-9:
                normal = (vec / vn) if best_dist >= 0.0 else (-vec / vn)
            else:
                diff = data.geom_xpos[ga] - data.geom_xpos[gb]
                dn = float(np.linalg.norm(diff))
                normal = (diff / dn) if dn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            return {
                'hand': hand,
                'region': region,
                'dist_m': round(best_dist, 6),
                'dist_mm': round(best_dist * 1000.0, 3),
                'hand_geom': _geom_name(model, ga),
                'hand_geom_id': ga,
                'target_geom': _geom_name(model, gb),
                'target_geom_id': gb,
                'point_hand_world': [round(float(v), 6) for v in pt_h],
                'point_target_world': [round(float(v), 6) for v in pt_t],
                'normal_target_to_hand': [round(float(v), 6) for v in normal],
            }

        def _grasp_wrench(entity: str, *, hands=None, mu_default: float = 0.8) -> dict:
            """Report factual CoM, contact points, lever arms, contact span, gravity torque & support load."""
            body_name = entity_bodies_map.get(entity)
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)) if body_name else -1
            if bid < 0:
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity))
            if bid < 0:
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{entity}'))
            if bid < 0:
                raise KeyError(f'Unknown entity body for {entity!r}')
            tree_bodies = sorted(_body_descendants(model, bid))
            masses = np.array([float(model.body_mass[b]) for b in tree_bodies], dtype=np.float64)
            total_mass = float(masses.sum())
            if total_mass > 1e-9:
                com = sum(float(model.body_mass[b]) * np.asarray(data.xipos[b], dtype=np.float64) for b in tree_bodies) / total_mass
            else:
                com = np.asarray(data.xpos[bid], dtype=np.float64).copy()
            grav = np.asarray(model.opt.gravity, dtype=np.float64)
            weight_vec = total_mass * grav
            weight_n = float(np.linalg.norm(weight_vec))

            ent_geom_set = set(_body_tree_geoms(model, bid))
            allowed_hands = set(hands) if hands is not None else set(hand_models_map.keys())
            hand_contacts = []
            support_contacts = []
            support_load_n = 0.0
            cf = np.zeros(6, dtype=np.float64)
            for i in range(int(data.ncon)):
                con = data.contact[i]
                g1, g2 = int(con.geom1), int(con.geom2)
                in1, in2 = g1 in ent_geom_set, g2 in ent_geom_set
                if in1 == in2:
                    continue
                other_g = g2 if in1 else g1
                fn = 0.0
                if int(con.efc_address) >= 0:
                    cf[:] = 0.0
                    mujoco.mj_contactForce(model, data, i, cf)
                    fn = max(0.0, float(cf[0]))
                mu = float(con.friction[0]) if len(con.friction) > 0 and float(con.friction[0]) > 0.0 else float(mu_default)
                pos = np.asarray(con.pos, dtype=np.float64)
                n_world = np.asarray(con.frame[:3], dtype=np.float64) * (-1.0 if in1 else 1.0)
                lever = float(np.linalg.norm(pos - com))
                hr = geom_to_hand_region.get(other_g)
                if hr is not None:
                    h_side, r_name = hr
                    if h_side in allowed_hands:
                        hand_contacts.append({
                            'hand': h_side,
                            'region': r_name,
                            'geom': _geom_name(model, other_g),
                            'dist_mm': round(float(con.dist) * 1000.0, 3),
                            'normal_force_n': round(fn, 4),
                            'mu': round(mu, 4),
                            'pos_world': [round(float(v), 5) for v in pos],
                            'normal_into_entity': [round(float(v), 4) for v in n_world],
                            'lever_arm_mm': round(lever * 1000.0, 2),
                        })
                else:
                    support_load_n += fn
                    support_contacts.append({
                        'geom': _geom_name(model, other_g),
                        'dist_mm': round(float(con.dist) * 1000.0, 3),
                        'normal_force_n': round(fn, 4),
                    })

            pts = np.array([row['pos_world'] for row in hand_contacts], dtype=np.float64) if hand_contacts else np.empty((0, 3))
            if len(pts) > 0:
                centroid = pts.mean(axis=0)
                r_cent = centroid - com
                cent_lever_mm = float(np.linalg.norm(r_cent) * 1000.0)
                req_grav_torque = float(np.linalg.norm(np.cross(r_cent, weight_vec)))
                if len(pts) >= 2:
                    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
                    span_mm = float(dists.max() * 1000.0)
                else:
                    span_mm = 0.0
                active_regs = sorted({f"{row['hand']}.{row['region']}" for row in hand_contacts})
                total_hand_fn = sum(float(row['normal_force_n']) for row in hand_contacts)
            else:
                centroid = None
                cent_lever_mm = None
                req_grav_torque = None
                span_mm = 0.0
                active_regs = []
                total_hand_fn = 0.0

            return {
                'entity': entity,
                'mass_kg': round(total_mass, 5),
                'weight_n': round(weight_n, 4),
                'com_world': [round(float(v), 5) for v in com],
                'support_load_n': round(support_load_n, 4),
                'support_load_fraction': round(support_load_n / weight_n, 4) if weight_n > 1e-6 else None,
                'support_contacts': support_contacts[:6],
                'hand_contact_count': len(hand_contacts),
                'active_hand_regions': active_regs,
                'total_hand_normal_force_n': round(total_hand_fn, 4),
                'contact_centroid_world': [round(float(v), 5) for v in centroid] if centroid is not None else None,
                'contact_centroid_lever_arm_mm': round(cent_lever_mm, 2) if cent_lever_mm is not None else None,
                'contact_span_mm': round(span_mm, 2),
                'required_gravity_torque_nm': round(req_grav_torque, 5) if req_grav_torque is not None else None,
                'hand_contacts': hand_contacts[:16],
                'conditional_note': (
                    'Factual snapshot at current ctx.data state (mass, CoM, contact lever arm, span, gravity torque, '
                    'and measured/model contact forces). Not a binary closed-loop grasp feasibility verdict.'
                ),
            }

        def _resolve_frame_idx(fr: int) -> int:
            fi = int(fr)
            if self.source_frames and fi in self.source_frames:
                return self.source_frames.index(fi)
            n_tot = len(self.source_times_s) if self.source_times_s is not None else 0
            if 0 <= fi < n_tot:
                return fi
            raise IndexError(f'Frame {fi} out of source_frames range')

        def _effective_policy(policy_override):
            if isinstance(policy_override, dict):
                return policy_override
            if isinstance(last_rehearsal_meta_map.get('policy'), dict):
                return last_rehearsal_meta_map['policy']
            if isinstance(bound_coupling_policy, dict):
                return bound_coupling_policy
            if isinstance(last_rehearsal_meta_map.get('privileged_cfg'), dict):
                return last_rehearsal_meta_map['privileged_cfg']
            return None

        def _apply_override_with_blend(eff_wrists_d, eff_q_d, side, ov, default_i0, default_i1):
            from scipy.spatial.transform import Rotation

            if side not in eff_wrists_d or not isinstance(ov, dict):
                return None
            ov_i0 = _resolve_frame_idx(ov['start_frame']) if ov.get('start_frame') is not None else default_i0
            ov_i1 = _resolve_frame_idx(ov['end_frame']) if ov.get('end_frame') is not None else default_i1
            if ov_i1 < ov_i0:
                raise ValueError(f'hand_overrides[{side!r}] start_frame must be <= end_frame')
            n_ov = ov_i1 - ov_i0 + 1
            bf = int(ov.get('blend_frames') or 0)
            if bf < 0:
                raise ValueError('blend_frames must be >= 0')
            earliest_idx = None
            n_tot = len(eff_wrists_d[side])
            frames_arr = np.asarray(self.source_frames, dtype=np.float64) if self.source_frames else np.arange(n_tot, dtype=np.float64)
            if bf > 0:
                dist = np.maximum(np.maximum(frames_arr[ov_i0] - frames_arr, frames_arr - frames_arr[ov_i1]), 0.0)
                w = 0.5 * (1.0 + np.cos(np.pi * np.minimum(dist / float(bf), 1.0)))
            else:
                w = None

            if ov.get('wrist_poses') is not None:
                wp = np.asarray(ov['wrist_poses'], dtype=np.float64)
                if wp.shape == (n_ov, 4, 4):
                    base_w = eff_wrists_d[side].copy()
                    eff_wrists_d[side][ov_i0:ov_i1 + 1] = wp
                    if w is not None:
                        # Blend boundary translation & rotation delta smoothly across blend wings.
                        dp_lo = wp[0, :3, 3] - base_w[ov_i0, :3, 3]
                        dr_lo = Rotation.from_matrix(wp[0, :3, :3] @ base_w[ov_i0, :3, :3].T).as_rotvec()
                        dp_hi = wp[-1, :3, 3] - base_w[ov_i1, :3, 3]
                        dr_hi = Rotation.from_matrix(wp[-1, :3, :3] @ base_w[ov_i1, :3, :3].T).as_rotvec()
                        for k_idx in range(0, ov_i0):
                            wk = float(w[k_idx])
                            if wk > 1e-12:
                                eff_wrists_d[side][k_idx, :3, 3] = base_w[k_idx, :3, 3] + wk * dp_lo
                                eff_wrists_d[side][k_idx, :3, :3] = Rotation.from_rotvec(wk * dr_lo).as_matrix() @ base_w[k_idx, :3, :3]
                        for k_idx in range(ov_i1 + 1, n_tot):
                            wk = float(w[k_idx])
                            if wk > 1e-12:
                                eff_wrists_d[side][k_idx, :3, 3] = base_w[k_idx, :3, 3] + wk * dp_hi
                                eff_wrists_d[side][k_idx, :3, :3] = Rotation.from_rotvec(wk * dr_hi).as_matrix() @ base_w[k_idx, :3, :3]
                    diff_idx = np.flatnonzero(np.max(np.abs(eff_wrists_d[side] - base_w), axis=(1, 2)) > 1e-9)
                    if len(diff_idx):
                        earliest_idx = int(diff_idx[0]) if earliest_idx is None else min(earliest_idx, int(diff_idx[0]))
                elif wp.shape == eff_wrists_d[side].shape:
                    base_w = eff_wrists_d[side]
                    diff_idx = np.flatnonzero(np.max(np.abs(wp - base_w), axis=(1, 2)) > 1e-9)
                    if len(diff_idx):
                        earliest_idx = int(diff_idx[0]) if earliest_idx is None else min(earliest_idx, int(diff_idx[0]))
                    eff_wrists_d[side] = wp.copy()
                else:
                    raise ValueError(f'hand_overrides[{side!r}].wrist_poses shape {wp.shape} mismatch')

            if ov.get('q_commands') is not None:
                qc = np.asarray(ov['q_commands'], dtype=np.float64)
                if qc.shape == (n_ov, eff_q_d[side].shape[1]):
                    base_q = eff_q_d[side].copy()
                    eff_q_d[side][ov_i0:ov_i1 + 1] = qc
                    if w is not None:
                        dq_lo = qc[0] - base_q[ov_i0]
                        dq_hi = qc[-1] - base_q[ov_i1]
                        for k_idx in range(0, ov_i0):
                            wk = float(w[k_idx])
                            if wk > 1e-12:
                                eff_q_d[side][k_idx] = base_q[k_idx] + wk * dq_lo
                        for k_idx in range(ov_i1 + 1, n_tot):
                            wk = float(w[k_idx])
                            if wk > 1e-12:
                                eff_q_d[side][k_idx] = base_q[k_idx] + wk * dq_hi
                    diff_idx = np.flatnonzero(np.max(np.abs(eff_q_d[side] - base_q), axis=1) > 1e-9)
                    if len(diff_idx):
                        earliest_idx = int(diff_idx[0]) if earliest_idx is None else min(earliest_idx, int(diff_idx[0]))
                elif qc.shape == eff_q_d[side].shape:
                    base_q = eff_q_d[side]
                    diff_idx = np.flatnonzero(np.max(np.abs(qc - base_q), axis=1) > 1e-9)
                    if len(diff_idx):
                        earliest_idx = int(diff_idx[0]) if earliest_idx is None else min(earliest_idx, int(diff_idx[0]))
                    eff_q_d[side] = qc.copy()
                else:
                    raise ValueError(f'hand_overrides[{side!r}].q_commands shape {qc.shape} mismatch')
            return earliest_idx

        max_total_script_steps = max(step_cap, MAX_CANDIDATES_BATCH_STEPS)

        def _window_remaining_steps() -> int:
            win_rem = max(0, step_cap - int(state_box.get('window_steps_used', 0)))
            tot_rem = max(0, max_total_script_steps - int(state_box['steps_used']))
            return min(win_rem, tot_rem)

        def _batch_remaining_steps() -> int:
            return max(0, max_total_script_steps - int(state_box['steps_used']))

        def _rollout_window(
            start_frame: int,
            end_frame: int,
            *,
            mode: str = 'kinematic_object_pd',
            modes: tuple[str, ...] | list[str] | None = None,
            unaided_end_frame: int | None = None,
            unaided_end_native_step: int | None = None,
            hand_overrides: dict | None = None,
            init_velocity: str = 'finite_diff',
            init_from: str = 'auto',
            max_steps: int | None = None,
            start_native_step: int | None = None,
            end_native_step: int | None = None,
            policy: dict | None = None,
            stop_on_exceed: bool = False,
            auto_fork_before_edits: bool = False,
        ) -> dict:
            """Run an explicit-mode (or dual-mode) local MuJoCo PD dynamic rollout over [start_frame, end_frame]."""
            mode_list, is_multi = _resolve_rollout_modes(mode, modes)
            if init_velocity not in ('finite_diff', 'zero'):
                raise ValueError('init_velocity must be "finite_diff" or "zero"')
            if init_from not in _VALID_INIT_FROM:
                raise ValueError(f'init_from must be one of {_VALID_INIT_FROM}')
            if self.source_times_s is None or len(self.source_times_s) < 2:
                return _unmeasured_rollout_result(mode, 'Missing source_times_s binding')
            if not hand_models_map or not hand_wrists_map or not hand_q_map:
                return _unmeasured_rollout_result(mode, 'Missing hand_models / hand_wrists / hand_q bindings')
            for side, hm in hand_models_map.items():
                if hm['mocap_id'] < 0 or hm['free_joint_id'] < 0:
                    return _unmeasured_rollout_result(mode, f'Hand {side!r} lacks mocap_body/free_joint PD binding')
                if side not in hand_wrists_map or side not in hand_q_map:
                    return _unmeasured_rollout_result(mode, f'Hand {side!r} lacks trajectory arrays')
                if any(a < 0 for a in hm['actuator_ids']):
                    return _unmeasured_rollout_result(mode, f'Hand {side!r} lacks actuator bindings')

            i0 = _resolve_frame_idx(start_frame)
            i1 = _resolve_frame_idx(end_frame)
            if i1 <= i0:
                raise ValueError('rollout_window requires start_frame < end_frame')
            unaided_i1 = _resolve_frame_idx(unaided_end_frame) if unaided_end_frame is not None else None
            if unaided_i1 is not None and unaided_i1 <= i0:
                raise ValueError('unaided_end_frame must be > start_frame')

            eff_wrists = {s: arr.copy() for s, arr in hand_wrists_map.items()}
            eff_q = {s: arr.copy() for s, arr in hand_q_map.items()}
            earliest_edit_idx = None
            if isinstance(hand_overrides, dict):
                for side, ov in hand_overrides.items():
                    e_idx = _apply_override_with_blend(eff_wrists, eff_q, side, ov, i0, i1)
                    if e_idx is not None:
                        earliest_edit_idx = e_idx if earliest_edit_idx is None else min(earliest_edit_idx, e_idx)

            if auto_fork_before_edits and earliest_edit_idx is not None and start_native_step is None:
                fork_i0 = max(0, min(i0, earliest_edit_idx - 1))
                i0 = fork_i0

            poses_src = self.authored_poses or (self.reference.get('object_poses') if isinstance(self.reference, dict) else {}) or {}
            eff_policy = _effective_policy(policy)

            def _resolve_mode_end_native_step(mode_name: str):
                if mode_name == 'unaided_object_pd':
                    if unaided_end_native_step is not None:
                        return int(unaided_end_native_step)
                    if unaided_end_frame is not None:
                        return None
                return end_native_step

            precomputed_init = None
            if init_from == 'unaided_prefix_replay':
                pre_w = original_unedited_hand_wrists_map if (original_unedited_available and baseline_matches_original_unedited) else hand_wrists_map
                pre_q = original_unedited_hand_q_map if (original_unedited_available and baseline_matches_original_unedited) else hand_q_map
                precomputed_init, pre_err, pre_used = _run_unaided_prefix_to_fork(
                    model=model,
                    base_qpos=data.qpos.copy(), formal_reset_state=formal_reset_state,
                    base_ctrl=data.ctrl.copy(),
                    base_mocap_pos=data.mocap_pos.copy(),
                    base_mocap_quat=data.mocap_quat.copy(),
                    entities=self.entities,
                    entity_bodies_map=entity_bodies_map,
                    hand_models_map=hand_models_map,
                    source_times_s=self.source_times_s,
                    prefix_hand_wrists=pre_w,
                    prefix_hand_q=pre_q,
                    fork_i0=i0,
                    start_native_step=start_native_step,
                    remaining_step_budget=_window_remaining_steps(),
                    prefix_used_edited_track=bool(active_edits_present_in_baseline is True),
                )
                state_box['window_steps_used'] = int(state_box.get('window_steps_used', 0)) + int(pre_used)
                state_box['steps_used'] += int(pre_used)
                if pre_err is not None or precomputed_init is None:
                    out_err = _unmeasured_rollout_result(
                        mode if modes is None else '+'.join(mode_list),
                        str((pre_err or {}).get('reason') or 'Unaided prefix replay failed'),
                        status=str((pre_err or {}).get('status') or 'unmeasured'),
                        init_source='unaided_prefix_replay',
                        init_state_kind='unavailable',
                        init_state_origin='unknown',
                        evidence_limitations=['init_state_origin_unverified'],
                    )
                    out_err['steps_remaining'] = _window_remaining_steps()
                    return out_err

            def _run_one(mode_name: str, mode_i1: int):
                res, used = _execute_local_rollout(
                    model=model,
                    base_qpos=data.qpos.copy(), formal_reset_state=formal_reset_state,
                    base_ctrl=data.ctrl.copy(),
                    base_mocap_pos=data.mocap_pos.copy(),
                    base_mocap_quat=data.mocap_quat.copy(),
                    entities=self.entities,
                    entity_bodies_map=entity_bodies_map,
                    hand_models_map=hand_models_map,
                    geom_to_hand_region=geom_to_hand_region,
                    source_frames=self.source_frames,
                    source_times_s=self.source_times_s,
                    poses_src=poses_src,
                    eff_wrists=eff_wrists,
                    eff_q=eff_q,
                    last_rehearsal=self.last_rehearsal,
                    last_rehearsal_meta=last_rehearsal_meta_map,
                    semantic_spec=self.semantic_spec,
                    policy=eff_policy,
                    i0=i0,
                    i1=mode_i1,
                    mode=mode_name,
                    init_velocity=init_velocity,
                    init_from=init_from,
                    max_steps=max_steps,
                    start_native_step=start_native_step,
                    end_native_step=_resolve_mode_end_native_step(mode_name),
                    stop_on_exceed=bool(stop_on_exceed),
                    remaining_step_budget=_window_remaining_steps(),
                    state_ref=bound_state_ref,
                    model_sha256=bound_model_sha256,
                    precomputed_init_state=precomputed_init,
                    real_checkpoint_state=self._real_checkpoint_state,
                )
                state_box['window_steps_used'] = int(state_box.get('window_steps_used', 0)) + int(used)
                state_box['steps_used'] += int(used)
                return res, int(used)

            if not is_multi:
                m0 = mode_list[0]
                m0_i1 = unaided_i1 if (m0 == 'unaided_object_pd' and unaided_i1 is not None) else i1
                out, _ = _run_one(m0, m0_i1)
                out['steps_remaining'] = _window_remaining_steps()
                return out

            by_mode = {}
            total_used = 0
            for m_name in mode_list:
                m_i1 = unaided_i1 if (m_name == 'unaided_object_pd' and unaided_i1 is not None) else i1
                m_res, m_used = _run_one(m_name, m_i1)
                by_mode[m_name] = m_res
                total_used += m_used
            ok_modes = [m_name for m_name in mode_list if by_mode[m_name].get('status') == 'ok']
            bad_modes = [m_name for m_name in mode_list if by_mode[m_name].get('status') != 'ok']
            if len(ok_modes) == len(mode_list):
                agg_status = 'ok'
            elif ok_modes:
                agg_status = 'partial'
            else:
                first_bad = by_mode[bad_modes[0]].get('status', 'unmeasured')
                agg_status = first_bad if first_bad != 'ok' else 'unmeasured'
            ref_row = by_mode[ok_modes[0]] if ok_modes else by_mode[mode_list[0]]
            mode_hashes = [by_mode[m_name].get('init_state_sha256') for m_name in ok_modes if by_mode[m_name].get('init_state_sha256')]
            same_start_modes = bool(mode_hashes and len(mode_hashes) == len(ok_modes) and len(set(mode_hashes)) == 1)
            multi_lims: list[str] = []
            for m_name in mode_list:
                for lim in (by_mode[m_name].get('evidence_limitations') or ()):
                    if isinstance(lim, str) and lim not in multi_lims:
                        multi_lims.append(lim)
            out_multi = {
                'status': agg_status,
                'mode': mode if modes is None else '+'.join(mode_list),
                'modes': list(mode_list),
                'same_start_across_modes': same_start_modes,
                'same_start_verified': same_start_modes,
                'init_state_sha256': mode_hashes[0] if same_start_modes else None,
                'state_sha256': ref_row.get('state_sha256'),
                'real_checkpoint_state_sha256': ref_row.get('real_checkpoint_state_sha256'),
                'real_checkpoint_state_sha256_verified': ref_row.get('real_checkpoint_state_sha256_verified'),
                'init_source': ref_row.get('init_source'),
                'init_state_kind': ref_row.get('init_state_kind'),
                'init_state_origin': ref_row.get('init_state_origin', 'unknown'),
                'evidence_limitations': multi_lims,
                'init_step': ref_row.get('init_step'),
                'init_time_s': ref_row.get('init_time_s'),
                'init_dt_err_ms': ref_row.get('init_dt_err_ms'),
                'init_note': ref_row.get('init_note'),
                'ok_count': len(ok_modes),
                'failed_count': len(bad_modes),
                'unmeasured_modes': bad_modes,
                'steps_run': int(total_used),
                'steps_remaining': _window_remaining_steps(),
                'by_mode': by_mode,
            }
            if 'privileged_object_pd' in by_mode:
                out_multi['privileged'] = by_mode['privileged_object_pd']
            if 'unaided_object_pd' in by_mode:
                out_multi['unaided'] = by_mode['unaided_object_pd']
            return out_multi

        def _rollout_candidates(
            candidates,
            *,
            end_frame: int,
            start_frame: int | None = None,
            mode: str = 'privileged_object_pd',
            modes: tuple[str, ...] | list[str] | None = None,
            unaided_end_frame: int | None = None,
            unaided_end_native_step: int | None = None,
            init_from: str = 'auto',
            init_velocity: str = 'finite_diff',
            auto_fork_before_edits: bool = True,
            fork_lead_frames: int = 1,
            max_steps_per_candidate: int | None = None,
            start_native_step: int | None = None,
            end_native_step: int | None = None,
            policy: dict | None = None,
            stop_on_exceed: bool = False,
            workers: int = 1,
        ) -> dict:
            """White-box same-start multi-candidate local MuJoCo rollout comparison (single or dual mode, no hidden scoring)."""
            global _FORK_ROLLOUT_SHARED
            import concurrent.futures
            import multiprocessing

            t_batch_0 = time.monotonic()
            mode_list, is_multi = _resolve_rollout_modes(mode, modes)
            if init_velocity not in ('finite_diff', 'zero'):
                raise ValueError('init_velocity must be "finite_diff" or "zero"')
            if init_from not in _VALID_INIT_FROM:
                raise ValueError(f'init_from must be one of {_VALID_INIT_FROM}')
            if not isinstance(candidates, (list, tuple)) or not candidates:
                raise ValueError('rollout_candidates requires a non-empty list of candidate specs')
            if len(candidates) > MAX_CANDIDATES_PER_BATCH:
                raise ValueError(f'rollout_candidates accepts at most {MAX_CANDIDATES_PER_BATCH} candidates per call')

            def _baseline_provenance_fields(warning_val: str | None = None) -> dict:
                return {
                    'baseline_sha256': baseline_sha256,
                    'original_unedited_baseline_sha256': original_unedited_baseline_sha256,
                    'baseline_matches_original_unedited': baseline_matches_original_unedited,
                    'active_edits_present_in_baseline': active_edits_present_in_baseline,
                    'warning': warning_val,
                }

            if self.source_times_s is None or len(self.source_times_s) < 2:
                return {
                    'status': 'unmeasured',
                    'mode': mode,
                    'modes': list(mode_list),
                    'reason': 'Missing source_times_s binding',
                    'init_state_origin': 'unknown',
                    'evidence_limitations': ['init_state_origin_unverified'],
                    **_baseline_provenance_fields(),
                    'comparison_rows': [],
                    'candidates': [],
                }
            if not hand_models_map or not hand_wrists_map or not hand_q_map:
                return {
                    'status': 'unmeasured',
                    'mode': mode,
                    'modes': list(mode_list),
                    'reason': 'Missing hand_models / hand_wrists / hand_q bindings',
                    'init_state_origin': 'unknown',
                    'evidence_limitations': ['init_state_origin_unverified'],
                    **_baseline_provenance_fields(),
                    'comparison_rows': [],
                    'candidates': [],
                }

            i1 = _resolve_frame_idx(end_frame)
            req_i0 = _resolve_frame_idx(start_frame) if start_frame is not None else None
            unaided_i1 = _resolve_frame_idx(unaided_end_frame) if unaided_end_frame is not None else None
            eff_policy = _effective_policy(policy)
            if (
                not is_multi
                and 'privileged_object_pd' in mode_list
                and _normalize_coupling_policy(eff_policy)[0] is None
            ):
                return {
                    'status': 'unmeasured',
                    'mode': mode,
                    'modes': list(mode_list),
                    'reason': 'privileged_object_pd requires explicit coupling_policy',
                    'init_state_origin': 'unknown',
                    'evidence_limitations': ['init_state_origin_unverified'],
                    **_baseline_provenance_fields(),
                    'comparison_rows': [],
                    'candidates': [],
                }

            def _diff_two_tracks(w_a, q_a, w_b, q_b):
                mod_hands = []
                min_idx = None
                max_idx = None
                for side in hand_models_map:
                    if side not in w_a or side not in q_a or side not in w_b or side not in q_b:
                        continue
                    dw = np.max(np.abs(w_a[side] - w_b[side]), axis=(1, 2)) > 1e-9
                    dq = np.max(np.abs(q_a[side] - q_b[side]), axis=1) > 1e-9
                    idx_arr = np.flatnonzero(dw | dq)
                    if len(idx_arr):
                        mod_hands.append(side)
                        lo_i, hi_i = int(idx_arr[0]), int(idx_arr[-1])
                        min_idx = lo_i if min_idx is None else min(min_idx, lo_i)
                        max_idx = hi_i if max_idx is None else max(max_idx, hi_i)
                return mod_hands, min_idx, max_idx

            def _require_original_unedited(context_label: str) -> None:
                if not original_unedited_available:
                    raise ValueError(
                        f"Candidate {context_label!r} requested frozen 'original_unedited' hand tracks, "
                        'but original_unedited_hand_wrists / original_unedited_hand_q are not bound in this probe context; '
                        "refusing to silently substitute merged 'baseline'."
                    )

            # Resolve every candidate spec into full-clip (eff_wrists, eff_q) tracks + exact modified span.
            prepared = []
            global_earliest_mod_idx = None
            for idx, spec in enumerate(candidates):
                base_w_ref = hand_wrists_map
                base_q_ref = hand_q_map
                base_source_name = 'baseline'
                cand_ref = None
                cand_refs = None
                source_kind = 'baseline'
                label = f'cand_{idx + 1}'
                declared_earliest_idx = None

                if isinstance(spec, str):
                    if spec == 'original_unedited':
                        _require_original_unedited('original_unedited')
                        base_w_ref = original_unedited_hand_wrists_map
                        base_q_ref = original_unedited_hand_q_map
                        base_source_name = 'original_unedited'
                        eff_w = {s: arr.copy() for s, arr in base_w_ref.items()}
                        eff_q_d = {s: arr.copy() for s, arr in base_q_ref.items()}
                        label = 'original_unedited'
                        source_kind = 'original_unedited'
                    elif spec == 'baseline':
                        eff_w = {s: arr.copy() for s, arr in hand_wrists_map.items()}
                        eff_q_d = {s: arr.copy() for s, arr in hand_q_map.items()}
                        label = 'baseline'
                        source_kind = 'baseline'
                    else:
                        if spec not in compiled_candidates_map:
                            raise KeyError(
                                f'Unknown compiled candidate_ref {spec!r}; available: {sorted(compiled_candidates_map)}'
                            )
                        eff_w = {s: arr.copy() for s, arr in hand_wrists_map.items()}
                        eff_q_d = {s: arr.copy() for s, arr in hand_q_map.items()}
                        crow = compiled_candidates_map[spec]
                        cand_ref = spec
                        label = crow.get('label') or spec
                        source_kind = 'compiled_candidate_ref'
                        for s, arr in crow['hand_wrists'].items():
                            if s in eff_w:
                                eff_w[s] = arr.copy()
                        for s, arr in crow['hand_q'].items():
                            if s in eff_q_d:
                                eff_q_d[s] = arr.copy()
                        if crow.get('modified_frames') is not None:
                            declared_earliest_idx = _resolve_frame_idx(crow['modified_frames'][0])
                        elif crow.get('frames') is not None:
                            bf = int(crow.get('blend_frames') or 0)
                            f0_decl = _resolve_frame_idx(crow['frames'][0])
                            declared_earliest_idx = max(0, f0_decl - bf)
                elif isinstance(spec, dict):
                    spec_source = spec.get('source')
                    if spec_source is not None and spec_source not in ('original_unedited', 'baseline'):
                        raise ValueError(
                            f"Candidate {spec.get('label') or f'cand_{idx + 1}'!r}: unsupported source {spec_source!r}; "
                            'expected "original_unedited" or "baseline"'
                        )
                    if spec_source == 'original_unedited':
                        label = str(spec.get('label') or '').strip() or 'original_unedited'
                        _require_original_unedited(label)
                        base_w_ref = original_unedited_hand_wrists_map
                        base_q_ref = original_unedited_hand_q_map
                        base_source_name = 'original_unedited'
                    else:
                        label = str(spec.get('label') or '').strip() or f'cand_{idx + 1}'
                    eff_w = {s: arr.copy() for s, arr in base_w_ref.items()}
                    eff_q_d = {s: arr.copy() for s, arr in base_q_ref.items()}
                    if spec.get('candidate_ref') is not None or spec.get('candidate_refs') is not None:
                        refs = (
                            [str(spec['candidate_ref'])]
                            if spec.get('candidate_ref') is not None
                            else [str(r) for r in (spec.get('candidate_refs') or ())]
                        )
                        if not refs:
                            raise ValueError(f'Candidate {label!r}: empty candidate_refs')
                        source_kind = 'compiled_candidate_ref'
                        cand_ref = refs[0] if len(refs) == 1 else None
                        cand_refs = refs
                        touched_hands = set()
                        for r in refs:
                            if r not in compiled_candidates_map:
                                raise KeyError(
                                    f'Unknown compiled candidate_ref {r!r}; available: {sorted(compiled_candidates_map)}'
                                )
                            crow = compiled_candidates_map[r]
                            c_hands = set(crow.get('hand_wrists', {}).keys()) | set(crow.get('hand_q', {}).keys())
                            overlap = touched_hands & c_hands
                            if overlap:
                                raise ValueError(
                                    f'Candidate {label!r}: conflicting candidate_refs modify the same hand(s) {sorted(overlap)}'
                                )
                            touched_hands |= c_hands
                            for s, arr in crow['hand_wrists'].items():
                                if s in eff_w:
                                    eff_w[s] = arr.copy()
                            for s, arr in crow['hand_q'].items():
                                if s in eff_q_d:
                                    eff_q_d[s] = arr.copy()
                            if crow.get('modified_frames') is not None:
                                r_lo = _resolve_frame_idx(crow['modified_frames'][0])
                                declared_earliest_idx = r_lo if declared_earliest_idx is None else min(declared_earliest_idx, r_lo)
                            elif crow.get('frames') is not None:
                                bf = int(crow.get('blend_frames') or 0)
                                r_lo = max(0, _resolve_frame_idx(crow['frames'][0]) - bf)
                                declared_earliest_idx = r_lo if declared_earliest_idx is None else min(declared_earliest_idx, r_lo)
                    elif spec.get('hand_overrides') is not None:
                        source_kind = 'raw_override'
                        ov_map = spec['hand_overrides']
                        if not isinstance(ov_map, dict):
                            raise ValueError(f'Candidate {label!r}: hand_overrides must be a dict')
                        d_i0 = _resolve_frame_idx(spec['start_frame']) if spec.get('start_frame') is not None else (req_i0 if req_i0 is not None else 0)
                        d_i1 = _resolve_frame_idx(spec['end_frame']) if spec.get('end_frame') is not None else i1
                        for s, ov in ov_map.items():
                            ov_eff = dict(ov)
                            if 'blend_frames' not in ov_eff and spec.get('blend_frames') is not None:
                                ov_eff['blend_frames'] = spec['blend_frames']
                            _apply_override_with_blend(eff_w, eff_q_d, s, ov_eff, d_i0, d_i1)
                    elif spec.get('hand') is not None:
                        source_kind = 'raw_override'
                        side = str(spec['hand'])
                        if side not in eff_w:
                            raise KeyError(f'Unknown hand {side!r} in candidate {label!r}')
                        d_i0 = _resolve_frame_idx(spec['start_frame']) if spec.get('start_frame') is not None else (req_i0 if req_i0 is not None else 0)
                        d_i1 = _resolve_frame_idx(spec['end_frame']) if spec.get('end_frame') is not None else i1
                        _apply_override_with_blend(eff_w, eff_q_d, side, spec, d_i0, d_i1)
                    else:
                        source_kind = base_source_name
                else:
                    raise TypeError(f'Candidate spec must be str or dict, got {type(spec).__name__}')

                mod_hands, mod_lo, mod_hi = _diff_two_tracks(eff_w, eff_q_d, base_w_ref, base_q_ref)
                eff_earliest = mod_lo
                if declared_earliest_idx is not None:
                    eff_earliest = declared_earliest_idx if eff_earliest is None else min(eff_earliest, declared_earliest_idx)
                if eff_earliest is not None:
                    global_earliest_mod_idx = eff_earliest if global_earliest_mod_idx is None else min(global_earliest_mod_idx, eff_earliest)

                prepared.append({
                    'index': idx,
                    'label': label,
                    'source_kind': source_kind,
                    'base_source_name': base_source_name,
                    'candidate_ref': cand_ref,
                    'candidate_refs': cand_refs,
                    'track_sha256': compute_hand_tracks_sha256(eff_w, eff_q_d),
                    'modified_hands': mod_hands,
                    'modified_frames': (
                        [
                            int(self.source_frames[mod_lo]) if self.source_frames else mod_lo,
                            int(self.source_frames[mod_hi]) if self.source_frames else mod_hi,
                        ]
                        if (mod_lo is not None and mod_hi is not None) else None
                    ),
                    'eff_wrists': eff_w,
                    'eff_q': eff_q_d,
                })

            # Check pairwise diffs across ALL prepared candidates (including 'original_unedited' vs edited/baseline)
            # so auto_fork_before_edits always forks strictly before the earliest divergence among all candidates.
            for a_i in range(len(prepared)):
                for b_i in range(a_i + 1, len(prepared)):
                    _, pair_lo, _ = _diff_two_tracks(
                        prepared[a_i]['eff_wrists'],
                        prepared[a_i]['eff_q'],
                        prepared[b_i]['eff_wrists'],
                        prepared[b_i]['eff_q'],
                    )
                    if pair_lo is not None:
                        global_earliest_mod_idx = (
                            pair_lo if global_earliest_mod_idx is None else min(global_earliest_mod_idx, pair_lo)
                        )

            requested_original_unedited = any(item['source_kind'] == 'original_unedited' for item in prepared)
            uses_original_unedited_base = any(item['base_source_name'] == 'original_unedited' for item in prepared)
            requested_baseline = any(item['source_kind'] == 'baseline' for item in prepared)
            receipt_warning = (
                BASELINE_PRIOR_EDITS_WARNING
                if (requested_baseline and active_edits_present_in_baseline is True and not requested_original_unedited)
                else None
            )

            orig_vs_base_earliest_idx = None
            if original_unedited_available and active_edits_present_in_baseline is True:
                _, orig_vs_base_earliest_idx, _ = _diff_two_tracks(
                    original_unedited_hand_wrists_map,
                    original_unedited_hand_q_map,
                    hand_wrists_map,
                    hand_q_map,
                )
                if (
                    init_from in ('auto', 'rehearsal_state')
                    and isinstance(self.last_rehearsal, dict)
                    and uses_original_unedited_base
                    and orig_vs_base_earliest_idx is not None
                ):
                    global_earliest_mod_idx = (
                        orig_vs_base_earliest_idx
                        if global_earliest_mod_idx is None
                        else min(global_earliest_mod_idx, orig_vs_base_earliest_idx)
                    )

            # Compute shared same-start fork index across ALL candidates.
            auto_backed_up = False
            if start_native_step is not None:
                fork_i0 = req_i0 if req_i0 is not None else max(0, (global_earliest_mod_idx - max(1, int(fork_lead_frames))) if global_earliest_mod_idx is not None else 0)
            elif auto_fork_before_edits and global_earliest_mod_idx is not None:
                safe_pre_idx = max(0, global_earliest_mod_idx - max(1, int(fork_lead_frames)))
                if req_i0 is not None:
                    fork_i0 = min(req_i0, safe_pre_idx)
                    auto_backed_up = fork_i0 < req_i0
                else:
                    fork_i0 = safe_pre_idx
                    auto_backed_up = True
            elif req_i0 is not None:
                fork_i0 = req_i0
            else:
                raise ValueError('rollout_candidates requires start_frame or start_native_step when no candidate modifies frames')

            if fork_i0 >= i1:
                raise ValueError(f'fork_start index ({fork_i0}) must be < end_frame index ({i1})')
            if unaided_i1 is not None and fork_i0 >= unaided_i1:
                raise ValueError(f'fork_start index ({fork_i0}) must be < unaided_end_frame index ({unaided_i1})')

            mode_i1_map = {
                m_name: (unaided_i1 if (m_name == 'unaided_object_pd' and unaided_i1 is not None) else i1)
                for m_name in mode_list
            }
            mode_end_native_map = {
                m_name: (
                    int(unaided_end_native_step)
                    if (m_name == 'unaided_object_pd' and unaided_end_native_step is not None)
                    else (None if (m_name == 'unaided_object_pd' and unaided_end_frame is not None) else end_native_step)
                )
                for m_name in mode_list
            }
            tasks = [
                (item['index'], m_name, mode_i1_map[m_name], mode_end_native_map[m_name], item['eff_wrists'], item['eff_q'], item['candidate_ref'])
                for item in prepared
                for m_name in mode_list
            ]
            rem_batch_budget = _batch_remaining_steps()
            use_orig_for_init = bool(original_unedited_available and uses_original_unedited_base)
            init_hand_wrists_shared = original_unedited_hand_wrists_map if use_orig_for_init else hand_wrists_map
            init_hand_q_shared = original_unedited_hand_q_map if use_orig_for_init else hand_q_map

            precomputed_init = None
            prefix_steps_run = 0
            if init_from == 'unaided_prefix_replay':
                prefix_used_edited = bool(
                    not use_orig_for_init and active_edits_present_in_baseline is True
                )
                precomputed_init, pre_err, pre_used = _run_unaided_prefix_to_fork(
                    model=model,
                    base_qpos=data.qpos.copy(), formal_reset_state=formal_reset_state,
                    base_ctrl=data.ctrl.copy(),
                    base_mocap_pos=data.mocap_pos.copy(),
                    base_mocap_quat=data.mocap_quat.copy(),
                    entities=self.entities,
                    entity_bodies_map=entity_bodies_map,
                    hand_models_map=hand_models_map,
                    source_times_s=self.source_times_s,
                    prefix_hand_wrists=init_hand_wrists_shared,
                    prefix_hand_q=init_hand_q_shared,
                    fork_i0=fork_i0,
                    start_native_step=start_native_step,
                    remaining_step_budget=rem_batch_budget,
                    prefix_used_edited_track=prefix_used_edited,
                )
                prefix_steps_run = int(pre_used)
                state_box['steps_used'] += prefix_steps_run
                if pre_err is not None or precomputed_init is None:
                    return {
                        'status': str((pre_err or {}).get('status') or 'unmeasured'),
                        'mode': mode if modes is None else '+'.join(mode_list),
                        'modes': list(mode_list),
                        'reason': str((pre_err or {}).get('reason') or 'Unaided prefix replay failed'),
                        'same_start_across_candidates': False,
                        'same_start_across_modes': False,
                        'same_start_verified': False,
                        'init_state_sha256': None,
                        'init_source': 'unaided_prefix_replay',
                        'init_state_kind': 'unavailable',
                        'init_state_origin': 'unknown',
                        'evidence_limitations': ['init_state_origin_unverified'],
                        'init_note': str((pre_err or {}).get('reason') or 'Unaided prefix replay failed'),
                        **_baseline_provenance_fields(receipt_warning),
                        'fork_start_frame': int(self.source_frames[fork_i0]) if self.source_frames else int(fork_i0),
                        'fork_end_frame': int(self.source_frames[i1]) if self.source_frames else int(i1),
                        'earliest_modified_frame': (
                            int(self.source_frames[global_earliest_mod_idx])
                            if (global_earliest_mod_idx is not None and self.source_frames)
                            else global_earliest_mod_idx
                        ),
                        'auto_backed_up_for_edits': bool(auto_backed_up),
                        'prefix_steps_run': prefix_steps_run,
                        'total_steps_run': prefix_steps_run,
                        'steps_remaining': _window_remaining_steps(),
                        'batch_steps_remaining': _batch_remaining_steps(),
                        'comparison_rows': [],
                        'candidates': [],
                    }
                rem_batch_budget = _batch_remaining_steps()

            per_task_budget = max(step_cap, MAX_ROLLOUT_CANDIDATE_STEPS)
            if max_steps_per_candidate is not None:
                per_task_budget = min(per_task_budget, max(1, int(max_steps_per_candidate)))
            per_task_budget = min(per_task_budget, rem_batch_budget // max(1, len(tasks))) if rem_batch_budget > 0 else 0

            poses_src = self.authored_poses or (self.reference.get('object_poses') if isinstance(self.reference, dict) else {}) or {}
            shared_kwargs = dict(
                model=model,
                base_qpos=data.qpos.copy(), formal_reset_state=formal_reset_state,
                base_ctrl=data.ctrl.copy(),
                base_mocap_pos=data.mocap_pos.copy(),
                base_mocap_quat=data.mocap_quat.copy(),
                entities=self.entities,
                entity_bodies_map=entity_bodies_map,
                hand_models_map=hand_models_map,
                geom_to_hand_region=geom_to_hand_region,
                source_frames=self.source_frames,
                source_times_s=self.source_times_s,
                poses_src=poses_src,
                init_hand_wrists=init_hand_wrists_shared,
                init_hand_q=init_hand_q_shared,
                last_rehearsal=self.last_rehearsal,
                last_rehearsal_meta=last_rehearsal_meta_map,
                semantic_spec=self.semantic_spec,
                policy=eff_policy,
                i0=fork_i0,
                i1=i1,
                mode=mode_list[0],
                init_velocity=init_velocity,
                init_from=init_from,
                max_steps=max_steps_per_candidate,
                start_native_step=start_native_step,
                end_native_step=end_native_step,
                stop_on_exceed=bool(stop_on_exceed),
                remaining_step_budget=per_task_budget,
                state_ref=bound_state_ref,
                model_sha256=bound_model_sha256,
                precomputed_init_state=precomputed_init,
                real_checkpoint_state=self._real_checkpoint_state,
            )

            req_workers = max(1, min(int(workers), len(tasks), 8))
            workers_used = 1
            raw_results: list[tuple[int, str, dict, int, float]] = []

            if req_workers > 1 and len(tasks) > 1:
                parallel_ok = False
                if sys.platform.startswith('linux') and state_box.get('closeup_path') is None:
                    try:
                        _FORK_ROLLOUT_SHARED = shared_kwargs
                        mp_ctx = multiprocessing.get_context('fork')
                        with concurrent.futures.ProcessPoolExecutor(max_workers=req_workers, mp_context=mp_ctx) as pool:
                            raw_results = list(pool.map(_fork_rollout_worker, tasks))
                        workers_used = req_workers
                        parallel_ok = True
                    except Exception:
                        raw_results = []
                        parallel_ok = False
                    finally:
                        _FORK_ROLLOUT_SHARED = None
                if not parallel_ok:
                    try:
                        def _thread_run(task_item):
                            c_idx, m_name, m_i1, m_end_nat, c_w, c_q, c_ref = task_item
                            tc0 = time.monotonic()
                            try:
                                kw = dict(shared_kwargs, mode=m_name, i1=int(m_i1), end_native_step=m_end_nat, candidate_ref=c_ref)
                                c_res, c_used = _execute_local_rollout(eff_wrists=c_w, eff_q=c_q, **kw)
                            except Exception as exc:
                                err = f'{type(exc).__name__}: {exc}'
                                c_res = _unmeasured_rollout_result(m_name, err, status='error')
                                c_used = 0
                            return c_idx, m_name, c_res, int(c_used), float(time.monotonic() - tc0)

                        with concurrent.futures.ThreadPoolExecutor(max_workers=req_workers) as tpool:
                            raw_results = list(tpool.map(_thread_run, tasks))
                        workers_used = req_workers
                        parallel_ok = True
                    except Exception:
                        raw_results = []
                        parallel_ok = False
                if not parallel_ok:
                    workers_used = 1

            if not raw_results:
                for c_idx, m_name, m_i1, m_end_nat, c_w, c_q, c_ref in tasks:
                    tc0 = time.monotonic()
                    try:
                        kw = dict(shared_kwargs, mode=m_name, i1=int(m_i1), end_native_step=m_end_nat, candidate_ref=c_ref)
                        c_res, c_used = _execute_local_rollout(eff_wrists=c_w, eff_q=c_q, **kw)
                    except Exception as exc:
                        err = f'{type(exc).__name__}: {exc}'
                        c_res = _unmeasured_rollout_result(m_name, err, status='error')
                        c_used = 0
                    raw_results.append((c_idx, m_name, c_res, int(c_used), float(time.monotonic() - tc0)))

            def _compact_mode_row(c_res: dict, c_wall: float) -> dict:
                mrow = {
                    'wall_time_s': round(c_wall, 4),
                    'status': c_res.get('status'),
                    'init_state_sha256': c_res.get('init_state_sha256'),
                    'init_state_origin': c_res.get('init_state_origin', 'unknown'),
                    'evidence_limitations': list(c_res.get('evidence_limitations') or ()),
                    'frames': c_res.get('frames'),
                    'native_step_range': c_res.get('native_step_range'),
                    't_start_s': c_res.get('t_start_s'),
                    't_end_s': c_res.get('t_end_s'),
                    'steps_run': c_res.get('steps_run', 0),
                    'halted_on_exceed': c_res.get('halted_on_exceed', False),
                    'first_exceed': c_res.get('first_exceed'),
                    'object_motion': c_res.get('object_motion') if isinstance(c_res.get('object_motion'), dict) else {},
                    'hand_tracking': c_res.get('hand_tracking') if isinstance(c_res.get('hand_tracking'), dict) else {},
                    'contact_load_summary': c_res.get('contact_load_summary') if isinstance(c_res.get('contact_load_summary'), dict) else {},
                    'hand_env_contacts': c_res.get('hand_env_contacts') if isinstance(c_res.get('hand_env_contacts'), list) else [],
                    'hand_object_contacts': c_res.get('hand_object_contacts') if isinstance(c_res.get('hand_object_contacts'), list) else [],
                    'health': c_res.get('health'),
                    'measured': c_res.get('measured'),
                    'missing': c_res.get('missing'),
                    'evidence_binding': c_res.get('evidence_binding'),
                }
                if c_res.get('reason') is not None:
                    mrow['reason'] = c_res['reason']
                    mrow['unmeasured_reason'] = c_res.get('unmeasured_reason', c_res['reason'])
                return mrow

            by_cand_mode: dict[tuple[int, str], tuple[dict, int, float]] = {
                (c_idx, m_name): (c_res, int(c_used), float(c_wall))
                for c_idx, m_name, c_res, c_used, c_wall in raw_results
            }
            total_steps = sum(int(r[3]) for r in raw_results)
            cand_rows = []
            first_ok_res = None
            first_any_res = raw_results[0][2] if raw_results else {}
            for _, _, c_res, _, _ in raw_results:
                if c_res.get('status') == 'ok':
                    first_ok_res = c_res
                    break
            ref_res = first_ok_res if first_ok_res is not None else first_any_res

            for item in prepared:
                c_idx = item['index']
                if not is_multi:
                    c_res, _c_used, c_wall = by_cand_mode[(c_idx, mode_list[0])]
                    row = {
                        'index': c_idx,
                        'label': item['label'],
                        'source_kind': item['source_kind'],
                        'candidate_ref': item['candidate_ref'],
                        'track_sha256': item['track_sha256'],
                        'modified_hands': item['modified_hands'],
                        'modified_frames': item['modified_frames'],
                        **_compact_mode_row(c_res, c_wall),
                    }
                    if item['candidate_refs'] is not None:
                        row['candidate_refs'] = item['candidate_refs']
                    cand_rows.append(row)
                else:
                    by_mode_rows = {}
                    c_wall_sum = 0.0
                    c_steps_sum = 0
                    mode_ok_cnt = 0
                    first_bad_mode_status = None
                    first_bad_mode_reason = None
                    c_origins: list[str] = []
                    c_lims: list[str] = []
                    for m_name in mode_list:
                        c_res, c_used, c_wall = by_cand_mode[(c_idx, m_name)]
                        mrow = _compact_mode_row(c_res, c_wall)
                        by_mode_rows[m_name] = mrow
                        c_wall_sum += c_wall
                        c_steps_sum += int(c_res.get('steps_run', 0))
                        if mrow.get('status') == 'ok':
                            mode_ok_cnt += 1
                            orig_val = mrow.get('init_state_origin')
                            if isinstance(orig_val, str) and orig_val not in c_origins:
                                c_origins.append(orig_val)
                        elif first_bad_mode_status is None:
                            first_bad_mode_status = mrow.get('status') or 'unmeasured'
                            first_bad_mode_reason = mrow.get('reason')
                        for lim in (mrow.get('evidence_limitations') or ()):
                            if isinstance(lim, str) and lim not in c_lims:
                                c_lims.append(lim)
                    if mode_ok_cnt == len(mode_list):
                        c_status = 'ok'
                    elif mode_ok_cnt > 0:
                        c_status = 'partial'
                    else:
                        c_status = first_bad_mode_status if first_bad_mode_status != 'ok' else 'unmeasured'
                    row = {
                        'index': c_idx,
                        'label': item['label'],
                        'source_kind': item['source_kind'],
                        'candidate_ref': item['candidate_ref'],
                        'track_sha256': item['track_sha256'],
                        'modified_hands': item['modified_hands'],
                        'modified_frames': item['modified_frames'],
                        'wall_time_s': round(c_wall_sum, 4),
                        'status': c_status,
                        'init_state_origin': c_origins[0] if len(c_origins) == 1 else 'unknown',
                        'evidence_limitations': c_lims,
                        'steps_run': int(c_steps_sum),
                        'by_mode': by_mode_rows,
                    }
                    if 'privileged_object_pd' in by_mode_rows:
                        row['privileged'] = by_mode_rows['privileged_object_pd']
                    if 'unaided_object_pd' in by_mode_rows:
                        row['unaided'] = by_mode_rows['unaided_object_pd']
                    if item['candidate_refs'] is not None:
                        row['candidate_refs'] = item['candidate_refs']
                    if first_bad_mode_reason is not None:
                        row['reason'] = first_bad_mode_reason
                        row['unmeasured_reason'] = first_bad_mode_reason
                    cand_rows.append(row)

            state_box['steps_used'] += int(total_steps)
            ok_count = sum(1 for r in cand_rows if r.get('status') == 'ok')
            partial_count = sum(1 for r in cand_rows if r.get('status') == 'partial')
            bad_rows = [r for r in cand_rows if r.get('status') != 'ok']
            if ok_count == len(cand_rows):
                batch_status = 'ok'
            elif ok_count > 0 or partial_count > 0:
                batch_status = 'partial'
            else:
                first_bad = bad_rows[0].get('status', 'unmeasured') if bad_rows else 'unmeasured'
                batch_status = first_bad if first_bad and first_bad != 'ok' else 'unmeasured'

            # Cryptographically verify start-state equality across candidates and across modes.
            cand_hashes = []
            mode_checks = []
            for r in cand_rows:
                if not is_multi:
                    if r.get('status') == 'ok' and r.get('init_state_sha256'):
                        cand_hashes.append(r['init_state_sha256'])
                else:
                    bm = r.get('by_mode') or {}
                    ok_m_hashes = [bm[m]['init_state_sha256'] for m in mode_list if m in bm and bm[m].get('status') == 'ok' and bm[m].get('init_state_sha256')]
                    if ok_m_hashes:
                        mode_ok = len(set(ok_m_hashes)) == 1
                        mode_checks.append(mode_ok)
                        if mode_ok:
                            cand_hashes.append(ok_m_hashes[0])
            same_start_across_modes = bool(mode_checks and all(mode_checks)) if is_multi else bool(cand_hashes)
            same_start_across_candidates = bool(cand_hashes and len(set(cand_hashes)) == 1)
            same_start_verified = bool(same_start_across_candidates and same_start_across_modes)

            def _compact_first_failure(c_res: dict | None) -> dict | None:
                if not isinstance(c_res, dict):
                    return None
                fe = c_res.get('first_exceed')
                if not isinstance(fe, dict):
                    return None
                raw_load = fe.get('direct_hand_load_n')
                if isinstance(raw_load, dict):
                    load_val = round(sum(float(v) for v in raw_load.values() if v is not None), 3)
                elif isinstance(raw_load, (int, float)):
                    load_val = round(float(raw_load), 3)
                else:
                    ent_name = fe.get('entity')
                    om_ent = (c_res.get('object_motion') or {}).get(ent_name) if isinstance(ent_name, str) else None
                    load_val = (
                        round(float(om_ent['peak_hand_contact_force_n']), 3)
                        if isinstance(om_ent, dict) and om_ent.get('peak_hand_contact_force_n') is not None
                        else None
                    )
                return {
                    'entity': fe.get('entity'),
                    'time_s': round(float(fe['time_s']), 4) if fe.get('time_s') is not None else None,
                    'reason': fe.get('reason'),
                    'pos_err_mm': round(float(fe['pos_err_mm']), 2) if fe.get('pos_err_mm') is not None else None,
                    'rot_err_rad': round(float(fe['rot_err_rad']), 4) if fe.get('rot_err_rad') is not None else None,
                    'direct_hand_load_n': load_val,
                }

            def _extract_entity_peaks(primary_res: dict | None, unaided_res: dict | None) -> dict:
                peaks: dict[str, dict] = {}
                seen_ents: list[str] = []
                for src in (primary_res, unaided_res):
                    if not isinstance(src, dict):
                        continue
                    for ent in (src.get('object_motion') or {}):
                        if ent not in seen_ents:
                            seen_ents.append(ent)
                    for ent in ((src.get('contact_load_summary') or {}).get('by_object') or {}):
                        if ent not in seen_ents:
                            seen_ents.append(ent)
                for ent in seen_ents:
                    om_p = ((primary_res or {}).get('object_motion') or {}).get(ent) if isinstance(primary_res, dict) else None
                    cl_p = (((primary_res or {}).get('contact_load_summary') or {}).get('by_object') or {}).get(ent) if isinstance(primary_res, dict) else None
                    pos_v = round(float(om_p['max_pos_err_mm']), 2) if isinstance(om_p, dict) and om_p.get('max_pos_err_mm') is not None else None
                    rot_v = round(float(om_p['max_rot_err_rad']), 4) if isinstance(om_p, dict) and om_p.get('max_rot_err_rad') is not None else None
                    if isinstance(om_p, dict) and om_p.get('peak_hand_contact_force_n') is not None:
                        load_v = round(float(om_p['peak_hand_contact_force_n']), 3)
                    elif isinstance(cl_p, dict) and cl_p.get('peak_hand_force_n') is not None:
                        load_v = round(float(cl_p['peak_hand_force_n']), 3)
                    else:
                        load_v = None
                    ent_row = {
                        'pos_err_mm': pos_v,
                        'rot_err_rad': rot_v,
                        'direct_hand_load_n': load_v,
                    }
                    if unaided_res is not None and unaided_res is not primary_res and isinstance(unaided_res, dict):
                        om_u = (unaided_res.get('object_motion') or {}).get(ent)
                        if isinstance(om_u, dict):
                            if om_u.get('max_pos_err_mm') is not None:
                                ent_row['unaided_pos_err_mm'] = round(float(om_u['max_pos_err_mm']), 2)
                            if om_u.get('max_rot_err_rad') is not None:
                                ent_row['unaided_rot_err_rad'] = round(float(om_u['max_rot_err_rad']), 4)
                    peaks[ent] = ent_row
                return peaks

            comparison_rows = []
            for item, row in zip(prepared, cand_rows):
                c_idx = item['index']
                priv_res = by_cand_mode.get((c_idx, 'privileged_object_pd'), (None, 0, 0.0))[0]
                un_res = by_cand_mode.get((c_idx, 'unaided_object_pd'), (None, 0, 0.0))[0]
                kin_res = by_cand_mode.get((c_idx, 'kinematic_object_pd'), (None, 0, 0.0))[0]
                cand_init_source = next(
                    (c.get('init_source') for c in (priv_res, un_res, kin_res) if isinstance(c, dict) and c.get('init_source') is not None),
                    ref_res.get('init_source'),
                )
                primary_res = next(
                    (c for c in (priv_res, un_res, kin_res) if isinstance(c, dict) and c.get('status') == 'ok'),
                    next((c for c in (priv_res, un_res, kin_res) if isinstance(c, dict)), None),
                )
                un_ok = un_res if (isinstance(un_res, dict) and un_res.get('status') == 'ok') else None
                comparison_rows.append({
                    'label': item['label'],
                    'candidate_ref': item['candidate_ref'],
                    'status': row.get('status'),
                    'init_source': cand_init_source,
                    **({'reason': row['reason']} if row.get('reason') else {}),
                    'privileged_first_failure': _compact_first_failure(priv_res),
                    'unaided_first_failure': _compact_first_failure(un_res),
                    'entity_peaks': _extract_entity_peaks(primary_res, un_ok),
                })

            batch_origins: list[str] = []
            batch_evidence_limitations: list[str] = []
            for _, _, c_res, _, _ in raw_results:
                if c_res.get('status') == 'ok':
                    orig_v = c_res.get('init_state_origin')
                    if isinstance(orig_v, str) and orig_v not in batch_origins:
                        batch_origins.append(orig_v)
                for lim in (c_res.get('evidence_limitations') or ()):
                    if isinstance(lim, str) and lim not in batch_evidence_limitations:
                        batch_evidence_limitations.append(lim)
            if len(batch_origins) == 1:
                batch_init_state_origin = batch_origins[0]
            else:
                batch_init_state_origin = (
                    ref_res.get('init_state_origin')
                    if isinstance(ref_res.get('init_state_origin'), str) and len(batch_origins) == 0
                    else 'unknown'
                )
            if (
                batch_init_state_origin == 'rehearsal_state_npz'
                and uses_original_unedited_base
                and orig_vs_base_earliest_idx is not None
                and orig_vs_base_earliest_idx <= fork_i0
            ):
                lim_tag = 'rehearsal_state_npz_recorded_after_prior_edits_diverges_from_original_unedited_before_fork'
                if lim_tag not in batch_evidence_limitations:
                    batch_evidence_limitations.append(lim_tag)
            if batch_init_state_origin == 'unknown' and 'init_state_origin_unverified' not in batch_evidence_limitations:
                batch_evidence_limitations.append('init_state_origin_unverified')

            out_batch = {
                'status': batch_status,
                'steps_per_rollout_budget': per_task_budget,
                'mode': mode if modes is None else '+'.join(mode_list),
                'same_start_across_candidates': same_start_across_candidates,
                'same_start_across_modes': same_start_across_modes,
                'same_start_verified': same_start_verified,
                'init_state_sha256': cand_hashes[0] if same_start_verified else None,
                'init_source': ref_res.get('init_source'),
                'init_state_kind': ref_res.get('init_state_kind'),
                'init_state_origin': batch_init_state_origin,
                'evidence_limitations': batch_evidence_limitations,
                'init_note': ref_res.get('init_note'),
                **_baseline_provenance_fields(receipt_warning),
                'fork_start_frame': int(self.source_frames[fork_i0]) if self.source_frames else int(fork_i0),
                'fork_end_frame': int(self.source_frames[i1]) if self.source_frames else int(i1),
                'fork_native_step': ref_res.get('init_step'),
                'fork_time_s': ref_res.get('init_time_s'),
                'init_dt_err_ms': ref_res.get('init_dt_err_ms'),
                'earliest_modified_frame': (
                    int(self.source_frames[global_earliest_mod_idx])
                    if (global_earliest_mod_idx is not None and self.source_frames)
                    else global_earliest_mod_idx
                ),
                'auto_backed_up_for_edits': bool(auto_backed_up),
                'workers_used': int(workers_used),
                'prefix_steps_run': int(prefix_steps_run),
                'total_steps_run': int(total_steps + prefix_steps_run),
                'steps_remaining': _window_remaining_steps(),
                'batch_steps_remaining': _batch_remaining_steps(),
                'wall_time_s': round(time.monotonic() - t_batch_0, 4),
                'candidate_count': len(cand_rows),
                'ok_count': int(ok_count),
                'failed_count': int(len(bad_rows)),
                'unmeasured_labels': [r['label'] for r in bad_rows],
                'comparison_rows': comparison_rows,
                'candidates': cand_rows,
            }
            if is_multi:
                out_batch['modes'] = list(mode_list)
                out_batch['partial_count'] = int(partial_count)
                if unaided_i1 is not None:
                    out_batch['unaided_end_frame'] = int(self.source_frames[unaided_i1]) if self.source_frames else int(unaided_i1)
                out_batch['mode_end_frames'] = {
                    m_name: (int(self.source_frames[mode_i1_map[m_name]]) if self.source_frames else int(mode_i1_map[m_name]))
                    for m_name in mode_list
                }
            return out_batch

        def _emit_hand_candidate(
            hand: str,
            start_frame: int,
            end_frame: int,
            *,
            wrist_poses=None,
            q_commands=None,
            reference_entity: str | None = None,
            blend_frames: int | None = None,
            replace_overlapping: bool = False,
            label: str = '',
            note: str = '',
        ) -> dict:
            if not can_emit_candidate or emit_npz_path is None:
                raise RuntimeError('emit_hand_candidate is only available in synthesize_hand_candidate_python')
            emitted_list = state_box.setdefault('emitted_candidates', [])
            if len(emitted_list) >= emit_cap:
                noun = 'hand candidate' if emit_cap == 1 else 'hand candidates'
                raise RuntimeError(
                    f'At most {emit_cap} {noun} may be emitted per synthesize_hand_candidate_python call'
                )
            idx = len(emitted_list)
            cand_label = str(label or '').strip()[:64] or f'c{idx + 1}'
            if any(row.get('label') == cand_label for row in emitted_list):
                raise ValueError(
                    f'Duplicate candidate label {cand_label!r}; pass distinct labels across ctx.emit_hand_candidate calls'
                )
            if hand not in hand_models_map:
                raise KeyError(f'Unknown hand {hand!r}; available: {sorted(hand_models_map)}')
            if not self.source_frames:
                raise RuntimeError('Missing source_frames binding for candidate emission')
            sf = int(start_frame)
            ef = int(end_frame)
            if sf not in self.source_frames or ef not in self.source_frames:
                raise ValueError(f'start_frame={sf} / end_frame={ef} must exist in ctx.source_frames')
            i0 = self.source_frames.index(sf)
            i1 = self.source_frames.index(ef)
            if i1 < i0:
                raise ValueError(f'start_frame ({sf}) must be <= end_frame ({ef})')
            n_win = i1 - i0 + 1
            n_tot = len(self.source_frames)
            if wrist_poses is None and q_commands is None:
                raise ValueError('emit_hand_candidate requires wrist_poses and/or q_commands')
            save_dict = {}
            if wrist_poses is not None:
                wp = np.asarray(wrist_poses, dtype=np.float64)
                if wp.shape == (n_tot, 4, 4) and n_win != n_tot:
                    wp = wp[i0:i1 + 1]
                if wp.shape != (n_win, 4, 4) or not bool(np.isfinite(wp).all()):
                    raise ValueError(
                        f'wrist_poses must be finite shape ({n_win}, 4, 4) or ({n_tot}, 4, 4), got {wp.shape}'
                    )
                # Validate valid SE(3) rotation matrices & bottom row.
                R = wp[:, :3, :3]
                ortho_err = float(np.max(np.abs(np.einsum('nij,nkj->nik', R, R) - np.eye(3)[None])))
                dets = np.linalg.det(R)
                bot_err = float(np.max(np.abs(wp[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
                if ortho_err > 1e-2 or float(np.min(dets)) < 0.95 or bot_err > 1e-3:
                    raise ValueError(
                        f'wrist_poses must contain valid SE(3) transforms (ortho_err={ortho_err:.4g}, min_det={float(np.min(dets)):.4g})'
                    )
                save_dict['wrist_poses'] = wp
            if q_commands is not None:
                nj = len(hand_models_map[hand]['joint_names'])
                qc = np.asarray(q_commands, dtype=np.float64)
                if qc.shape == (n_tot, nj) and n_win != n_tot:
                    qc = qc[i0:i1 + 1]
                if qc.shape != (n_win, nj) or not bool(np.isfinite(qc).all()):
                    raise ValueError(
                        f'q_commands must be finite shape ({n_win}, {nj}) or ({n_tot}, {nj}), got {qc.shape}'
                    )
                save_dict['q_commands'] = qc
            if blend_frames is not None:
                bf = int(blend_frames)
                if bf < 0 or bf > 60:
                    raise ValueError('blend_frames must be an integer in [0, 60]')
            else:
                bf = None
            emit_npz_path.parent.mkdir(parents=True, exist_ok=True)
            per_cand_npz = emit_npz_path if idx == 0 else (emit_npz_path.parent / f'candidate_emit_{idx}.npz')
            np.savez(str(per_cand_npz), **save_dict)
            meta = {
                'label': cand_label,
                'index': idx,
                'hand': hand,
                'frames': [sf, ef],
                'has_wrist_poses': 'wrist_poses' in save_dict,
                'has_q_commands': 'q_commands' in save_dict,
                'reference_entity': str(reference_entity) if reference_entity else None,
                'blend_frames': bf,
                'replace_overlapping': bool(replace_overlapping),
                'note': str(note or '')[:400],
                'npz_path': str(per_cand_npz),
            }
            emitted_list.append(meta)
            state_box['emitted_candidate'] = emitted_list[0]
            return {k: v for k, v in meta.items() if k != 'npz_path'}

        def _emit_object_candidate(
            entity: str,
            start_frame: int,
            end_frame: int,
            poses_se3,
            *,
            blend_frames: int | None = None,
            frame: str = 'world',
            mode: str = 'append',
            label: str = '',
            note: str = '',
        ) -> dict:
            if not can_emit_obj_candidate or obj_emit_root is None:
                raise RuntimeError('emit_object_candidate is only available in Stage 2 (object_semantic) inspect_scene_python')
            emitted_obj_list = state_box.setdefault('emitted_object_candidates', [])
            if len(emitted_obj_list) >= obj_emit_cap:
                noun = 'object candidate' if obj_emit_cap == 1 else 'object candidates'
                raise RuntimeError(
                    f'At most {obj_emit_cap} {noun} may be emitted per inspect_scene_python call'
                )
            idx = len(emitted_obj_list)
            cand_label = str(label or '').strip()[:64] or f'c{idx + 1}'
            if any(row.get('label') == cand_label for row in emitted_obj_list):
                raise ValueError(
                    f'Duplicate candidate label {cand_label!r}; pass distinct labels across ctx.emit_object_candidate calls'
                )
            if not isinstance(entity, str) or not entity.strip():
                raise ValueError('entity must be a non-empty string')
            ent_name = entity.strip()
            if ent_name not in self.entities:
                raise KeyError(f'Unknown entity {ent_name!r}; available: {sorted(self.entities)}')
            if ent_name in hand_models_map or ent_name.startswith('hand_'):
                raise ValueError(f'emit_object_candidate only operates on scene objects, not hand {ent_name!r}')
            if self.authored_poses and ent_name not in self.authored_poses:
                raise KeyError(f'Entity {ent_name!r} has no authored pose track bound in ctx.authored_poses')
            if not self.source_frames:
                raise RuntimeError('Missing source_frames binding for object candidate emission')
            if isinstance(start_frame, bool) or not isinstance(start_frame, (int, np.integer)):
                raise ValueError('start_frame must be an integer')
            if isinstance(end_frame, bool) or not isinstance(end_frame, (int, np.integer)):
                raise ValueError('end_frame must be an integer')
            sf = int(start_frame)
            ef = int(end_frame)
            if sf not in self.source_frames or ef not in self.source_frames:
                raise ValueError(f'start_frame={sf} / end_frame={ef} must exist in ctx.source_frames')
            i0 = self.source_frames.index(sf)
            i1 = self.source_frames.index(ef)
            if i1 < i0:
                raise ValueError(f'start_frame ({sf}) must be <= end_frame ({ef})')
            n_win = i1 - i0 + 1
            poses_arr = np.asarray(poses_se3, dtype=np.float64)
            if poses_arr.shape != (n_win, 4, 4) or not bool(np.isfinite(poses_arr).all()):
                raise ValueError(f'poses_se3 must be finite shape ({n_win}, 4, 4), got {poses_arr.shape}')
            R = poses_arr[:, :3, :3]
            ortho_err = float(np.max(np.abs(np.einsum('nji,njk->nik', R, R) - np.eye(3)[None, :, :])))
            dets = np.linalg.det(R)
            det_err = float(np.max(np.abs(dets - 1.0)))
            bot_err = float(np.max(np.abs(poses_arr[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])[None, :])))
            if ortho_err > 1e-3 or det_err > 1e-3 or bot_err > 1e-4:
                raise ValueError(
                    f'poses_se3 must contain valid SE(3) transforms '
                    f'(ortho_err={ortho_err:.4g}, min_det={float(dets.min()):.4g}, '
                    f'max_det={float(dets.max()):.4g}, bottom_row_err={bot_err:.4g})'
                )
            if blend_frames is not None:
                if isinstance(blend_frames, bool) or not isinstance(blend_frames, (int, np.integer)):
                    raise ValueError('blend_frames must be an integer in [0, 60]')
                bf = int(blend_frames)
                if bf < 0 or bf > 60:
                    raise ValueError('blend_frames must be an integer in [0, 60]')
            else:
                bf = None
            if frame not in ('world', 'object_local'):
                raise ValueError(f'Unsupported frame {frame!r}; expected "world" or "object_local"')
            if mode not in ('append', 'replace_entity'):
                raise ValueError(f'Unsupported mode {mode!r}; expected "append" or "replace_entity"')
            obj_emit_root.mkdir(parents=True, exist_ok=True)
            per_obj_npz = obj_emit_root / f'object_emit_{idx}.npz'
            np.savez(str(per_obj_npz), poses_se3=poses_arr)
            meta = {
                'label': cand_label,
                'index': idx,
                'entity': ent_name,
                'frames': [sf, ef],
                'blend_frames': bf,
                'frame': frame,
                'mode': mode,
                'note': str(note or '')[:400],
                'npz_path': str(per_obj_npz),
            }
            emitted_obj_list.append(meta)
            return {k: v for k, v in meta.items() if k != 'npz_path'}

        def _solve_hand_ik(
            hand: str,
            entity: str,
            target_specs,
            *,
            frame_idx: int | None = None,
            init_wrist=None,
            init_q=None,
            ref_wrist=None,
            ref_q=None,
            prev_wrist=None,
            prev_q=None,
            lock_wrist: bool = False,
            target_gap_m: float = -0.0008,
            worktop_clearance_m: float = 0.004,
            max_iters: int = 35,
        ) -> dict:
            """White-box single-frame MuJoCo LM hand IK calculator (no hidden policy, no side effects on ctx.data)."""
            from library.hand_ik_solver import solve_hand_frame_lm
            from library.model import body_pose

            if hand not in hand_models_map:
                raise KeyError(f'Unknown hand {hand!r}; available: {sorted(hand_models_map)}')
            if entity not in self.entities:
                raise KeyError(f'Unknown entity {entity!r}; available: {sorted(self.entities)}')
            if not isinstance(target_specs, (list, tuple)) or not target_specs:
                raise ValueError('target_specs must be a non-empty list of target specification dicts')
            hm = hand_models_map[hand]
            if hm['free_joint_id'] < 0:
                raise RuntimeError(f'Hand {hand!r} lacks free_joint_id binding')

            d_ik = mujoco.MjData(model)
            saved_qpos = data.qpos.copy()
            saved_qvel = data.qvel.copy()
            saved_ctrl = data.ctrl.copy() if int(model.nu) > 0 else None
            saved_mpos = data.mocap_pos.copy() if int(model.nmocap) > 0 else None
            saved_mquat = data.mocap_quat.copy() if int(model.nmocap) > 0 else None
            saved_time = float(data.time)
            try:
                if frame_idx is not None:
                    _set_frame(frame_idx)
                d_ik.qpos[:] = data.qpos
                d_ik.qvel[:] = 0.0
                mujoco.mj_fwdPosition(model, d_ik)
            finally:
                if frame_idx is not None:
                    data.qpos[:] = saved_qpos
                    data.qvel[:] = saved_qvel
                    if saved_ctrl is not None:
                        data.ctrl[:] = saved_ctrl
                    if saved_mpos is not None:
                        data.mocap_pos[:] = saved_mpos
                    if saved_mquat is not None:
                        data.mocap_quat[:] = saved_mquat
                    data.time = saved_time
                    mujoco.mj_forward(model, data)

            ent_bid = -1
            bname = entity_bodies_map.get(entity)
            if bname:
                ent_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))
            if ent_bid < 0:
                ent_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity))
            if ent_bid < 0:
                ent_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{entity}'))
            if ent_bid < 0:
                raise KeyError(f'Could not resolve MuJoCo body for entity {entity!r}')

            entity_geoms_list = _body_tree_geoms(model, ent_bid)
            entity_geoms_set = set(int(g) for g in entity_geoms_list)
            all_hand_geoms = set()
            for _h_info in hand_models_map.values():
                all_hand_geoms.update(int(g) for g in _h_info.get('all_geom_ids', ()))
                _rb = int(_h_info.get('root_body_id', -1))
                if _rb >= 0:
                    all_hand_geoms.update(int(g) for g in _body_tree_geoms(model, _rb))
            all_free_geoms = set()
            for _b in range(1, int(model.nbody)):
                if (
                    int(model.body_jntnum[_b]) > 0
                    and int(model.jnt_type[int(model.body_jntadr[_b])]) == int(mujoco.mjtJoint.mjJNT_FREE)
                ):
                    all_free_geoms.update(int(g) for g in _body_tree_geoms(model, _b))
            other_free_geoms = (all_free_geoms - entity_geoms_set) - all_hand_geoms
            # Collect ALL colliding static/environment geoms (both explicit static entities and worldbody rgb_source_support).
            static_geoms_list = [
                int(g)
                for g in range(int(model.ngeom))
                if (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
                and g not in all_hand_geoms
                and g not in all_free_geoms
                and g not in entity_geoms_set
            ]

            ent_pose = body_pose(d_ik, ent_bid)
            q_adrs = np.asarray(hm['joint_qpos_adrs'], dtype=int)
            dof_indices = list(range(int(hm['free_dof_adr']), int(hm['free_dof_adr']) + 6)) + [int(a) for a in hm['joint_dof_adrs']]
            limits = np.asarray(hm['joint_limits'], dtype=float)
            w_start = body_pose(d_ik, int(hm['root_body_id'])) if init_wrist is None else np.asarray(init_wrist, dtype=float)
            q_start = d_ik.qpos[q_adrs].copy() if init_q is None else np.asarray(init_q, dtype=float)
            if w_start.shape != (4, 4):
                raise ValueError(f'init_wrist must have shape (4, 4), got {w_start.shape}')
            if len(q_start) != len(q_adrs):
                raise ValueError(f'init_q length {len(q_start)} != hand joint count {len(q_adrs)}')

            return solve_hand_frame_lm(
                model,
                d_ik,
                free_joint_id=int(hm['free_joint_id']),
                q_adrs=q_adrs,
                dof_indices=dof_indices,
                limits=limits,
                init_wrist=w_start,
                init_q=q_start,
                entity_pose=ent_pose,
                entity_geoms=entity_geoms_list,
                other_free_geoms=other_free_geoms,
                static_geoms=static_geoms_list,
                hand_geoms=hm['all_geom_ids'],
                region_geom_info=hm['regions'],
                rubbing_body_pairs=rubbing_body_pairs,
                target_specs=target_specs,
                entity_vertices=entity_vertices_map.get(entity),
                worktop_clearance_m=float(worktop_clearance_m),
                target_gap_m=float(target_gap_m),
                max_iters=max(1, min(int(max_iters), 80)),
                lock_wrist=bool(lock_wrist),
                ref_wrist=ref_wrist,
                ref_q=ref_q,
                prev_wrist=prev_wrist,
                prev_q=prev_q,
                entity_name=entity,
            )

        def _solve_hand_window_ik(
            hand: str,
            entity: str,
            frames,
            targets,
            *,
            wrist_mode: str = 'full',
            movable_groups: list[str] | None = None,
            avoid_entities: list[str] | None = None,
            worktop_clearance_m: float = 0.004,
            avoid_clearance_m: float = 0.004,
            avoid_weight: float = 20.0,
            target_gap_m: float = -0.0008,
            step_stride: int = 2,
            blend_frames: int = 0,
            max_iters: int = 40,
            base_wrists=None,
            base_q=None,
            reg_ref: float = 1.0,
            reg_prev: float = 1.0,
            collision_infill_threshold_m: float = -0.001,
        ) -> dict:
            """White-box multi-frame LM + PCHIP + collision-infill window hand IK (zero side effects on ctx.data)."""
            from library.coupling_modes import ordered_geom_distance
            from library.window_hand_ik import _resolve_entity_body_and_geoms, solve_hand_window_ik

            if isinstance(avoid_weight, bool) or not isinstance(avoid_weight, (int, float, np.integer, np.floating)):
                raise TypeError(f'avoid_weight must be a finite non-negative float, got {type(avoid_weight).__name__}')
            avoid_weight_f = float(avoid_weight)
            if not math.isfinite(avoid_weight_f) or avoid_weight_f < 0.0:
                raise ValueError('avoid_weight must be finite and non-negative')

            poses_src = self.authored_poses
            if not poses_src and isinstance(self.reference, dict):
                poses_src = self.reference.get('object_poses') or {}

            av_list: list[str] | None = None
            eff_avoid_entities = avoid_entities
            eff_targets = targets
            eff_reg_ref = float(reg_ref)
            eff_reg_prev = float(reg_prev)

            if avoid_entities is not None:
                if isinstance(avoid_entities, str):
                    av_list = [avoid_entities]
                elif isinstance(avoid_entities, (list, tuple, set)):
                    av_list = list(dict.fromkeys(str(x) for x in avoid_entities))
                else:
                    raise TypeError(
                        f'avoid_entities must be a list of entity names or None, got {type(avoid_entities).__name__}'
                    )
                if avoid_weight_f == 0.0:
                    eff_avoid_entities = []
                else:
                    eff_avoid_entities = list(av_list)
                    if av_list and abs(avoid_weight_f - 15.0) > 1e-6:
                        # Scale target & regularization residuals by 15.0 / avoid_weight so the LM barrier weight
                        # matches avoid_weight cleanly without mutating caller inputs or breaking joint target solving.
                        w_scale = max(0.1, min(15.0, 15.0 / avoid_weight_f))
                        eff_reg_ref = float(reg_ref) * w_scale
                        eff_reg_prev = float(reg_prev) * w_scale

                        def _scale_spec(spec):
                            if not isinstance(spec, dict):
                                return spec
                            sc = dict(spec)
                            raw_w = sc.get('weight', 1.0)
                            if callable(raw_w):
                                orig_fn = raw_w
                                sc['weight'] = (
                                    lambda fi, fr, _fn=orig_fn, _s=w_scale: (
                                        None if _fn(fi, fr) is None else float(_fn(fi, fr)) * _s
                                    )
                                )
                            elif isinstance(raw_w, (list, tuple, np.ndarray)):
                                sc['weight'] = [(None if v is None else float(v) * w_scale) for v in raw_w]
                            elif raw_w is None:
                                sc['weight'] = w_scale
                            else:
                                sc['weight'] = float(raw_w) * w_scale
                            return sc

                        if isinstance(targets, dict):
                            eff_targets = _scale_spec(targets)
                        elif isinstance(targets, (list, tuple)):
                            eff_targets = [_scale_spec(ts) for ts in targets]

            sol = solve_hand_window_ik(
                model=model,
                base_qpos=data.qpos.copy(),
                entities=self.entities,
                entity_bodies_map=entity_bodies_map,
                hand_models_map=hand_models_map,
                hand_wrists_map=hand_wrists_map,
                hand_q_map=hand_q_map,
                poses_src=poses_src or {},
                source_frames=self.source_frames,
                source_times_s=self.source_times_s,
                rubbing_body_pairs=rubbing_body_pairs,
                entity_vertices_map=entity_vertices_map,
                hand=hand,
                entity=entity,
                frames=frames,
                targets=eff_targets,
                wrist_mode=wrist_mode,
                movable_groups=movable_groups,
                avoid_entities=eff_avoid_entities,
                worktop_clearance_m=worktop_clearance_m,
                avoid_clearance_m=avoid_clearance_m,
                target_gap_m=target_gap_m,
                step_stride=step_stride,
                blend_frames=blend_frames,
                max_iters=max_iters,
                base_wrists=base_wrists,
                base_q=base_q,
                reg_ref=eff_reg_ref,
                reg_prev=eff_reg_prev,
                collision_infill_threshold_m=collision_infill_threshold_m,
            )

            # Measure exact per-avoid-entity minimum clearance across the solved window (isolated MjData copy).
            avoid_entity_min_mm: dict[str, float | None] = {}
            avoid_entity_clearances: dict[str, dict] = {}
            if av_list:
                hm = hand_models_map[hand]
                hand_geoms_list = [int(g) for g in hm['all_geom_ids']]
                all_hand_geoms = set()
                for _h_info in hand_models_map.values():
                    all_hand_geoms.update(int(g) for g in _h_info.get('all_geom_ids', ()))
                    _rb = int(_h_info.get('root_body_id', -1))
                    if _rb >= 0:
                        all_hand_geoms.update(int(g) for g in _body_tree_geoms(model, _rb))
                all_free_geoms = set()
                for _b in range(1, int(model.nbody)):
                    if (
                        int(model.body_jntnum[_b]) > 0
                        and int(model.jnt_type[int(model.body_jntadr[_b])]) == int(mujoco.mjtJoint.mjJNT_FREE)
                    ):
                        all_free_geoms.update(int(g) for g in _body_tree_geoms(model, _b))
                _, anchor_geoms = _resolve_entity_body_and_geoms(mujoco, model, entity, entity_bodies_map)
                anchor_geom_set = set(int(g) for g in anchor_geoms)
                all_scene_static_geoms = [
                    int(g)
                    for g in range(int(model.ngeom))
                    if (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
                    and g not in all_hand_geoms
                    and g not in all_free_geoms
                    and g not in anchor_geom_set
                ]

                av_geom_map: dict[str, tuple[list[int], float]] = {}
                for av_name in av_list:
                    _, av_geoms = _resolve_entity_body_and_geoms(mujoco, model, av_name, entity_bodies_map)
                    if not av_geoms and av_name.lower() == 'worktop' and all_scene_static_geoms:
                        av_geoms = list(all_scene_static_geoms)
                    if not av_geoms:
                        raise KeyError(f'Unknown avoid entity {av_name!r}; available: {sorted(self.entities)}')
                    filtered = [int(g) for g in av_geoms if int(g) not in all_hand_geoms]
                    req_m = float(worktop_clearance_m) if av_name.lower() == 'worktop' else float(avoid_clearance_m)
                    av_geom_map[av_name] = (filtered, req_m)

                ent_free_joints: list[tuple[str, int]] = []
                for ent_name, track in (poses_src or {}).items():
                    if track is None or len(track) == 0:
                        continue
                    bname = entity_bodies_map.get(ent_name)
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)) if bname else -1
                    if bid < 0:
                        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent_name))
                    if bid < 0:
                        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent_name}'))
                    if bid >= 0 and int(model.body_jntnum[bid]) > 0:
                        jid = int(model.body_jntadr[bid])
                        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                            ent_free_joints.append((ent_name, jid))

                other_hands_b = [
                    (
                        int(o_hm['free_joint_id']),
                        np.asarray(o_hm['joint_qpos_adrs'], dtype=int),
                        hand_wrists_map.get(o_side),
                        hand_q_map.get(o_side),
                    )
                    for o_side, o_hm in hand_models_map.items()
                    if o_side != hand
                ]
                q_adrs_h = np.asarray(hm['joint_qpos_adrs'], dtype=int)
                fj_h = int(hm['free_joint_id'])
                d_meas = mujoco.MjData(model)
                base_qpos_copy = data.qpos.copy()
                seg_buf = np.zeros(6, dtype=np.float64)
                n_tot_w = len(sol['wrist_poses'])
                src_frames_list = [int(f) for f in self.source_frames] if self.source_frames else list(range(n_tot_w))
                per_ent_min = {av_name: math.inf for av_name in av_list}
                per_ent_worst_f: dict[str, int | None] = {av_name: None for av_name in av_list}

                for fid in sol['window_frames']:
                    abs_i = src_frames_list.index(int(fid)) if (self.source_frames and int(fid) in src_frames_list) else int(fid)
                    d_meas.qpos[:] = base_qpos_copy
                    d_meas.qvel[:] = 0.0
                    for ent_name, jid in ent_free_joints:
                        tr = poses_src[ent_name]
                        if abs_i < len(tr):
                            _set_free_pose(mujoco, np, model, d_meas, jid, tr[abs_i])
                    for o_fj, o_qadrs, o_w, o_q in other_hands_b:
                        if o_fj >= 0 and o_w is not None and abs_i < len(o_w):
                            _set_free_pose(mujoco, np, model, d_meas, o_fj, o_w[abs_i])
                        if len(o_qadrs) and o_q is not None and abs_i < len(o_q):
                            d_meas.qpos[o_qadrs] = o_q[abs_i]
                    _set_free_pose(mujoco, np, model, d_meas, fj_h, sol['wrist_poses'][abs_i])
                    if len(q_adrs_h):
                        d_meas.qpos[q_adrs_h] = sol['q_command'][abs_i]
                    mujoco.mj_fwdPosition(model, d_meas)
                    for av_name, (av_geoms, _req_m) in av_geom_map.items():
                        for hg in hand_geoms_list:
                            for ag in av_geoms:
                                if hg == ag:
                                    continue
                                d_val = ordered_geom_distance(model, d_meas, hg, ag, 10.0, seg_buf)
                                if np.isfinite(d_val) and d_val < per_ent_min[av_name]:
                                    per_ent_min[av_name] = float(d_val)
                                    per_ent_worst_f[av_name] = int(fid)

                for av_name in av_list:
                    d_min = per_ent_min[av_name]
                    req_m = av_geom_map[av_name][1]
                    d_mm = round(float(d_min) * 1000.0, 3) if np.isfinite(d_min) else None
                    avoid_entity_min_mm[av_name] = d_mm
                    avoid_entity_clearances[av_name] = {
                        'min_clearance_mm': d_mm,
                        'worst_frame': per_ent_worst_f[av_name],
                        'requested_clearance_mm': round(float(req_m) * 1000.0, 3),
                        'cleared': bool(np.isfinite(d_min) and d_min >= req_m - 0.0005),
                    }

            sol['avoid_entities'] = list(av_list) if av_list is not None else []
            sol['avoid_entity_min_clearance_mm'] = avoid_entity_min_mm
            sol['avoid_entity_clearances'] = avoid_entity_clearances
            return sol

        def _run_physical_probe(
            *,
            start_time_s: float,
            duration_s: float = 0.25,
            entity: str | None = None,
            hands: list[str] | tuple[str, ...] | None = None,
            wrist_deltas: dict | None = None,
            joint_deltas: dict | None = None,
            torque_origin: str = 'com',
            measure_wrenches: bool = True,
            candidate_ref: str | None = None,
        ) -> dict:
            """White-box unaided physical hypothesis probe on native MuJoCo clock."""
            from scipy.spatial.transform import Rotation
            from library.coupling_modes import build_native_clock
            from library.model import PoseSampler, body_pose, pose_quaternion
            from library.physical_probe_base import (
                collect_object_body_ids,
                make_evidence_binding,
                measure_entity_contact_wrenches,
                restore_probe_state,
                run_unaided_probe_steps,
                separate_measured_missing,
            )

            t_req = float(start_time_s)
            dur = float(duration_s)
            if not math.isfinite(t_req):
                raise ValueError('start_time_s must be finite')
            if not (math.isfinite(dur) and dur >= 0.0):
                raise ValueError('duration_s must be a finite non-negative number')
            dt = float(model.opt.timestep)
            if not (math.isfinite(dt) and dt > 0.0):
                raise RuntimeError(f'Invalid model timestep: {dt}')

            n_steps = max(1, int(round(dur / dt))) if dur > 0.0 else 0
            rem_budget = _window_remaining_steps()
            if n_steps > rem_budget:
                mm_unm = separate_measured_missing({
                    'max_pos_err_m': (None, 'step_budget_exceeded'),
                    'max_rot_err_rad': (None, 'step_budget_exceeded'),
                })
                return {
                    'status': 'unmeasured',
                    'reason': f'Probe requires {n_steps} steps, exceeding remaining probe step budget ({rem_budget})',
                    'init_source': None,
                    'measured': mm_unm['measured'],
                    'missing': mm_unm['missing'],
                    'entities': {},
                    'health': {
                        'status': 'unmeasured',
                        'valid_prefix_steps': 0,
                        'attempted_steps': 0,
                        'valid_samples': 0,
                        'failed_step': None,
                        'warnings_triggered': {},
                        'clock_drift_s': 0.0,
                        'stripped_force_peak_n': 0.0,
                    },
                    'evidence_binding': make_evidence_binding(
                        state_ref=bound_state_ref,
                        candidate_ref=candidate_ref,
                        model_sha256=bound_model_sha256,
                        init_state_sha256=None,
                        init_source=None,
                        native_dt=dt,
                        native_step_range=None,
                        warnings_count=0,
                        object_forces_stripped=True,
                    ),
                    'steps_remaining': rem_budget,
                }

            # Resolve dynamic free entities and static entities in the scene.
            free_obj_info: dict[str, tuple[int, int, int, int]] = {}
            entity_body_ids_map: dict[str, list[int]] = {}
            entity_root_bid_map: dict[str, int] = {}
            geom_to_source: dict[int, str] = {}
            for gid, (h_side, r_name) in geom_to_hand_region.items():
                geom_to_source[int(gid)] = f'hand:{h_side}:{r_name}'

            cand_entity_names = list(self.entities)
            if entity is not None and entity not in cand_entity_names:
                cand_entity_names.append(entity)

            for ent_name in cand_entity_names:
                bname = entity_bodies_map.get(ent_name)
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)) if bname else -1
                if bid < 0:
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent_name))
                if bid < 0:
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent_name}'))
                if bid <= 0:
                    continue
                bids_tree = collect_object_body_ids(model, [bid])
                entity_root_bid_map[ent_name] = bid
                entity_body_ids_map[ent_name] = bids_tree
                is_free = (
                    int(model.body_jntnum[bid]) > 0
                    and int(model.jnt_type[int(model.body_jntadr[bid])]) == int(mujoco.mjtJoint.mjJNT_FREE)
                )
                egeoms = _body_tree_geoms(model, bid)
                if is_free:
                    jid = int(model.body_jntadr[bid])
                    free_obj_info[ent_name] = (bid, jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]))
                    for g in egeoms:
                        geom_to_source.setdefault(int(g), f'entity:{ent_name}')
                else:
                    for g in egeoms:
                        geom_to_source.setdefault(int(g), f'support:{ent_name}')

            # Also discover any unnamed free object bodies (for minimal models without ctx.entities).
            known_hand_root_bids = {int(hm['root_body_id']) for hm in hand_models_map.values() if int(hm['root_body_id']) > 0}
            known_hand_body_ids = set(collect_object_body_ids(model, list(known_hand_root_bids)))
            all_free_root_bids: list[int] = [info[0] for info in free_obj_info.values()]
            for b in range(1, int(model.nbody)):
                if b in known_hand_body_ids or b in all_free_root_bids:
                    continue
                if (
                    int(model.body_jntnum[b]) > 0
                    and int(model.jnt_type[int(model.body_jntadr[b])]) == int(mujoco.mjtJoint.mjJNT_FREE)
                ):
                    all_free_root_bids.append(b)
                    bname = model.body(b).name or f'body_{b}'
                    if not free_obj_info and (entity is None or entity == bname):
                        jid = int(model.body_jntadr[b])
                        free_obj_info[bname] = (b, jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]))
                        entity_root_bid_map[bname] = b
                        entity_body_ids_map[bname] = collect_object_body_ids(model, [b])
                        for g in _body_tree_geoms(model, b):
                            geom_to_source.setdefault(int(g), f'entity:{bname}')

            # Unassigned static colliding geoms default to 'support'.
            for g in range(int(model.ngeom)):
                if int(g) not in geom_to_source and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g])):
                    obid = int(model.geom_bodyid[g])
                    if obid == 0 or (int(model.body_weldid[obid]) == 0 and int(model.body_mocapid[obid]) < 0):
                        geom_to_source[int(g)] = 'support'

            if entity is not None:
                if entity not in entity_root_bid_map:
                    raise KeyError(f'Unknown entity {entity!r}; available: {sorted(entity_root_bid_map)}')
                target_entities = [entity]
            else:
                target_entities = list(free_obj_info.keys())

            all_obj_body_ids = collect_object_body_ids(model, all_free_root_bids)

            # Resolve hands & optional candidate_ref track overlay.
            if hands is not None:
                if isinstance(hands, str):
                    selected_hands = [hands]
                else:
                    selected_hands = [str(h) for h in hands]
                for hs in selected_hands:
                    if hs not in hand_models_map:
                        raise KeyError(f'Unknown hand {hs!r}; available: {sorted(hand_models_map)}')
            else:
                selected_hands = list(hand_models_map.keys())

            eff_wrists = {s: arr.copy() for s, arr in hand_wrists_map.items()}
            eff_q = {s: arr.copy() for s, arr in hand_q_map.items()}
            if candidate_ref is not None:
                if candidate_ref not in compiled_candidates_map:
                    raise KeyError(
                        f'Unknown compiled candidate_ref {candidate_ref!r}; available: {sorted(compiled_candidates_map)}'
                    )
                crow = compiled_candidates_map[candidate_ref]
                for s, arr in crow['hand_wrists'].items():
                    eff_wrists[s] = arr.copy()
                for s, arr in crow['hand_q'].items():
                    eff_q[s] = arr.copy()

            # Parse wrist_deltas: {hand: [dx,dy,dz] | [dx,dy,dz,rx,ry,rz] | {'pos':..., 'rotvec':..., 'frame':...}}.
            parsed_wrist_deltas: dict[str, dict[str, Any]] = {}
            if wrist_deltas is not None:
                if not isinstance(wrist_deltas, dict):
                    raise ValueError('wrist_deltas must be a dict mapping hand name to delta')
                for h_key, raw_d in wrist_deltas.items():
                    h_side = str(h_key)
                    if h_side not in hand_models_map:
                        mbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, h_side))
                        if mbid < 0 or int(model.body_mocapid[mbid]) < 0:
                            raise KeyError(f'Unknown hand/mocap target {h_side!r} in wrist_deltas')
                    frame_mode = 'world'
                    if isinstance(raw_d, dict):
                        dpos = np.asarray(raw_d.get('pos', [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                        drot = np.asarray(raw_d.get('rotvec', [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                        frame_mode = str(raw_d.get('frame', 'world'))
                        if frame_mode not in ('world', 'local'):
                            raise ValueError(f'Invalid wrist_deltas frame {frame_mode!r}; expected "world" or "local"')
                    else:
                        vec = np.asarray(raw_d, dtype=np.float64).reshape(-1)
                        if len(vec) == 3:
                            dpos = vec.copy()
                            drot = np.zeros(3, dtype=np.float64)
                        elif len(vec) == 6:
                            dpos = vec[:3].copy()
                            drot = vec[3:6].copy()
                        else:
                            raise ValueError(
                                f'wrist_deltas[{h_side!r}] sequence must have length 3 or 6, got {len(vec)}'
                            )
                    if not (bool(np.isfinite(dpos).all()) and bool(np.isfinite(drot).all())):
                        raise ValueError(f'wrist_deltas[{h_side!r}] must be finite')
                    parsed_wrist_deltas[h_side] = {
                        'pos': dpos,
                        'rotvec': drot,
                        'rot_mat': Rotation.from_rotvec(drot).as_matrix(),
                        'frame': frame_mode,
                    }

            # Parse joint_deltas: {joint_name: delta_rad}.
            parsed_hand_joint_deltas: dict[tuple[str, int], float] = {}
            parsed_extra_act_deltas: list[tuple[int, float]] = []
            applied_joint_deltas_out: dict[str, float] = {}
            if joint_deltas is not None:
                if not isinstance(joint_deltas, dict):
                    raise ValueError('joint_deltas must be a dict mapping joint_name to delta_rad')
                hand_jname_lookup: dict[str, tuple[str, int]] = {}
                for h_side, hm in hand_models_map.items():
                    for col, jn in enumerate(hm['joint_names']):
                        hand_jname_lookup[str(jn)] = (h_side, col)
                for jn_raw, delta_val in joint_deltas.items():
                    jn = str(jn_raw)
                    dv = float(delta_val)
                    if not math.isfinite(dv):
                        raise ValueError(f'joint_deltas[{jn!r}] must be finite')
                    if jn in hand_jname_lookup:
                        parsed_hand_joint_deltas[hand_jname_lookup[jn]] = dv
                        applied_joint_deltas_out[jn] = dv
                    else:
                        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
                        if jid < 0:
                            raise KeyError(f'Unknown joint {jn!r} in joint_deltas')
                        matched_act = False
                        for aid in range(int(model.nu)):
                            if int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT) and int(model.actuator_trnid[aid, 0]) == jid:
                                parsed_extra_act_deltas.append((aid, dv))
                                matched_act = True
                        if not matched_act:
                            raise KeyError(f'Joint {jn!r} has no bound actuator in model')
                        applied_joint_deltas_out[jn] = dv

            # Build source clock and reference samplers if available.
            has_source_clock = self.source_times_s is not None and len(self.source_times_s) >= 2
            source_t = None
            actual_clock = None
            native_clock = None
            if has_source_clock:
                times_all = np.asarray(self.source_times_s, dtype=np.float64).reshape(-1)
                source_t, actual_clock, native_clock, _ = build_native_clock(times_all, dt)

            poses_src = self.authored_poses or (self.reference.get('object_poses') if isinstance(self.reference, dict) else {}) or {}
            obj_samplers: dict[str, Any] = {}
            hand_samplers: dict[str, Any] = {}
            if has_source_clock and source_t is not None:
                for ent_name in target_entities:
                    arr = poses_src.get(ent_name)
                    if arr is not None and len(arr) == len(source_t):
                        obj_samplers[ent_name] = PoseSampler(source_t, arr)
                for h_side in hand_models_map:
                    arr = eff_wrists.get(h_side)
                    if arr is not None and len(arr) == len(source_t):
                        hand_samplers[h_side] = PoseSampler(source_t, arr)

            # Restore isolated probe state at start_time_s without mutating ctx.data.
            d_probe = mujoco.MjData(model)
            d_probe.qpos[:] = data.qpos
            d_probe.qvel[:] = data.qvel
            if int(model.na) > 0:
                d_probe.act[:] = data.act
            if int(model.nu) > 0:
                d_probe.ctrl[:] = data.ctrl
            if int(model.nmocap) > 0:
                d_probe.mocap_pos[:] = data.mocap_pos
                d_probe.mocap_quat[:] = data.mocap_quat

            init_source = 'current_data_state'
            init_step: int | None = None
            t_restore = t_req
            quat_buf = np.empty(4, dtype=np.float64)

            # Priority 1: rehearsal NPZ state (Path A qpos/qvel or Path B reconstructed).
            reh = self.last_rehearsal if isinstance(self.last_rehearsal, dict) else None
            restored_from_reh = False
            if reh is not None:
                if 'qpos' in reh and 'qvel' in reh:
                    t_raw = None
                    for tk in ('state_time_s', 'reference_time_s', 'time_s', 't'):
                        if tk in reh and reh[tk] is not None:
                            t_raw = reh[tk]
                            break
                    if t_raw is not None:
                        reh_t = np.asarray(t_raw, dtype=np.float64).reshape(-1)
                        qpos_arr = np.asarray(reh['qpos'], dtype=np.float64)
                        qvel_arr = np.asarray(reh['qvel'], dtype=np.float64)
                        n_avail = min(len(reh_t), len(qpos_arr), len(qvel_arr))
                        if (
                            n_avail > 0
                            and bool(np.isfinite(reh_t[:n_avail]).all())
                            and qpos_arr.ndim == 2 and qvel_arr.ndim == 2
                            and qpos_arr.shape[1] == int(model.nq) and qvel_arr.shape[1] == int(model.nv)
                        ):
                            ti = int(np.argmin(np.abs(reh_t[:n_avail] - t_req)))
                            if (
                                abs(float(reh_t[ti]) - t_req) <= max(0.02, 2.0 * dt)
                                and bool(np.isfinite(qpos_arr[ti]).all()) and bool(np.isfinite(qvel_arr[ti]).all())
                            ):
                                d_probe.qpos[:] = qpos_arr[ti]
                                d_probe.qvel[:] = qvel_arr[ti]
                                if 'qacc_warmstart' in reh:
                                    qws = np.asarray(reh['qacc_warmstart'], dtype=np.float64)
                                    if qws.ndim == 2 and ti < len(qws) and qws.shape[1] == int(model.nv) and bool(np.isfinite(qws[ti]).all()):
                                        d_probe.qacc_warmstart[:] = qws[ti]
                                if int(model.na) > 0 and 'act' in reh:
                                    act_arr = np.asarray(reh['act'], dtype=np.float64)
                                    if act_arr.ndim == 2 and ti < len(act_arr) and act_arr.shape[1] == int(model.na) and bool(np.isfinite(act_arr[ti]).all()):
                                        d_probe.act[:] = act_arr[ti]
                                if 'native_time_s' in reh:
                                    nt_arr = np.asarray(reh['native_time_s'], dtype=np.float64).reshape(-1)
                                    t_restore = float(nt_arr[ti]) if (ti < len(nt_arr) and math.isfinite(float(nt_arr[ti]))) else float(reh_t[ti])
                                elif actual_clock is not None and ti < len(actual_clock) and abs(float(reh_t[ti]) - float(native_clock[ti])) <= 1e-6:
                                    t_restore = float(actual_clock[ti])
                                else:
                                    t_restore = float(reh_t[ti])
                                init_source = 'rehearsal_state'
                                init_step = int(ti)
                                restored_from_reh = True

                if not restored_from_reh:
                    t_raw = None
                    for tk in ('reference_time_s', 'state_time_s', 'time_s', 't'):
                        if tk in reh and reh[tk] is not None:
                            t_raw = reh[tk]
                            break
                    cap_ents = _decode_str_array(last_rehearsal_meta_map.get('capture_entities')) or _decode_str_array(reh.get('capture_entities'))
                    reh_hands = _decode_str_array(last_rehearsal_meta_map.get('hands')) or _decode_str_array(reh.get('hands'))
                    if (
                        t_raw is not None
                        and isinstance(cap_ents, list) and cap_ents
                        and isinstance(reh_hands, list) and reh_hands
                        and 'actual_body_pose' in reh and 'actual_wrist_root_pose' in reh and 'q_actual' in reh
                    ):
                        reh_t = np.asarray(t_raw, dtype=np.float64).reshape(-1)
                        if len(reh_t) > 0 and bool(np.isfinite(reh_t).all()):
                            ti = int(np.argmin(np.abs(reh_t - t_req)))
                            bp = np.asarray(reh['actual_body_pose'], dtype=np.float64)
                            wp = np.asarray(reh['actual_wrist_root_pose'], dtype=np.float64)
                            qa = np.asarray(reh['q_actual'], dtype=np.float64)
                            lv = np.asarray(reh['linear_velocity_world'], dtype=np.float64) if 'linear_velocity_world' in reh else None
                            av = np.asarray(reh['angular_velocity_world'], dtype=np.float64) if 'angular_velocity_world' in reh else None
                            expected_j = sum(len(hand_models_map[s]['joint_qpos_adrs']) for s in reh_hands if s in hand_models_map)
                            if (
                                abs(float(reh_t[ti]) - t_req) <= max(0.02, 2.0 * dt)
                                and bp.ndim == 3 and bp.shape[1] == len(cap_ents) and bp.shape[2] == 7 and ti < len(bp)
                                and wp.ndim == 3 and wp.shape[1] == len(reh_hands) and wp.shape[2] == 7 and ti < len(wp)
                                and qa.ndim == 2 and qa.shape[1] == expected_j and ti < len(qa)
                                and all(ent_n in cap_ents for ent_n in free_obj_info)
                                and all(s in reh_hands for s in hand_models_map)
                            ):
                                rmat_buf = np.empty(9, dtype=np.float64)
                                d_probe.qvel[:] = 0.0
                                for ent_n, (bid, jid, qadr, dadr) in free_obj_info.items():
                                    ci = cap_ents.index(ent_n)
                                    p7 = bp[ti, ci].copy()
                                    p7[3:7] /= max(1e-12, float(np.linalg.norm(p7[3:7])))
                                    d_probe.qpos[qadr:qadr + 7] = p7
                                    if lv is not None and ti < len(lv) and bool(np.isfinite(lv[ti, ci]).all()):
                                        d_probe.qvel[dadr:dadr + 3] = lv[ti, ci]
                                    if av is not None and ti < len(av) and bool(np.isfinite(av[ti, ci]).all()):
                                        mujoco.mju_quat2Mat(rmat_buf, p7[3:7])
                                        d_probe.qvel[dadr + 3:dadr + 6] = rmat_buf.reshape(3, 3).T @ av[ti, ci]
                                j_off = 0
                                i_lo_r, i_hi_r = max(0, ti - 1), min(len(reh_t) - 1, ti + 1)
                                dt_r = float(reh_t[i_hi_r] - reh_t[i_lo_r])
                                for hi, side in enumerate(reh_hands):
                                    if side not in hand_models_map:
                                        continue
                                    hm = hand_models_map[side]
                                    nj = len(hm['joint_qpos_adrs'])
                                    p7 = wp[ti, hi].copy()
                                    p7[3:7] /= max(1e-12, float(np.linalg.norm(p7[3:7])))
                                    d_probe.qpos[hm['free_qpos_adr']:hm['free_qpos_adr'] + 7] = p7
                                    h_cap_key = f'hand:{side}'
                                    if h_cap_key in cap_ents and lv is not None and av is not None and ti < len(lv):
                                        hci = cap_ents.index(h_cap_key)
                                        dadr = hm['free_dof_adr']
                                        d_probe.qvel[dadr:dadr + 3] = lv[ti, hci]
                                        mujoco.mju_quat2Mat(rmat_buf, p7[3:7])
                                        d_probe.qvel[dadr + 3:dadr + 6] = rmat_buf.reshape(3, 3).T @ av[ti, hci]
                                    q_slice = qa[ti, j_off:j_off + nj]
                                    dq_slice = (qa[i_hi_r, j_off:j_off + nj] - qa[i_lo_r, j_off:j_off + nj]) / dt_r if dt_r > 1e-9 else np.zeros(nj)
                                    j_off += nj
                                    for col, (qadr, dadr) in enumerate(zip(hm['joint_qpos_adrs'], hm['joint_dof_adrs'])):
                                        d_probe.qpos[qadr] = float(q_slice[col])
                                        d_probe.qvel[dadr] = float(dq_slice[col])
                                if actual_clock is not None and ti < len(actual_clock) and abs(float(reh_t[ti]) - float(native_clock[ti])) <= 1e-6:
                                    t_restore = float(actual_clock[ti])
                                else:
                                    t_restore = float(reh_t[ti])
                                init_source = 'rehearsal_state'
                                init_step = int(ti)
                                restored_from_reh = True

            # Priority 2: reference kinematic state interpolated at start_time_s.
            if not restored_from_reh and has_source_clock and source_t is not None and (poses_src or hand_samplers):
                t_clamped = float(np.clip(t_req, float(source_t[0]), float(source_t[-1])))
                t_lo = max(float(source_t[0]), t_clamped - dt)
                t_hi = min(float(source_t[-1]), t_clamped + dt)
                dt_fd = float(t_hi - t_lo)
                d_probe.qvel[:] = 0.0
                for ent_n, (bid, jid, qadr, dadr) in free_obj_info.items():
                    track = poses_src.get(ent_n)
                    if track is not None and len(track) == len(source_t):
                        smp = obj_samplers.get(ent_n) or PoseSampler(source_t, track)
                        p0 = smp.at(t_clamped)
                        _set_free_pose(mujoco, np, model, d_probe, jid, p0)
                        if dt_fd > 1e-9:
                            pa, pb = smp.at(t_lo), smp.at(t_hi)
                            d_probe.qvel[dadr:dadr + 3] = (pb[:3, 3] - pa[:3, 3]) / dt_fd
                            w_world = Rotation.from_matrix(pb[:3, :3] @ pa[:3, :3].T).as_rotvec() / dt_fd
                            d_probe.qvel[dadr + 3:dadr + 6] = p0[:3, :3].T @ w_world
                for h_side, hm in hand_models_map.items():
                    if h_side in hand_samplers:
                        smp = hand_samplers[h_side]
                        w0 = smp.at(t_clamped)
                        if hm['free_joint_id'] >= 0:
                            _set_free_pose(mujoco, np, model, d_probe, hm['free_joint_id'], w0)
                            if dt_fd > 1e-9 and hm['free_dof_adr'] >= 0:
                                wa, wb = smp.at(t_lo), smp.at(t_hi)
                                dadr = hm['free_dof_adr']
                                d_probe.qvel[dadr:dadr + 3] = (wb[:3, 3] - wa[:3, 3]) / dt_fd
                                w_world = Rotation.from_matrix(wb[:3, :3] @ wa[:3, :3].T).as_rotvec() / dt_fd
                                d_probe.qvel[dadr + 3:dadr + 6] = w0[:3, :3].T @ w_world
                        if hm['mocap_id'] >= 0:
                            mujoco.mju_mat2Quat(quat_buf, np.ascontiguousarray(w0[:3, :3], dtype=np.float64).reshape(9))
                            d_probe.mocap_pos[hm['mocap_id']] = w0[:3, 3]
                            d_probe.mocap_quat[hm['mocap_id']] = quat_buf
                    q_arr = eff_q.get(h_side)
                    if q_arr is not None and len(q_arr) == len(source_t):
                        for col, (qadr, dadr, aid) in enumerate(zip(hm['joint_qpos_adrs'], hm['joint_dof_adrs'], hm['actuator_ids'])):
                            q_val = float(np.interp(t_clamped, source_t, q_arr[:, col]))
                            if qadr >= 0:
                                d_probe.qpos[qadr] = q_val
                            if aid >= 0:
                                d_probe.ctrl[aid] = q_val
                            if dadr >= 0 and dt_fd > 1e-9:
                                qa_lo = float(np.interp(t_lo, source_t, q_arr[:, col]))
                                qa_hi = float(np.interp(t_hi, source_t, q_arr[:, col]))
                                d_probe.qvel[dadr] = (qa_hi - qa_lo) / dt_fd
                t_restore = t_clamped
                init_source = 'reference_pose'

            # Restore & sync d_probe.time unconditionally and capture init_state_sha256.
            init_state_sha256 = restore_probe_state(model, d_probe, time_s=t_restore)
            base_mocap_pos_p = d_probe.mocap_pos.copy() if int(model.nmocap) > 0 else np.zeros((0, 3), dtype=np.float64)
            base_mocap_quat_p = d_probe.mocap_quat.copy() if int(model.nmocap) > 0 else np.zeros((0, 4), dtype=np.float64)
            base_ctrl_p = d_probe.ctrl.copy() if int(model.nu) > 0 else np.zeros(0, dtype=np.float64)

            expected_times_s = float(d_probe.time) + np.arange(n_steps + 1, dtype=np.float64) * dt
            # Precompute q_ref along expected_times_s for hands with trajectories.
            probe_q_refs: dict[str, np.ndarray] = {}
            if has_source_clock and source_t is not None:
                t_clip_arr = np.clip(expected_times_s, float(source_t[0]), float(source_t[-1]))
                for h_side, hm in hand_models_map.items():
                    q_arr = eff_q.get(h_side)
                    if q_arr is not None and len(q_arr) == len(source_t) and len(hm['actuator_ids']):
                        probe_q_refs[h_side] = np.stack(
                            [np.interp(t_clip_arr, source_t, q_arr[:, c]) for c in range(len(hm['actuator_ids']))],
                            axis=-1,
                        )

            def _apply_wrist_delta_to_pose(pose4: np.ndarray, delta_spec: dict[str, Any]) -> np.ndarray:
                out_p = pose4.copy()
                if delta_spec['frame'] == 'local':
                    out_p[:3, 3] = pose4[:3, 3] + pose4[:3, :3] @ delta_spec['pos']
                    out_p[:3, :3] = pose4[:3, :3] @ delta_spec['rot_mat']
                else:
                    out_p[:3, 3] = pose4[:3, 3] + delta_spec['pos']
                    out_p[:3, :3] = delta_spec['rot_mat'] @ pose4[:3, :3]
                return out_p

            def _clamp_ctrl(aid: int, val: float) -> float:
                if bool(model.actuator_ctrllimited[aid]):
                    lo, hi = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
                    return float(np.clip(val, lo, hi))
                return float(val)

            # Standalone mocap delta targets (when wrist_deltas names a mocap body outside hand_models_map).
            extra_mocap_deltas: list[tuple[int, dict[str, Any]]] = []
            for h_side, dspec in parsed_wrist_deltas.items():
                if h_side not in hand_models_map:
                    mbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, h_side))
                    mid = int(model.body_mocapid[mbid])
                    extra_mocap_deltas.append((mid, dspec))

            def _step_control(k_idx: int, t_k: float, d_cur) -> None:
                for h_side, hm in hand_models_map.items():
                    mid = int(hm['mocap_id'])
                    if mid >= 0:
                        if h_side in hand_samplers and source_t is not None:
                            t_q = float(np.clip(t_k, float(source_t[0]), float(source_t[-1])))
                            wt = hand_samplers[h_side].at(t_q)
                        else:
                            wt = np.eye(4, dtype=np.float64)
                            wt[:3, 3] = base_mocap_pos_p[mid]
                            rmat = np.empty(9, dtype=np.float64)
                            mujoco.mju_quat2Mat(rmat, base_mocap_quat_p[mid])
                            wt[:3, :3] = rmat.reshape(3, 3)
                        if h_side in parsed_wrist_deltas:
                            wt = _apply_wrist_delta_to_pose(wt, parsed_wrist_deltas[h_side])
                        d_cur.mocap_pos[mid] = wt[:3, 3]
                        d_cur.mocap_quat[mid] = pose_quaternion(wt, native=True)

                    if h_side in probe_q_refs:
                        qt = probe_q_refs[h_side][k_idx]
                        for col, aid in enumerate(hm['actuator_ids']):
                            if aid >= 0:
                                val = float(qt[col]) + float(parsed_hand_joint_deltas.get((h_side, col), 0.0))
                                d_cur.ctrl[aid] = _clamp_ctrl(aid, val)
                    else:
                        for col, aid in enumerate(hm['actuator_ids']):
                            if aid >= 0:
                                val = float(base_ctrl_p[aid]) + float(parsed_hand_joint_deltas.get((h_side, col), 0.0))
                                d_cur.ctrl[aid] = _clamp_ctrl(aid, val)

                for mid, dspec in extra_mocap_deltas:
                    wt = np.eye(4, dtype=np.float64)
                    wt[:3, 3] = base_mocap_pos_p[mid]
                    rmat = np.empty(9, dtype=np.float64)
                    mujoco.mju_quat2Mat(rmat, base_mocap_quat_p[mid])
                    wt[:3, :3] = rmat.reshape(3, 3)
                    wt = _apply_wrist_delta_to_pose(wt, dspec)
                    d_cur.mocap_pos[mid] = wt[:3, 3]
                    d_cur.mocap_quat[mid] = pose_quaternion(wt, native=True)

                for aid, dv in parsed_extra_act_deltas:
                    d_cur.ctrl[aid] = _clamp_ctrl(aid, float(base_ctrl_p[aid]) + dv)

            # Per-entity telemetry accumulators.
            ent_acc: dict[str, dict[str, Any]] = {}
            for ent_n in target_entities:
                ent_acc[ent_n] = {
                    'samples': 0,
                    'p0_act': None,
                    'r0_act': None,
                    'max_disp_m': 0.0,
                    'end_disp_m': 0.0,
                    'max_rot_start_rad': 0.0,
                    'end_rot_start_rad': 0.0,
                    'has_ref': ent_n in obj_samplers,
                    'max_pos_err_m': 0.0,
                    'end_pos_err_m': 0.0,
                    'peak_pos_err_t': None,
                    'max_rot_err_rad': 0.0,
                    'end_rot_err_rad': 0.0,
                    'peak_rot_err_t': None,
                    'entity_weight_n': None,
                    'peak_support_normal_n': 0.0,
                    'sum_support_normal_n': 0.0,
                    'peak_hand_normal_n': 0.0,
                    'peak_net_force_norm_n': 0.0,
                    'peak_net_torque_norm_nm': 0.0,
                    'peak_torque_time_s': None,
                    'peak_torque_wrench': None,
                    'end_wrench': None,
                    'sources': {},
                }

            def _sample_step(k_idx: int, t_k: float, d_cur) -> None:
                for ent_n in target_entities:
                    acc = ent_acc[ent_n]
                    bid = entity_root_bid_map[ent_n]
                    act_pose = body_pose(d_cur, bid)
                    if acc['p0_act'] is None:
                        acc['p0_act'] = act_pose[:3, 3].copy()
                        acc['r0_act'] = act_pose[:3, :3].copy()
                    disp = float(np.linalg.norm(act_pose[:3, 3] - acc['p0_act']))
                    drot = float(np.linalg.norm(Rotation.from_matrix(act_pose[:3, :3] @ acc['r0_act'].T).as_rotvec()))
                    acc['max_disp_m'] = max(acc['max_disp_m'], disp)
                    acc['end_disp_m'] = disp
                    acc['max_rot_start_rad'] = max(acc['max_rot_start_rad'], drot)
                    acc['end_rot_start_rad'] = drot
                    acc['samples'] += 1

                    if acc['has_ref'] and source_t is not None:
                        t_q = float(np.clip(t_k, float(source_t[0]), float(source_t[-1])))
                        ref_pose = obj_samplers[ent_n].at(t_q)
                        perr = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
                        rerr = float(np.linalg.norm(Rotation.from_matrix(ref_pose[:3, :3] @ act_pose[:3, :3].T).as_rotvec()))
                        acc['end_pos_err_m'] = perr
                        acc['end_rot_err_rad'] = rerr
                        if perr >= acc['max_pos_err_m']:
                            acc['max_pos_err_m'] = perr
                            acc['peak_pos_err_t'] = t_k
                        if rerr >= acc['max_rot_err_rad']:
                            acc['max_rot_err_rad'] = rerr
                            acc['peak_rot_err_t'] = t_k

                    if measure_wrenches:
                        w = measure_entity_contact_wrenches(
                            model,
                            d_cur,
                            entity_body_ids=entity_body_ids_map[ent_n],
                            geom_to_source=geom_to_source,
                            torque_origin=torque_origin,
                            entity_root_body_id=bid,
                        )
                        acc['entity_weight_n'] = w['entity_weight_n']
                        acc['peak_support_normal_n'] = max(acc['peak_support_normal_n'], w['support_normal_force_n'])
                        acc['sum_support_normal_n'] += w['support_normal_force_n']
                        acc['peak_hand_normal_n'] = max(acc['peak_hand_normal_n'], w['hand_normal_force_n'])
                        acc['peak_net_force_norm_n'] = max(acc['peak_net_force_norm_n'], w['net_force_norm_n'])
                        if w['net_torque_norm_nm'] >= acc['peak_net_torque_norm_nm']:
                            acc['peak_net_torque_norm_nm'] = w['net_torque_norm_nm']
                            acc['peak_torque_time_s'] = t_k
                            acc['peak_torque_wrench'] = w
                        acc['end_wrench'] = w

                        for src, srow in w['by_source'].items():
                            sacc = acc['sources'].get(src)
                            if sacc is None:
                                sacc = {
                                    'contact_steps': 0,
                                    'sum_normal_n': 0.0,
                                    'peak_normal_n': 0.0,
                                    'peak_force_norm_n': 0.0,
                                    'sum_force_world': np.zeros(3, dtype=np.float64),
                                    'peak_torque_norm_nm': 0.0,
                                    'sum_torque_world': np.zeros(3, dtype=np.float64),
                                    'peak_torque_world': np.zeros(3, dtype=np.float64),
                                    'peak_lever_torque_world': np.zeros(3, dtype=np.float64),
                                    'peak_couple_torque_world': np.zeros(3, dtype=np.float64),
                                    'peak_torque_time_s': t_k,
                                }
                                acc['sources'][src] = sacc
                            sacc['contact_steps'] += 1
                            sacc['sum_normal_n'] += srow['normal_force_n']
                            sacc['peak_normal_n'] = max(sacc['peak_normal_n'], srow['normal_force_n'])
                            sacc['peak_force_norm_n'] = max(sacc['peak_force_norm_n'], srow['force_norm_n'])
                            sacc['sum_force_world'] += np.asarray(srow['force_world_n'], dtype=np.float64)
                            sacc['sum_torque_world'] += np.asarray(srow['torque_world_nm'], dtype=np.float64)
                            if srow['torque_norm_nm'] >= sacc['peak_torque_norm_nm']:
                                sacc['peak_torque_norm_nm'] = srow['torque_norm_nm']
                                sacc['peak_torque_world'] = np.asarray(srow['torque_world_nm'], dtype=np.float64)
                                sacc['peak_lever_torque_world'] = np.asarray(srow['lever_torque_world_nm'], dtype=np.float64)
                                sacc['peak_couple_torque_world'] = np.asarray(srow['couple_torque_world_nm'], dtype=np.float64)
                                sacc['peak_torque_time_s'] = t_k

            step_res = run_unaided_probe_steps(
                model,
                d_probe,
                object_body_ids=all_obj_body_ids,
                expected_times_s=expected_times_s,
                step_control_fn=_step_control,
                sample_fn=_sample_step,
            )
            state_box['window_steps_used'] = int(state_box.get('window_steps_used', 0)) + int(step_res['attempted_steps'])
            state_box['steps_used'] += int(step_res['attempted_steps'])

            # Summarize per-entity measurements with explicit measured-vs-missing separation.
            entities_out: dict[str, dict[str, Any]] = {}
            for ent_n in target_entities:
                acc = ent_acc[ent_n]
                n_s = int(acc['samples'])
                has_samples = n_s > 0
                channels: dict[str, tuple[Any, str | None]] = {}
                if not has_samples:
                    for ch in (
                        'max_pos_err_m', 'end_pos_err_m', 'max_rot_err_rad', 'end_rot_err_rad',
                        'disp_from_start_m', 'rot_from_start_rad',
                        'peak_support_normal_force_n', 'mean_support_normal_force_n',
                        'support_weight_ratio', 'peak_hand_normal_force_n',
                        'peak_net_force_norm_n', 'peak_net_torque_norm_nm',
                        'dominant_torque_source', 'contact_wrenches_by_source',
                    ):
                        channels[ch] = (None, 'no_valid_samples')
                else:
                    channels['disp_from_start_m'] = (round(acc['max_disp_m'], 6), None)
                    channels['end_disp_from_start_m'] = (round(acc['end_disp_m'], 6), None)
                    channels['rot_from_start_rad'] = (round(acc['max_rot_start_rad'], 6), None)
                    channels['end_rot_from_start_rad'] = (round(acc['end_rot_start_rad'], 6), None)
                    if acc['has_ref']:
                        channels['max_pos_err_m'] = (round(acc['max_pos_err_m'], 6), None)
                        channels['end_pos_err_m'] = (round(acc['end_pos_err_m'], 6), None)
                        channels['max_rot_err_rad'] = (round(acc['max_rot_err_rad'], 6), None)
                        channels['end_rot_err_rad'] = (round(acc['end_rot_err_rad'], 6), None)
                        channels['peak_pos_err_time_s'] = (
                            (round(float(acc['peak_pos_err_t']), 6), None) if acc['peak_pos_err_t'] is not None else (None, 'no_peak_time')
                        )
                        channels['peak_rot_err_time_s'] = (
                            (round(float(acc['peak_rot_err_t']), 6), None) if acc['peak_rot_err_t'] is not None else (None, 'no_peak_time')
                        )
                    else:
                        channels['max_pos_err_m'] = (None, 'no_reference_pose_track')
                        channels['end_pos_err_m'] = (None, 'no_reference_pose_track')
                        channels['max_rot_err_rad'] = (None, 'no_reference_pose_track')
                        channels['end_rot_err_rad'] = (None, 'no_reference_pose_track')

                    if measure_wrenches:
                        mean_sup = acc['sum_support_normal_n'] / float(n_s)
                        w_n = acc['entity_weight_n']
                        channels['entity_weight_n'] = (round(float(w_n), 5), None) if w_n is not None else (None, 'unmeasured_weight')
                        channels['peak_support_normal_force_n'] = (round(acc['peak_support_normal_n'], 5), None)
                        channels['mean_support_normal_force_n'] = (round(mean_sup, 5), None)
                        if w_n is not None and float(w_n) > 1e-9:
                            channels['support_weight_ratio'] = (round(mean_sup / float(w_n), 5), None)
                            channels['peak_support_weight_ratio'] = (round(acc['peak_support_normal_n'] / float(w_n), 5), None)
                        else:
                            channels['support_weight_ratio'] = (None, 'zero_entity_weight')
                            channels['peak_support_weight_ratio'] = (None, 'zero_entity_weight')
                        channels['peak_hand_normal_force_n'] = (round(acc['peak_hand_normal_n'], 5), None)
                        channels['peak_net_force_norm_n'] = (round(acc['peak_net_force_norm_n'], 5), None)
                        channels['peak_net_torque_norm_nm'] = (round(acc['peak_net_torque_norm_nm'], 6), None)

                        src_summary: dict[str, dict[str, Any]] = {}
                        dom_src = None
                        dom_tau = -1.0
                        for src, sacc in sorted(acc['sources'].items()):
                            cs = int(sacc['contact_steps'])
                            mean_f = sacc['sum_force_world'] / float(max(1, cs))
                            mean_t = sacc['sum_torque_world'] / float(max(1, cs))
                            src_summary[src] = {
                                'contact_steps': cs,
                                'active_fraction': round(cs / float(n_s), 4),
                                'peak_normal_force_n': round(float(sacc['peak_normal_n']), 5),
                                'mean_normal_force_n': round(float(sacc['sum_normal_n'] / float(max(1, cs))), 5),
                                'peak_force_norm_n': round(float(sacc['peak_force_norm_n']), 5),
                                'mean_force_world_n': [round(float(v), 5) for v in mean_f],
                                'peak_torque_norm_nm': round(float(sacc['peak_torque_norm_nm']), 6),
                                'mean_torque_world_nm': [round(float(v), 6) for v in mean_t],
                                'peak_torque_world_nm': [round(float(v), 6) for v in sacc['peak_torque_world']],
                                'peak_lever_torque_world_nm': [round(float(v), 6) for v in sacc['peak_lever_torque_world']],
                                'peak_couple_torque_world_nm': [round(float(v), 6) for v in sacc['peak_couple_torque_world']],
                                'peak_torque_time_s': round(float(sacc['peak_torque_time_s']), 6),
                            }
                            if sacc['peak_torque_norm_nm'] > dom_tau:
                                dom_tau = sacc['peak_torque_norm_nm']
                                dom_src = src
                        channels['contact_wrenches_by_source'] = (src_summary, None)
                        channels['dominant_torque_source'] = (
                            (dom_src, None) if dom_src is not None else (None, 'no_active_contacts')
                        )
                        if acc['peak_torque_time_s'] is not None:
                            channels['peak_torque_time_s'] = (round(float(acc['peak_torque_time_s']), 6), None)
                        if acc['end_wrench'] is not None:
                            channels['end_wrench'] = (acc['end_wrench'], None)
                    else:
                        for ch in (
                            'peak_support_normal_force_n', 'mean_support_normal_force_n',
                            'support_weight_ratio', 'peak_hand_normal_force_n',
                            'peak_net_force_norm_n', 'peak_net_torque_norm_nm',
                            'dominant_torque_source', 'contact_wrenches_by_source',
                        ):
                            channels[ch] = (None, 'measure_wrenches_disabled')

                entities_out[ent_n] = separate_measured_missing(channels)

            # Build top-level measured / missing view.
            if len(target_entities) == 1:
                primary_ent = target_entities[0]
                top_measured = dict(entities_out[primary_ent]['measured'])
                top_missing = dict(entities_out[primary_ent]['missing'])
            elif target_entities:
                top_measured = {ent_n: entities_out[ent_n]['measured'] for ent_n in target_entities}
                top_missing = {
                    f'{ent_n}:{k}': reason
                    for ent_n in target_entities
                    for k, reason in entities_out[ent_n]['missing'].items()
                }
            else:
                mm_empty = separate_measured_missing({'entities': (None, 'no_target_entities')})
                top_measured = mm_empty['measured']
                top_missing = mm_empty['missing']

            native_range = (
                [int(init_step), int(init_step + step_res['valid_prefix_steps'])]
                if init_step is not None
                else [0, int(step_res['valid_prefix_steps'])]
            )
            health_doc = {
                'status': step_res['status'],
                'valid_prefix_steps': int(step_res['valid_prefix_steps']),
                'attempted_steps': int(step_res['attempted_steps']),
                'valid_samples': int(step_res['valid_samples']),
                'failed_step': step_res['failed_step'],
                'warnings_triggered': dict(step_res['warnings_triggered']),
                'clock_drift_s': round(float(step_res['clock_drift_s']), 9) if math.isfinite(float(step_res['clock_drift_s'])) else None,
                'stripped_force_peak_n': round(float(step_res['stripped_force_peak_n']), 4) if math.isfinite(float(step_res['stripped_force_peak_n'])) else None,
            }
            evidence_binding = make_evidence_binding(
                state_ref=bound_state_ref,
                candidate_ref=candidate_ref,
                model_sha256=bound_model_sha256,
                init_state_sha256=init_state_sha256,
                init_source=init_source,
                native_dt=dt,
                native_step_range=native_range,
                warnings_count=sum(step_res['warnings_triggered'].values()),
                object_forces_stripped=True,
            )
            probe_init_origin, probe_evidence_limitations = _classify_init_state_provenance(
                init_source,
                last_rehearsal_meta=last_rehearsal_meta_map,
            )
            last_valid_t = float(expected_times_s[max(0, min(len(expected_times_s) - 1, step_res['valid_samples'] - 1))])
            return {
                'status': step_res['status'],
                'init_source': init_source,
                'init_state_origin': probe_init_origin,
                'evidence_limitations': probe_evidence_limitations,
                'init_step': init_step,
                'init_state_sha256': init_state_sha256,
                'entity': target_entities[0] if len(target_entities) == 1 else None,
                'target_entities': target_entities,
                'hands': selected_hands,
                't_start_s': round(float(expected_times_s[0]), 6),
                't_end_s': round(last_valid_t, 6),
                'duration_s': round(dur, 6),
                'torque_origin': torque_origin if isinstance(torque_origin, str) else 'custom',
                'applied_wrist_deltas': {
                    s: {
                        'pos': [round(float(v), 6) for v in dspec['pos']],
                        'rotvec': [round(float(v), 6) for v in dspec['rotvec']],
                        'frame': dspec['frame'],
                    }
                    for s, dspec in parsed_wrist_deltas.items()
                },
                'applied_joint_deltas': applied_joint_deltas_out,
                'measured': top_measured,
                'missing': top_missing,
                'entities': entities_out,
                'health': health_doc,
                'evidence_binding': evidence_binding,
                'steps_remaining': _window_remaining_steps(),
            }

        hand_summary_cache: list[dict[str, Any] | None] = [None]

        def _hand_model_summary() -> dict[str, Any]:
            if hand_summary_cache[0] is None:
                hand_summary_cache[0] = build_hand_model_summary_card(
                    mujoco,
                    np,
                    model,
                    hand_models_map,
                    hand_meta_map=hand_meta_map,
                )
            return copy.deepcopy(hand_summary_cache[0])

        self.help = _help
        self.hand_model_summary = _hand_model_summary
        self.set_frame = _set_frame
        self.geom_distance = _geom_distance
        self.region_distance = _region_distance
        self.jac_geom = _jac_geom
        self.contacts = _contacts
        self.grasp_wrench = _grasp_wrench
        self.solve_hand_ik = _solve_hand_ik
        self.solve_hand_window_ik = _solve_hand_window_ik
        self.rollout_window = _rollout_window
        self.rollout_candidates = _rollout_candidates
        self.run_physical_probe = _run_physical_probe
        self.step = _step
        self.render_closeup = _render_closeup
        if can_emit_candidate:
            self.emit_hand_candidate = _emit_hand_candidate
        if can_emit_obj_candidate:
            self.emit_object_candidate = _emit_object_candidate

        # Register ALL live bound methods on ctx so ctx.help() auto-generates exact signatures via inspect.signature.
        method_registry.update({
            'help': self.help,
            'hand_model_summary': self.hand_model_summary,
            'set_frame': self.set_frame,
            'geom_distance': self.geom_distance,
            'region_distance': self.region_distance,
            'jac_geom': self.jac_geom,
            'contacts': self.contacts,
            'grasp_wrench': self.grasp_wrench,
            'solve_hand_ik': self.solve_hand_ik,
            'solve_hand_window_ik': self.solve_hand_window_ik,
            'rollout_window': self.rollout_window,
            'rollout_candidates': self.rollout_candidates,
            'run_physical_probe': self.run_physical_probe,
            'step': self.step,
            'render_closeup': self.render_closeup,
        })
        if self.retained_controls is not None:
            self.sample_retained = _sample_at_frames
            method_registry['sample_retained'] = self.sample_retained
        if can_emit_candidate:
            method_registry['emit_hand_candidate'] = self.emit_hand_candidate
        if can_emit_obj_candidate:
            method_registry['emit_object_candidate'] = self.emit_object_candidate


def _load_trace_rows(trace_path: Path) -> list[dict]:
    opener = gzip.open if trace_path.suffix == '.gz' else open
    rows = []
    with opener(trace_path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= MAX_TRACE_ROWS:
                break
    return rows


def _worker_main(job_json_path: str) -> int:
    # Add repo root and import core/pass1 federated namespaces inside isolated (-I) child process.
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import core  # noqa: F401
    import pass1  # noqa: F401

    import mujoco
    import numpy as np
    # Pre-warm NumPy's lazy arrayprint formatter before executing user code with restricted __import__.
    _ = str(np.zeros(1, dtype=np.float64))
    _ = repr(np.zeros(1, dtype=np.float64))

    job_path = Path(job_json_path).resolve(strict=True)
    job = json.loads(job_path.read_text(encoding='utf-8'))
    result_path = Path(job['result_path'])
    code = job['code']
    max_output_bytes = int(job['max_output_bytes'])
    max_sim_steps = int(job['max_sim_steps'])
    closeup_dir = Path(job['closeup_dir'])
    allow_candidate_emit = bool(job.get('allow_candidate_emit', False))
    candidate_emit_path = Path(job['candidate_emit_path']) if job.get('candidate_emit_path') else None
    max_emitted_candidates = min(max(int(job.get('max_emitted_candidates', 1)), 1), MAX_EMITTED_CANDIDATES)
    can_emit_object_candidate = bool(job.get('can_emit_object_candidate', False))
    object_emit_dir = Path(job['object_emit_dir']) if job.get('object_emit_dir') else None
    max_emitted_object_candidates = min(
        max(int(job.get('max_emitted_object_candidates', MAX_EMITTED_OBJECT_CANDIDATES)), 1),
        MAX_EMITTED_OBJECT_CANDIDATES,
    )

    runtime_state = {
        'steps_used': 0,
        'closeup_path': None,
        'emitted_candidate': None,
        'emitted_candidates': [],
        'emitted_object_candidates': [],
        'accessed_skills': [],
    }
    writer = _BoundedWriter(max_output_bytes)
    status = 'ok'
    error_text = None

    try:
        # Defense-in-depth AST validation inside child process.
        tree = validate_probe_code(code)

        model_path = Path(job['model_path'])
        if model_path.suffix.lower() == '.mjb':
            model = mujoco.MjModel.from_binary_path(str(model_path))
        else:
            model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)

        payload_arrays = {}
        payload_npz = job.get('payload_npz')
        if payload_npz and Path(payload_npz).is_file():
            with np.load(payload_npz, allow_pickle=False) as archive:
                payload_arrays = {k: np.array(archive[k]) for k in archive.files}

        if 'integration_state' in payload_arrays:
            state_arr = np.asarray(payload_arrays['integration_state'], dtype=np.float64)
            mujoco.mj_resetData(model, data)
            mujoco.mj_setState(model, data, state_arr, mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(model, data)
            mujoco.mj_setState(model, data, state_arr, mujoco.mjtState.mjSTATE_INTEGRATION)
        else:
            mujoco.mj_forward(model, data)

        source_times_s = payload_arrays.get('source_times_s')
        raw_poses = {
            name: payload_arrays[key]
            for name, key in (job.get('raw_pose_keys') or {}).items()
            if key in payload_arrays
        }
        authored_poses = {
            name: payload_arrays[key]
            for name, key in (job.get('authored_pose_keys') or {}).items()
            if key in payload_arrays
        }
        hand_wrists = {
            side: payload_arrays[key]
            for side, key in (job.get('hand_wrist_keys') or {}).items()
            if key in payload_arrays
        }
        hand_q = {
            side: payload_arrays[key]
            for side, key in (job.get('hand_q_keys') or {}).items()
            if key in payload_arrays
        }
        original_unedited_hand_wrists = {
            side: payload_arrays[key]
            for side, key in (job.get('original_unedited_hand_wrist_keys') or {}).items()
            if key in payload_arrays
        }
        original_unedited_hand_q = {
            side: payload_arrays[key]
            for side, key in (job.get('original_unedited_hand_q_keys') or {}).items()
            if key in payload_arrays
        }
        video_hand_wrists = {
            side: payload_arrays[key]
            for side, key in (job.get('video_hand_wrist_keys') or {}).items()
            if key in payload_arrays
        }
        video_hand_q = {
            side: payload_arrays[key]
            for side, key in (job.get('video_hand_q_keys') or {}).items()
            if key in payload_arrays
        }
        hand_confidence = {
            side: payload_arrays[key]
            for side, key in (job.get('hand_confidence_keys') or {}).items()
            if key in payload_arrays
        }

        reference = None
        ref_meta = job.get('reference_meta')
        if isinstance(ref_meta, dict):
            reference = {}
            if 't_key' in ref_meta and ref_meta['t_key'] in payload_arrays:
                reference['t'] = payload_arrays[ref_meta['t_key']]
            if 'q_nominal_key' in ref_meta and ref_meta['q_nominal_key'] in payload_arrays:
                reference['q_nominal'] = payload_arrays[ref_meta['q_nominal_key']]
            obj_poses = {
                name: payload_arrays[key]
                for name, key in (ref_meta.get('object_pose_keys') or {}).items()
                if key in payload_arrays
            }
            if obj_poses:
                reference['object_poses'] = obj_poses

        last_rehearsal = None
        if job.get('last_rehearsal_keys'):
            last_rehearsal = {
                name: payload_arrays[key]
                for name, key in job['last_rehearsal_keys'].items()
                if key in payload_arrays
            }
        elif job.get('last_rehearsal_path') and Path(job['last_rehearsal_path']).is_file():
            with np.load(job['last_rehearsal_path'], allow_pickle=False) as reh:
                last_rehearsal = {k: np.array(reh[k]) for k in reh.files}

        trace = job.get('trace_rows')
        if trace is None and job.get('trace_path') and Path(job['trace_path']).is_file():
            trace = _load_trace_rows(Path(job['trace_path']))

        compiled_candidates = {}
        for cref, cmeta in (job.get('compiled_candidates_meta') or {}).items():
            if not isinstance(cmeta, dict):
                continue
            cw = {
                side: payload_arrays[key]
                for side, key in (cmeta.get('hand_wrist_keys') or {}).items()
                if key in payload_arrays
            }
            cq = {
                side: payload_arrays[key]
                for side, key in (cmeta.get('hand_q_keys') or {}).items()
                if key in payload_arrays
            }
            compiled_candidates[str(cref)] = {
                'candidate_ref': str(cmeta.get('candidate_ref') or cref),
                'label': str(cmeta.get('label') or cref),
                'hand': cmeta.get('hand'),
                'frames': cmeta.get('frames'),
                'blend_frames': int(cmeta.get('blend_frames') or 0),
                'base_state_ref': cmeta.get('base_state_ref'),
                'modified_hands': list(cmeta.get('modified_hands') or ()),
                'modified_frames': cmeta.get('modified_frames'),
                'hand_wrists': cw,
                'hand_q': cq,
            }

        entity_vertices_loaded = {
            ent: payload_arrays[key]
            for ent, key in (job.get('entity_vertices_keys') or {}).items()
            if key in payload_arrays
        }

        real_checkpoint_state = None
        rc_meta = job.get('real_checkpoint_state_meta')
        if isinstance(rc_meta, dict):
            real_checkpoint_state = dict(rc_meta.get('fields') or {})
            for field_name, arr_key in (rc_meta.get('array_keys') or {}).items():
                if arr_key in payload_arrays:
                    real_checkpoint_state[field_name] = payload_arrays[arr_key]

        def _skill_sandbox_factory() -> dict:
            g = {
                '__builtins__': _make_safe_builtins(writer),
                'np': np,
                'mujoco': mujoco,
                'math': math,
                'json': json,
            }
            try:
                from scipy.spatial.transform import Rotation as _Rotation
                g['Rotation'] = _Rotation
            except Exception:
                pass
            return g

        ctx = SceneProbeContext(
            model=model,
            data=data,
            entities=job.get('entities') or [],
            hands=job.get('hands') or [],
            source_frames=job.get('source_frames') or [],
            source_times_s=source_times_s,
            raw_poses=raw_poses,
            authored_poses=authored_poses,
            semantic_spec=job.get('semantic_spec'),
            last_rehearsal=last_rehearsal,
            last_rehearsal_meta=job.get('last_rehearsal_meta'),
            coupling_policy=job.get('coupling_policy'),
            compiled_candidates=compiled_candidates or None,
            reference=reference,
            trace=trace,
            audit=job.get('audit'),
            entity_bodies=job.get('entity_bodies') or {},
            hand_meta=job.get('hand_meta') or {},
            hand_regions=job.get('hand_regions'),
            hand_wrists=hand_wrists,
            hand_q=hand_q,
            original_unedited_hand_wrists=original_unedited_hand_wrists or None,
            original_unedited_hand_q=original_unedited_hand_q or None,
            video_hand_wrists=video_hand_wrists,
            video_hand_q=video_hand_q,
            hand_confidence=hand_confidence,
            adjacent_hand_body_pairs=job.get('adjacent_hand_body_pairs'),
            entity_vertices=entity_vertices_loaded or None,
            max_sim_steps=max_sim_steps,
            closeup_dir=closeup_dir,
            runtime_state=runtime_state,
            allow_candidate_emit=allow_candidate_emit,
            candidate_emit_path=candidate_emit_path,
            max_emitted_candidates=max_emitted_candidates,
            can_emit_object_candidate=can_emit_object_candidate,
            object_emit_dir=object_emit_dir,
            max_emitted_object_candidates=max_emitted_object_candidates,
            state_ref=job.get('state_ref'),
            model_sha256=job.get('model_sha256'),
            skill_library_root=job.get('skill_library_root'),
            skill_library_subdir=job.get('skill_library_subdir') or 'pass1_skills',
            exclude_video_id=job.get('exclude_video_id'),
            skill_sandbox_globals_factory=_skill_sandbox_factory,
            real_checkpoint_state=real_checkpoint_state,
        )

        compiled = _builtins.compile(tree, '<readonly_probe>', 'exec')
        namespace = {
            '__builtins__': _make_safe_builtins(writer),
            '__name__': '__probe__',
            'ctx': ctx,
            'np': np,
            'mujoco': mujoco,
            'math': math,
            'json': json,
        }

        prev_stdout = sys.stdout
        sys.stdout = writer
        try:
            _builtins.exec(compiled, namespace)
        finally:
            sys.stdout = prev_stdout
    except Exception as exc:
        status = 'error'
        error_text = f'{type(exc).__name__}: {exc}'
        if isinstance(exc, NameError) and exc.name in ('dir', 'hasattr'):
            error_text += ' | Use ctx.help("members") for public names and ctx.help("name") for details.'

    stdout_text, truncated = writer.finalize()
    payload = {
        'status': status,
        'stdout': stdout_text,
        'truncated': truncated,
        'stdout_truncated': truncated,
        'steps_used': int(runtime_state['steps_used']),
        'closeup_path': runtime_state['closeup_path'],
        'emitted_candidate': runtime_state.get('emitted_candidate'),
        'emitted_candidates': runtime_state.get('emitted_candidates') or [],
        'emitted_object_candidates': runtime_state.get('emitted_object_candidates') or [],
        'accessed_skills': list(runtime_state.get('accessed_skills') or ()),
        'error': error_text,
    }
    tmp_result = result_path.with_suffix('.tmp')
    tmp_result.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp_result, result_path)
    return 0


def run_readonly_probe(
    code: str,
    *,
    model=None,
    data=None,
    model_path: str | Path | None = None,
    integration_state=None,
    entities: list[str] | None = None,
    hands: list[str] | None = None,
    entity_bodies: dict[str, str] | None = None,
    hand_meta: dict[str, dict] | None = None,
    hand_regions: dict[str, dict] | None = None,
    source_frames: list[int] | None = None,
    source_times_s=None,
    raw_poses: dict | None = None,
    authored_poses: dict | None = None,
    hand_wrists: dict | None = None,
    hand_q: dict | None = None,
    original_unedited_hand_wrists: dict | None = None,
    original_unedited_hand_q: dict | None = None,
    video_hand_wrists: dict | None = None,
    video_hand_q: dict | None = None,
    hand_confidence: dict | None = None,
    adjacent_hand_body_pairs: list | None = None,
    entity_vertices: dict | None = None,
    semantic_spec: dict | None = None,
    coupling_policy: dict | None = None,
    compiled_candidates: dict | None = None,
    last_rehearsal_path: str | Path | None = None,
    last_rehearsal_arrays: dict | None = None,
    last_rehearsal_meta: dict | None = None,
    reference: dict | None = None,
    trace_path: str | Path | None = None,
    trace_rows: list | None = None,
    audit: dict | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_sim_steps: int = DEFAULT_MAX_SIM_STEPS,
    allow_candidate_emit: bool = False,
    max_emitted_candidates: int = 1,
    can_emit_object_candidate: bool = False,
    max_emitted_object_candidates: int = MAX_EMITTED_OBJECT_CANDIDATES,
    python_executable: str | None = None,
    state_ref: str | None = None,
    model_sha256: str | None = None,
    skill_library_root: str | Path | None = None,
    skill_library_subdir: str = 'pass1_skills',
    exclude_video_id: str | None = None,
    real_checkpoint_state: dict | None = None,
) -> dict:
    """Validate and run a read-only Python probe in an isolated child subprocess."""
    import numpy as np

    started = time.monotonic()

    def _error_result(message: str, *, stdout: str = '', truncated: bool = False, steps_used: int = 0) -> dict:
        return {
            'status': 'error',
            'evidence_kind': 'read_only_query',
            'prediction_only': True,
            'execution_head_mutated': False,
            'stdout': stdout,
            'truncated': bool(truncated),
            'stdout_truncated': bool(truncated),
            'elapsed_s': round(time.monotonic() - started, 4),
            'steps_used': int(steps_used),
            'image_png_bytes': None,
            'accessed_skills': [],
            'error': message,
        }

    try:
        validate_probe_code(code)
    except ValueError as exc:
        return _error_result(str(exc))

    if model_path is None and model is None:
        return _error_result('Probe requires either model or model_path')

    eff_timeout = min(max(float(timeout_s), 0.1), MAX_TIMEOUT_S)
    eff_max_bytes = min(max(int(max_output_bytes), 256), MAX_OUTPUT_BYTES_CAP)
    eff_max_steps = min(max(int(max_sim_steps), 0), MAX_SIM_STEPS_CAP)
    eff_max_emits = min(max(int(max_emitted_candidates), 1), MAX_EMITTED_CANDIDATES)
    eff_max_obj_emits = min(max(int(max_emitted_object_candidates), 1), MAX_EMITTED_OBJECT_CANDIDATES)
    py_exe = str(python_executable or sys.executable)

    with tempfile.TemporaryDirectory(prefix='readonly_probe_') as tmp_root:
        tmp_path = Path(tmp_root)
        job_dir = tmp_path / 'job'
        scratch_dir = tmp_path / 'scratch'
        closeup_dir = job_dir / 'closeup'
        job_dir.mkdir(parents=True, exist_ok=True)
        scratch_dir.mkdir(parents=True, exist_ok=True)

        resolved_model_path: str
        if model_path is not None:
            resolved_model_path = str(Path(model_path).resolve(strict=True))
        else:
            if __package__:
                from .model import save_compiled_model_checked
            else:
                from library.model import save_compiled_model_checked
            mjb_path = job_dir / 'model.mjb'
            save_compiled_model_checked(model, mjb_path)
            resolved_model_path = str(mjb_path)

        arrays_to_save: dict[str, np.ndarray] = {}
        if integration_state is not None:
            arrays_to_save['integration_state'] = np.asarray(integration_state, dtype=np.float64)
        elif model is not None and data is not None:
            import mujoco
            state_buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION), dtype=np.float64)
            mujoco.mj_getState(model, data, state_buf, mujoco.mjtState.mjSTATE_INTEGRATION)
            arrays_to_save['integration_state'] = state_buf

        if source_times_s is not None:
            arrays_to_save['source_times_s'] = np.asarray(source_times_s, dtype=np.float64)

        raw_pose_keys = {}
        for idx, (ent, arr) in enumerate((raw_poses or {}).items()):
            key = f'raw_pose_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            raw_pose_keys[str(ent)] = key

        authored_pose_keys = {}
        for idx, (ent, arr) in enumerate((authored_poses or {}).items()):
            key = f'authored_pose_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            authored_pose_keys[str(ent)] = key

        hand_wrist_keys = {}
        for idx, (side, arr) in enumerate((hand_wrists or {}).items()):
            key = f'hand_wrist_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            hand_wrist_keys[str(side)] = key

        hand_q_keys = {}
        for idx, (side, arr) in enumerate((hand_q or {}).items()):
            key = f'hand_q_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            hand_q_keys[str(side)] = key

        original_unedited_hand_wrist_keys = {}
        for idx, (side, arr) in enumerate((original_unedited_hand_wrists or {}).items()):
            if arr is None:
                continue
            key = f'orig_hand_wrist_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            original_unedited_hand_wrist_keys[str(side)] = key

        original_unedited_hand_q_keys = {}
        for idx, (side, arr) in enumerate((original_unedited_hand_q or {}).items()):
            if arr is None:
                continue
            key = f'orig_hand_q_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            original_unedited_hand_q_keys[str(side)] = key

        video_hand_wrist_keys = {}
        for idx, (side, arr) in enumerate((video_hand_wrists or {}).items()):
            key = f'video_hand_wrist_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            video_hand_wrist_keys[str(side)] = key

        video_hand_q_keys = {}
        for idx, (side, arr) in enumerate((video_hand_q or {}).items()):
            key = f'video_hand_q_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            video_hand_q_keys[str(side)] = key

        hand_confidence_keys = {}
        for idx, (side, arr) in enumerate((hand_confidence or {}).items()):
            key = f'hand_conf_{idx}'
            arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
            hand_confidence_keys[str(side)] = key

        reference_meta = None
        if isinstance(reference, dict):
            reference_meta = {}
            if 't' in reference and reference['t'] is not None:
                arrays_to_save['ref_t'] = np.asarray(reference['t'], dtype=np.float64)
                reference_meta['t_key'] = 'ref_t'
            if 'q_nominal' in reference and reference['q_nominal'] is not None:
                arrays_to_save['ref_q_nominal'] = np.asarray(reference['q_nominal'], dtype=np.float64)
                reference_meta['q_nominal_key'] = 'ref_q_nominal'
            if isinstance(reference.get('object_poses'), dict):
                obj_keys = {}
                for idx, (ent, arr) in enumerate(reference['object_poses'].items()):
                    key = f'ref_obj_pose_{idx}'
                    arrays_to_save[key] = np.asarray(arr, dtype=np.float64)
                    obj_keys[str(ent)] = key
                reference_meta['object_pose_keys'] = obj_keys

        last_rehearsal_keys = {}
        if isinstance(last_rehearsal_arrays, dict):
            for idx, (k, arr) in enumerate(last_rehearsal_arrays.items()):
                try:
                    np_arr = np.asarray(arr)
                except Exception:
                    continue
                if np_arr.dtype == object:
                    continue
                key = f'reh_{idx}'
                arrays_to_save[key] = np_arr
                last_rehearsal_keys[str(k)] = key

        compiled_candidates_meta = {}
        if isinstance(compiled_candidates, dict):
            for c_idx, (cref, crow) in enumerate(compiled_candidates.items()):
                if not isinstance(crow, dict):
                    continue
                cw_keys = {}
                for s_idx, (side, arr) in enumerate((crow.get('hand_wrists') or {}).items()):
                    k = f'cc_{c_idx}_w_{s_idx}'
                    arrays_to_save[k] = np.asarray(arr, dtype=np.float64)
                    cw_keys[str(side)] = k
                cq_keys = {}
                for s_idx, (side, arr) in enumerate((crow.get('hand_q') or {}).items()):
                    k = f'cc_{c_idx}_q_{s_idx}'
                    arrays_to_save[k] = np.asarray(arr, dtype=np.float64)
                    cq_keys[str(side)] = k
                compiled_candidates_meta[str(cref)] = {
                    'candidate_ref': str(crow.get('candidate_ref') or cref),
                    'label': str(crow.get('label') or cref),
                    'hand': crow.get('hand'),
                    'frames': list(crow['frames']) if isinstance(crow.get('frames'), (list, tuple)) else None,
                    'blend_frames': int(crow.get('blend_frames') or 0),
                    'base_state_ref': crow.get('base_state_ref'),
                    'modified_hands': list(crow.get('modified_hands') or ()),
                    'modified_frames': (
                        list(crow['modified_frames'])
                        if isinstance(crow.get('modified_frames'), (list, tuple)) and len(crow['modified_frames']) == 2
                        else None
                    ),
                    'hand_wrist_keys': cw_keys,
                    'hand_q_keys': cq_keys,
                }

        entity_vertices_keys = {}
        if isinstance(entity_vertices, dict):
            for idx, (ent, verts) in enumerate(entity_vertices.items()):
                if verts is None:
                    continue
                v_arr = np.asarray(verts, dtype=np.float64)
                if v_arr.ndim == 2 and v_arr.shape[1] == 3 and len(v_arr) > 0:
                    key = f'ent_verts_{idx}'
                    arrays_to_save[key] = v_arr
                    entity_vertices_keys[str(ent)] = key

        real_checkpoint_state_meta = None
        if isinstance(real_checkpoint_state, dict):
            rc_array_keys = {}
            rc_fields = {}
            _rc_arr_fields = (
                'integration_state', 'formal_reset_integration_state',
                'qpos',
                'qvel',
                'act',
                'qacc_warmstart',
                'ctrl',
                'prev_ctrl',
                'mocap_pos',
                'mocap_quat',
            )
            for k, v in real_checkpoint_state.items():
                if (k in _rc_arr_fields and v is not None) or (
                        k.startswith(('previous_', 'retained_')) and isinstance(v, np.ndarray)):
                    arr_key = f'real_ckpt_{k}'
                    arrays_to_save[arr_key] = np.asarray(v, dtype=np.float64)
                    rc_array_keys[k] = arr_key
                elif k not in _rc_arr_fields:
                    rc_fields[k] = v
            real_checkpoint_state_meta = {
                'fields': rc_fields,
                'array_keys': rc_array_keys,
            }

        payload_npz_path = None
        if arrays_to_save:
            payload_npz_path = str(job_dir / 'payload.npz')
            np.savez(payload_npz_path, **arrays_to_save)

        result_path = job_dir / 'result.json'
        candidate_emit_path = (job_dir / 'candidate_emit.npz') if allow_candidate_emit else None
        object_emit_dir = job_dir if can_emit_object_candidate else None
        job_doc = {
            'code': code,
            'model_path': resolved_model_path,
            'payload_npz': payload_npz_path,
            'result_path': str(result_path),
            'closeup_dir': str(closeup_dir),
            'allow_candidate_emit': bool(allow_candidate_emit),
            'candidate_emit_path': str(candidate_emit_path) if candidate_emit_path is not None else None,
            'max_emitted_candidates': eff_max_emits,
            'can_emit_object_candidate': bool(can_emit_object_candidate),
            'object_emit_dir': str(object_emit_dir) if object_emit_dir is not None else None,
            'max_emitted_object_candidates': eff_max_obj_emits,
            'max_output_bytes': eff_max_bytes,
            'max_sim_steps': eff_max_steps,
            'entities': list(entities or ()),
            'hands': list(hands or ()),
            'entity_bodies': dict(entity_bodies or {}),
            'hand_meta': dict(hand_meta or {}),
            'hand_regions': hand_regions,
            'source_frames': [int(f) for f in (source_frames or ())],
            'raw_pose_keys': raw_pose_keys,
            'authored_pose_keys': authored_pose_keys,
            'hand_wrist_keys': hand_wrist_keys,
            'hand_q_keys': hand_q_keys,
            'original_unedited_hand_wrist_keys': original_unedited_hand_wrist_keys,
            'original_unedited_hand_q_keys': original_unedited_hand_q_keys,
            'video_hand_wrist_keys': video_hand_wrist_keys,
            'video_hand_q_keys': video_hand_q_keys,
            'hand_confidence_keys': hand_confidence_keys,
            'adjacent_hand_body_pairs': [list(map(int, p)) for p in (adjacent_hand_body_pairs or ())],
            'entity_vertices_keys': entity_vertices_keys or None,
            'semantic_spec': semantic_spec,
            'coupling_policy': coupling_policy,
            'compiled_candidates_meta': compiled_candidates_meta or None,
            'last_rehearsal_path': str(Path(last_rehearsal_path).resolve()) if last_rehearsal_path else None,
            'last_rehearsal_keys': last_rehearsal_keys or None,
            'last_rehearsal_meta': dict(last_rehearsal_meta) if isinstance(last_rehearsal_meta, dict) else None,
            'reference_meta': reference_meta,
            'trace_path': str(Path(trace_path).resolve()) if trace_path else None,
            'trace_rows': trace_rows,
            'audit': audit,
            'state_ref': str(state_ref) if state_ref is not None else None,
            'model_sha256': str(model_sha256) if model_sha256 is not None else None,
            'skill_library_root': str(Path(skill_library_root).resolve()) if skill_library_root is not None else None,
            'skill_library_subdir': str(skill_library_subdir) if skill_library_subdir else 'pass1_skills',
            'exclude_video_id': str(exclude_video_id) if exclude_video_id is not None else None,
            'real_checkpoint_state_meta': real_checkpoint_state_meta,
        }
        job_json_path = job_dir / 'job.json'
        job_json_path.write_text(json.dumps(job_doc, ensure_ascii=False), encoding='utf-8')

        child_env = {
            'HOME': str(scratch_dir),
            'TMPDIR': str(scratch_dir),
            'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
            'PYTHONDONTWRITEBYTECODE': '1',
        }
        for key in _ENV_PASSTHROUGH:
            if key in os.environ:
                child_env[key] = os.environ[key]

        proc = subprocess.Popen(
            [py_exe, '-B', '-I', str(Path(__file__).resolve()), '--worker', str(job_json_path)],
            cwd=str(scratch_dir),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _, stderr_bytes = proc.communicate(timeout=eff_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            return _error_result(f'Probe timed out after {eff_timeout:.2f}s (subprocess killed)')

        if not result_path.is_file():
            stderr_tail = (stderr_bytes or b'').decode('utf-8', errors='replace').strip()[-800:]
            return _error_result(
                f'Probe subprocess exited with code {proc.returncode}'
                + (f': {stderr_tail}' if stderr_tail else '')
            )

        res = json.loads(result_path.read_text(encoding='utf-8'))
        stdout_text, clipped_here = _truncate_utf8(str(res.get('stdout', '')), eff_max_bytes)
        truncated = bool(clipped_here or res.get('truncated', False) or res.get('stdout_truncated', False))
        if truncated:
            marker = f'\n...[stdout truncated at {eff_max_bytes} bytes]...'
            marker_bytes = len(marker.encode('utf-8'))
            if eff_max_bytes > marker_bytes:
                prefix, _ = _truncate_utf8(stdout_text, eff_max_bytes - marker_bytes)
                stdout_text = prefix + marker

        image_png_bytes = None
        closeup_path_str = res.get('closeup_path')
        if isinstance(closeup_path_str, str) and closeup_path_str:
            cpath = Path(closeup_path_str).resolve()
            if cpath.is_file() and cpath.is_relative_to(closeup_dir.resolve()):
                image_png_bytes = cpath.read_bytes()

        emitted_candidates = []
        raw_emits = res.get('emitted_candidates')
        if not isinstance(raw_emits, list) or not raw_emits:
            raw_single = res.get('emitted_candidate')
            raw_emits = [raw_single] if isinstance(raw_single, dict) else []
        if allow_candidate_emit and raw_emits and candidate_emit_path is not None:
            job_dir_resolved = job_dir.resolve()
            for raw_emit in raw_emits[:eff_max_emits]:
                if not isinstance(raw_emit, dict):
                    continue
                epath_str = raw_emit.get('npz_path') or str(candidate_emit_path)
                epath = Path(epath_str).resolve()
                if epath.is_file() and epath.is_relative_to(job_dir_resolved):
                    with np.load(epath, allow_pickle=False) as earc:
                        emitted_arrays = {k: np.array(earc[k]) for k in earc.files}
                    cand_entry = {k: v for k, v in raw_emit.items() if k != 'npz_path'}
                    cand_entry['arrays'] = emitted_arrays
                    emitted_candidates.append(cand_entry)
        emitted_candidate = emitted_candidates[0] if emitted_candidates else None

        emitted_object_candidates = []
        raw_obj_emits = res.get('emitted_object_candidates')
        if can_emit_object_candidate and isinstance(raw_obj_emits, list) and raw_obj_emits:
            job_dir_resolved = job_dir.resolve()
            for raw_emit in raw_obj_emits[:eff_max_obj_emits]:
                if not isinstance(raw_emit, dict):
                    continue
                epath_str = raw_emit.get('npz_path')
                if not epath_str:
                    continue
                epath = Path(epath_str).resolve()
                if epath.is_file() and epath.is_relative_to(job_dir_resolved):
                    with np.load(epath, allow_pickle=False) as earc:
                        poses_se3 = np.array(earc['poses_se3'])
                    cand_entry = {k: v for k, v in raw_emit.items() if k != 'npz_path'}
                    cand_entry['poses_se3'] = poses_se3
                    emitted_object_candidates.append(cand_entry)

        out_res = {
            'status': 'ok' if res.get('status') == 'ok' else 'error',
            'evidence_kind': 'read_only_query',
            'prediction_only': True,
            'execution_head_mutated': False,
            'stdout': stdout_text,
            'truncated': truncated,
            'stdout_truncated': truncated,
            'elapsed_s': round(time.monotonic() - started, 4),
            'steps_used': int(res.get('steps_used', 0)),
            'image_png_bytes': image_png_bytes,
            'accessed_skills': list(res.get('accessed_skills') or ()),
            'error': res.get('error'),
        }
        if allow_candidate_emit:
            out_res['emitted_candidate'] = emitted_candidate
            out_res['emitted_candidates'] = emitted_candidates
        if can_emit_object_candidate:
            out_res['emitted_object_candidates'] = emitted_object_candidates
        return out_res


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        sys.exit(_worker_main(sys.argv[2]))
    sys.stderr.write('Usage: readonly_probe.py --worker <job.json>\n')
    sys.exit(2)
