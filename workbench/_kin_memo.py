"""Pluggable, instance-scoped, exact-float64 LRU memoization for deterministic ``ctx.kin`` solvers.

Design invariants (strictly red-line compliant):
- **Zero global state**: every ``KinMemoCache`` instance belongs to one ``KinematicsWorkbenchAPI``
  (matching ``_hull_cache`` lifetime) and is discarded automatically when ``WorkbenchContext`` ends.
- **Exact content-addressed keys**: IEEE-754 float64 little-endian byte serialization with explicit
  type tags (``None`` / ``bool`` / ``int`` / ``float`` / ``str`` / ``ndarray`` / sequences / mappings)
  and ``-0.0 -> +0.0`` sign normalization; zero rounding or fuzzy hashing.
- **Live ``MjModel`` fingerprinting**: every lookup hashes compiled model geometry, kinematics,
  masses, friction, pairs, sites, meshes, actuators, and gravity so in-place model mutations never
  produce stale cache hits.
- **Deep-copy mutation isolation**: cached snapshots freeze all NumPy arrays read-only, and every
  cache hit returns a freshly allocated mutable deep copy so caller edits can never poison the cache.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import hashlib
import math
import struct
from typing import Any

import mujoco
import numpy as np

# Default bounded LRU capacity per KinematicsWorkbenchAPI instance (~128 solved keyframes / force
# balance results occupies <2 MB RAM while covering multi-turn sweeps without unbounded growth).
DEFAULT_KIN_MEMO_MAX_ENTRIES: int = 128

_PACK_I64 = struct.Struct('<q').pack
_PACK_F64 = struct.Struct('<d').pack


def _update_array(h: Any, arr: np.ndarray) -> None:
    """Feed exact array dtype, shape, and contiguous little-endian bytes into hasher ``h``."""
    a = np.asarray(arr)
    if a.dtype.kind == 'f':
        # Normalize IEEE-754 negative zero (-0.0 -> +0.0) without altering any non-zero bit pattern
        # or NaN payloads; always serialize as exact little-endian float64.
        a64 = np.ascontiguousarray(a, dtype='<f8')
        if bool(np.any(a64 == 0.0)):
            a64 = a64.copy()
            a64[a64 == 0.0] = 0.0
        raw_bytes = a64.tobytes()
        dtype_tag = b'<f8'
    elif a.dtype.kind == 'b':
        a_b = np.ascontiguousarray(a, dtype=np.uint8)
        raw_bytes = a_b.tobytes()
        dtype_tag = b'bool'
    elif a.dtype.kind == 'i':
        a_i = np.ascontiguousarray(a, dtype='<i8')
        raw_bytes = a_i.tobytes()
        dtype_tag = b'<i8'
    elif a.dtype.kind == 'u':
        a_u = np.ascontiguousarray(a, dtype='<u8')
        raw_bytes = a_u.tobytes()
        dtype_tag = b'<u8'
    else:
        raise TypeError(f'Unsupported ndarray dtype for canonical digest: {a.dtype!r}')
    h.update(b'A')
    h.update(_PACK_I64(len(dtype_tag)))
    h.update(dtype_tag)
    h.update(_PACK_I64(a.ndim))
    for dim in a.shape:
        h.update(_PACK_I64(int(dim)))
    h.update(_PACK_I64(len(raw_bytes)))
    h.update(raw_bytes)


def _update_canonical(h: Any, val: Any) -> None:
    """Recursively hash ``val`` with strict type tags and length prefixes (collision-free)."""
    if val is None:
        h.update(b'N')
        return
    if isinstance(val, (bool, np.bool_)):
        h.update(b'B1' if bool(val) else b'B0')
        return
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        h.update(b'I')
        raw = str(iv).encode('ascii')
        h.update(_PACK_I64(len(raw)))
        h.update(raw)
        return
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if fv == 0.0:
            fv = 0.0
        elif math.isnan(fv):
            fv = math.nan
        h.update(b'F')
        h.update(_PACK_F64(fv))
        return
    if isinstance(val, str):
        raw = val.encode('utf-8')
        h.update(b'S')
        h.update(_PACK_I64(len(raw)))
        h.update(raw)
        return
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        h.update(b'Y')
        h.update(_PACK_I64(len(raw)))
        h.update(raw)
        return
    if isinstance(val, np.ndarray):
        _update_array(h, val)
        return
    if isinstance(val, Mapping):
        h.update(b'D')
        items = list(val.items())
        h.update(_PACK_I64(len(items)))
        # Sort by canonical key digest so dict key ordering is deterministic when passed as mapping.
        keyed = []
        for k, v in items:
            kh = hashlib.blake2b(digest_size=16)
            _update_canonical(kh, k)
            keyed.append((kh.digest(), k, v))
        keyed.sort(key=lambda item: item[0])
        for _kd, k, v in keyed:
            _update_canonical(h, k)
            _update_canonical(h, v)
        return
    if isinstance(val, (list, tuple)):
        h.update(b'L' if isinstance(val, list) else b'T')
        h.update(_PACK_I64(len(val)))
        for item in val:
            _update_canonical(h, item)
        return
    raise TypeError(f'Unsupported value type for canonical digest: {type(val).__name__}')


def canonical_digest(tag: str, *parts: Any) -> str:
    """Compute a deterministic 256-bit hex digest over ``(tag, *parts)`` with exact float64 bytes."""
    h = hashlib.blake2b(digest_size=32)
    _update_canonical(h, str(tag))
    h.update(_PACK_I64(len(parts)))
    for part in parts:
        _update_canonical(h, part)
    return h.hexdigest()


def compute_model_fingerprint(model: mujoco.MjModel) -> bytes:
    """Compute a live 256-bit fingerprint over all compiled ``MjModel`` kinematic/contact/actuator fields.

    Runs directly against live ``model`` buffers (never cached on ``id(model)``) so any in-place
    test or scene edit to ``geom_size``, ``geom_pos``, ``geom_friction``, ``actuator_ctrlrange``,
    ``actuator_forcerange``, ``body_mass``, ``mesh_vert``, ``opt.gravity``, etc. immediately changes
    the digest and prevents stale cache hits.
    """
    h = hashlib.blake2b(digest_size=32)
    dims = (
        int(model.nq),
        int(model.nv),
        int(model.nu),
        int(model.nbody),
        int(model.njnt),
        int(model.ngeom),
        int(model.nsite),
        int(model.nmesh),
        int(model.npair),
    )
    for d in dims:
        h.update(_PACK_I64(d))

    def _feed_raw(arr: Any) -> None:
        a = np.ascontiguousarray(arr)
        h.update(_PACK_I64(a.nbytes))
        h.update(memoryview(a).cast('B'))

    # Body kinematics & inertia
    for attr in (
        'body_parentid',
        'body_rootid',
        'body_weldid',
        'body_jntadr',
        'body_jntnum',
        'body_geomadr',
        'body_geomnum',
        'body_mocapid',
        'body_pos',
        'body_quat',
        'body_ipos',
        'body_iquat',
        'body_mass',
    ):
        _feed_raw(getattr(model, attr))

    # Joint kinematics & default configuration
    if int(model.njnt) > 0:
        for attr in (
            'jnt_type',
            'jnt_qposadr',
            'jnt_dofadr',
            'jnt_bodyid',
            'jnt_limited',
            'jnt_range',
            'jnt_pos',
            'jnt_axis',
        ):
            _feed_raw(getattr(model, attr))
    if int(model.nq) > 0:
        _feed_raw(model.qpos0)

    # Collision / surface geometry & contact friction
    if int(model.ngeom) > 0:
        for attr in (
            'geom_type',
            'geom_contype',
            'geom_conaffinity',
            'geom_bodyid',
            'geom_dataid',
            'geom_pos',
            'geom_quat',
            'geom_size',
            'geom_rbound',
            'geom_friction',
            'geom_priority',
            'geom_condim',
            'geom_solmix',
        ):
            _feed_raw(getattr(model, attr))

    # Explicit contact pairs (affect effective_pair_friction)
    if int(model.npair) > 0:
        for attr in ('pair_dim', 'pair_geom1', 'pair_geom2', 'pair_friction'):
            _feed_raw(getattr(model, attr))

    # Mesh vertices (affect mj_geomDistance, _mesh_witness, and _geom_min_world_z)
    if int(model.nmesh) > 0:
        for attr in ('mesh_vertadr', 'mesh_vertnum', 'mesh_vert'):
            _feed_raw(getattr(model, attr))

    # Sites (affect wrist compliance feedforward)
    if int(model.nsite) > 0:
        for attr in ('site_bodyid', 'site_pos', 'site_quat'):
            _feed_raw(getattr(model, attr))

    # Actuators (affect affine position-servo mapping, torque/ctrl clamping, wrist compliance)
    if int(model.nu) > 0:
        for attr in (
            'actuator_trntype',
            'actuator_dyntype',
            'actuator_gaintype',
            'actuator_biastype',
            'actuator_trnid',
            'actuator_ctrllimited',
            'actuator_forcelimited',
            'actuator_ctrlrange',
            'actuator_forcerange',
            'actuator_gainprm',
            'actuator_biasprm',
            'actuator_gear',
        ):
            _feed_raw(getattr(model, attr))

    _feed_raw(model.opt.gravity)
    return h.digest()


def _freeze_snapshot(val: Any) -> Any:
    """Deep-copy ``val`` into an immutable snapshot with read-only NumPy buffers."""
    if isinstance(val, np.ndarray):
        cp = val.copy()
        cp.flags.writeable = False
        return cp
    if isinstance(val, dict):
        return {k: _freeze_snapshot(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_freeze_snapshot(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_freeze_snapshot(x) for x in val)
    return val


def _thaw_mutable(val: Any) -> Any:
    """Materialize a fresh mutable deep copy from a frozen cache snapshot."""
    if isinstance(val, np.ndarray):
        return val.copy()
    if isinstance(val, dict):
        return {k: _thaw_mutable(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_thaw_mutable(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_thaw_mutable(x) for x in val)
    return val


def chains_signature_for_sides(
    chains: Sequence[Mapping[str, Any]],
    sides: Sequence[str],
) -> tuple[Any, ...]:
    """Build a compact canonical tuple capturing chain metadata for ``sides``."""
    want = {str(s) for s in sides}
    out: list[Any] = []
    for ch in chains:
        s = str(ch.get('side') or '')
        if s not in want:
            continue
        out.append((
            str(ch.get('chain_id') or ''),
            s,
            int(ch.get('root_body_id', -1)),
            int(ch.get('endpoint_body_id', -1)),
            tuple(int(g) for g in (ch.get('geom_ids') or ())),
            tuple(int(a) for a in (ch.get('actuator_ids') or ())),
            tuple(str(t) for t in (ch.get('region_tags') or ())),
        ))
    return tuple(out)


class KinMemoCache:
    """Instance-scoped bounded LRU cache with immutable storage and mutable deep-copy retrieval."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_KIN_MEMO_MAX_ENTRIES,
        enabled: bool = True,
    ) -> None:
        if isinstance(max_entries, (bool, np.bool_)) or not isinstance(max_entries, (int, np.integer)):
            raise ValueError(f'max_entries must be a non-negative integer, got {max_entries!r}')
        if int(max_entries) < 0:
            raise ValueError(f'max_entries must be >= 0, got {max_entries!r}')
        if not isinstance(enabled, (bool, np.bool_)):
            raise TypeError(f'enabled must be bool, got {type(enabled).__name__}')
        self.max_entries: int = int(max_entries)
        self.enabled: bool = bool(enabled)
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._puts: int = 0
        self._evictions: int = 0

    def get(self, key: str) -> Any | None:
        """Return a fresh mutable deep copy on cache hit, or ``None`` on miss / disabled."""
        if not self.enabled or self.max_entries <= 0:
            return None
        entry = self._store.get(key)
        if entry is None:
            self._misses += 1
            return None
        self._store.move_to_end(key)
        self._hits += 1
        return _thaw_mutable(entry)

    def put(self, key: str, value: Any) -> None:
        """Store an immutable read-only deep copy of ``value`` under ``key`` with LRU eviction."""
        if not self.enabled or self.max_entries <= 0:
            return
        frozen = _freeze_snapshot(value)
        if key in self._store:
            self._store[key] = frozen
            self._store.move_to_end(key)
        else:
            self._store[key] = frozen
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
                self._evictions += 1
        self._puts += 1

    def clear(self) -> None:
        """Clear all cached entries (preserving enabled/max_entries configuration)."""
        self._store.clear()

    def stats(self) -> dict[str, int | bool]:
        """Return audit counters for cache diagnostics and testing."""
        return {
            'enabled': bool(self.enabled),
            'max_entries': int(self.max_entries),
            'size': len(self._store),
            'hits': int(self._hits),
            'misses': int(self._misses),
            'puts': int(self._puts),
            'evictions': int(self._evictions),
        }


__all__ = [
    'DEFAULT_KIN_MEMO_MAX_ENTRIES',
    'KinMemoCache',
    'canonical_digest',
    'chains_signature_for_sides',
    'compute_model_fingerprint',
]
