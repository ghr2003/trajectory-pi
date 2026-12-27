"""White-box rigid-frame posture reset cost and contact-excluded free-chain blend.

Harvested from Research Lab V3.2 Wave 7 (``free_blend``, L2) and Wave 9
(``reset_cost_mm``, L3). Strictly embodiment-agnostic, read-only on ``ctx.data``,
zero arbitrary policy constants, and zero hidden physics stepping.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .candidate import Candidate, RolloutResult


def reset_cost_mm(
    delta_p: np.ndarray,
    delta_R: np.ndarray,
    ref_local: np.ndarray,
    world_mm: np.ndarray,
    decimals: int,
) -> np.ndarray:
    """Signed world error change for raw posture at executed base.

    For each sample, ``delta_p`` (m) and ``delta_R`` (world-from-local matrix)
    are execution minus reference. ``ref_local`` is ``(sample, chain, axis)`` (m);
    ``world_mm`` is the measured ``(sample, chain)`` error norm in mm.
    Differencing transforms avoids a world coordinate round trip. Summaries
    consume values at review precision, including for peak ties near zero.
    """
    offset = delta_p[:, None, :] + ref_local @ delta_R.swapaxes(1, 2)
    after_mm = np.linalg.norm(offset, axis=-1) * 1e3
    return np.round(after_mm - world_mm, decimals) + 0.0  # canonical zero


def check_grid(series: Mapping[str, Any] | None, times: np.ndarray) -> None:
    """Validate full state grid, including the terminal sample."""
    if not isinstance(series, Mapping) or not series or series.get('early_stopped'):
        raise ValueError('Complete native rollout required')
    if times.ndim != 1 or times.size < 2:
        raise ValueError('At least one command and terminal sample required')
    observed = np.asarray(series.get('reference_times_s'))
    if observed.shape != times.shape or observed.dtype.kind not in 'iuf':
        raise ValueError('Incomplete reference clock')
    if not np.isfinite(observed).all() or not np.isfinite(times).all():
        raise ValueError('Nonfinite clock')
    diffs = np.diff(times)
    # Strictly nearer own sample than either neighbour.
    if np.min(diffs) <= 0 or np.max(np.abs(observed - times)) * 2 >= np.min(diffs):
        raise ValueError('Mismatched native reference grid')
    for key in ('n_steps', 'observed_state_steps', 'expected_state_steps'):
        val = series.get(key, len(times))
        if isinstance(val, (bool, np.bool_)) or val != len(times):
            raise ValueError('Incomplete rollout')


def contact_columns(
    ct: Mapping[str, Any] | None,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate exact sparse schema for the four consumed columns; no prefix slicing."""
    if not isinstance(ct, Mapping) or not ct:
        raise ValueError('Measured contact table required')
    off = np.asarray(ct.get('step_offsets'))
    if off.shape != (count + 1,) or off.dtype.kind not in 'iu':
        raise ValueError('Full integer contact offsets required')
    if off[0] != 0 or np.any(off[1:] < off[:-1]):
        raise ValueError('Invalid sparse contact offsets')
    side = np.asarray(ct.get('hand_side'), dtype='O')
    region = np.asarray(ct.get('hand_region'), dtype='O')
    geom = np.asarray(ct.get('hand_geom_id'))
    normal = np.asarray(ct.get('normal_force_n'))
    for col in (side, region, geom, normal):
        if col.shape != (int(off[-1]),):
            raise ValueError('Incomplete contact column')
    for labels in (side, region):
        if any(not isinstance(x, str) or not x or x != x.strip() for x in labels):
            raise ValueError('Invalid contact label')
    if geom.size and (geom.dtype.kind not in 'iu' or np.any(geom < 0)):
        raise ValueError('Complete geometry identifiers required')
    if normal.dtype.kind not in 'iuf' or not np.isfinite(normal).all() or np.any(normal < 0):
        raise ValueError('Invalid normal loads')
    return side, region, geom, normal


def attribution(
    chains: Sequence[Mapping[str, Any]],
    mapping: Mapping[Any, Any],
    s: str,
    g: Any,
    r: str,
) -> list[Mapping[str, Any]]:
    """Anchor side-local region labels via global geometry, including non-chain loads."""
    g_int = int(g)
    mapped = mapping.get(g_int, mapping.get(str(g_int)))
    if mapped is not None and (not isinstance(mapped, (tuple, list)) or tuple(mapped) != (s, r)):
        raise ValueError('Contact contradicts region map')
    owners = [ch for ch in chains if g_int in ch['geom_ids']]
    if any(ch['side'] != s for ch in owners):
        raise ValueError('Contact side contradicts geometry')
    tagged = [ch for ch in chains if r in ch['region_tags']]
    local = [ch for ch in tagged if ch['side'] == s]
    if tagged and not local:
        raise ValueError('Contact side contradicts region')
    if not owners and mapped is None:
        if not local:
            raise ValueError('Unattributable positive load')
        return tagged  # No geometry anchor: even remote homonyms are ambiguous.
    return owners + local


def loaded_keys(
    chains: Sequence[Mapping[str, Any]],
    columns: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    mapping: Mapping[Any, Any],
) -> set[tuple[str, str]]:
    """Return union of all possible chains carrying recorded positive loads."""
    side, region, geom, normal = columns
    if not set(side) <= {ch['side'] for ch in chains}:
        raise ValueError('Unknown contact side')
    active = normal > 0
    blocked: set[tuple[str, str]] = set()
    for s, g, r in set(zip(side[active], geom[active], region[active])):
        for ch in attribution(chains, mapping, s, g, r):
            blocked.add((ch['side'], ch['chain_id']))
    return blocked


def free_scope(
    chains: Sequence[Mapping[str, Any]],
    busy: set[tuple[str, str]],
    side: str,
    chain_ids: Sequence[str] | str | None,
) -> tuple[list[str], list[int]]:
    """Resolve eligible unloaded chains and non-shared actuator slots across all sides."""
    if not isinstance(side, str) or not side:
        raise ValueError('Valid hand side required')
    keys = {ch['chain_id'] for ch in chains if ch['side'] == side}
    if not keys:
        raise ValueError('No chains for this side')
    if chain_ids is None:
        requested = keys
    elif isinstance(chain_ids, str):
        requested = {chain_ids}
    elif isinstance(chain_ids, (bytes, bytearray, Mapping)):
        raise ValueError('Unknown chain for this side')
    else:
        try:
            requested = set(chain_ids)
        except TypeError as exc:
            raise ValueError('Unknown chain for this side') from exc
    if not requested <= keys:
        raise ValueError('Unknown chain for this side')
    scope: list[str] = []
    slots: set[int] = set()
    blocked: set[int] = set()
    for ch in chains:
        ids = {int(a) for a in ch['actuator_ids'] if int(a) >= 0}
        if ch['side'] == side and ch['chain_id'] in requested and (side, ch['chain_id']) not in busy:
            scope.append(ch['chain_id'])
            slots.update(ids)
        else:
            blocked.update(ids)
    return scope, sorted(slots - blocked)


def pulse(phase: Any) -> np.ndarray:
    """Minimum integrated squared jerk for unit midpoint and resting edges.

    Scalar or array of dimensionless phases; zero outside ``[0, 1]``. Symmetry
    and continuity fix each quintic: value, slope, curvature vanish at the
    edge; value one, slope and jerk zero at center.
    """
    p = np.clip(np.asarray(phase, dtype=float), 0, 1)
    x = 2 * np.minimum(p, 1 - p)
    return np.clip(x**3 * (20 - 25 * x + 8 * x**2) / 3, 0, 1)


def free_blend(
    row: RolloutResult,
    chains: Sequence[Mapping[str, Any]],
    series: Mapping[str, Any] | None,
    side: str,
    alpha: float,
    chain_ids: Sequence[str] | str | None,
) -> Candidate:
    """Apply the minimum-jerk pulse to eligible unloaded slots only, preserving base motion."""
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, (int, float, np.number))
        or np.ndim(alpha) != 0
        or not np.isfinite(alpha)
        or not 0 <= float(alpha) <= 1
    ):
        raise ValueError('Unit interval alpha required')
    if not isinstance(series, Mapping) or not series or isinstance(row, Candidate):
        raise ValueError('Measured native row required')
    if isinstance(row, RolloutResult) and (
        not row.horizon_complete
        or bool(row.metrics.get('early_stopped', False))
    ):
        raise ValueError('Complete native rollout required')
    cand = row.as_candidate()
    d = cand.dense_commands
    times = np.asarray(d['reference_time_s'], dtype=float)
    check_grid(series, times)
    columns = contact_columns(series.get('contact_table'), len(times))
    lookup = series.get('lookup')
    raw_map = lookup.get('geom_region_map') if isinstance(lookup, Mapping) else None
    mapping = raw_map if isinstance(raw_map, Mapping) else {}
    busy = loaded_keys(chains, columns, mapping)
    scope, ids = free_scope(chains, busy, side, chain_ids)
    actual = np.asarray(d['actual_time_s'], dtype=float)
    if actual.shape != times.shape or not np.isfinite(actual).all() or np.any(np.diff(actual) <= 0):
        raise ValueError('Increasing actual clock required')
    t = actual[:-1]
    u = d['actuator_target'].copy()
    if u.ndim != 2 or u.shape[0] != len(t):
        raise ValueError('Actuator target length must match command grid')
    if any(slot >= u.shape[1] for slot in ids):
        raise ValueError('Actuator slot out of range')
    if not ids or len(t) < 3 or float(alpha) == 0.0:  # no interior edit
        return cand
    w = float(alpha) * pulse((t - t[0]) / (t[-1] - t[0]))
    target = cand.blend_window('video', scope=scope, ramp_s=0).cand
    v = target.dense_commands['actuator_target'][:, ids].astype(float)
    u[:, ids] = u[:, ids] + w[:, None] * (v - u[:, ids])
    rec = dict(op='free_blend', alpha=float(alpha), scope=scope)
    return cand.with_dense(dict(d, actuator_target=u), edit_record=rec)


__all__ = [
    'attribution',
    'check_grid',
    'contact_columns',
    'free_blend',
    'free_scope',
    'loaded_keys',
    'pulse',
    'reset_cost_mm',
]
