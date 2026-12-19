"""Pure-geometry cross-geom & same-chain opposing-clamp detection and escape basis.

Hardware-agnostic and object-agnostic: works on any compiled MuJoCo articulated hand
by resolving geom-to-chain ownership dynamically from ``HandKinematicModel`` and
computing orthonormal lateral escape directions directly from MuJoCo contact normals.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import mujoco
import numpy as np

# Exact opposing-normal cosine threshold matching retarget_pass1_min.py single-geom check.
OPPOSING_NORMAL_DOT_THRESH: float = -0.35
# Geometric conditioning threshold for cross-product degeneracy: sin(11.5 deg) ≈ 0.20.
# Below this norm, push_a and push_b are nearly antipodal (|cos| > 0.98), so cross(push_a, push_b)
# is ill-conditioned and the tangent basis is anchored to the hand-root retraction projection.
ANTIPODAL_CROSS_NORM_MIN: float = 0.20


@dataclass(frozen=True)
class PushContact:
    """One penetrating hand-geom contact push sample."""

    pen_m: float
    push_normal: np.ndarray
    pos_world: np.ndarray
    hand_geom_id: int
    chain_id: str


@dataclass(frozen=True)
class OpposingClampPair:
    """Detected opposing-normal penetration clamp between two contacts."""

    tier: str  # 'same_geom' | 'same_chain' | 'cross_chain'
    chain_id: str
    a: PushContact
    b: PushContact
    normal_dot: float


def _unit_finite_vec3(raw: Any) -> np.ndarray | None:
    """Return a unit-length finite float64 3-vector, or ``None`` if non-finite or near-zero."""
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size != 3 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-9:
        return None
    out = arr / norm
    return out if np.isfinite(out).all() else None


def build_geom_to_chain_map(hm: Any) -> dict[int, str]:
    """Dynamically map every collision geom of ``hm`` to its kinematic finger chain or ``'palm'``."""
    out: dict[int, str] = {}
    for fname, fc in (getattr(hm, 'fingers', None) or {}).items():
        for dg in getattr(fc, 'digit_geom_ids', ()) or ():
            out[int(dg)] = str(fname)
        tip_g = getattr(fc, 'tip_geom_id', None)
        if tip_g is not None and int(tip_g) >= 0:
            out[int(tip_g)] = str(fname)
    for hg in getattr(hm, 'collision_geom_ids', ()) or ():
        out.setdefault(int(hg), 'palm')
    return out


def _sanitize_push_contacts(pushes: Sequence[PushContact]) -> list[PushContact]:
    """Filter out non-finite/non-positive penetrations and normalize all push normals to unit length."""
    clean: list[PushContact] = []
    for p in pushes:
        if not (isinstance(p.pen_m, (int, float)) and not isinstance(p.pen_m, bool) and math.isfinite(float(p.pen_m)) and float(p.pen_m) > 0.0):
            continue
        u_n = _unit_finite_vec3(p.push_normal)
        if u_n is None:
            continue
        try:
            pos = np.asarray(p.pos_world, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if pos.size != 3 or not np.isfinite(pos).all():
            continue
        clean.append(PushContact(
            pen_m=float(p.pen_m),
            push_normal=u_n,
            pos_world=pos.copy(),
            hand_geom_id=int(p.hand_geom_id),
            chain_id=str(p.chain_id),
        ))
    return clean


def _best_opposing_in_list(
    plist: Sequence[PushContact],
    *,
    tier: str,
    chain_id: str,
    dot_thresh: float,
    require_distinct_geoms: bool = False,
    require_distinct_chains: bool = False,
) -> OpposingClampPair | None:
    best: OpposingClampPair | None = None
    best_key: tuple[float, float] = (0.0, 0.0)
    n = len(plist)
    for ia in range(n):
        pa = plist[ia]
        for ib in range(ia + 1, n):
            pb = plist[ib]
            if require_distinct_geoms and pa.hand_geom_id == pb.hand_geom_id:
                continue
            if require_distinct_chains and pa.chain_id == pb.chain_id:
                continue
            dv = float(np.dot(pa.push_normal, pb.push_normal))
            if not math.isfinite(dv) or dv >= dot_thresh:
                continue
            # Prefer deeper clamps and more strongly opposing normals.
            score = (max(pa.pen_m, pb.pen_m), -dv)
            if best is None or score > best_key:
                best_key = score
                best = OpposingClampPair(
                    tier=tier,
                    chain_id=chain_id,
                    a=pa,
                    b=pb,
                    normal_dot=dv,
                )
    return best


def detect_opposing_clamps(
    pushes: Sequence[PushContact],
    *,
    dot_thresh: float = OPPOSING_NORMAL_DOT_THRESH,
    include_cross_chain_fallback: bool = True,
) -> list[OpposingClampPair]:
    """Detect opposing-normal clamps at same-geom, same-chain (cross-geom), and cross-chain tiers.

    Returns at most one worst opposing pair per clamped geom/chain, prioritizing tighter
    mechanical saddles (same_geom -> same_chain -> cross_chain fallback).
    """
    clean_pushes = _sanitize_push_contacts(pushes)
    if len(clean_pushes) < 2 or not math.isfinite(float(dot_thresh)):
        return []

    by_geom: dict[int, list[PushContact]] = {}
    by_chain: dict[str, list[PushContact]] = {}
    for p in clean_pushes:
        by_geom.setdefault(p.hand_geom_id, []).append(p)
        by_chain.setdefault(p.chain_id, []).append(p)

    clamps: list[OpposingClampPair] = []
    clamped_chains: set[str] = set()

    # Tier 1: same-geom opposing faces (e.g. a single geom wedged between two opposing surfaces).
    for hg, plist in sorted(by_geom.items()):
        if len(plist) < 2:
            continue
        pair = _best_opposing_in_list(
            plist,
            tier='same_geom',
            chain_id=plist[0].chain_id,
            dot_thresh=dot_thresh,
        )
        if pair is not None:
            clamps.append(pair)
            clamped_chains.add(pair.chain_id)

    # Tier 2: same-chain cross-geom opposing clamp (e.g. proximal/middle link vs distal link straddling a thin rim).
    for ch, plist in sorted(by_chain.items()):
        if ch in clamped_chains or len(plist) < 2:
            continue
        pair = _best_opposing_in_list(
            plist,
            tier='same_chain',
            chain_id=ch,
            dot_thresh=dot_thresh,
            require_distinct_geoms=True,
        )
        if pair is not None:
            clamps.append(pair)
            clamped_chains.add(ch)

    # Tier 3: cross-chain opposing clamp fallback (distinct kinematic chains simultaneously wedged deep).
    if include_cross_chain_fallback and not clamps:
        pair = _best_opposing_in_list(
            clean_pushes,
            tier='cross_chain',
            chain_id='hand',
            dot_thresh=dot_thresh,
            require_distinct_chains=True,
        )
        if pair is not None:
            clamps.append(pair)

    return clamps


def compute_escape_tangent_basis(
    pa_n: np.ndarray,
    pb_n: np.ndarray,
    pa_pos: np.ndarray,
    pb_pos: np.ndarray,
    root_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute orthonormal escape tangent pair ``(u_primary, u_secondary)`` orthogonal to the clamping axis.

    Clamping axis is ``n_axis = normalize(u_a - u_b)`` where ``u_a, u_b`` are unit-normalized
    input push normals. Both returned vectors are unit-length (or zero if inputs are degenerate
    or non-finite) and strictly orthogonal to ``n_axis`` and to each other.
    """
    z = np.zeros(3, dtype=np.float64)
    ua = _unit_finite_vec3(pa_n)
    ub = _unit_finite_vec3(pb_n)
    if ua is None or ub is None:
        return z, z.copy()
    n_axis = _unit_finite_vec3(ua - ub)
    if n_axis is None:
        return z, z.copy()

    back = np.zeros(3, dtype=np.float64)
    bn = 0.0
    try:
        pa_p = np.asarray(pa_pos, dtype=np.float64).reshape(3)
        pb_p = np.asarray(pb_pos, dtype=np.float64).reshape(3)
        r_p = np.asarray(root_pos, dtype=np.float64).reshape(3)
        if np.isfinite(pa_p).all() and np.isfinite(pb_p).all() and np.isfinite(r_p).all():
            # Overflow-safe midpoint difference: 0.5*(r - pa) + 0.5*(r - pb)
            cand_back = 0.5 * (r_p - pa_p) + 0.5 * (r_p - pb_p)
            if np.isfinite(cand_back).all():
                cand_back = cand_back - float(np.dot(cand_back, n_axis)) * n_axis
                cand_bn = float(np.linalg.norm(cand_back))
                if math.isfinite(cand_bn) and cand_bn > 1e-5:
                    back = cand_back
                    bn = cand_bn
    except (TypeError, ValueError):
        pass

    lat = np.cross(ua, ub)
    ln = float(np.linalg.norm(lat))
    if math.isfinite(ln) and ln >= ANTIPODAL_CROSS_NORM_MIN:
        u_primary = _unit_finite_vec3(lat - float(np.dot(lat, n_axis)) * n_axis)
    elif bn > 1e-5:
        # Nearly antipodal walls: retract off the rim toward the hand root along obstacle tangent.
        u_primary = _unit_finite_vec3(back)
    else:
        # Arbitrary deterministic orthogonal vector if root coincides with clamping axis or positions are non-finite.
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(n_axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u_primary = _unit_finite_vec3(np.cross(n_axis, ref))

    if u_primary is None:
        return z, z.copy()

    u_secondary = _unit_finite_vec3(np.cross(n_axis, u_primary))
    if u_secondary is None:
        return u_primary, z.copy()
    # Orient u_secondary toward hand-root retraction when informative so +2 prefers retraction.
    if bn > 1e-5 and float(np.dot(u_secondary, back)) < 0.0:
        u_secondary = -u_secondary

    return u_primary, u_secondary


def detect_data_opposing_clamp(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: Any,
    obj_geom_to_oi: Mapping[int, int],
    static_geom_set: set[int],
    *,
    fixed_obstacle_geoms: set[int] | None = None,
    min_pen_m: float = 0.0,
    dot_thresh: float = OPPOSING_NORMAL_DOT_THRESH,
) -> tuple[bool, frozenset[str]]:
    """Fast single-pass check on live ``data.contact`` for same-geom or same-chain opposing clamps."""
    hand_geom_set = set(hm.collision_geom_ids)
    geom_to_chain = build_geom_to_chain_map(hm)
    pushes: list[PushContact] = []
    min_pen_eff = max(0.0, float(min_pen_m)) if math.isfinite(float(min_pen_m)) else 0.0
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        dist = float(c.dist)
        if not math.isfinite(dist) or dist >= 0.0:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
        if in1 == in2:
            continue
        hg = g1 if in1 else g2
        og = g2 if in1 else g1
        is_obs = (
            og in obj_geom_to_oi
            or og in static_geom_set
            or bool(fixed_obstacle_geoms and og in fixed_obstacle_geoms)
        )
        if not is_obs:
            continue
        u_norm = _unit_finite_vec3(c.frame[:3])
        if u_norm is None:
            continue
        pos_c = np.asarray(c.pos, dtype=np.float64)
        if not np.isfinite(pos_c).all():
            continue
        push = (-u_norm) if hg == g1 else u_norm
        pushes.append(PushContact(
            pen_m=-dist,
            push_normal=push,
            pos_world=pos_c.copy(),
            hand_geom_id=hg,
            chain_id=geom_to_chain.get(hg, 'palm'),
        ))
    clamps = detect_opposing_clamps(pushes, dot_thresh=dot_thresh, include_cross_chain_fallback=False)
    active_chains: set[str] = set()
    for cl in clamps:
        if max(cl.a.pen_m, cl.b.pen_m) > min_pen_eff:
            active_chains.add(cl.chain_id)
    return bool(active_chains), frozenset(c for c in active_chains if c != 'palm')


__all__ = [
    'ANTIPODAL_CROSS_NORM_MIN',
    'OPPOSING_NORMAL_DOT_THRESH',
    'OpposingClampPair',
    'PushContact',
    'build_geom_to_chain_map',
    'compute_escape_tangent_basis',
    'detect_data_opposing_clamp',
    'detect_opposing_clamps',
]
