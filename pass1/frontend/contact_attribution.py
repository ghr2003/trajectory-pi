"""First-principles disambiguation of unmeasured / proximity-derived hand-object contacts for Pass 1.

Responsibilities (pluggable, single-responsibility, zero hardware/task/object-name hardcoding):
1. Preserve tactile-measured contacts (``measured == True``) byte-for-byte without modification.
2. Anatomical-region reachability filter: eliminate unmeasured contacts where NO canonical
   anatomical region (``thumb``, ``index``, ``middle``, ``ring``, ``pinky``, ``palm``) lies
   within the geometric contact reach ``contact_proximity_m`` (0.025 m, existing Pass 1 fallback
   bound) — suppressing forearm/wrist/dorsal spillover while never stripping the sole contacting
   hand of an unsupported airborne object.
3. Per-frame cross-object conflict resolution when one hand trips proximity on >= 2 objects:
   - Newtonian airborne priority: every unsupported object keeps its required hand holder(s),
     preventing an airborne-committed hand from spilling phantom contacts onto stationary
     background objects or onto another airborne object already owned by the other hand.
   - Active-motion priority: when a hand manipulates a moving object alongside a stationary
     neighbor, drop the unmeasured stationary spillover.
   - Voronoi per-region ownership: assign each reachable anatomical region to its strictly
     closest candidate object (order-invariant tie-break by object ID) and drop occluded
     objects that own zero regions, while preserving genuine simultaneous multi-object touch
     with distinct anatomical regions.
   - Direct-support-stack exclusivity: when two supported objects in direct vertical support
     contact (``pair_contact``) both trigger on the same hand, keep the closer stack member.
4. Standalone stationary fly-by guard: for an unmeasured contact run on an unmoved,
   environment-supported object, verify physical reach consistent with the frozen 50% contact
   coverage contract (median gap <= ``support_clearance_m`` or closest approach <=
   ``stationary_pos_m``); drop pure near-miss fly-by runs that never reach contact range.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from core.frozen.phase_interactions import REGIONS as SEMANTIC_REGIONS

# Existing Pass 1 geometric contact proximity bound (mocap_frontend.py fallback / evidence_provenance.py).
DEFAULT_CONTACT_PROXIMITY_M = 0.025
# Same step-speed stillness bounds established in support_graph.py & mocap_frontend._split_airborne_stationary_spans.
_STEP_STILL_LIN_SPEED_M_S = 0.02
_STEP_STILL_ROT_SPEED_RAD_S = 0.25


def _debounce_bool_1d(mask: np.ndarray, *, min_run: int = 2) -> np.ndarray:
    """Suppress isolated 1-frame flickers in a 1D boolean mask."""
    out = np.asarray(mask, dtype=bool).copy()
    n = len(out)
    if n < 3 or min_run <= 1:
        return out
    changed = True
    while changed:
        changed = False
        i = 0
        while i < n:
            j = i + 1
            while j < n and out[j] == out[i]:
                j += 1
            if (j - i) < min_run and i > 0 and j < n and out[i - 1] == out[j]:
                out[i:j] = out[i - 1]
                changed = True
            i = j
    return out


def _compute_object_locally_moving(
    object_poses: np.ndarray,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Return ``(T, M)`` boolean mask of frames where each object is locally in motion."""
    n_frames, n_objects = int(object_poses.shape[0]), int(object_poses.shape[1])
    moving = np.zeros((n_frames, n_objects), dtype=bool)
    if n_frames <= 1 or n_objects == 0:
        return moving
    dt_steps = np.maximum(1e-6, np.diff(np.asarray(timestamps, dtype=np.float64).reshape(-1)))
    for oi in range(n_objects):
        pos = object_poses[:, oi, :3, 3]
        rot = object_poses[:, oi, :3, :3]
        lin_spd = np.linalg.norm(np.diff(pos, axis=0), axis=-1) / dt_steps
        rel_rot = rot[1:] @ np.swapaxes(rot[:-1], -1, -2)
        rot_spd = Rotation.from_matrix(rel_rot).magnitude() / dt_steps
        step_moving = (lin_spd > _STEP_STILL_LIN_SPEED_M_S) | (rot_spd > _STEP_STILL_ROT_SPEED_RAD_S)
        raw_frame_moving = np.zeros(n_frames, dtype=bool)
        raw_frame_moving[:-1] |= step_moving
        raw_frame_moving[1:] |= step_moving
        moving[:, oi] = _debounce_bool_1d(raw_frame_moving, min_run=2)
    return moving


def _is_object_stationary_over_span(
    poses_obj: np.ndarray,
    s: int,
    e: int,
    *,
    stationary_pos_m: float,
    stationary_rot_rad: float,
) -> bool:
    if e <= s:
        return True
    seg = poses_obj[s : e + 1]
    pos_disp = float(np.linalg.norm(seg[:, :3, 3] - seg[0, :3, 3], axis=-1).max())
    rel_rot = seg[:, :3, :3] @ seg[0, :3, :3].T
    rot_disp = float(Rotation.from_matrix(rel_rot).magnitude().max())
    return bool(pos_disp <= stationary_pos_m and rot_disp <= stationary_rot_rad)


def _compute_voronoi_region_ownership(
    region_dists_ti_hi: np.ndarray,
    cands: Sequence[int],
    object_ids: Sequence[str],
    *,
    contact_proximity_m: float,
    support_clearance_m: float,
) -> tuple[dict[int, int], dict[int, int]]:
    """SSOT Voronoi per-region ownership across ``cands`` for a single ``(frame, hand)``.

    Returns ``(owned_regions, owned_close_regions)`` mapping each candidate object index to
    the number of anatomical regions strictly closest to it within ``contact_proximity_m``
    and within ``support_clearance_m`` respectively (order-invariant tie-break by object ID).
    """
    owned_regions: dict[int, int] = {oi: 0 for oi in cands}
    owned_close_regions: dict[int, int] = {oi: 0 for oi in cands}
    if not cands:
        return owned_regions, owned_close_regions
    n_regions = int(region_dists_ti_hi.shape[1])
    for ri in range(n_regions):
        best_oi: int | None = None
        best_d = float("inf")
        best_key: tuple[float, str] | None = None
        for oi in cands:
            d_r = float(region_dists_ti_hi[oi, ri])
            if d_r > float(contact_proximity_m):
                continue
            key = (round(d_r, 9), str(object_ids[oi]))
            if best_key is None or key < best_key:
                best_key = key
                best_oi = oi
                best_d = d_r
        if best_oi is not None:
            owned_regions[best_oi] += 1
            if best_d <= float(support_clearance_m):
                owned_close_regions[best_oi] += 1
    return owned_regions, owned_close_regions


def attribute_unmeasured_hand_contacts(
    *,
    contact_bool: np.ndarray,
    unmeasured_mask: np.ndarray,
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    hand_sides: Sequence[str],
    hand_keypoints_21: np.ndarray,
    surface_indices: Mapping[str, Mapping[str, Any]],
    region_keypoints: Mapping[str, Sequence[int]],
    query_closest_to_surface: Callable[[np.ndarray, Mapping[str, Any]], tuple[float, np.ndarray | None]],
    passive_env_supported: np.ndarray,
    pair_contact: np.ndarray,
    timestamps: np.ndarray,
    contact_proximity_m: float = DEFAULT_CONTACT_PROXIMITY_M,
    support_clearance_m: float = 0.015,
    stationary_pos_m: float = 0.009,
    stationary_rot_rad: float = 0.14,
    region_query_cache: dict[tuple[int, int, int, str], tuple[float, np.ndarray | None]] | None = None,
) -> np.ndarray:
    """Filter & disambiguate unmeasured proximity contacts while preserving measured ground truth."""
    raw = np.asarray(contact_bool, dtype=bool)
    unm = np.asarray(unmeasured_mask, dtype=bool)
    if raw.size == 0 or not np.any(unm):
        return raw.copy()

    n_frames, n_hands, n_objects = raw.shape
    if unm.shape != (n_hands, n_objects):
        raise ValueError(f"unmeasured_mask shape {unm.shape} != {(n_hands, n_objects)}")

    n_regions = len(SEMANTIC_REGIONS)
    region_dists = np.full((n_frames, n_hands, n_objects, n_regions), float("inf"), dtype=np.float64)
    min_dist = np.full((n_frames, n_hands, n_objects), float("inf"), dtype=np.float64)

    # Precompute exact per-region distances ONLY on active (t, h, o) entries for speed and SSOT consistency.
    active_triples = np.argwhere(raw)
    region_idx_lists = [list(region_keypoints[r]) for r in SEMANTIC_REGIONS]
    is_palm = [r == "palm" for r in SEMANTIC_REGIONS]
    sidx_list = [surface_indices[oid] for oid in object_ids]
    has_mesh_obj = [bool(sidx_list[oi].get("has_mesh")) for oi in range(n_objects)]

    for ti, hi, oi in active_triples:
        ti_i, hi_i, oi_i = int(ti), int(hi), int(oi)
        R = object_poses[ti_i, oi_i, :3, :3]
        t_vec = object_poses[ti_i, oi_i, :3, 3]
        kp_local = (hand_keypoints_21[ti_i, hi_i] - t_vec[None, :]) @ R
        sidx = sidx_list[oi_i]
        best_d = float("inf")
        for ri in range(n_regions):
            region_name = SEMANTIC_REGIONS[ri]
            cache_key = (ti_i, hi_i, oi_i, region_name)
            cached = region_query_cache.get(cache_key) if region_query_cache is not None else None
            if cached is not None:
                d_val, u_loc = cached
            else:
                idxs = region_idx_lists[ri]
                q_pts = kp_local[idxs].mean(axis=0, keepdims=True) if is_palm[ri] else kp_local[idxs]
                d_val, u_loc = query_closest_to_surface(q_pts, sidx)
                if region_query_cache is not None:
                    region_query_cache[cache_key] = (float(d_val), u_loc)
            region_dists[ti_i, hi_i, oi_i, ri] = d_val
            if d_val < best_d:
                best_d = d_val
        min_dist[ti_i, hi_i, oi_i] = best_d

    obj_moving = _compute_object_locally_moving(object_poses, timestamps)
    out = raw.copy()

    # Stages 1 & 2: per-frame reachability and cross-object conflict resolution.
    for ti in range(n_frames):
        # Stage 1: drop unmeasured contacts where no canonical anatomical region is within contact_proximity_m,
        # unless the object lacks triangle faces (sparse vertex distances are upper bounds) or the object is
        # unsupported with no other genuine reachable holder (never strip an unsupported airborne object to zero
        # hands, and never treat a hand owning 0 Voronoi regions on oi as a replacement holder for oi).
        stage1_snap = out[ti].copy()
        stage1 = stage1_snap.copy()
        for oi in range(n_objects):
            if not has_mesh_obj[oi]:
                continue
            active_hs = [hi for hi in range(n_hands) if stage1_snap[hi, oi]]
            if not active_hs:
                continue
            reachable_hs: list[int] = []
            for hi in active_hs:
                if not unm[hi, oi]:
                    reachable_hs.append(hi)
                    continue
                if float(min_dist[ti, hi, oi]) > float(contact_proximity_m):
                    continue
                if bool(passive_env_supported[ti, oi]):
                    reachable_hs.append(hi)
                    continue
                hi_active = [oj for oj in range(n_objects) if stage1_snap[hi, oj]]
                if len(hi_active) <= 1:
                    reachable_hs.append(hi)
                    continue
                own_r, _ = _compute_voronoi_region_ownership(
                    region_dists[ti, hi],
                    hi_active,
                    object_ids,
                    contact_proximity_m=float(contact_proximity_m),
                    support_clearance_m=float(support_clearance_m),
                )
                if int(own_r.get(oi, 0)) > 0:
                    reachable_hs.append(hi)
            for hi in active_hs:
                if not unm[hi, oi]:
                    continue
                if float(min_dist[ti, hi, oi]) <= float(contact_proximity_m):
                    continue
                if not bool(passive_env_supported[ti, oi]) and not reachable_hs:
                    continue
                stage1[hi, oi] = False

        # If every hand has <= 1 surviving object on frame ti, no multi-object conflict exists.
        if int(np.sum(stage1, axis=1).max(initial=0)) <= 1:
            out[ti] = stage1
            continue

        # Stage 2a: mandatory airborne coverage (Newton's 2nd law — unsupported objects cannot float).
        required: list[set[int]] = [set() for _ in range(n_hands)]
        airborne_objs = [oi for oi in range(n_objects) if not bool(passive_env_supported[ti, oi])]

        # Pass 1: sole-hand unsupported objects lock their unique contacting hand immediately.
        for oi in airborne_objs:
            hs = [hi for hi in range(n_hands) if stage1[hi, oi]]
            if len(hs) == 1:
                required[hs[0]].add(oi)

        # Snapshot Pass 1 locks so Pass 2 is 100% invariant to object_ids ordering.
        sole_required = [set(s) for s in required]
        pass2_required: list[set[int]] = [set() for _ in range(n_hands)]
        pruned_airborne: set[tuple[int, int]] = set()

        # Pass 2: multi-hand unsupported objects prune spillover hands already committed elsewhere or
        # strictly closer to another object while a closer hand holds this unsupported object.
        for oi in airborne_objs:
            hs = [hi for hi in range(n_hands) if stage1[hi, oi]]
            if len(hs) < 2:
                continue
            # First prune unmeasured hands already locked onto another airborne object in Pass 1.
            h_avail = [
                hi
                for hi in hs
                if not (unm[hi, oi] and bool(sole_required[hi]) and oi not in sole_required[hi])
            ]
            if not h_avail:
                h_avail = list(hs)
            else:
                for hi in hs:
                    if hi not in h_avail:
                        pruned_airborne.add((hi, oi))

            # Next prune unmeasured spillover hands that truly prefer another object (measured via
            # SSOT Voronoi close-region ownership first, falling back to min_dist only on ties so
            # 1 stray finger grazing a stationary base never breaks a genuine bimanual carry)
            # whenever another surviving hand is dedicated to oi (does not prefer another object)
            # OR is strictly closer to oi.
            prefers_other_map: dict[int, bool] = {}
            for hi in h_avail:
                hi_cands = [oj for oj in range(n_objects) if stage1[hi, oj]]
                other_objs = [oj for oj in hi_cands if oj != oi]
                if not other_objs:
                    prefers_other_map[hi] = False
                    continue
                _, owned_close_hi = _compute_voronoi_region_ownership(
                    region_dists[ti, hi],
                    hi_cands,
                    object_ids,
                    contact_proximity_m=float(contact_proximity_m),
                    support_clearance_m=float(support_clearance_m),
                )
                own_self = int(owned_close_hi.get(oi, 0))
                d_self = float(min_dist[ti, hi, oi])
                prefers_other_map[hi] = any(
                    (int(owned_close_hi.get(oj, 0)) > own_self)
                    or (int(owned_close_hi.get(oj, 0)) == own_self and float(min_dist[ti, hi, oj]) < d_self - 1e-6)
                    for oj in other_objs
                )

            ordered_h = sorted(
                h_avail,
                key=lambda h: (round(float(min_dist[ti, h, oi]), 9), str(hand_sides[h])),
            )
            kept_h = list(ordered_h)
            for hi in reversed(ordered_h):
                if len(kept_h) <= 1 or not unm[hi, oi] or not prefers_other_map[hi]:
                    continue
                d_self = float(min_dist[ti, hi, oi])
                has_dedicated_or_closer = any(
                    (not prefers_other_map[hj]) or float(min_dist[ti, hj, oi]) < d_self - 1e-6
                    for hj in kept_h
                    if hj != hi
                )
                if has_dedicated_or_closer:
                    kept_h.remove(hi)
                    pruned_airborne.add((hi, oi))
            for hi in kept_h:
                pass2_required[hi].add(oi)

        for hi in range(n_hands):
            required[hi].update(pass2_required[hi])

        # Stage 2b: resolve each hand's remaining multi-object candidate set.
        resolved = stage1.copy()
        for hi, oi in pruned_airborne:
            if unm[hi, oi]:
                resolved[hi, oi] = False

        # Snapshot pre-2b occupancy so sole-moving-driver priority is 100% invariant to hand_sides order.
        resolved_pre_2b = resolved.copy()

        for hi in range(n_hands):
            cands = [oi for oi in range(n_objects) if resolved[hi, oi]]
            if len(cands) < 2:
                continue

            if required[hi]:
                # Hand owns >= 1 airborne object(s): keep required + measured contacts, drop unmeasured spillover.
                for oi in cands:
                    if unm[hi, oi] and oi not in required[hi]:
                        resolved[hi, oi] = False
                continue

            # All remaining candidates are environment-supported: resolve via motion, Voronoi regions, and stacks.
            surviving = list(cands)

            # (i) Active-motion priority: if a candidate is actively moving AND is at least as close to
            # hand hi as a stationary unmeasured neighbor, drop the farther stationary spillover (never
            # let a distant object moved by the OTHER hand override a closer stationary object held by hi).
            moving_cands = [oi for oi in surviving if bool(obj_moving[ti, oi])]
            if moving_cands:
                closest_moving_d = min(float(min_dist[ti, hi, om]) for om in moving_cands)
                next_surv = [
                    oi
                    for oi in surviving
                    if (not unm[hi, oi])
                    or bool(obj_moving[ti, oi])
                    or float(min_dist[ti, hi, oi]) < closest_moving_d - 1e-6
                ]
                if next_surv:
                    surviving = next_surv

            # (ii) Voronoi per-region ownership: assign each reachable anatomical region to its strictly
            # closest surviving object; drop unmeasured candidates owning zero regions.
            owned_close_regions: dict[int, int] = {oi: 0 for oi in surviving}
            if len(surviving) >= 2:
                owned_regions, owned_close_regions = _compute_voronoi_region_ownership(
                    region_dists[ti, hi],
                    surviving,
                    object_ids,
                    contact_proximity_m=float(contact_proximity_m),
                    support_clearance_m=float(support_clearance_m),
                )
                next_surv = [
                    oi
                    for oi in surviving
                    if (not unm[hi, oi]) or owned_regions[oi] > 0
                ]
                if next_surv:
                    surviving = next_surv

            # (iii) Direct vertical support-stack exclusivity: when two surviving unmeasured supported
            # objects are in direct support contact (e.g. sponge scrubbing plate, plate on scale),
            # prioritize an actively moving member driven by this hand (sole driver or close-region
            # coupled), then more Voronoi-owned close regions, then smaller min_dist, then object ID.
            if len(surviving) >= 2:
                drop_stack: set[int] = set()
                for idx_a in range(len(surviving)):
                    for idx_b in range(idx_a + 1, len(surviving)):
                        oa, ob = surviving[idx_a], surviving[idx_b]
                        if not (bool(pair_contact[ti, oa, ob]) or bool(pair_contact[ti, ob, oa])):
                            continue
                        ca = int(owned_close_regions.get(oa, 0))
                        cb = int(owned_close_regions.get(ob, 0))
                        a_sole_moving = bool(obj_moving[ti, oa]) and not any(
                            resolved_pre_2b[hj, oa] for hj in range(n_hands) if hj != hi
                        )
                        b_sole_moving = bool(obj_moving[ti, ob]) and not any(
                            resolved_pre_2b[hj, ob] for hj in range(n_hands) if hj != hi
                        )
                        a_active_move = a_sole_moving or (bool(obj_moving[ti, oa]) and ca > 0 and ca >= cb)
                        b_active_move = b_sole_moving or (bool(obj_moving[ti, ob]) and cb > 0 and cb >= ca)
                        ka = (
                            not a_active_move,
                            -ca,
                            round(float(min_dist[ti, hi, oa]), 9),
                            str(object_ids[oa]),
                        )
                        kb = (
                            not b_active_move,
                            -cb,
                            round(float(min_dist[ti, hi, ob]), 9),
                            str(object_ids[ob]),
                        )
                        loser = ob if ka < kb else oa
                        if unm[hi, loser]:
                            drop_stack.add(loser)
                next_surv = [oi for oi in surviving if oi not in drop_stack]
                if next_surv:
                    surviving = next_surv

            surv_set = set(surviving)
            for oi in cands:
                if oi not in surv_set and unm[hi, oi]:
                    resolved[hi, oi] = False

        out[ti] = resolved

    # Suppress isolated 1-frame True spikes on unmeasured channels without EVER resurrecting
    # False->True (never reviving Stage 1/2 drops or raw==False frames) and without hand-order
    # dependence (evaluate drops simultaneously against a frozen snapshot).
    if n_frames >= 3:
        snap = out.copy()
        proposed_drop = np.zeros_like(snap, dtype=bool)
        for hi in range(n_hands):
            for oi in range(n_objects):
                if not unm[hi, oi]:
                    continue
                col = snap[:, hi, oi]
                proposed_drop[1:-1, hi, oi] = col[1:-1] & (~col[:-2]) & (~col[2:])
        for ti in range(1, n_frames - 1):
            for oi in range(n_objects):
                if not np.any(proposed_drop[ti, :, oi]):
                    continue
                if not bool(passive_env_supported[ti, oi]):
                    remaining = snap[ti, :, oi] & (~proposed_drop[ti, :, oi])
                    if not np.any(remaining):
                        proposed_drop[ti, :, oi] = False
        out[proposed_drop] = False

    # Stage 3: standalone stationary fly-by guard on unmeasured supported objects (requires exact triangle mesh).
    # Consistent with frozen REPLAY_CONTACT_COVERAGE = 0.50: if an unmeasured contact run on an
    # environment-supported object never moves the object AND never reaches within stationary_pos_m
    # on any frame while keeping median closest-region gap > support_clearance_m, drop the fly-by run.
    for hi in range(n_hands):
        for oi in range(n_objects):
            if not unm[hi, oi] or not has_mesh_obj[oi]:
                continue
            mask = out[:, hi, oi]
            i = 0
            while i < n_frames:
                if not mask[i]:
                    i += 1
                    continue
                j = i + 1
                while j < n_frames and mask[j]:
                    j += 1
                r0, r1 = i, j - 1
                i = j
                if not bool(np.all(passive_env_supported[r0 : r1 + 1, oi])):
                    continue
                if not _is_object_stationary_over_span(
                    object_poses[:, oi],
                    r0,
                    r1,
                    stationary_pos_m=float(stationary_pos_m),
                    stationary_rot_rad=float(stationary_rot_rad),
                ):
                    continue
                run_d = min_dist[r0 : r1 + 1, hi, oi]
                finite_d = run_d[np.isfinite(run_d)]
                if len(finite_d) == 0:
                    continue
                if float(np.min(finite_d)) > float(stationary_pos_m) and float(np.median(finite_d)) > float(support_clearance_m):
                    out[r0 : r1 + 1, hi, oi] = False

    return out
