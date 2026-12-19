"""Advisory phase-coverage diagnostics from native ``STEP_SERIES`` using frozen contract SSOT.

This module imports every replay cutoff, continuous interaction-span merger, core-window trim,
condition ID formatter, and bimanual overlap partitioner directly from
``core.frozen.phase_interactions`` so advisory coverage numbers match
``core.frozen.final_review.phase_review`` by construction. It is an advisory diagnostic over
recorded native step series and never replaces independent replay verification.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from core.frozen.phase_interactions import (
    REPLAY_CONTACT_COVERAGE,
    REPLAY_GRASP_GROUP_COVERAGE,
    REPLAY_GRASP_OPPOSITION_COVERAGE,
    REPLAY_REGRASP_UNION_COVERAGE,
    REPLAY_SUPPORT_COVERAGE,
    _bimanual_overlap_segments,
    core_bounds,
    hand_load_conditions,
    interaction_spans,
    span_core,
)

# Frozen SSOT replay coverage thresholds keyed by interaction role.
_ROLE_REPLAY_CUTOFF: Mapping[str, float] = {
    'contact': float(REPLAY_CONTACT_COVERAGE),
    'support': float(REPLAY_SUPPORT_COVERAGE),
    'regrasp': float(REPLAY_REGRASP_UNION_COVERAGE),
    'grasp': float(REPLAY_GRASP_GROUP_COVERAGE),
    'bimanual_grasp': float(REPLAY_GRASP_GROUP_COVERAGE),
}
_OPPOSITION_REPLAY_CUTOFF = float(REPLAY_GRASP_OPPOSITION_COVERAGE)

# Documented fallback defaults matching core/sim/object_contacts.py (0.05 N) and
# standard DEPLOYMENT.json phase evaluation policy (0.012 s) when scene policy is absent.
_DEFAULT_CONTACT_FORCE_N = 0.05
_DEFAULT_TRANSITION_GRACE_S = 0.012
_SEAM_TIME_TOL_S = 1e-6


def _validate_scalar_threshold(name: str, value: Any, *, allow_zero: bool) -> float:
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a real number, not bool')
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite real number: {value!r}') from exc
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        bound = 'nonnegative' if allow_zero else 'positive'
        raise ValueError(f'{name} must be finite and {bound}, got {value!r}')
    return out


def resolve_phase_policy(
    ctx: Any,
    *,
    force_n: float | None = None,
    grace_s: float | None = None,
) -> tuple[float, float, str]:
    """Resolve ``(force_n, grace_s, policy_source)`` from explicit args, live scene contract, or fallback."""
    scene = getattr(ctx, '_scene', None)
    # SSOT: Scene.__init__ stores the physical coupling contract (including policy.evaluation)
    # on scene.coupling_contract; fall back to scene.config only for synthetic contexts.
    coupling = getattr(scene, 'coupling_contract', None) if scene is not None else None
    cfg = getattr(scene, 'config', None) if scene is not None else None
    policy = (
        coupling.get('policy')
        if isinstance(coupling, Mapping) and isinstance(coupling.get('policy'), Mapping)
        else (cfg.get('policy') if isinstance(cfg, Mapping) else None)
    )
    eval_cfg = policy.get('evaluation') if isinstance(policy, Mapping) else None
    cls_cfg = policy.get('classification') if isinstance(policy, Mapping) else None

    sources: set[str] = set()
    if force_n is not None:
        eff_force = _validate_scalar_threshold('force_n', force_n, allow_zero=False)
        sources.add('explicit')
    else:
        raw_force = (
            eval_cfg.get('contact_force_n') if isinstance(eval_cfg, Mapping) and eval_cfg.get('contact_force_n') is not None
            else (cls_cfg.get('contact_force_n') if isinstance(cls_cfg, Mapping) else None)
        )
        if raw_force is not None:
            eff_force = _validate_scalar_threshold('policy.contact_force_n', raw_force, allow_zero=False)
            sources.add('scene_contract')
        else:
            eff_force = _DEFAULT_CONTACT_FORCE_N
            sources.add('default_fallback')

    if grace_s is not None:
        eff_grace = _validate_scalar_threshold('grace_s', grace_s, allow_zero=True)
        sources.add('explicit')
    else:
        raw_grace = eval_cfg.get('contact_transition_grace_s') if isinstance(eval_cfg, Mapping) else None
        if raw_grace is not None:
            eff_grace = _validate_scalar_threshold('policy.contact_transition_grace_s', raw_grace, allow_zero=True)
            sources.add('scene_contract')
        else:
            eff_grace = _DEFAULT_TRANSITION_GRACE_S
            sources.add('default_fallback')

    policy_source = next(iter(sources)) if len(sources) == 1 else 'mixed'
    return eff_force, eff_grace, policy_source


def read_coverage_slice(
    series: Mapping[str, Any],
    steps: int | None = None,
) -> tuple[np.ndarray, dict[tuple[str, str, str], np.ndarray]]:
    """Extract reference clock and per-``(hand, entity, region)`` normal loads from a native ``STEP_SERIES``."""
    if 'reference_times_s' not in series or 'contact_table' not in series:
        raise ValueError('STEP_SERIES is missing reference_times_s or contact_table')
    t = np.asarray(series['reference_times_s'], dtype=np.float64).reshape(-1)
    if steps is None:
        n = int(len(t))
    else:
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
            if isinstance(steps, float) and math.isfinite(steps) and int(steps) == steps:
                steps_int = int(steps)
            else:
                raise ValueError(f'steps must be a nonnegative integer control count, got {steps!r}')
        else:
            steps_int = int(steps)
        if steps_int < 0:
            raise ValueError(f'steps must be >= 0, got {steps_int}')
        n = steps_int + 1
    if n < 1 or n > len(t) or not bool(np.isfinite(t[:n]).all()) or bool(np.any(np.diff(t[:n]) < 0.0)):
        raise ValueError('Invalid native control count or non-monotonic/non-finite reference clock')

    ct = series['contact_table']
    if not isinstance(ct, Mapping) or 'step_offsets' not in ct:
        raise ValueError('Missing contact_table.step_offsets')
    raw_offsets = np.asarray(ct['step_offsets'], dtype=np.int64).reshape(-1)
    if len(raw_offsets) < n + 1:
        raise ValueError(f'Missing contact offsets: expected >= {n + 1}, got {len(raw_offsets)}')
    offsets = raw_offsets[: n + 1]
    counts = np.diff(offsets)
    if int(offsets[0]) < 0 or bool(np.any(counts < 0)):
        raise ValueError('Invalid negative or non-monotonic contact_table.step_offsets')

    s0, s1 = int(offsets[0]), int(offsets[n])
    hand_sides = ct['hand_side']
    obj_entities = ct['obj_entity']
    hand_regions = ct['hand_region']
    forces = np.asarray(ct['normal_force_n'], dtype=np.float64).reshape(-1)
    min_len = min(len(hand_sides), len(obj_entities), len(hand_regions), len(forces))
    if s1 > min_len:
        raise ValueError(f'contact_table offsets end at {s1} > column length {min_len}')
    sub_forces = forces[s0:s1]
    if sub_forces.size > 0 and not bool(np.isfinite(sub_forces).all()):
        raise ValueError('Non-finite normal_force_n in contact_table')
    if sub_forces.size > 0 and bool(np.any(sub_forces < 0.0)):
        raise ValueError('Negative normal_force_n in contact_table')

    idx = np.repeat(np.arange(n, dtype=np.int64), counts)
    lanes: dict[tuple[str, str, str], np.ndarray] = {}
    for row_i, h, e, r, f in zip(
        idx,
        hand_sides[s0:s1],
        obj_entities[s0:s1],
        hand_regions[s0:s1],
        sub_forces,
    ):
        key = (str(h), str(e), str(r))
        buf = lanes.get(key)
        if buf is None:
            buf = np.zeros(n, dtype=np.float64)
            lanes[key] = buf
        buf[int(row_i)] += float(f)
    return t[:n].copy(), lanes


def analyze_phase_coverage(
    contract: Mapping[str, Any],
    parts: Sequence[tuple[np.ndarray, Mapping[tuple[str, str, str], np.ndarray]]],
    *,
    dt_s: float,
    force_n: float,
    grace_s: float,
    policy_source: str = 'explicit',
) -> dict[str, Any]:
    """Compute frozen-SSOT replay coverage diagnostics for every contract span touching ``parts[-1]``."""
    dt = _validate_scalar_threshold('dt_s', dt_s, allow_zero=False)
    thr = _validate_scalar_threshold('force_n', force_n, allow_zero=False)
    grace = _validate_scalar_threshold('grace_s', grace_s, allow_zero=True)
    if not parts:
        raise ValueError('Expected at least one native STEP_SERIES slice')
    for before, after in zip(parts, parts[1:]):
        if abs(float(before[0][-1]) - float(after[0][0])) > _SEAM_TIME_TOL_S:
            raise ValueError('Discontinuous reference times across phase coverage slices')

    # Keep the incoming post-step state at each seam (avoid double-counting shared seam timestamp).
    t = np.concatenate([times[int(i > 0):] for i, (times, _) in enumerate(parts)])
    if len(t) == 0 or not bool(np.isfinite(t).all()) or bool(np.any(np.diff(t) < 0.0)):
        raise ValueError('Invalid stitched reference clock')
    start = float(parts[-1][0][0])
    results: list[dict[str, Any]] = []

    def _measure(
        name: str,
        span_ref: Mapping[str, Any],
        cutoff: float,
        sats: np.ndarray,
        groups: list[str],
    ) -> None:
        a, b = float(span_ref['reference_times_s'][0]), float(span_ref['reference_times_s'][1])
        if b < start or a > float(t[-1]):
            return
        lo, hi = core_bounds(span_ref, grace)
        core = span_core(span_ref, t, grace)
        times = t[core]
        hits = sats[core]
        n = int(len(hits))
        count = int(hits.sum())
        missing = bool(float(t[0]) > float(lo))
        closed = bool(float(t[-1]) >= float(hi))
        # Future native timestamps estimated at 1x reference speed; advisory only.
        through_hi = int(np.floor((hi - float(t[-1])) / dt + 1e-9))
        first = max(1, int(np.ceil((lo - float(t[-1])) / dt - 1e-9)))
        future = max(0, through_hi - first + 1)
        total = n + future
        required = int(np.ceil(cutoff * total - 1e-10)) if total > 0 else 0
        slack = count + future - required

        gaps = np.diff(np.r_[0, (~hits).astype(np.int64), 0])
        starts = np.flatnonzero(gaps == 1)
        ends = np.flatnonzero(gaps == -1)
        runs = [(int(j - i), float(times[i]), float(times[j - 1])) for i, j in zip(starts, ends)]
        worst = max(runs, default=None)
        over = np.flatnonzero(np.cumsum(~hits) > (total - required)) if total > 0 else np.empty(0, dtype=np.int64)

        if missing or total == 0:
            status = 'unknown'
        elif slack < 0:
            status = 'short' if closed else 'projected_short'
        elif closed:
            status = 'covered'
        elif n > 0 and count < cutoff * n:
            status = 'behind'
        else:
            status = 'in_progress'

        results.append(dict(
            metric=name,
            groups=groups,
            core_s=[float(lo), float(hi)],
            hits=count,
            samples=n,
            fraction=(float(count) / float(n)) if n > 0 else None,
            cutoff=float(cutoff),
            longest_miss=worst,
            missing_history=missing,
            closed=closed,
            status=status,
            future_1x=future,
            slack_1x=None if status == 'unknown' else int(slack),
            overrun_s=None if (missing or len(over) == 0) else float(times[int(over[0])]),
        ))

    entities = contract.get('entities')
    if not isinstance(entities, Mapping) or not entities:
        raise ValueError('No phase contract entities')

    for entity, phases in entities.items():
        bm_spans: list[dict[str, Any]] = []
        bm_sats: list[np.ndarray] = []
        bm_labels: list[list[str]] = []
        for span in interaction_spans(phases):
            a, b = float(span['reference_times_s'][0]), float(span['reference_times_s'][1])
            item = span['interaction']
            hand = str(item['hand'])
            role = str(item['role'])
            if (b < start or a > float(t[-1])) and role != 'bimanual_grasp':
                continue
            if role not in _ROLE_REPLAY_CUTOFF:
                raise ValueError(f'Unsupported phase interaction role {role!r}')
            cutoff = _ROLE_REPLAY_CUTOFF[role]
            conditions = hand_load_conditions(str(entity), span)
            all_sat = np.ones(len(t), dtype=bool)
            labels: list[str] = []
            for cond_id, group_regions in conditions:
                vals: list[np.ndarray] = []
                for i, (ts, lanes) in enumerate(parts):
                    v = np.zeros(len(ts), dtype=np.float64)
                    for region in group_regions:
                        lane = lanes.get((hand, str(entity), str(region)))
                        if lane is not None:
                            v += lane
                    vals.append(v[int(i > 0):])
                sat = np.concatenate(vals) >= thr
                all_sat &= sat
                label = f"{hand}:{'+'.join(str(r) for r in group_regions)}"
                labels.append(label)
                _measure(f'{cond_id}:coverage', span, cutoff, sat, [label])
            if role == 'grasp':
                prefix = f"phase:{entity}:{span['phase_indices'][0]}:{role}:{hand}"
                _measure(f'{prefix}:simultaneous_coverage', span, _OPPOSITION_REPLAY_CUTOFF, all_sat, labels)
            elif role == 'bimanual_grasp':
                bm_spans.append(span)
                bm_sats.append(all_sat)
                bm_labels.append(labels)

        for lo_seg, hi_seg, active_indices in _bimanual_overlap_segments(bm_spans):
            seg_ordinals = sorted({
                p for idx_bm in active_indices for p in bm_spans[idx_bm]['phase_indices']
                if float(phases[p]['reference_times_s'][1]) > lo_seg + 1e-12
                and float(phases[p]['reference_times_s'][0]) < hi_seg - 1e-12
            })
            seg_ordinal = seg_ordinals[0] if seg_ordinals else bm_spans[active_indices[0]]['phase_indices'][0]
            if len(active_indices) >= 2:
                joint = np.sum([bm_sats[idx_bm] for idx_bm in active_indices], axis=0) >= 2
            else:
                joint = np.zeros(len(t), dtype=bool)
            seg_labels = [lbl for idx_bm in active_indices for lbl in bm_labels[idx_bm]]
            _measure(
                f'phase:{entity}:{seg_ordinal}:bimanual_grasp:opposition',
                dict(reference_times_s=[lo_seg, hi_seg]),
                _OPPOSITION_REPLAY_CUTOFF,
                joint,
                seg_labels,
            )

    return dict(
        observed_s=[float(t[0]), float(t[-1])],
        row_start_s=start,
        force_n=thr,
        grace_s=grace,
        policy_source=policy_source,
        metrics=results,
    )


def _state_integration_sha256(series: Mapping[str, Any] | None, row_idx: int) -> str:
    """Compute canonical ``<f8`` SHA-256 of ``series['state_integration'][row_idx]`` (matches native_eval SSOT)."""
    if not isinstance(series, Mapping) or 'state_integration' not in series:
        return ''
    arr = np.asarray(series['state_integration'], dtype='<f8')
    if arr.ndim != 2 or row_idx < 0 or row_idx >= int(arr.shape[0]):
        return ''
    row = np.ascontiguousarray(arr[row_idx], dtype='<f8')
    if not bool(np.isfinite(row).all()):
        return ''
    return hashlib.sha256(row.tobytes()).hexdigest()


def _row_start_state_sha256(row_obj: Any, series: Mapping[str, Any] | None) -> str:
    """Resolve authoritative physical start-state SHA-256 from ``STEP_SERIES`` or candidate metadata."""
    sha = _state_integration_sha256(series, 0)
    if sha:
        return sha
    if hasattr(row_obj, 'as_candidate'):
        try:
            cand = row_obj.as_candidate()
            cand_sha = str(getattr(cand, 'start_state_digest', '') or '').strip()
            if cand_sha:
                return cand_sha
        except (AttributeError, TypeError, ValueError):
            pass
    return str(getattr(row_obj, 'start_state_digest', '') or '').strip()


def collect_phase_coverage(
    ctx: Any,
    kin_api: Any,
    row: Any,
    *,
    steps: int | None = None,
    history: bool = True,
    force_n: float | None = None,
    grace_s: float | None = None,
) -> dict[str, Any]:
    """Resolve live row + optional committed history prefixes and run ``analyze_phase_coverage``."""
    row_obj, ss = kin_api._row_series(row)
    if ss is None:
        raise ValueError('Need a RolloutResult with saved native STEP_SERIES')
    meta = ctx.meta
    contract = meta.get('phase_contract')
    if not isinstance(contract, Mapping) or not contract.get('entities'):
        raise ValueError('No phase contract')

    eff_force, eff_grace, policy_source = resolve_phase_policy(ctx, force_n=force_n, grace_s=grace_s)
    parts: list[tuple[np.ndarray, dict[tuple[str, str, str], np.ndarray]]] = [read_coverage_slice(ss, steps)]
    start = float(parts[0][0][0])
    needed = min(
        (
            float(sp['reference_times_s'][0])
            for phases in contract['entities'].values()
            for sp in interaction_spans(phases)
            if float(sp['reference_times_s'][0]) < start <= float(sp['reference_times_s'][1])
        ),
        default=start,
    )
    warnings: list[str] = []
    if history and needed < start:
        expected_state_sha = _row_start_state_sha256(row_obj, ss)
        for entry in reversed(meta.get('committed_history') or ()):
            if float(parts[0][0][0]) <= needed:
                break
            try:
                actual_end = entry['actual_end']
                end = float(actual_end['reference_time_s'])
                if end > start + _SEAM_TIME_TOL_S:
                    continue
                if abs(end - float(parts[0][0][0])) > _SEAM_TIME_TOL_S:
                    warnings.append('Missing contiguous committed prefix')
                    break
                entry_end_sha = str(actual_end.get('state_sha256') or '').strip()
                if expected_state_sha and entry_end_sha and entry_end_sha != expected_state_sha:
                    warnings.append('Prefix start_state_digest mismatch (branch diverged)')
                    break
                br = ctx.load_batch(entry['batch_ref'])
                prev_row, saved = kin_api._row_series(br.by_id[entry['candidate_id']])
                if saved is None or prev_row.compiled_digest != entry['compiled_digest']:
                    warnings.append('Missing or mismatched prefix series')
                    break
                prefix_steps = int(entry['new_native_steps'])
                saved_end_sha = _state_integration_sha256(saved, prefix_steps)
                if expected_state_sha:
                    if saved_end_sha and saved_end_sha != expected_state_sha:
                        warnings.append('Prefix end state_integration mismatch (branch diverged)')
                        break
                    if not entry_end_sha and not saved_end_sha:
                        warnings.append('Prefix missing end state_sha256 for seam verification')
                        break
                part = read_coverage_slice(saved, prefix_steps)
                origin = entry['start_ref']
                raw_origin_t = origin.get('reference_time_s')
                if raw_origin_t is not None:
                    expected = float(raw_origin_t)
                elif origin.get('kind') == 'formal_reset':
                    expected = 0.0
                else:
                    raise KeyError('start_ref.reference_time_s')
                if abs(float(part[0][-1]) - end) > _SEAM_TIME_TOL_S or abs(float(part[0][0]) - expected) > _SEAM_TIME_TOL_S:
                    warnings.append('Prefix clock mismatch')
                    break
                parts.insert(0, part)
                expected_state_sha = (
                    _state_integration_sha256(saved, 0)
                    or str(origin.get('state_sha256') or '').strip()
                    or _row_start_state_sha256(prev_row, saved)
                )
            except (KeyError, ValueError, TypeError, FileNotFoundError, OSError) as exc:
                warnings.append(f'Prefix unavailable: {exc}')
                break

    report = analyze_phase_coverage(
        contract,
        parts,
        dt_s=float(meta['dt_s']),
        force_n=eff_force,
        grace_s=eff_grace,
        policy_source=policy_source,
    )
    return dict(report, warnings=warnings, prefix_count=len(parts) - 1)


__all__ = [
    'analyze_phase_coverage',
    'collect_phase_coverage',
    'read_coverage_slice',
    'resolve_phase_policy',
]
