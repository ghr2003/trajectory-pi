"""Pure causal prefix boundary helpers used by Pass 1."""
import math

CAUSAL_LOOP_DEFAULTS = dict(
    pre_onset_lead_s=0.12,
    min_partial_advance_s=0.20,
    checkpoint_grid_s=0.04,
    continuation_horizon_s=0.25,
    polish_generations_after_admissible=1,
)


def physical_onset_time(attempt):
    """Use only an observed precursor or a measured deviation at the window start."""
    autopsy = attempt.get('physical_autopsy') or {}
    value = autopsy.get('reference_time_s')
    if autopsy.get('status') in ('observed_divergence', 'at_window_start') and type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def causal_prefix_limits(attempt, data, policy):
    """Reference-clock limits on a prefix of a later-failing native trace."""
    refs = data['reference_time_s']
    failure_step = next((i for i, ok in enumerate(data['qualification']) if ok is not True), None)
    if failure_step is None:
        return None
    failure = refs[failure_step]
    advance = policy.get('min_partial_advance_s', CAUSAL_LOOP_DEFAULTS['min_partial_advance_s'])
    return dict(
        onset_s=physical_onset_time(attempt),
        failure_s=failure,
        safe_end_s=failure - continuation_horizon(policy),
        minimum_end_s=refs[0] + advance,
    )


def continuation_horizon(policy):
    return max(.25, policy.get('continuation_horizon_s', CAUSAL_LOOP_DEFAULTS['continuation_horizon_s']))


def rolling_boundary_step(count, dt, policy):
    return count - math.ceil(continuation_horizon(policy) / dt - 1e-9)


def commit_boundary_steps(attempt, data, policy, task_end_s, dt):
    """Reference-clock admission with sufficient retained native steps for the probe."""
    from bisect import bisect_left, bisect_right
    count = data['native_steps']
    refs = data['reference_time_s']
    full = attempt['formal']['full_window_qualified']
    if full and refs[-1] >= task_end_s - 1e-9:
        return range(count, count + 1) if count > 0 and refs[-1] > refs[0] + 1e-9 else range(0)
    minimum = refs[0] + policy.get('min_partial_advance_s', CAUSAL_LOOP_DEFAULTS['min_partial_advance_s'])
    if full:
        upper = rolling_boundary_step(count, dt, policy)
    else:
        limits = causal_prefix_limits(attempt, data, policy)
        if limits is None:
            return range(0)
        first_bad = next(i for i, ok in enumerate(data['qualification']) if ok is not True)
        upper = min(
            first_bad - 1,
            bisect_right(refs, limits['safe_end_s'] + 1e-9) - 1,
            first_bad - math.ceil(continuation_horizon(policy) / dt - 1e-9) - 1,
        )
    return range(max(1, bisect_left(refs, minimum - 1e-9), bisect_right(refs, refs[0] + 1e-9)), upper + 1)
