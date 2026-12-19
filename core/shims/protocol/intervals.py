"""Left-hold interval semantics for native evidence and batched CUDA evidence."""
import math
from .errors import require


def compare(value, condition):
    threshold = condition["value"]
    return {
        "lt": value < threshold, "le": value <= threshold,
        "gt": value > threshold, "ge": value >= threshold, "eq": value == threshold,
    }[condition["comparison"]]


def native_intervals(p, actual, reference, values, known):
    require(len(actual) == len(reference) == len(values) == len(known),
            "insufficient_observation", "Interval arrays differ")
    window = p["window"]
    a, b = window["reference_start_s"], window["reference_end_s"]
    total = observed = satisfied = integral = longest = run = 0.0
    for i in range(len(actual) - 1):
        dt = actual[i + 1] - actual[i]
        dr = reference[i + 1] - reference[i]
        require(math.isfinite(dt) and dt > 0 and math.isfinite(dr) and dr >= 0,
                "insufficient_observation", "Invalid canonical clock interval")
        fraction = (1.0 if a <= reference[i] <= b else 0.0) if dr == 0 else max(
            0.0, min(1.0, (b - reference[i]) / dr) - max(0.0, (a - reference[i]) / dr)
        )
        length = fraction * (dt if p["time_basis"] == "actual" else dr)
        total += length
        ok = (known[i] and known[i + 1] and values[i] is not None
              and values[i + 1] is not None and math.isfinite(values[i]) and math.isfinite(values[i + 1]))
        if not ok or fraction == 0:
            run = 0.0
            continue
        observed += length
        integral += length * values[i]
        holds = compare(values[i], p["condition"]) if p.get("condition") else True
        if holds:
            satisfied += length
            run += length
            longest = max(longest, run)
        else:
            run = 0.0
    return dict(
        satisfied_duration_s=satisfied, observed_duration_s=observed,
        window_duration_s=total, unknown_duration_s=total - observed,
        coverage_fraction=observed / total if total > 0 else 0.0,
        integral=integral, longest_contiguous_duration=longest,
    )
