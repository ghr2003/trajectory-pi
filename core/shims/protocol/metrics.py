"""Minimal predicate vocabulary validation for Core authority checks."""
from .errors import require

ROWS = {
    ("coupling", "mode"): (["1"],),
    ("semantic", "inside_margin"): (["m"],),
    ("wrist", "force_norm"): (["N"],),
    ("wrist", "torque_norm"): (["N*m"],),
    ("penetration", "max_depth"): (["m"],),
    ("clearance", "min"): (["m"],),
    ("surface", "load"): (["N"],),
    ("surface", "first_supported"): (["actual_s", "reference_s"],),
    ("surface", "unsupported_duration"): (["actual_s"],),
    ("collision", "normal_load"): (["N"],),
    ("object", "position_error"): (["m"],),
    ("object", "rotation_error"): (["rad"],),
    ("object", "angular_velocity_world"): (["rad/s"],),
    ("estimated", "angular_velocity_world"): (["rad/s"],),
    ("control", "tracking_error"): (["rad"],),
    ("joint", "position_error"): (["rad", "m"],),
    ("joint", "position"): (["rad", "m"],),
    ("joint", "velocity"): (["rad/s", "m/s"],),
    ("events", "time_gap"): (["actual_s", "reference_s"],),
}


def validate_predicate(p):
    parts = p["metric"].split(":")
    key = (parts[0], parts[-1])
    require(key in ROWS and len(parts) >= (4 if key[0] == "events" else 3),
            "unsupported_predicate", "Metric is not installed: " + p["metric"])
    allowed_units = ROWS[key][0]
    temporal = p["reducer"] in ("integral", "duration", "observed_duration", "longest_contiguous_duration")
    if temporal:
        require(p.get("schema") == "trajectory.predicate.v2" and p.get("metric_unit") in allowed_units
                and p.get("time_basis") in ("actual", "reference") and p.get("integration_rule") == "left_hold_v1",
                "predicate_semantics_required", "Temporal predicates require v2 metric_unit, time_basis and left_hold_v1")
        time_unit = p["time_basis"] + "_s"
        expected = p["metric_unit"] + "*" + time_unit if p["reducer"] == "integral" else time_unit
        require(p["unit"] == expected, "schema_mismatch", "Temporal predicate output unit must be " + expected)
        if p["reducer"] in ("duration", "longest_contiguous_duration"):
            require(p.get("condition", {}).get("unit") == p["metric_unit"],
                    "predicate_semantics_required", "Condition duration requires metric units")
    else:
        require(p["unit"] in allowed_units, "schema_mismatch", "Predicate unit differs from measured metric")
    require(p["window"]["reference_end_s"] >= p["window"]["reference_start_s"], "schema_mismatch", "Predicate window reversed")
    return p
