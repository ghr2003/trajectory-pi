"""Minimal JSON-schema builder primitives for Core protocol shims."""


def obj(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def arr(items, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum}


S = {"type": "string", "minLength": 1}
N = {"type": "number"}
POS = {"type": "number", "exclusiveMinimum": 0}
V3 = dict(arr(N, 3), maxItems=3)
REF = obj({"artifact_id": S, "sha256": S, "schema": S, "json_pointer": {"type": "string"}}, ("artifact_id",))
WINDOW = obj({"reference_start_s": N, "reference_end_s": N}, ("reference_start_s", "reference_end_s"))
TRAJECTORY_MODE = {"enum": ["reference_residual", "local_absolute"]}
PREDICATE = obj(
    {
        "metric": S, "window": WINDOW, "schema": {"const": "trajectory.predicate.v2"},
        "metric_unit": S,
        "condition": obj({"comparison": {"enum": ["lt", "le", "gt", "ge", "eq"]}, "value": N, "unit": S}, ("comparison", "value", "unit")),
        "time_basis": {"enum": ["actual", "reference"]},
        "integration_rule": {"const": "left_hold_v1"},
        "reducer": {"enum": ["min", "max", "mean", "integral", "first", "last", "duration", "observed_duration", "longest_contiguous_duration"]},
        "comparison": {"enum": ["lt", "le", "gt", "ge", "eq"]},
        "value": N, "unit": S, "minimum_coverage": {"type": "number", "minimum": 0, "maximum": 1},
        "baseline": {"enum": ["absolute", "difference"]}, "threshold_source": S,
        "onset_min_duration_s": {"type": "number", "minimum": 0},
    },
    ("metric", "window", "reducer", "comparison", "value", "unit", "minimum_coverage", "threshold_source"),
)
