"""Strict finite JSON/schema validation without numerical or Harness imports."""
import json
import math
from numbers import Integral, Real
import re
from .errors import ProtocolError, require


def _validate(value, schema, path, registry, issues):
    if isinstance(schema, str):
        if registry is None:
            from .schemas import SCHEMAS
            registry = SCHEMAS
        require(schema in registry, "schema_mismatch", "Unknown schema " + schema)
        schema = registry[schema]
    if "$ref" in schema:
        return _validate(value, schema["$ref"].removeprefix("#/$defs/"), path, registry, issues)

    def check(ok, keyword, message, **detail):
        if not ok:
            issues.append(dict(path=path, keyword=keyword, message=message, **detail))

    for kw in ("oneOf", "anyOf"):
        if kw in schema:
            branches = []
            for idx, choice in enumerate(schema[kw]):
                errs = []
                _validate(value, choice, path, registry, errs)
                consts = {k: v["const"] for k, v in choice.get("properties", {}).items() if "const" in v}
                m = sum(value.get(k) == v for k, v in consts.items()) if isinstance(value, dict) else 0
                c = sum(k in value and value[k] != v for k, v in consts.items()) if isinstance(value, dict) else 0
                r = len(set(choice.get("required", [])) & set(value)) if isinstance(value, dict) else 0
                branches.append((c, -m, len(errs), -r, idx, errs, consts))
            acc = [b for b in branches if not b[5]]
            if not acc:
                best = min(branches, key=lambda b: b[:5]) if branches else None
                check(False, kw, "No matching schema branch")
                if best:
                    issues.extend(best[5])
            elif kw == "oneOf" and len(acc) != 1:
                check(False, kw, "More than one schema branch matched")
    for part in schema.get("allOf", ()):
        _validate(value, part, path, registry, issues)
    if "const" in schema:
        check(value == schema["const"], "const", "Incorrect constant", expected=schema["const"])
    if "enum" in schema:
        check(value in schema["enum"], "enum", "Unsupported value", allowed=schema["enum"])
    kind = schema.get("type")
    checks = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str), "integer": isinstance(value, Integral) and not isinstance(value, bool), "number": isinstance(value, Real) and not isinstance(value, bool), "boolean": type(value) is bool, "null": value is None}
    if kind and not checks.get(kind, False):
        check(False, "type", "Must be " + kind)
        return
    if kind == "object":
        missing = sorted(set(schema.get("required", [])) - set(value))
        check(not missing, "required", "Missing required fields", fields=missing)
        props, extra = schema.get("properties", {}), schema.get("additionalProperties", True)
        unknown = sorted(str(k) for k in set(value) - set(props))
        check(extra is not False or not unknown, "additionalProperties", "Unknown fields", fields=unknown)
        for k, item in value.items():
            if k in props:
                _validate(item, props[k], f"{path}.{k}", registry, issues)
            elif isinstance(extra, dict):
                _validate(item, extra, f"{path}.{k}", registry, issues)
    if kind == "array":
        check(schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", float("inf")), "items", "Invalid array length")
        if schema.get("uniqueItems"):
            check(len({repr(v) for v in value}) == len(value), "uniqueItems", "Duplicate items")
        for i, item in enumerate(value):
            _validate(item, schema.get("items", {}), f"{path}[{i}]", registry, issues)
    if kind == "string":
        check(schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", float("inf")), "length", "Invalid string length")
        if "pattern" in schema:
            check(re.search(schema["pattern"], value) is not None, "pattern", "Invalid identifier")
    if kind in ("integer", "number"):
        for k, ok in [("minimum", lambda b: value >= b), ("maximum", lambda b: value <= b), ("exclusiveMinimum", lambda b: value > b), ("exclusiveMaximum", lambda b: value < b)]:
            if k in schema:
                check(ok(schema[k]), k, "Outside " + k)


def validate(value, schema, path="$", registry=None):
    issues = []

    def finite(item, loc):
        if isinstance(item, Real) and not isinstance(item, bool) and not math.isfinite(item):
            issues.append(dict(path=loc, keyword="finite", message="Must be finite"))
        elif isinstance(item, dict):
            if not all(isinstance(k, str) for k in item):
                issues.append(dict(path=loc, keyword="keys", message="Keys must be strings"))
            for k, ch in item.items():
                finite(ch, f"{loc}.{k}")
        elif isinstance(item, list):
            for i, ch in enumerate(item):
                finite(ch, f"{loc}[{i}]")

    finite(value, path)
    _validate(value, schema, path, registry, issues)
    if issues:
        vis = issues[:64]
        raise ProtocolError("schema_mismatch", "; ".join(f"{i['path']}: {i['message']}" for i in vis[:8]), contract_help=dict(issues=vis, total_issues=len(issues)))
    return value


def strict_loads(text):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "schema_mismatch", "Duplicate JSON field " + k)
            out[k] = v
        return out

    def invalid(v):
        raise ProtocolError("schema_mismatch", "Non-finite JSON number " + v)

    result = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    validate(result, {})
    return result
