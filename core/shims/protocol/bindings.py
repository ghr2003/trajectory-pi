"""Canonical identities; hashes never upgrade old physics or predicted states."""
from decimal import Decimal
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
from .errors import require


def canonical(value):
    def encode(item):
        if item is None:
            return "null"
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, Integral):
            return str(int(item))
        if isinstance(item, Real):
            num = float(item)
            if not math.isfinite(num):
                raise ValueError("Nonfinite canonical number")
            if num == 0:
                return "0"
            raw = repr(num).lower()
            if 1e-6 <= abs(num) < 1e21:
                raw = format(Decimal(raw), "f")
                return raw.rstrip("0").rstrip(".") if "." in raw else raw
            coef, exp = raw.split("e")
            return coef.removesuffix(".0") + "e" + ("+" if int(exp) >= 0 else "-") + str(abs(int(exp)))
        if isinstance(item, str):
            return json.dumps(item, ensure_ascii=False)
        if isinstance(item, (list, tuple)):
            return "[" + ",".join(encode(v) for v in item) + "]"
        if isinstance(item, dict):
            if not all(isinstance(k, str) for k in item):
                raise TypeError("Canonical object keys must be strings")
            return "{" + ",".join(encode(k) + ":" + encode(item[k]) for k in sorted(item, key=lambda k: k.encode("utf-16-be"))) + "}"
        raise TypeError("Unsupported canonical value: " + type(item).__name__)
    return encode(value).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def resolve_file_ref(ref, parent):
    rel = Path(ref["path"])
    require(not rel.is_absolute() and ".." not in rel.parts, "binding_mismatch", "Expected a relative immutable file reference")
    path = (Path(parent) / rel).resolve()
    require(path.is_file() and file_digest(path) == ref["sha256"], "binding_mismatch", "Immutable dependency missing or changed")
    return path
