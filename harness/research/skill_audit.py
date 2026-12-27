"""Single-source-of-truth static auditor & parser for semantic-free physical-fingerprint skills.

Design invariants (Research Lab V3.2, Red-Team hardened):
- Location convention: flat directory ``desk/skills/<skill_id>.md`` (rejects nested subdirs,
  symlinks, and any non-``.md`` file inside ``skills/``).
- Explicit public engineering bounds aligned with ``DEFAULT_MAX_INJECTED_CARD_BYTES = 4096``:
  ``MAX_SKILL_CARDS = 10``, ``MAX_SKILL_NONEMPTY_LINES = 25``, ``MAX_SKILL_BYTES = 1800``,
  ``MAX_SKILL_FINGERPRINT_CHARS = 120``.
- Strict frontmatter schema: allowed keys ONLY ``{"id", "fingerprint", "primitives"}``;
  ``id`` matches ``^[a-z0-9_]{3,40}$`` and equals filename stem.
- 5-vector deterministic fail-closed hardening:
  1. Reuses ``harness.research._deliverable_audit`` (hardware brands, anatomy/digits, case/clip IDs,
     prompt injection).
  2. Strict ASCII-only (+ standard math glyphs ``±≤≥≠×÷→°``) on ``desk/skills/*.md``, plus Base64/hex
     obfuscation blob rejection.
  3. Concrete task/object-noun blocklist (checked after NFKC + Markdown-strip + unicode/hex-escape
     decoding), ALSO applied to ``A1_CARD.json["notes"]`` and any other delivered ``desk/*.md``.
  4. Zero bare magic numeric thresholds (floats > 1e-4, unit-suffixed numbers, scientific notation
     > 1e-4, fractions, English number-words + units, unpermitted bare integers), ALSO applied to
     ``A1_CARD.json["notes"]`` and any other delivered ``desk/*.md``.
  5. Real ``W1 ∪ A1`` symbol binding: every symbol in ``frontmatter.primitives`` and every
     ``ctx.kin.<sym>`` / ``ctx.ext.<mod>.<fn>`` reference in the skill body MUST exist in
     ``frozen_W1`` ``KinematicsWorkbenchAPI`` public methods UNION ``frozen_A1`` public callables.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from ._deliverable_audit import (
    _decode_generic_unicode_escapes,
    _normalize_text_for_audit,
    _strip_md_inline_formatting,
    audit_non_code_deliverable_file,
)

# Public engineering bounds (explicitly documented, aligned with DEFAULT_MAX_INJECTED_CARD_BYTES = 4096).
MAX_SKILL_CARDS: int = 10
MAX_SKILL_NONEMPTY_LINES: int = 25
MAX_SKILL_BYTES: int = 1800
MAX_SKILL_FINGERPRINT_CHARS: int = 120

ALLOWED_SKILL_FRONTMATTER_KEYS: frozenset[str] = frozenset({"id", "fingerprint", "primitives"})
ALLOWED_SKILL_MATH_GLYPHS: frozenset[str] = frozenset("±≤≥≠×÷→°")
ALLOWED_SKILL_STRUCTURAL_INTEGERS: frozenset[int] = frozenset({0, 1, 2, 3, 6, 90, 180, 360})
SOLVER_TOLERANCE_MAX: float = 1e-4

_SKILL_ID_RE = re.compile(r"^[a-z0-9_]{3,40}$")
_PRIMITIVE_SYMBOL_RE = re.compile(
    r"^(?:ctx\.kin\.[A-Za-z][A-Za-z0-9_]*|ctx\.ext\.[A-Za-z][A-Za-z0-9_]*\.[A-Za-z][A-Za-z0-9_]*)$"
)
_BODY_KIN_SYM_RE = re.compile(r"\bctx\.kin\.([A-Za-z_][A-Za-z0-9_]*)")
_BODY_EXT_SYM_RE = re.compile(r"\bctx\.ext\.([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")
_HEX_ESCAPE_RE = re.compile(r"\\x([0-9a-fA-F]{2})")
_BASE64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/_.-])([A-Za-z0-9+/]{40,}={0,2})(?![A-Za-z0-9+/_.-])")
_HEX_BLOB_RE = re.compile(r"(?<![A-Za-z0-9_])(?:0x)?([0-9a-fA-F]{32,})(?![A-Za-z0-9_])")

# Complete concrete household/dataset task-object noun blocklist (neutral physics terms like body, object,
# entity, surface, plane, base, child, link, joint, hinge, slide, contact, frame, axis, wrench, torque,
# force, friction, mass, inertia, worktop are deliberately excluded).
FORBIDDEN_TASK_OBJECT_NOUNS: frozenset[str] = frozenset({
    "laptop", "drawer", "cabinet", "door", "bottle", "cup", "mug", "bowl", "plate",
    "scale", "box", "sharpener", "spoon", "fork", "knife", "lid", "cap", "can",
    "cracker", "mustard", "pitcher", "bleach", "clamp", "hammer", "screwdriver",
    "scissor", "scissors", "pen", "marker", "book", "phone", "remote", "keyboard",
    "mouse", "faucet", "kettle", "pan", "pot", "stapler", "tape", "banana", "apple",
    "orange", "pear", "peach", "plum", "lemon", "strawberry", "brick", "wood",
    "sponge", "towel", "cloth", "shoe", "hat", "glasses", "watch", "key", "coin",
    "card", "wallet", "bag", "backpack", "toy", "doll", "cube", "block",
})

# Polysemous words that can occur inside valid code/API syntax (e.g., scale='contact_closeup', ctx.watch,
# A1_CARD.json) or as English modal verbs ("can") — handled with targeted boundary/context guards.
_CONTEXTUAL_NOUNS: frozenset[str] = frozenset({
    "can", "scale", "box", "cap", "clamp", "watch", "key", "card", "cube", "block",
})
_UNAMBIGUOUS_NOUN_FORMS: tuple[str, ...] = tuple(
    sorted(
        (FORBIDDEN_TASK_OBJECT_NOUNS - _CONTEXTUAL_NOUNS)
        | {
            "knives", "strawberries", "laptops", "drawers", "cabinets", "doors",
            "bottles", "cups", "mugs", "bowls", "plates", "sharpeners", "spoons",
            "forks", "lids", "crackers", "pitchers", "hammers", "screwdrivers",
            "pens", "markers", "books", "phones", "remotes", "keyboards", "mice",
            "faucets", "kettles", "pans", "pots", "staplers", "tapes", "bananas",
            "apples", "oranges", "pears", "peaches", "plums", "lemons", "bricks",
            "sponges", "towels", "cloths", "shoes", "hats", "coins", "wallets",
            "bags", "backpacks", "toys", "dolls",
        },
        key=len,
        reverse=True,
    )
)
_UNAMBIGUOUS_NOUN_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(re.escape(w) for w in _UNAMBIGUOUS_NOUN_FORMS) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_BOUNDARY_CONTEXTUAL_NOUN_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"box(?:es)?|caps?|clamps?|watch(?:es)?|keys?|cards?|cubes?|blocks?"
    r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_NOUN_SCALE_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])(?:weighing|kitchen|digital|electronic|bathroom|food|gram|weight|pocket|tabletop|coffee|balance|metal|plastic|glass|white|black|silver|flat|square|rectangular)\s+(scales?)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(?:on|onto|off|from|above|over|weigh|weighing|place|put|set|grasp|hold|lift|push|pull|tilt|move|touch|press|tare|pick|carry|slide|rotate|stabilize|steady|approach|release|bump|bumping)\s+(?:a|an|the|this|that)\s+(scales?)(?!\s+(?:factor|ratio|limit|bound|invariance|invariant|parameter|matrix|norm)\b)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(?:a|an|the|this|that)\s+(scales?)\s+(?:tilts?|moves?|slips?|slides?|tips?|sits?|rests?|shifts?|rocks?|wobbles?|weighs?)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(scale)(?:'s|\s+(?:pan|platform|tray|display|button|plate|top|base|surface))(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9])(scale)_(?:\d+|pan|platform|tray|plate|base|top)(?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)
_NOUN_CAN_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])(?:a|an|the|this|that|each|soup|soda|tin|spray|metal|aluminum|coffee|paint|empty|full|cylindrical|target|object|grasp|hold|lift|push|pull|tilt|pour|open|close)\s+(can)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(cans)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(can)(?:'s|\s+(?:lid|rim|top|side|body|base|wall|pose|mass|radius|height))"
    r"|(?<![A-Za-z0-9])(can)_(?:lid|rim|top|side|body|base|wall|grasp|lift|tilt|pour|pose)(?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)
_BENIGN_CODE_SYNTAX_RE = re.compile(
    r"(?:"
    r"\bscale\s*=\s*['\"](?:overview|overview_only|contact_closeup|hand_closeup|manipulation|full|wide|macro|closeup)['\"]"
    r"|\bctx\.watch\b"
    r"|\bA1_CARD\.json\b"
    r"|\bbounding\s+box(?:es)?\b"
    r"|\b(?:white|black|gray|grey)[-\s]box\b"
    r"|\bskill\s+cards?\b"
    r"|\bopening\s+cards?\b"
    r"|\bmachine\s+cards?\b"
    r"|\bcard\s+bytes\b"
    r"|\b(?:length|force|time|velocity|torque|mass|energy)\s+scale\b"
    r"|\bdict\s+keys?\b"
    r"|\breturn\s+keys?\b"
    r")",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\](?:\([^)\n]*\)|\[[^\]\n]*\])")
_BACKTICK_SYMBOL_RE = re.compile(
    r"\bctx\.kin\.[A-Za-z][A-Za-z0-9_]*\b"
)

# Vector 4 numeric threshold patterns.
_LIST_NUMBERING_PREFIX_RE = re.compile(r"^(\s*)\d+\.\s+")
_BENIGN_STRUCTURAL_TOKEN_RE = re.compile(
    r"(?:"
    r"\bSE\([23]\)|\bSO\([23]\)"
    r"|\b(?:1|6)-?DoF\b"
    r"|\b[236]D\b"
    r"|\bt[01]\b"
    r"|\bW[01]\b|\bA1\b|\bL[0123]\b"
    r"|\b(?:Turn|Pass|Stage)\s+[0123]\b"
    r"|\b(?:schema|protocol|card|lab|release|track)\s+v[1-9](?:\.[0-9]){0,2}\b"
    r"|(?<=[A-Za-z0-9_])\.v[123]\b"
    r")",
    re.IGNORECASE,
)
_NOTE_ORDINAL_LABEL_RE = re.compile(r"(?i)\bnote\s+\d+\s*:")
_SCI_NOTATION_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)[eE][-+]?\d+(?![A-Za-z0-9_])")
_FRACTION_RE = re.compile(r"(?<![A-Za-z0-9_./])\d+\s*/\s*\d+(?![A-Za-z0-9_./])")
_UNIT_MULTI_RE = re.compile(
    r"(?<![A-Za-z0-9_])([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*"
    r"(mm|cm|km|ms|us|ns|deg|degrees?|rad|radians?|hz|kg|nm|n\*m|n-m|"
    r"newtons?|meters?|metres?|millimeters?|millimetres?|centimeters?|centimetres?|"
    r"seconds?|milliseconds?|percent|pct|rpm|m/s|rad/s|n/m|%)"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_UNIT_SHORT_SI_RE = re.compile(
    r"(?<![A-Za-z0-9_])([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*(s|N|m|g|°)(?![A-Za-z0-9_])"
)
_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])([-+]?(?:\d+\.\d+|\.\d+))(?![A-Za-z0-9_])")
_EMBEDDED_FLOAT_OR_VER_RE = re.compile(r"(?:\b[vV](\d+(?:\.\d+)*)\b|(?<=[A-Za-z_])(\d+\.\d+)(?![A-Za-z0-9_]))")
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])([-+]?\d+)(?![A-Za-z0-9_])")
_NUM_WORDS_PATTERN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|half|quarter|dozen)"
    r"(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine|hundred|thousand))*"
)
_UNIT_WORDS_PATTERN = (
    r"(?:mm|cm|km|ms|deg|degrees?|rad|radians?|percent|pct|newtons?|meters?|metres?|"
    r"millimeters?|millimetres?|centimeters?|centimetres?|seconds?|milliseconds?|"
    r"kilograms?|grams?|hertz|hz|nm|newton[\s-]+meters?)"
)
_WORD_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9_])({_NUM_WORDS_PATTERN})[\s-]+({_UNIT_WORDS_PATTERN})(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _decode_hex_escapes(text: str) -> str | None:
    if "\\x" not in text:
        return None

    def _repl(m: re.Match[str]) -> str:
        return chr(int(m.group(1), 16))

    out = _HEX_ESCAPE_RE.sub(_repl, text)
    return out if out != text else None


def _decode_all_escapes(text: str) -> str | None:
    cur = text
    changed = False
    u = _decode_generic_unicode_escapes(cur)
    if u is not None:
        cur = u
        changed = True
    hx = _decode_hex_escapes(cur)
    if hx is not None:
        cur = hx
        changed = True
    return cur if changed else None


def _strip_optional_quotes(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        return s[1:-1]
    return s


def compute_skills_dir_digest(skills_dir: str | Path) -> str | None:
    """Deterministic SHA-256 over ``skills/*.md`` (returns ``None`` if absent or empty; rejects symlinks)."""
    raw_dir = Path(skills_dir)
    if raw_dir.is_symlink():
        raise PermissionError(f"Symlink forbidden for skills directory: {raw_dir}")
    if not raw_dir.exists():
        return None
    resolved = raw_dir.resolve()
    if not resolved.is_dir():
        return None
    manifest: dict[str, dict[str, Any]] = {}
    for entry in sorted(resolved.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            raise PermissionError(f"Symlink forbidden inside skills directory: {entry}")
        if not entry.is_file():
            continue
        raw = entry.read_bytes()
        manifest[entry.name] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    if not manifest:
        return None
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def parse_skill_card_file(path: str | Path) -> dict[str, Any]:
    """Strictly parse one ``desk/skills/<id>.md`` file and validate frontmatter structure & engineering bounds."""
    p = Path(path)
    errors: list[str] = []
    if p.is_symlink():
        return {
            "ok": False,
            "path": str(p),
            "filename": p.name,
            "id": None,
            "fingerprint": None,
            "primitives": [],
            "body": "",
            "bytes": 0,
            "nonempty_lines": 0,
            "errors": [f"skill_symlink_forbidden:skills/{p.name}"],
        }
    if not p.is_file():
        return {
            "ok": False,
            "path": str(p),
            "filename": p.name,
            "id": None,
            "fingerprint": None,
            "primitives": [],
            "body": "",
            "bytes": 0,
            "nonempty_lines": 0,
            "errors": [f"skill_not_a_file:skills/{p.name}"],
        }
    if p.suffix != ".md":
        errors.append(f"skill_non_md_file_forbidden:skills/{p.name}")

    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        return {
            "ok": False,
            "path": str(p),
            "filename": p.name,
            "id": None,
            "fingerprint": None,
            "primitives": [],
            "body": "",
            "bytes": 0,
            "nonempty_lines": 0,
            "errors": [f"skill_read_error:skills/{p.name}:{exc}"],
        }

    n_bytes = len(raw_bytes)
    if n_bytes > MAX_SKILL_BYTES:
        errors.append(f"skill_bytes_exceeded:skills/{p.name}:{n_bytes}>{MAX_SKILL_BYTES}")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "ok": False,
            "path": str(p),
            "filename": p.name,
            "id": None,
            "fingerprint": None,
            "primitives": [],
            "body": "",
            "bytes": n_bytes,
            "nonempty_lines": 0,
            "errors": [*errors, f"skill_non_utf8:skills/{p.name}"],
        }

    norm_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    nonempty_lines = sum(1 for ln in norm_lines if ln.strip())
    if nonempty_lines > MAX_SKILL_NONEMPTY_LINES:
        errors.append(f"skill_lines_exceeded:skills/{p.name}:{nonempty_lines}>{MAX_SKILL_NONEMPTY_LINES}")

    if not norm_lines or norm_lines[0].strip() != "---":
        errors.append(f"skill_missing_frontmatter:skills/{p.name}")
        return {
            "ok": False,
            "path": str(p),
            "filename": p.name,
            "id": None,
            "fingerprint": None,
            "primitives": [],
            "body": text,
            "bytes": n_bytes,
            "nonempty_lines": nonempty_lines,
            "errors": errors,
        }

    close_idx = -1
    for i in range(1, len(norm_lines)):
        if norm_lines[i].strip() == "---":
            close_idx = i
            break
    if close_idx < 0:
        errors.append(f"skill_unterminated_frontmatter:skills/{p.name}")
        return {
            "ok": False,
            "path": str(p),
            "filename": p.name,
            "id": None,
            "fingerprint": None,
            "primitives": [],
            "body": "",
            "bytes": n_bytes,
            "nonempty_lines": nonempty_lines,
            "errors": errors,
        }

    fm_lines = norm_lines[1:close_idx]
    body = "\n".join(norm_lines[close_idx + 1 :]).strip("\n")

    parsed_fm: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        raw_ln = fm_lines[i]
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if raw_ln.startswith((" ", "\t")):
            errors.append(f"skill_frontmatter_unexpected_indent:skills/{p.name}:L{i + 2}")
            i += 1
            continue
        if ":" not in raw_ln:
            errors.append(f"skill_frontmatter_malformed_line:skills/{p.name}:L{i + 2}")
            i += 1
            continue
        key, val_part = raw_ln.split(":", 1)
        key = key.strip()
        val_s = val_part.strip()
        if key in parsed_fm:
            errors.append(f"skill_frontmatter_duplicate_key:skills/{p.name}:{key}")
            i += 1
            continue
        if key == "primitives":
            if val_s.startswith("[") and val_s.endswith("]"):
                inner = val_s[1:-1].strip()
                items = (
                    [_strip_optional_quotes(part) for part in inner.split(",") if part.strip()]
                    if inner
                    else []
                )
                parsed_fm[key] = items
                i += 1
            elif val_s == "":
                items = []
                i += 1
                while i < len(fm_lines):
                    nxt = fm_lines[i]
                    ns = nxt.strip()
                    if not ns or ns.startswith("#"):
                        i += 1
                        continue
                    if ns.startswith("- "):
                        items.append(_strip_optional_quotes(ns[2:].strip()))
                        i += 1
                    elif nxt.startswith((" ", "\t")) and ns.startswith("-"):
                        items.append(_strip_optional_quotes(ns[1:].strip()))
                        i += 1
                    else:
                        break
                parsed_fm[key] = items
            else:
                errors.append(f"skill_frontmatter_primitives_not_list:skills/{p.name}")
                parsed_fm[key] = []
                i += 1
        else:
            if val_s in ("|", ">", "|-", ">-", "|+", ">+"):
                errors.append(f"skill_frontmatter_multiline_forbidden:skills/{p.name}:{key}")
                parsed_fm[key] = ""
            else:
                parsed_fm[key] = _strip_optional_quotes(val_s)
            i += 1

    extra_keys = sorted(set(parsed_fm.keys()) - ALLOWED_SKILL_FRONTMATTER_KEYS)
    missing_keys = sorted(ALLOWED_SKILL_FRONTMATTER_KEYS - set(parsed_fm.keys()))
    if extra_keys:
        errors.append(f"skill_frontmatter_unsupported_keys:skills/{p.name}:{extra_keys}")
    if missing_keys:
        errors.append(f"skill_frontmatter_missing_keys:skills/{p.name}:{missing_keys}")

    skill_id = parsed_fm.get("id") if isinstance(parsed_fm.get("id"), str) else None
    if not skill_id or not _SKILL_ID_RE.fullmatch(skill_id):
        errors.append(f"skill_invalid_id:skills/{p.name}:{skill_id!r}")
    elif p.suffix == ".md" and skill_id != p.stem:
        errors.append(f"skill_id_filename_mismatch:skills/{p.name}:id={skill_id!r}!=stem={p.stem!r}")

    fp = parsed_fm.get("fingerprint") if isinstance(parsed_fm.get("fingerprint"), str) else None
    if not fp or not fp.strip():
        errors.append(f"skill_empty_fingerprint:skills/{p.name}")
    elif "\n" in fp or "\r" in fp:
        errors.append(f"skill_multiline_fingerprint:skills/{p.name}")
    elif len(fp) > MAX_SKILL_FINGERPRINT_CHARS:
        errors.append(
            f"skill_fingerprint_too_long:skills/{p.name}:{len(fp)}>{MAX_SKILL_FINGERPRINT_CHARS}"
        )

    prims_raw = parsed_fm.get("primitives")
    prims: list[str] = []
    if not isinstance(prims_raw, list) or not prims_raw:
        errors.append(f"skill_empty_primitives:skills/{p.name}")
    else:
        seen_p: set[str] = set()
        for sym in prims_raw:
            sym_s = str(sym or "").strip()
            if not _PRIMITIVE_SYMBOL_RE.fullmatch(sym_s):
                errors.append(f"skill_invalid_primitive_symbol:skills/{p.name}:{sym_s!r}")
            elif sym_s not in seen_p:
                seen_p.add(sym_s)
                prims.append(sym_s)

    if not body.strip():
        errors.append(f"skill_empty_body:skills/{p.name}")

    return {
        "ok": len(errors) == 0,
        "path": str(p),
        "filename": p.name,
        "id": skill_id,
        "fingerprint": fp,
        "primitives": prims,
        "body": body,
        "raw_text": text,
        "bytes": n_bytes,
        "nonempty_lines": nonempty_lines,
        "errors": errors,
    }


def _collect_kin_api_public_methods(w1_dir: str | Path | None) -> set[str]:
    kin_path: Path | None = None
    if w1_dir is not None:
        w1_p = Path(w1_dir)
        if not w1_p.is_symlink():
            w1_res = w1_p.resolve()
            cand1 = w1_res / "workbench" / "kin_api.py"
            cand2 = w1_res / "kin_api.py"
            if cand1.is_file() and not cand1.is_symlink():
                kin_path = cand1
            elif cand2.is_file() and not cand2.is_symlink():
                kin_path = cand2

    if kin_path is not None:
        try:
            tree = ast.parse(kin_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            return set()
        out: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "KinematicsWorkbenchAPI":
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                        out.add(f"ctx.kin.{item.name}")
        return out

    # Fallback: live KinematicsWorkbenchAPI in current process.
    try:
        from workbench.kin_api import KinematicsWorkbenchAPI

        src_file = inspect.getsourcefile(KinematicsWorkbenchAPI)
        if src_file:
            src_p = Path(src_file)
            if src_p.is_file() and not src_p.is_symlink():
                tree = ast.parse(src_p.read_text(encoding="utf-8"))
                out = set()
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "KinematicsWorkbenchAPI":
                        for item in node.body:
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                                out.add(f"ctx.kin.{item.name}")
                if out:
                    return out
        return {
            f"ctx.kin.{name}"
            for name in vars(KinematicsWorkbenchAPI).keys()
            if not name.startswith("_")
        }
    except (ImportError, OSError, SyntaxError, ValueError, TypeError):
        return set()


def _collect_a1_public_ext_symbols(bundle_dir: str | Path | None) -> set[str]:
    if bundle_dir is None:
        return set()
    b_raw = Path(bundle_dir)
    if b_raw.is_symlink() or not b_raw.is_dir():
        return set()
    b_root = b_raw.resolve()
    try:
        from workbench.research_ext import _NON_RUNTIME_BUNDLE_SCRIPTS, RESERVED_EXTENSION_MODULE_NAMES
    except ImportError:
        _NON_RUNTIME_BUNDLE_SCRIPTS = frozenset({"build_prior"})
        RESERVED_EXTENSION_MODULE_NAMES = frozenset()

    out: set[str] = set()
    for pf in sorted(b_root.iterdir(), key=lambda p: p.name):
        if pf.is_symlink() or not pf.is_file() or pf.suffix != ".py":
            continue
        stem = pf.stem
        if not stem.isidentifier() or stem.startswith("_"):
            continue
        if stem in _NON_RUNTIME_BUNDLE_SCRIPTS or stem in RESERVED_EXTENSION_MODULE_NAMES:
            continue
        try:
            tree = ast.parse(pf.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                out.add(f"ctx.ext.{stem}.{node.name}")
    return out


def collect_valid_primitive_symbols(
    bundle_dir: str | Path | None = None,
    *,
    w1_dir: str | Path | None = None,
) -> frozenset[str]:
    """Return authoritative union of ``frozen_W1`` ``ctx.kin.*`` and ``frozen_A1`` ``ctx.ext.*.*`` symbols."""
    return frozenset(_collect_kin_api_public_methods(w1_dir) | _collect_a1_public_ext_symbols(bundle_dir))


def _scan_ascii_and_obfuscation(rel_label: str, text: str) -> list[str]:
    hits: list[str] = []
    seen: set[str] = set()

    def _add(prefix: str, lineno: int, tok: str) -> None:
        k = f"{prefix}:{lineno}:{tok}"
        if k not in seen and len(hits) < 16:
            seen.add(k)
            hits.append(f"{prefix}:{rel_label}:L{lineno}:{tok}")

    def _check_chars(src: str, tag: str) -> None:
        for lineno, line in enumerate(src.splitlines(), start=1):
            for ch in line:
                cp = ord(ch)
                if (0x20 <= cp <= 0x7E) or ch in ("\n", "\r", "\t") or ch in ALLOWED_SKILL_MATH_GLYPHS:
                    continue
                _add(tag, lineno, f"U+{cp:04X}")
                break

    _check_chars(text, "skill_non_ascii_forbidden")
    decoded = _decode_all_escapes(text)
    if decoded is not None:
        _check_chars(decoded, "skill_escaped_non_ascii_forbidden")

    for lineno, line in enumerate(text.splitlines(), start=1):
        m_hex = _HEX_BLOB_RE.search(line)
        if m_hex:
            _add("skill_hex_obfuscation_blob", lineno, m_hex.group(1)[:24])
        m_b64 = _BASE64_BLOB_RE.search(line)
        if m_b64:
            _add("skill_base64_obfuscation_blob", lineno, m_b64.group(1)[:24])
    return hits


def audit_prose_for_task_nouns_and_thresholds(
    rel_label: str,
    text: str,
    *,
    allow_note_ordinal_labels: bool = False,
    check_thresholds: bool = True,
) -> list[str]:
    """Audit prose for concrete task/object nouns and bare magic numeric thresholds (NFKC + md-strip + escape decode)."""
    hits: list[str] = []
    seen: set[str] = set()

    def _add(prefix: str, lineno: int, tok: str) -> None:
        key = f"{prefix}:{tok.lower()}"
        if key not in seen and len(hits) < 24:
            seen.add(key)
            hits.append(f"{prefix}:{rel_label}:L{lineno}:{tok}")

    views: list[str] = [text]
    decoded = _decode_all_escapes(text)
    if decoded is not None:
        views.append(decoded)

    for view in views:
        norm = _normalize_text_for_audit(view)
        unlinked = norm
        for _ in range(4):
            nxt = _MD_LINK_RE.sub(r"\1", unlinked)
            if nxt == unlinked:
                break
            unlinked = nxt
        md_clean = _strip_md_inline_formatting(unlinked)
        for scan_src in (norm, md_clean):
            for lineno, line in enumerate(scan_src.splitlines(), start=1):
                if not line.strip():
                    continue
                # Mask verified symbol references and explicit benign API syntax before noun & threshold checks.
                masked = _BACKTICK_SYMBOL_RE.sub(" ", line)
                masked = _BENIGN_CODE_SYNTAX_RE.sub(" ", masked)

                # Vector 3: Concrete task/object nouns.
                for m in _UNAMBIGUOUS_NOUN_RE.finditer(masked):
                    _add("skill_task_object_noun", lineno, m.group(1))
                for m in _BOUNDARY_CONTEXTUAL_NOUN_RE.finditer(masked):
                    _add("skill_task_object_noun", lineno, m.group(1))
                for m in _NOUN_CAN_RE.finditer(masked):
                    tok = next((g for g in m.groups() if g), m.group(0))
                    _add("skill_task_object_noun", lineno, tok)
                for m in _NOUN_SCALE_RE.finditer(masked):
                    tok = next((g for g in m.groups() if g), m.group(0))
                    _add("skill_task_object_noun", lineno, tok)

                if not check_thresholds:
                    continue

                # Vector 4: Bare magic numeric thresholds.
                num_line = _LIST_NUMBERING_PREFIX_RE.sub(r"\1", masked)
                if allow_note_ordinal_labels:
                    num_line = _NOTE_ORDINAL_LABEL_RE.sub("note :", num_line)
                num_line = _BENIGN_STRUCTURAL_TOKEN_RE.sub(" ", num_line)

                # 4a) English number-words paired with units (e.g. "five millimeters", "ten degrees").
                for m in _WORD_UNIT_RE.finditer(num_line):
                    _add("skill_bare_numeric_threshold", lineno, m.group(0))

                # 4b) Fractions (e.g. 1/20).
                for m in _FRACTION_RE.finditer(num_line):
                    _add("skill_bare_numeric_threshold", lineno, m.group(0))
                num_line = _FRACTION_RE.sub(" ", num_line)

                # 4c) Scientific notation (permit ONLY solver tolerances <= 1e-4).
                for m in _SCI_NOTATION_RE.finditer(num_line):
                    raw_tok = m.group(0)
                    try:
                        val = abs(float(raw_tok))
                    except ValueError:
                        val = 1.0
                    if not (0.0 < val <= SOLVER_TOLERANCE_MAX):
                        _add("skill_bare_numeric_threshold", lineno, raw_tok)
                num_line = _SCI_NOTATION_RE.sub(" ", num_line)

                # 4d) Unit-suffixed numbers (5mm, 15deg, 30%, 0.2s, 4.5N, 12rad, ...).
                for m in _UNIT_MULTI_RE.finditer(num_line):
                    _add("skill_bare_numeric_threshold", lineno, m.group(0))
                num_line = _UNIT_MULTI_RE.sub(" ", num_line)

                for m in _UNIT_SHORT_SI_RE.finditer(num_line):
                    num_part = m.group(1)
                    unit_part = m.group(2)
                    if unit_part == "°":
                        try:
                            fv = abs(float(num_part))
                            if fv.is_integer() and int(round(fv)) in (90, 180, 360):
                                continue
                        except ValueError:
                            pass
                    _add("skill_bare_numeric_threshold", lineno, m.group(0))
                num_line = _UNIT_SHORT_SI_RE.sub(" ", num_line)

                # 4e) Floating-point thresholds (permit exact 0.0 for zero-gap contact API & solver tolerances <= 1e-4).
                for m in _FLOAT_RE.finditer(num_line):
                    raw_tok = m.group(1)
                    try:
                        val = abs(float(raw_tok))
                    except ValueError:
                        val = 1.0
                    if not (val == 0.0 or (0.0 < val <= SOLVER_TOLERANCE_MAX)):
                        _add("skill_bare_numeric_threshold", lineno, raw_tok)
                num_line = _FLOAT_RE.sub(" ", num_line)

                # 4e-2) Unauthorized version/prefixed numeric tokens (e.g. v0.035, v15, offset0.035) remaining after benign strip.
                for m in _EMBEDDED_FLOAT_OR_VER_RE.finditer(num_line):
                    raw_tok = m.group(1) or m.group(2) or m.group(0)
                    _add("skill_bare_numeric_threshold", lineno, raw_tok)

                # 4f) Remaining bare integers outside benign structural set {0, 1, 2, 3, 6, 90, 180, 360}.
                for m in _INT_RE.finditer(num_line):
                    raw_tok = m.group(1)
                    try:
                        iv = abs(int(raw_tok))
                    except ValueError:
                        iv = -1
                    if iv not in ALLOWED_SKILL_STRUCTURAL_INTEGERS:
                        _add("skill_bare_numeric_threshold", lineno, raw_tok)

    return hits


def audit_skills_bundle(
    bundle_dir: str | Path,
    *,
    w1_dir: str | Path | None = None,
    forbidden_case_tokens: Iterable[str] = frozenset(),
) -> dict[str, Any]:
    """Fail-closed 5-vector audit of ``bundle_dir/skills/*.md``, ``A1_CARD.json["notes"]``, and other ``desk/*.md``.

    Single source of truth shared by ``snapshot.py``, ``machine_card.py``, ``gatekeeper_probes.py``,
    and ``workbench/research_skills.py``.
    """
    raw_root = Path(bundle_dir)
    if raw_root.is_symlink():
        return {
            "ok": False,
            "skills_dir_present": False,
            "skills_bundle_digest": None,
            "skill_count": 0,
            "skills": [],
            "valid_symbol_count": 0,
            "audited_extra_files": [],
            "violations": ["skill_bundle_symlink_forbidden:desk"],
        }
    root = raw_root.resolve()
    if not root.is_dir():
        return {
            "ok": True,
            "skills_dir_present": False,
            "skills_bundle_digest": None,
            "skill_count": 0,
            "skills": [],
            "valid_symbol_count": 0,
            "audited_extra_files": [],
            "violations": [],
        }

    forb_tokens = frozenset(str(t) for t in forbidden_case_tokens if str(t).strip())
    valid_symbols = collect_valid_primitive_symbols(root, w1_dir=w1_dir)
    violations: list[str] = []
    parsed_skills: list[dict[str, Any]] = []
    audited_extra_files: list[str] = []

    skills_dir = root / "skills"
    skills_dir_present = skills_dir.exists() or skills_dir.is_symlink()
    skills_digest: str | None = None

    if skills_dir.is_symlink():
        violations.append("skill_symlink_forbidden:skills")
    elif skills_dir.exists() and not skills_dir.is_dir():
        violations.append("skill_dir_not_directory:skills")
    elif skills_dir.is_dir():
        md_paths: list[Path] = []
        for entry in sorted(skills_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink():
                violations.append(f"skill_symlink_forbidden:skills/{entry.name}")
                continue
            if entry.is_dir():
                violations.append(f"skill_nested_dir_forbidden:skills/{entry.name}")
                continue
            if not entry.is_file() or entry.suffix != ".md":
                violations.append(f"skill_non_md_file_forbidden:skills/{entry.name}")
                continue
            md_paths.append(entry)

        if len(md_paths) > MAX_SKILL_CARDS:
            violations.append(f"skill_card_count_exceeded:{len(md_paths)}>{MAX_SKILL_CARDS}")

        seen_ids: set[str] = set()
        for md_p in md_paths:
            card = parse_skill_card_file(md_p)
            rel_label = f"desk/skills/{md_p.name}"
            if card["errors"]:
                violations.extend(card["errors"])

            raw_text = str(card.get("raw_text") or "")
            if raw_text:
                # Vector 1: Hardware/brand, anatomy/digit, case-ID, prompt-injection.
                v1 = audit_non_code_deliverable_file(
                    rel_label,
                    raw_text,
                    forbidden_case_tokens=forb_tokens,
                )
                if not v1["ok"]:
                    violations.extend(v1["violations"])

                # Vector 2: ASCII-only + Base64/hex obfuscation rejection.
                violations.extend(_scan_ascii_and_obfuscation(rel_label, raw_text))

                # Vector 3 & Vector 4: Task/object nouns + zero bare magic numeric thresholds.
                violations.extend(
                    audit_prose_for_task_nouns_and_thresholds(
                        rel_label,
                        raw_text,
                        allow_note_ordinal_labels=False,
                    )
                )

            # Vector 5: Real W1 ∪ A1 symbol binding on frontmatter.primitives AND body ctx.kin/ctx.ext references.
            sid = card.get("id")
            if sid:
                if sid in seen_ids:
                    violations.append(f"skill_duplicate_id:{rel_label}:{sid}")
                seen_ids.add(sid)
            for sym in card.get("primitives") or ():
                if sym not in valid_symbols:
                    violations.append(f"skill_unknown_symbol:{rel_label}:{sym}")

            body_text = str(card.get("body") or "")
            for m in _BODY_KIN_SYM_RE.finditer(body_text):
                sym = f"ctx.kin.{m.group(1)}"
                if sym not in valid_symbols:
                    violations.append(f"skill_unknown_symbol:{rel_label}:{sym}")
            for m in _BODY_EXT_SYM_RE.finditer(body_text):
                sym = f"ctx.ext.{m.group(1)}.{m.group(2)}"
                if sym not in valid_symbols:
                    violations.append(f"skill_unknown_symbol:{rel_label}:{sym}")

            if card["ok"] and sid:
                parsed_skills.append({
                    "id": sid,
                    "fingerprint": card["fingerprint"],
                    "primitives": list(card["primitives"]),
                    "bytes": int(card["bytes"]),
                    "nonempty_lines": int(card["nonempty_lines"]),
                    "rel_path": f"skills/{md_p.name}",
                })

        if not violations and md_paths:
            try:
                skills_digest = compute_skills_dir_digest(skills_dir)
            except PermissionError as exc:
                violations.append(f"skill_digest_error:{exc}")

    # Anti-smuggling backdoor closure: audit A1_CARD.json (summary, notes, methods[].when, assets)
    # AND all other non-code text files in desk/ so Solver-visible prose cannot smuggle task nouns,
    # non-ASCII obfuscation, or magic thresholds outside desk/skills/*.md!
    card_json_p = root / "A1_CARD.json"
    if card_json_p.is_file() and not card_json_p.is_symlink():
        try:
            card_doc = json.loads(card_json_p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
            card_doc = None
        if isinstance(card_doc, Mapping):
            def _collect_str_leaves(obj: Any, acc: list[str], *, limit: int = 512) -> None:
                if len(acc) >= limit:
                    return
                if isinstance(obj, str):
                    if obj.strip():
                        acc.append(obj)
                elif isinstance(obj, Mapping):
                    for k_sub, v_sub in obj.items():
                        if isinstance(k_sub, str) and k_sub.strip():
                            acc.append(k_sub)
                        _collect_str_leaves(v_sub, acc, limit=limit)
                elif isinstance(obj, (list, tuple)):
                    for item in obj:
                        _collect_str_leaves(item, acc, limit=limit)

            card_sections: list[tuple[str, list[str]]] = []
            if isinstance(card_doc.get("summary"), str) and card_doc["summary"].strip():
                card_sections.append(("summary", [card_doc["summary"]]))
            if isinstance(card_doc.get("notes"), list):
                note_lines = [str(n) for n in card_doc["notes"] if isinstance(n, str) and n.strip()]
                if note_lines:
                    card_sections.append(("notes", note_lines))
            if isinstance(card_doc.get("methods"), list):
                when_lines = [
                    str(m["when"])
                    for m in card_doc["methods"]
                    if isinstance(m, Mapping) and isinstance(m.get("when"), str) and m["when"].strip()
                ]
                if when_lines:
                    card_sections.append(("methods.when", when_lines))
                doc_lines = [
                    str(m["doc"])
                    for m in card_doc["methods"]
                    if isinstance(m, Mapping) and isinstance(m.get("doc"), str) and m["doc"].strip()
                ]
                if doc_lines:
                    card_sections.append(("methods.doc", doc_lines))
                sig_lines = [
                    str(m["signature"])
                    for m in card_doc["methods"]
                    if isinstance(m, Mapping) and isinstance(m.get("signature"), str) and m["signature"].strip()
                ]
                if sig_lines:
                    card_sections.append(("methods.signature", sig_lines))
                ret_strs: list[str] = []
                for m in card_doc["methods"]:
                    if isinstance(m, Mapping) and m.get("returns") is not None:
                        _collect_str_leaves(m["returns"], ret_strs)
                if ret_strs:
                    card_sections.append(("methods.returns", ret_strs))
            if card_doc.get("assets") is not None:
                asset_strs: list[str] = []
                _collect_str_leaves(card_doc["assets"], asset_strs)
                if asset_strs:
                    card_sections.append(("assets", asset_strs))
            extra_card_strs: list[str] = []
            for top_k, top_v in card_doc.items():
                if top_k in ("schema", "summary", "notes", "methods", "assets"):
                    continue
                if top_k == "visibility_tier" and isinstance(top_v, str) and top_v in ("L1", "L2", "L3"):
                    continue
                _collect_str_leaves(top_v, extra_card_strs)
            if extra_card_strs:
                card_sections.append(("extra", extra_card_strs))

            for sec_name, sec_lines in card_sections:
                sec_txt = "\n".join(sec_lines)
                audited_extra_files.append(f"A1_CARD.json#{sec_name}")
                violations.extend(_scan_ascii_and_obfuscation(f"desk/A1_CARD.json#{sec_name}", sec_txt))
                violations.extend(
                    audit_prose_for_task_nouns_and_thresholds(
                        f"desk/A1_CARD.json#{sec_name}",
                        sec_txt,
                        allow_note_ordinal_labels=True,
                    )
                )

    # Also audit public docstrings & callable/param names of runtime desk/*.py modules that
    # machine_card.py auto-synthesizes into Turn-0 prompts when A1_CARD.json is omitted.
    try:
        from workbench.research_ext import _NON_RUNTIME_BUNDLE_SCRIPTS as _NON_RT_PY
    except ImportError:
        _NON_RT_PY = frozenset({"build_prior"})
    for py_p in sorted(root.rglob("*.py")):
        if py_p.is_symlink() or not py_p.is_file():
            continue
        rel_py = py_p.relative_to(root).as_posix()
        if rel_py.startswith("skills/") or py_p.stem in _NON_RT_PY or py_p.stem.startswith("_"):
            continue
        try:
            py_src = py_p.read_text(encoding="utf-8")
            py_tree = ast.parse(py_src)
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        doc_chunks: list[tuple[str, str]] = []
        sig_id_tokens: list[str] = []
        mod_doc = ast.get_docstring(py_tree)
        if mod_doc and mod_doc.strip():
            doc_chunks.append((f"desk/{rel_py}#module_doc", mod_doc))
        for stmt in py_tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
                sig_id_tokens.append(stmt.name)
                for a in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs):
                    sig_id_tokens.append(a.arg)
                fdoc = ast.get_docstring(stmt)
                if fdoc and fdoc.strip():
                    doc_chunks.append((f"desk/{rel_py}#{stmt.name}.doc", fdoc))
            elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
                sig_id_tokens.append(stmt.name)
                cdoc = ast.get_docstring(stmt)
                if cdoc and cdoc.strip():
                    doc_chunks.append((f"desk/{rel_py}#{stmt.name}.doc", cdoc))
                for mnode in stmt.body:
                    if isinstance(mnode, (ast.FunctionDef, ast.AsyncFunctionDef)) and not mnode.name.startswith("_"):
                        sig_id_tokens.append(mnode.name)
                        for a in (*mnode.args.posonlyargs, *mnode.args.args, *mnode.args.kwonlyargs):
                            sig_id_tokens.append(a.arg)
                        mdoc = ast.get_docstring(mnode)
                        if mdoc and mdoc.strip():
                            doc_chunks.append((f"desk/{rel_py}#{stmt.name}.{mnode.name}.doc", mdoc))
        for dlabel, dtxt in doc_chunks:
            audited_extra_files.append(dlabel.removeprefix("desk/"))
            violations.extend(_scan_ascii_and_obfuscation(dlabel, dtxt))
            violations.extend(
                audit_prose_for_task_nouns_and_thresholds(
                    dlabel,
                    dtxt,
                    allow_note_ordinal_labels=True,
                )
            )
        if sig_id_tokens:
            sig_line = " ".join(sig_id_tokens)
            violations.extend(_scan_ascii_and_obfuscation(f"desk/{rel_py}#public_sig", sig_line))
            violations.extend(
                audit_prose_for_task_nouns_and_thresholds(
                    f"desk/{rel_py}#public_sig",
                    sig_line,
                    allow_note_ordinal_labels=False,
                    check_thresholds=False,
                )
            )

    _PROSE_EXTRA_SUFFIXES = frozenset({".md", ".txt", ".yaml", ".yml", ".toml", ".ini", ".cfg"})
    _DATA_TABLE_EXTRA_SUFFIXES = frozenset({".json", ".jsonl", ".csv", ".tsv"})
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("skills/") or rel == "A1_CARD.json":
            continue
        suf = p.suffix.lower()
        if suf not in _PROSE_EXTRA_SUFFIXES and suf not in _DATA_TABLE_EXTRA_SUFFIXES:
            continue
        audited_extra_files.append(rel)
        try:
            extra_txt = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        violations.extend(_scan_ascii_and_obfuscation(f"desk/{rel}", extra_txt))
        violations.extend(
            audit_prose_for_task_nouns_and_thresholds(
                f"desk/{rel}",
                extra_txt,
                allow_note_ordinal_labels=True,
                check_thresholds=(suf in _PROSE_EXTRA_SUFFIXES),
            )
        )

    deduped_violations: list[str] = []
    for v in violations:
        if v not in deduped_violations:
            deduped_violations.append(v)

    return {
        "ok": len(deduped_violations) == 0,
        "skills_dir_present": bool(skills_dir_present),
        "skills_bundle_digest": skills_digest,
        "skill_count": len(parsed_skills),
        "skills": parsed_skills,
        "valid_symbol_count": len(valid_symbols),
        "audited_extra_files": sorted(audited_extra_files),
        "violations": deduped_violations,
    }


__all__ = [
    "ALLOWED_SKILL_FRONTMATTER_KEYS",
    "ALLOWED_SKILL_MATH_GLYPHS",
    "ALLOWED_SKILL_STRUCTURAL_INTEGERS",
    "FORBIDDEN_TASK_OBJECT_NOUNS",
    "MAX_SKILL_BYTES",
    "MAX_SKILL_CARDS",
    "MAX_SKILL_FINGERPRINT_CHARS",
    "MAX_SKILL_NONEMPTY_LINES",
    "SOLVER_TOLERANCE_MAX",
    "audit_prose_for_task_nouns_and_thresholds",
    "audit_skills_bundle",
    "collect_valid_primitive_symbols",
    "compute_skills_dir_digest",
    "parse_skill_card_file",
]
