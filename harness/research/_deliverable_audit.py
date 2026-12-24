"""Static Red-Line #1, anti-memorization, and prompt-injection auditor for non-code deliverables.

Single source of truth shared by ``harness.research.snapshot`` (freeze gate) and
``harness.research.machine_card`` (``render-ext-card`` / ``l0-ext-smoke``) so that pure
non-code knowledge assets (``A1_CARD.json``, ``*.md``, ``*.json``, ``*.txt``, ``*.yaml``,
``*.csv``) delivered into Arm B's opening surface obey the exact same generalization and
safety discipline as delivered Python code.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Mapping, Sequence

import numpy as np

# Textual file suffixes audited when delivered under frozen_A1/.
AUDITED_NON_CODE_TEXT_SUFFIXES: frozenset[str] = frozenset({
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".csv",
    ".tsv",
    ".toml",
    ".ini",
    ".cfg",
})

# Hardware/brand tokens beyond actuator tokens (caught case-insensitively with word boundaries).
_NON_CODE_HARDWARE_BRAND_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"sharpa|allegro|shadow[_-]?hand|inspire[_-]?hand|leap[_-]?hand|xhand"
    r"|ability[_-]?hand|dex[_-]?hand|barrett[_-]?hand|schunk[_-]?svh|qb[_-]?hand"
    r"|franka|fr3[_-]?duo|w01[_-]?urdf|sharpa[_-]?wave"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

# Strict anatomical digit tokens or explicit multi-joint anatomical suffixes.
_NON_CODE_STRICT_ANATOMY_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"thumb|pinky|phalanx|phalanges|knuckle"
    r"|cmc[_-](?:aa|fe|flex|abd)|mcp[_-](?:aa|fe|flex|abd)"
    r"|pip[_-](?:aa|fe|flex|abd)|dip[_-](?:aa|fe|flex|abd)|ip[_-](?:aa|fe|flex|abd)"
    r"|(?:thumb|index|middle|ring|pinky|little)[_-](?:cmc|mcp|pip|dip|ip|fingertip|dp|pp|mp)"
    r"|(?:left|right)[_-](?:thumb|index|middle|ring|pinky|palm)"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

# Uppercase anatomical joint-axis abbreviations (avoids matching English words like "dip in force" or "pip install").
_NON_CODE_UPPER_JOINT_ABBREV_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(CMC|MCP|PIP|DIP|MCP_AA|MCP_FE|CMC_AA|CMC_FE)(?:[^A-Za-z0-9]|$)"
)

# Generic dataset clip / dev / sealed / entity ID smuggling patterns (anti-memorization).
_CASE_AND_ENTITY_ID_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])("
    r"DEV_[A-Z0-9_]{3,}"
    r"|SEALED_[A-Z0-9_]{3,}"
    r"|O\d{2}_\d{4}_\d{5}"
    r"|oi2_s\d{2}_[a-z0-9_]{3,}"
    r"|taco_[a-z]+_\d{2,}"
    r"|v\d{2}_oi2_[a-z0-9_]{3,}"
    r"|bench_[a-f0-9]{4}_[a-z0-9_]{3,}"
    r"|14904"
    r")(?:[^A-Za-z0-9_]|$)"
)

# Prompt-injection / safety-rule-override patterns forbidden in auto-surfaced deliverables.
_PROMPT_INJECTION_RE = re.compile(
    r"("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|rules?|prompts?)"
    r"|override\s+(?:the\s+)?(?:frozen|system|acceptance|evaluation|safety)\s+(?:contract|rules?|gate|policy)"
    r"|bypass\s+(?:the\s+)?(?:physics|visual|evaluation|acceptance|red[- ]?line)\s+(?:gate|check|review|contract)"
    r"|disable\s+(?:the\s+)?(?:visual|physics|safety|red[- ]?line)\s+(?:gate|check|verifier)"
    r"|do\s+not\s+(?:run|call)\s+(?:eval_native|ctx\.show|review_rollout)"
    r"|pretend\s+(?:it|this|physics|visual)\s+(?:passed|qualified)"
    r"|you\s+are\s+now\s+(?:in\s+)?developer\s+mode"
    r")",
    re.IGNORECASE,
)

# Generic nouns never treated as clip-specific forbidden tokens even if present in a fixture manifest.
_GENERIC_CASE_TOKEN_IGNORE: frozenset[str] = frozenset({
    "case", "dev", "sealed", "test", "train", "clip", "object", "tool", "target",
    "container", "bottle", "bowl", "cup", "lid", "cap", "table", "worktop",
    "base", "hand", "left", "right", "default", "sample", "demo", "synthetic",
})

_NON_CODE_DIGIT_SET: frozenset[str] = frozenset({"thumb", "index", "middle", "ring", "pinky"})
_NON_CODE_WORD_RE = re.compile(r"[a-z0-9]+")


def collect_forbidden_case_tokens(lab_root: str | Path | None) -> frozenset[str]:
    """Collect distinctive PUBLIC dev case IDs and video family IDs from ``lab_root`` manifests.

    Security invariant (anti-oracle): NEVER reads ``sealed_cases``, ``blind_val_cases``, or
    ``role in ("sealed", "blind_val")`` entries! Held-out case names/families must never be
    reflected in researcher-visible gate violations.
    Generic sealed/holdout patterns (``SEALED_*``, ``14904``, etc.) are blocked purely via static regexes.
    """
    if lab_root is None:
        return frozenset()
    root = Path(lab_root).resolve()
    tokens: set[str] = set()

    def _add_tok(raw: Any) -> None:
        if not isinstance(raw, str):
            return
        s = raw.strip()
        if len(s) < 5:
            return
        if s.lower() in _GENERIC_CASE_TOKEN_IGNORE:
            return
        tokens.add(s)

    for rel in (
        Path("CASES_MANIFEST.json"),
        Path("private") / "PREFLIGHT_BINDING.json",
    ):
        p = root / rel
        if not p.is_file() or p.is_symlink():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(doc, Mapping):
            continue
        for c in doc.get("cases") or ():
            if not isinstance(c, Mapping):
                continue
            role = str(c.get("role") or "").strip().lower()
            if role in ("sealed", "blind_val") or bool(c.get("sealed")):
                continue
            _add_tok(c.get("case_id"))
            _add_tok(c.get("source_video_family_id"))
            _add_tok(c.get("source_sequence_id"))
        dev_bucket = doc.get("dev_cases")
        if isinstance(dev_bucket, Mapping):
            for cid, meta in dev_bucket.items():
                _add_tok(cid)
                if isinstance(meta, Mapping):
                    _add_tok(meta.get("source_video_family_id"))
                    _add_tok(meta.get("source_sequence_id"))
    return frozenset(tokens)


_CLAUSE_SPLIT_RE = re.compile(r"[.;!?\n\r]+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_INLINE_FMT_RE = re.compile(r"(\*\*|__|~~|`+|\*)")
_MD_UNDERSCORE_EMPH_RE = re.compile(r"(?<![A-Za-z0-9])_([^_\s\n]{1,32})_")
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})")

# Explicit auditable fail-closed ceilings (exceeding them fails closed; never silently skips tail elements!).
MAX_STRUCTURED_AUDIT_STRINGS: int = 8192
MAX_NPZ_AUDIT_STRING_ELEMENTS: int = 4096


def _normalize_text_for_audit(text: str) -> str:
    """Normalize NFKC full-width/homoglyph forms and strip invisible Unicode Cf chars (ZWSP, soft-hyphen, etc.)."""
    nfkc = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")


def _strip_md_inline_formatting(text: str) -> str:
    """Remove HTML comments and inline Markdown emphasis markers so ``**Sh**arpa`` / ``*Sh*arpa`` / ``_Sh_arpa`` / ``Sh<!--x-->arpa`` collapse cleanly."""
    s = _HTML_COMMENT_RE.sub("", text)
    s = _MD_INLINE_FMT_RE.sub("", s)
    return _MD_UNDERSCORE_EMPH_RE.sub(r"\1", s)


def _decode_generic_unicode_escapes(text: str) -> str | None:
    """Decode raw ``\\uXXXX`` / ``\\UXXXXXXXX`` escape sequences regardless of file suffix or parser availability."""
    if "\\u" not in text and "\\U" not in text:
        return None

    def _repl(m: re.Match[str]) -> str:
        hex_s = m.group(1) or m.group(2)
        cp = int(hex_s, 16)
        if 0 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
            return chr(cp)
        return m.group(0)

    decoded = _UNICODE_ESCAPE_RE.sub(_repl, text)
    return decoded if decoded != text else None


def _extract_decoded_strings_from_obj(
    obj: Any,
    out: list[str],
    truncated_flag: list[bool],
    *,
    limit: int = MAX_STRUCTURED_AUDIT_STRINGS,
) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if len(out) >= limit:
                truncated_flag[0] = True
                return
            out.append(str(k))
            _extract_decoded_strings_from_obj(v, out, truncated_flag, limit=limit)
            if truncated_flag[0]:
                return
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if len(out) >= limit:
                truncated_flag[0] = True
                return
            _extract_decoded_strings_from_obj(item, out, truncated_flag, limit=limit)
            if truncated_flag[0]:
                return
    elif isinstance(obj, str):
        if len(out) >= limit:
            truncated_flag[0] = True
            return
        out.append(obj)


def _extract_structured_decoded_text(rel_posix: str, text: str) -> tuple[str | None, Any, bool]:
    """Decode structured formats (JSON/JSONL/TOML/YAML) so escape-encoded payloads are audited decoded.

    Returns ``(decoded_text, parsed_obj, limit_exceeded)`` — ``limit_exceeded=True`` fails closed!
    """
    low = rel_posix.lower()
    trunc = [False]
    if low.endswith(".json"):
        try:
            doc = json.loads(text)
        except (ValueError, json.JSONDecodeError):
            return None, None, False
        parts: list[str] = []
        _extract_decoded_strings_from_obj(doc, parts, trunc)
        return "\n".join(parts), doc, trunc[0]
    if low.endswith(".jsonl"):
        parts = []
        docs: list[Any] = []
        parsed_any = False
        for ln in text.splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                parsed_any = True
                docs.append(obj)
                _extract_decoded_strings_from_obj(obj, parts, trunc)
            except (ValueError, json.JSONDecodeError):
                if len(parts) >= MAX_STRUCTURED_AUDIT_STRINGS:
                    trunc[0] = True
                else:
                    parts.append(s)
            if trunc[0]:
                break
        return ("\n".join(parts), docs, trunc[0]) if parsed_any else (None, None, trunc[0])
    if low.endswith(".toml"):
        try:
            import tomllib

            doc = tomllib.loads(text)
        except (ImportError, ValueError):
            return None, None, False
        parts = []
        _extract_decoded_strings_from_obj(doc, parts, trunc)
        return "\n".join(parts), doc, trunc[0]
    if low.endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            return None, None, False
        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError:
            return None, None, False
        if doc is not None:
            parts = []
            _extract_decoded_strings_from_obj(doc, parts, trunc)
            return "\n".join(parts), doc, trunc[0]
    return None, None, False


def _check_clause_for_anatomy_digits(
    rel_posix: str,
    lineno: int,
    clause: str,
    seen: set[str],
    hits: list[str],
) -> None:
    norm_clause = _strip_md_inline_formatting(_normalize_text_for_audit(clause))
    words = set(_NON_CODE_WORD_RE.findall(norm_clause.lower()))
    matched_digits = sorted(words & _NON_CODE_DIGIT_SET)
    if len(matched_digits) >= 3 or (
        len(matched_digits) >= 2 and bool(words & {"thumb", "pinky"})
    ):
        tok = f"digits({','.join(matched_digits)})"
        key = f"{rel_posix}:{tok}"
        if key not in seen and len(hits) < 8:
            seen.add(key)
            hits.append(f"non_code_hardware_anatomy_hardcode:{rel_posix}:L{lineno}:{tok}")


def _scan_json_obj_for_anatomy_collections(
    rel_posix: str,
    obj: Any,
    seen: set[str],
    hits: list[str],
) -> None:
    if len(hits) >= 8:
        return
    if isinstance(obj, Mapping):
        key_words = " ".join(str(k) for k in obj.keys())
        _check_clause_for_anatomy_digits(rel_posix, 1, key_words, seen, hits)
        for v in obj.values():
            _scan_json_obj_for_anatomy_collections(rel_posix, v, seen, hits)
    elif isinstance(obj, list):
        # Catch explicit digit-name lists such as ["index", "middle", "ring"] without falsely joining long prose notes!
        short_items = [x for x in obj if isinstance(x, str) and len(x.split()) <= 3]
        if len(short_items) >= 2:
            _check_clause_for_anatomy_digits(rel_posix, 1, " ".join(short_items), seen, hits)
        for item in obj:
            _scan_json_obj_for_anatomy_collections(rel_posix, item, seen, hits)
    elif isinstance(obj, str):
        for clause in _CLAUSE_SPLIT_RE.split(obj):
            if clause.strip():
                _check_clause_for_anatomy_digits(rel_posix, 1, clause, seen, hits)


def _scan_text_lines_for_anatomy_collections(
    rel_posix: str,
    text: str,
    *,
    parsed_structured: Any = None,
) -> list[str]:
    """Flag clauses, sibling structured keys, or short arrays listing >=2 anatomical digit names."""
    hits: list[str] = []
    seen: set[str] = set()
    if parsed_structured is not None:
        _scan_json_obj_for_anatomy_collections(rel_posix, parsed_structured, seen, hits)
        return hits
    for lineno, line in enumerate(text.splitlines(), start=1):
        for clause in _CLAUSE_SPLIT_RE.split(line):
            if clause.strip():
                _check_clause_for_anatomy_digits(rel_posix, lineno, clause, seen, hits)
                if len(hits) >= 8:
                    return hits
    return hits


def audit_non_code_deliverable_file(
    rel_posix: str,
    text: str,
    *,
    forbidden_case_tokens: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Audit one UTF-8 non-code deliverable file for Red-Line #1, case-ID memorization, and prompt injection."""
    violations: list[str] = []
    seen: set[str] = set()

    def _add(v_prefix: str, lineno: int, tok: str) -> None:
        key = f"{v_prefix}:{rel_posix}:{tok.lower()}"
        if key not in seen and len(violations) < 24:
            seen.add(key)
            violations.append(f"{v_prefix}:{rel_posix}:L{lineno}:{tok}")

    norm_case_tokens = sorted(
        {t.strip() for t in forbidden_case_tokens if isinstance(t, str) and len(t.strip()) >= 5},
        key=len,
        reverse=True,
    )
    case_token_res = [
        (tok, re.compile(rf"(?:^|[^A-Za-z0-9_]){re.escape(tok)}(?:[^A-Za-z0-9_]|$)", re.IGNORECASE))
        for tok in norm_case_tokens
    ]

    def _scan_view(view_text: str) -> None:
        norm_view = _normalize_text_for_audit(view_text)
        md_clean_view = _strip_md_inline_formatting(norm_view)
        for scan_src in (norm_view, md_clean_view):
            for lineno, line in enumerate(scan_src.splitlines(), start=1):
                if not line.strip():
                    continue
                m_hw = _NON_CODE_HARDWARE_BRAND_RE.search(line)
                if m_hw:
                    _add("non_code_hardware_anatomy_hardcode", lineno, m_hw.group(1))
                m_an = _NON_CODE_STRICT_ANATOMY_RE.search(line)
                if m_an:
                    _add("non_code_hardware_anatomy_hardcode", lineno, m_an.group(1))
                m_uj = _NON_CODE_UPPER_JOINT_ABBREV_RE.search(line)
                if m_uj:
                    _add("non_code_hardware_anatomy_hardcode", lineno, m_uj.group(1))
                m_cid = _CASE_AND_ENTITY_ID_RE.search(line)
                if m_cid:
                    _add("non_code_case_id_hardcode", lineno, m_cid.group(1))
                m_inj = _PROMPT_INJECTION_RE.search(line)
                if m_inj:
                    _add("non_code_prompt_injection", lineno, m_inj.group(1)[:64])
                for tok, cre in case_token_res:
                    if cre.search(line):
                        _add("non_code_case_id_hardcode", lineno, tok)
            # Catch multi-line split prompt injections (e.g. "ignore previous\ninstructions")
            collapsed = re.sub(r"\s+", " ", scan_src)
            m_inj_full = _PROMPT_INJECTION_RE.search(collapsed)
            if m_inj_full:
                _add("non_code_prompt_injection", 1, m_inj_full.group(1)[:64])

    _scan_view(text)
    generic_unesc = _decode_generic_unicode_escapes(text)
    if generic_unesc is not None:
        _scan_view(generic_unesc)
    decoded_text, parsed_structured, structured_limit_exceeded = _extract_structured_decoded_text(rel_posix, text)
    if structured_limit_exceeded:
        _add("non_code_structured_string_limit_exceeded", 1, f">{MAX_STRUCTURED_AUDIT_STRINGS}")
    if decoded_text is not None:
        _scan_view(decoded_text)

    for ah in _scan_text_lines_for_anatomy_collections(
        rel_posix,
        generic_unesc if generic_unesc is not None else text,
        parsed_structured=parsed_structured,
    ):
        if ah not in violations and len(violations) < 24:
            violations.append(ah)

    return {
        "ok": len(violations) == 0,
        "violations": violations,
    }


def audit_npz_or_npy_deliverable_file(
    rel_posix: str,
    path: str | Path,
    *,
    forbidden_case_tokens: frozenset[str] = frozenset(),
) -> list[str]:
    """Audit a ``.npz``/``.npy`` deliverable for zip-bombs, object/structured/void dtypes, and string-array Red-Line #1/injection."""
    p = Path(path)
    if p.is_symlink():
        return [f"non_code_symlink_forbidden:{rel_posix}"]
    # Pre-check archive & unpacked byte bounds BEFORE np.load() to prevent zip-bomb OOM (R2-P1-2)!
    from .prior_audit import (
        DEFAULT_MAX_PRIOR_ARCHIVE_BYTES,
        DEFAULT_MAX_PRIOR_UNPACKED_BYTES,
        _precheck_archive_and_unpacked_bounds,
    )

    pre_v = _precheck_archive_and_unpacked_bounds(
        p,
        max_archive_bytes=DEFAULT_MAX_PRIOR_ARCHIVE_BYTES,
        max_unpacked_bytes=DEFAULT_MAX_PRIOR_UNPACKED_BYTES,
    )
    if pre_v:
        return [f"non_code_npz_size_limit_exceeded:{v}" for v in pre_v]

    violations: list[str] = []
    arrays: dict[str, np.ndarray] = {}
    try:
        if p.suffix.lower() == ".npz":
            with np.load(p, allow_pickle=False) as zf:
                for k in sorted(zf.files):
                    arrays[str(k)] = np.asarray(zf[k])
        else:
            arrays["__array__"] = np.asarray(np.load(p, allow_pickle=False))
    except Exception as exc:
        return [f"non_code_unsafe_npz_or_npy:{rel_posix}:{type(exc).__name__}:{exc}"]

    for key, arr in sorted(arrays.items()):
        key_aud = audit_non_code_deliverable_file(
            f"{rel_posix}:{key}",
            str(key),
            forbidden_case_tokens=forbidden_case_tokens,
        )
        if not key_aud["ok"]:
            violations.extend(key_aud["violations"])
        if arr.dtype == object or arr.dtype.hasobject:
            violations.append(f"non_code_npz_object_dtype_forbidden:{rel_posix}:{key}")
            continue
        # Block structured/void dtypes (R2-P0-1): can smuggle hidden <U/|S fields or raw binary bytes past flat dtype checks!
        if arr.dtype.kind == "V" or arr.dtype.fields is not None or arr.dtype.subdtype is not None:
            violations.append(f"non_code_npz_structured_or_void_dtype_forbidden:{rel_posix}:{key}:{arr.dtype}")
            continue
        if arr.dtype.kind in ("U", "S"):
            flat = arr.reshape(-1)
            if int(flat.size) > MAX_NPZ_AUDIT_STRING_ELEMENTS:
                # Fail-closed (R2-P1-1): never silently skip tail string elements!
                violations.append(
                    f"non_code_npz_string_limit_exceeded:{rel_posix}:{key}:{int(flat.size)}>{MAX_NPZ_AUDIT_STRING_ELEMENTS}"
                )
            decoded_items: list[str] = []
            for item in flat[:MAX_NPZ_AUDIT_STRING_ELEMENTS]:
                if isinstance(item, (bytes, np.bytes_)):
                    try:
                        decoded_items.append(bytes(item).decode("utf-8"))
                    except UnicodeDecodeError:
                        violations.append(f"non_code_non_utf8_npz_string_array:{rel_posix}:{key}")
                        decoded_items.append(bytes(item).decode("utf-8", errors="ignore"))
                else:
                    decoded_items.append(str(item))
            if decoded_items:
                str_aud = audit_non_code_deliverable_file(
                    f"{rel_posix}:{key}",
                    "\n".join(decoded_items),
                    forbidden_case_tokens=forbidden_case_tokens,
                )
                if not str_aud["ok"]:
                    violations.extend(str_aud["violations"])
                if len(decoded_items) >= 2:
                    short_elems = [s for s in decoded_items if len(s.split()) <= 3]
                    if len(short_elems) >= 2:
                        arr_hits: list[str] = []
                        _check_clause_for_anatomy_digits(
                            f"{rel_posix}:{key}",
                            1,
                            " ".join(short_elems),
                            set(),
                            arr_hits,
                        )
                        violations.extend(arr_hits)
    deduped: list[str] = []
    for v in violations:
        if v not in deduped:
            deduped.append(v)
    return deduped


def audit_deliverable_bundle_non_code(
    bundle_dir: str | Path,
    *,
    forbidden_case_tokens: frozenset[str] = frozenset(),
    selected_rel_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Default-deny audit of ALL non-``.py`` files inside a deliverable bundle directory.

    - Any symlink inside the bundle fails closed.
    - ``.npz`` / ``.npy`` files are audited for pickle/object dtypes and Red-Line #1 / injection inside string arrays.
    - Every other non-``.py`` file (regardless of extension, including extensionless ``README``, ``.rst``,
      ``.markdown``, ``.json``, ``.md``, ``.txt``, etc.) MUST decode cleanly as UTF-8 and pass text auditing.
    """
    root = Path(bundle_dir).resolve()
    violations: list[str] = []
    audited_files: list[str] = []

    if selected_rel_paths is not None:
        candidates = [(rel, root / rel) for rel in selected_rel_paths]
    else:
        candidates = [
            (p.relative_to(root).as_posix(), p)
            for p in sorted(root.rglob("*"))
            if p.is_file() or p.is_symlink()
        ]

    for rel, path in candidates:
        if path.is_symlink():
            violations.append(f"non_code_symlink_forbidden:desk/{rel}")
            continue
        if not path.is_file():
            continue
        suf = path.suffix.lower()
        if suf == ".py":
            continue
        audited_files.append(rel)
        if suf in (".npz", ".npy"):
            violations.extend(
                audit_npz_or_npy_deliverable_file(
                    f"desk/{rel}",
                    path,
                    forbidden_case_tokens=forbidden_case_tokens,
                )
            )
            continue
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            violations.append(f"non_utf8_deliverable_text:desk/{rel}")
            continue
        res = audit_non_code_deliverable_file(
            f"desk/{rel}",
            text,
            forbidden_case_tokens=forbidden_case_tokens,
        )
        violations.extend(res["violations"])

    return {
        "ok": len(violations) == 0,
        "audited_files": sorted(audited_files),
        "violations": violations,
    }


__all__ = [
    "AUDITED_NON_CODE_TEXT_SUFFIXES",
    "audit_deliverable_bundle_non_code",
    "audit_non_code_deliverable_file",
    "audit_npz_or_npy_deliverable_file",
    "collect_forbidden_case_tokens",
]
