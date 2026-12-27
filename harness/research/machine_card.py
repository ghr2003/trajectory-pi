"""Compact machine-native contract card (``A1_CARD.json``) & method-specific L0 smoke validation.

Design principles (V5.1, Codex + Red-Team hardened):
- **Optional, never prescriptive**: Researchers are NEVER forced to emit ``A1_CARD.json``. If present,
  it is validated strictly; if absent, a compact opening card is synthesized deterministically.
- **Strict sandbox parity**: Both ``build_compact_opening_card`` and ``run_extension_l0_smoke`` load untrusted
  extension bundles using the EXACT SAME ``make_safe_builtins`` as ``_worker.py`` / Pass 2 ``service.py``,
  redirect untrusted stdout to a private buffer (blocking stdout-spoof JSON injection), and catch ``SystemExit``
  fail-closed (blocking ``raise SystemExit(0)`` gate bypasses).
- **Hard byte budget**: Default-injected opening cards strictly respect ``max_card_bytes`` (never bloating
  ``card_out`` with validation error lists and always preserving the ``... (N more methods)`` truncation notice).
- **Zero redundant ``ctx`` argument**: Detects and rejects leading ``ctx`` / ``context`` (including defaulted
  ``(ctx=None, ...)``) in ``A1_CARD.json`` signatures for auto-bound functions.
"""
from __future__ import annotations

import contextlib
import inspect
import io
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ._deliverable_audit import (
    AUDITED_NON_CODE_TEXT_SUFFIXES,
    audit_deliverable_bundle_non_code,
)
from .skill_audit import audit_skills_bundle
from workbench.research_ext import (
    ExtensionRegistryProxy,
    bind_research_extension_bundle,
    compute_extension_bundle_digest,
)
from workbench.sandbox import make_extension_safe_builtins

MACHINE_CARD_SCHEMA = "trajectory.machine_card.v1"
DEFAULT_MAX_INJECTED_CARD_BYTES = 4096
ALLOWED_VISIBILITY_TIERS: frozenset[str] = frozenset({"L1", "L2", "L3"})

_ALLOWED_CARD_TOP_KEYS: frozenset[str] = frozenset({
    "schema",
    "summary",
    "methods",
    "assets",
    "notes",
    "visibility_tier",
})
ALLOWED_CARD_TOP_KEYS: frozenset[str] = _ALLOWED_CARD_TOP_KEYS
_ALLOWED_METHOD_KEYS: frozenset[str] = frozenset({
    "symbol",
    "when",
    "signature",
    "returns",
    "eval_cost",
    "read_only",
    "smoke_args",
    "smoke_kwargs",
    "expected_return_keys",
})
ALLOWED_METHOD_KEYS: frozenset[str] = _ALLOWED_METHOD_KEYS


def _strip_ext_prefix(symbol: str) -> str:
    s = str(symbol or "").strip()
    if s.startswith("ctx.ext."):
        return s[len("ctx.ext."):]
    return s


def _extract_leading_param_name(decl_sig: str) -> str:
    s = str(decl_sig or "").strip()
    if not s.startswith("("):
        return ""
    inner = s[1:].lstrip()
    tok = inner.split(",", 1)[0].split(")", 1)[0].split(":", 1)[0].split("=", 1)[0].strip()
    return tok.lstrip("*")


def validate_machine_card_doc(
    card_doc: Mapping[str, Any],
    *,
    max_card_bytes: int = DEFAULT_MAX_INJECTED_CARD_BYTES,
) -> list[str]:
    """Validate an explicit ``A1_CARD.json`` document against ``trajectory.machine_card.v1``."""
    errs: list[str] = []
    if not isinstance(card_doc, Mapping):
        return ["A1_CARD.json must be a JSON object"]
    if str(card_doc.get("schema") or "") != MACHINE_CARD_SCHEMA:
        errs.append(f"A1_CARD.json schema must be {MACHINE_CARD_SCHEMA!r}, got {card_doc.get('schema')!r}")
    extra_top = sorted(set(card_doc.keys()) - _ALLOWED_CARD_TOP_KEYS)
    if extra_top:
        errs.append(f"A1_CARD.json contains unsupported top-level keys: {extra_top}")
    if "summary" in card_doc and not isinstance(card_doc["summary"], str):
        errs.append("A1_CARD.json 'summary' must be a string")
    if "notes" in card_doc:
        notes_v = card_doc["notes"]
        if not isinstance(notes_v, list) or not all(isinstance(n, str) for n in notes_v):
            errs.append("A1_CARD.json 'notes' must be a list of strings")
    if "assets" in card_doc:
        assets_v = card_doc["assets"]
        if not isinstance(assets_v, (list, Mapping)):
            errs.append("A1_CARD.json 'assets' must be a list or object")
    if "visibility_tier" in card_doc:
        vt_v = card_doc["visibility_tier"]
        if not isinstance(vt_v, str) or vt_v not in ALLOWED_VISIBILITY_TIERS:
            errs.append(
                f"A1_CARD.json 'visibility_tier' must be one of {sorted(ALLOWED_VISIBILITY_TIERS)}, got {vt_v!r}"
            )

    raw_bytes = len(json.dumps(card_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if max_card_bytes > 0 and raw_bytes > int(max_card_bytes):
        errs.append(f"A1_CARD.json serialized size {raw_bytes} bytes exceeds max_card_bytes={int(max_card_bytes)}")

    methods = card_doc.get("methods")
    if not isinstance(methods, list):
        errs.append("A1_CARD.json 'methods' must be a list")
        return errs

    seen_syms: set[str] = set()
    for idx, entry in enumerate(methods):
        if not isinstance(entry, Mapping):
            errs.append(f"A1_CARD.json methods[{idx}] must be an object")
            continue
        extra_m = sorted(set(entry.keys()) - _ALLOWED_METHOD_KEYS)
        if extra_m:
            errs.append(f"A1_CARD.json methods[{idx}] has unsupported keys: {extra_m}")
        sym = str(entry.get("symbol") or "").strip()
        short_sym = _strip_ext_prefix(sym)
        parts = short_sym.split(".")
        if len(parts) != 2 or not all(p.isidentifier() and not p.startswith("_") for p in parts):
            errs.append(f"A1_CARD.json methods[{idx}].symbol invalid: {sym!r} (expected 'ctx.ext.<mod>.<fn>')")
        elif short_sym in seen_syms:
            errs.append(f"A1_CARD.json duplicate method symbol: {sym!r}")
        else:
            seen_syms.add(short_sym)
        if "when" in entry and not isinstance(entry["when"], str):
            errs.append(f"A1_CARD.json methods[{idx}].when must be a non-executable descriptive string")
        if "signature" in entry and not isinstance(entry["signature"], str):
            errs.append(f"A1_CARD.json methods[{idx}].signature must be a string")
        if "eval_cost" in entry and not isinstance(entry["eval_cost"], str):
            errs.append(f"A1_CARD.json methods[{idx}].eval_cost must be a string")
        if "read_only" in entry and not isinstance(entry["read_only"], bool):
            errs.append(f"A1_CARD.json methods[{idx}].read_only must be boolean")
        if "smoke_args" in entry and not isinstance(entry["smoke_args"], list):
            errs.append(f"A1_CARD.json methods[{idx}].smoke_args must be a list")
        if "smoke_kwargs" in entry and not isinstance(entry["smoke_kwargs"], Mapping):
            errs.append(f"A1_CARD.json methods[{idx}].smoke_kwargs must be an object")
        if "expected_return_keys" in entry:
            erk = entry["expected_return_keys"]
            if not isinstance(erk, list) or not all(isinstance(k, str) and bool(k) for k in erk):
                errs.append(f"A1_CARD.json methods[{idx}].expected_return_keys must be a list of non-empty strings")
    return errs


def _make_card_safe_builtins() -> dict[str, Any]:
    return make_extension_safe_builtins(lambda _s: None)


def build_compact_opening_card(
    bundle_dir: str | Path,
    *,
    max_card_bytes: int = DEFAULT_MAX_INJECTED_CARD_BYTES,
    enforce_ast_audit: bool = True,
    forbidden_tokens: Iterable[str] | None = None,
    w1_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a bounded machine-readable opening card for ``bundle_dir`` inside sandboxed builtins."""
    digest, manifest = compute_extension_bundle_digest(bundle_dir)
    bundle_root = Path(bundle_dir).resolve()
    budget = max(64, int(max_card_bytes)) if int(max_card_bytes) > 0 else 0

    class _InspectStub:
        def __init__(self) -> None:
            self._instance_extensions: dict[str, Any] = {}

    stub = _InspectStub()
    sink_buf = io.StringIO()
    with contextlib.redirect_stdout(sink_buf):
        proxy = bind_research_extension_bundle(
            stub,
            bundle_dir=bundle_root,
            expected_bundle_digest=digest,
            enforce_ast_audit=enforce_ast_audit,
            restricted_builtins=_make_card_safe_builtins(),
        )
    help_doc = proxy.help()
    methods_info = help_doc.get("methods") or {}
    explicit_card = proxy.card()

    card_errors: list[str] = []
    if help_doc.get("card_error"):
        card_errors.append(str(help_doc["card_error"]))
    forb_set = frozenset(forbidden_tokens or ())
    nc_audit = audit_deliverable_bundle_non_code(
        bundle_root,
        forbidden_case_tokens=forb_set,
    )
    if not nc_audit["ok"]:
        card_errors.extend(nc_audit["violations"])
    skills_audit = audit_skills_bundle(
        bundle_root,
        w1_dir=w1_dir,
        forbidden_case_tokens=forb_set,
    )
    if not skills_audit["ok"]:
        card_errors.extend(skills_audit["violations"])
    if explicit_card is not None:
        card_errors.extend(validate_machine_card_doc(explicit_card, max_card_bytes=budget or DEFAULT_MAX_INJECTED_CARD_BYTES))
        for m in explicit_card.get("methods") or ():
            if not isinstance(m, Mapping):
                continue
            short = _strip_ext_prefix(str(m.get("symbol") or ""))
            if short not in methods_info:
                card_errors.append(f"card_symbol_not_found:{m.get('symbol')!r}")
                continue
            if methods_info[short].get("binds_ctx"):
                first_tok = _extract_leading_param_name(str(m.get("signature") or ""))
                if first_tok in ("ctx", "context"):
                    card_errors.append(
                        f"card_signature_includes_redundant_ctx:{m.get('symbol')!r}: "
                        f"ctx.ext auto-binds ctx; omit leading {first_tok!r}"
                    )

    if explicit_card is not None and not card_errors:
        all_methods_list: list[dict[str, Any]] = []
        for m in explicit_card.get("methods") or ():
            short = _strip_ext_prefix(str(m["symbol"]))
            actual = methods_info.get(short)
            item: dict[str, Any] = {
                "symbol": f"ctx.ext.{short}",
                "signature": str(m.get("signature") or (actual["signature"] if actual else "(...)")),
            }
            if m.get("when"):
                item["when"] = str(m["when"])[:200]
            if m.get("returns") is not None:
                item["returns"] = m["returns"]
            if m.get("eval_cost"):
                item["eval_cost"] = str(m["eval_cost"])[:64]
            if m.get("read_only") is True:
                item["read_only"] = True
            all_methods_list.append(item)
        card_out: dict[str, Any] = {
            "schema": MACHINE_CARD_SCHEMA,
            "source": "explicit_A1_CARD.json",
            "bundle_digest": digest,
            "summary": str(explicit_card.get("summary") or "")[:600],
            "methods": all_methods_list,
        }
        if isinstance(explicit_card.get("notes"), list) and explicit_card["notes"]:
            card_out["notes"] = [str(n)[:320] for n in explicit_card["notes"][:12]]
        if explicit_card.get("assets"):
            card_out["assets"] = explicit_card["assets"]
        if isinstance(explicit_card.get("visibility_tier"), str) and explicit_card["visibility_tier"] in ALLOWED_VISIBILITY_TIERS:
            card_out["visibility_tier"] = explicit_card["visibility_tier"]
    else:
        all_methods_list = [
            {
                "symbol": info["symbol"],
                "signature": info["signature"],
                **({"doc": info["doc"]} if info.get("doc") else {}),
            }
            for _, info in sorted(methods_info.items())
        ]
        # Keep explicit card validation errors strictly in outer validation_errors (NEVER bloat card_out! P1-6)
        card_out = {
            "schema": MACHINE_CARD_SCHEMA,
            "source": "auto_synthesized",
            "bundle_digest": digest,
            "methods": all_methods_list,
        }

    # Enforce strict hard byte budget on serialized card_out (never exceeds max_card_bytes!)
    # Preserve summary, methods, notes, and assets greedily so valid near-limit non-code cards keep their content!
    encoded = json.dumps(card_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    truncated = False
    if budget > 0 and len(encoded) > budget:
        truncated = True
        kept: list[dict[str, Any]] = []
        base_doc: dict[str, Any] = {
            "schema": MACHINE_CARD_SCHEMA,
            "source": card_out["source"],
            "bundle_digest": digest,
            "methods": kept,
            "truncated": True,
            "total_methods": len(all_methods_list),
        }
        if card_out.get("visibility_tier"):
            base_doc["visibility_tier"] = card_out["visibility_tier"]

        def _fits(doc_obj: Mapping[str, Any]) -> bool:
            return len(json.dumps(doc_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= budget

        if card_out.get("summary"):
            raw_sum = str(card_out["summary"])
            for cap_len in (len(raw_sum), 300, 160, 120):
                base_doc["summary"] = raw_sum[:cap_len]
                if _fits(base_doc):
                    break
            else:
                base_doc.pop("summary", None)
        for m in all_methods_list:
            cand_m = {"symbol": m["symbol"], "signature": m["signature"]}
            kept.append(cand_m)
            if not _fits(base_doc):
                kept.pop()
                break
        if isinstance(card_out.get("notes"), list) and card_out["notes"]:
            kept_notes: list[str] = []
            base_doc["notes"] = kept_notes
            for note_s in card_out["notes"]:
                kept_notes.append(str(note_s))
                if not _fits(base_doc):
                    kept_notes.pop()
                    break
            if not kept_notes:
                base_doc.pop("notes", None)
        if card_out.get("assets"):
            base_doc["assets"] = card_out["assets"]
            if not _fits(base_doc):
                base_doc.pop("assets", None)
        card_out = base_doc
        encoded = json.dumps(card_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    return {
        "bundle_digest": digest,
        "card": card_out,
        "visibility_tier": card_out.get("visibility_tier"),
        "all_methods": all_methods_list,
        "serialized_bytes": len(encoded),
        "max_card_bytes": int(max_card_bytes),
        "truncated": truncated,
        "non_code_audit_ok": bool(nc_audit["ok"] and skills_audit["ok"]),
        "skills_audit": skills_audit,
        "skills_catalog": list(skills_audit.get("skills") or ()),
        "validation_errors": card_errors,
        "available_symbols": [f"ctx.ext.{k}" for k in sorted(methods_info.keys())],
        "manifest_files": sorted(manifest.keys()),
    }


def format_opening_ext_card_text(
    bundle_dir: str | Path,
    *,
    max_card_bytes: int = DEFAULT_MAX_INJECTED_CARD_BYTES,
    enforce_ast_audit: bool = True,
    forbidden_tokens: Iterable[str] | None = None,
    w1_dir: str | Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Render a compact, zero-turn-discovery text block for the Solver opening prompt (strictly <= max_card_bytes).

    Supports BOTH Python ``ctx.ext`` extension bundles, pure non-code experience/prior bundles
    (``A1_CARD.json`` with ``methods: []``, ``notes``, ``assets``, and/or ``desk/*.md|*.json|*.npz``),
    and semantic-free physical-fingerprint skills (``desk/skills/<id>.md`` surfaced solely via a
    compact 1-line-per-card catalog for on-demand ``ctx.skills.read('<id>')``).
    Non-code or skills deliverables that fail auditing are never injected (fail-closed).
    """
    info = build_compact_opening_card(
        bundle_dir,
        max_card_bytes=max_card_bytes,
        enforce_ast_audit=enforce_ast_audit,
        forbidden_tokens=forbidden_tokens,
        w1_dir=w1_dir,
    )
    all_methods = info.get("all_methods") or []
    card_doc = info.get("card") if isinstance(info.get("card"), Mapping) else {}
    skills_audit = info.get("skills_audit") if isinstance(info.get("skills_audit"), Mapping) else {}
    # SSOT fail-closed gate: trust authoritative booleans from non-code & skills auditors!
    if not bool(info.get("non_code_audit_ok", True)) or not bool(skills_audit.get("ok", True)):
        return "", info
    manifest_files = [str(f) for f in (info.get("manifest_files") or ())]
    # Exclude skills/*.md from generic Desk files hints so Solver NEVER bypasses ctx.skills.read('<id>')!
    non_code_assets = [
        f for f in manifest_files
        if f != "A1_CARD.json"
        and not f.endswith(".py")
        and not f.startswith("skills/")
        and not Path(f).name.startswith((".", "_"))
    ]
    skills_catalog = [s for s in (info.get("skills_catalog") or ()) if isinstance(s, Mapping) and s.get("id")]
    explicit_summary = str(card_doc.get("summary") or "").strip()
    explicit_notes = [str(n).strip() for n in (card_doc.get("notes") or ()) if str(n).strip()]
    explicit_assets = card_doc.get("assets")
    has_non_code_surface = (
        bool(explicit_summary)
        or bool(explicit_notes)
        or bool(explicit_assets)
        or bool(non_code_assets)
        or bool(skills_catalog)
    )
    if not all_methods and not has_non_code_surface:
        return "", info

    budget = int(max_card_bytes) if int(max_card_bytes) > 0 else DEFAULT_MAX_INJECTED_CARD_BYTES
    vis_tier = info.get("visibility_tier")
    tier_tag = f" [Tier {vis_tier}]" if isinstance(vis_tier, str) and vis_tier in ALLOWED_VISIBILITY_TIERS else ""
    if all_methods:
        header = (
            f"[Available ctx.ext methods & advisory priors{tier_tag} | bundle={info['bundle_digest'][:12]} | "
            f"optional researcher artifacts; frozen contract remains authoritative; inspect via ctx.ext.help()]\n"
        )
    else:
        header = (
            f"[Advisory Experience & Prior Card{tier_tag} | bundle={info['bundle_digest'][:12]} | "
            f"optional researcher artifacts in desk/; frozen contract remains authoritative]\n"
        )
    if len(header.encode("utf-8")) > budget:
        compact_hdr = (
            f"[ctx.ext{tier_tag} {info['bundle_digest'][:12]}: call ctx.ext.help()]\n"
            if all_methods
            else f"[Advisory priors{tier_tag} {info['bundle_digest'][:12]}: see desk/]\n"
        )
        return compact_hdr.encode("utf-8")[:budget].decode("utf-8", errors="ignore"), info

    lines: list[str] = [header]
    used = len(header.encode("utf-8"))
    omitted = 0
    footer_reserve = 72

    def _try_append(line_s: str, *, reserve: int = 0) -> bool:
        nonlocal used
        lb = len(line_s.encode("utf-8"))
        if used + lb <= budget - reserve:
            lines.append(line_s)
            used += lb
            return True
        return False

    if explicit_summary:
        _try_append(f"Summary: {explicit_summary}\n", reserve=footer_reserve if all_methods else 0)

    for idx_m, m in enumerate(all_methods):
        parts = [f"- {m['symbol']}{m.get('signature', '(...)')}"]
        if m.get("when"):
            parts.append(f"when={m['when']}")
        if m.get("eval_cost"):
            parts.append(f"cost={m['eval_cost']}")
        if m.get("doc") and not m.get("when"):
            parts.append(f"— {m['doc']}")
        line = " | ".join(parts) + "\n"
        remaining_after = len(all_methods) - idx_m - 1
        reserve = footer_reserve if remaining_after > 0 else 0
        if not _try_append(line, reserve=reserve):
            short_line = f"- {m['symbol']}{m.get('signature', '(...)')}\n"
            if not _try_append(short_line, reserve=reserve):
                omitted += len(all_methods) - idx_m
                break

    if explicit_notes:
        for note in explicit_notes:
            if not _try_append(f"Note: {note}\n", reserve=footer_reserve if omitted > 0 else 0):
                break

    if explicit_assets:
        assets_txt = (
            json.dumps(explicit_assets, ensure_ascii=False, separators=(",", ":"))
            if isinstance(explicit_assets, Mapping)
            else ", ".join(str(x) for x in explicit_assets)
        )
        _try_append(f"Assets: {assets_txt[:600]}\n", reserve=footer_reserve if omitted > 0 else 0)
    elif non_code_assets:
        asset_hints = [
            f"desk/{f} ({'files.read_npz' if f.endswith('.npz') else 'files.read'})"
            for f in non_code_assets[:8]
        ]
        _try_append(f"Desk files: {', '.join(asset_hints)}\n", reserve=footer_reserve if omitted > 0 else 0)

    if skills_catalog:
        sk_hdr = "Optional physical-fingerprint skills (call ctx.skills.read('<id>') ONLY when symptom matches):\n"
        if _try_append(sk_hdr, reserve=footer_reserve if omitted > 0 else 0):
            for sk in skills_catalog:
                prims_s = ", ".join(str(p) for p in (sk.get("primitives") or ()))
                sk_line = f"- {sk['id']}: {sk['fingerprint']} [uses: {prims_s}]\n"
                if not _try_append(sk_line, reserve=footer_reserve if omitted > 0 else 0):
                    break

    if omitted > 0:
        notice = f"... ({omitted} more methods; call ctx.ext.help() for full index)\n"
        if not _try_append(notice):
            short_notice = f"... (+{omitted}; ctx.ext.help())\n"
            _try_append(short_notice)

    text_out = "".join(lines)
    if len(text_out.encode("utf-8")) > budget:
        text_out = text_out.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    return text_out, info


def run_extension_l0_smoke(
    bundle_dir: str | Path,
    *,
    ctx: Any = None,
    max_card_bytes: int = DEFAULT_MAX_INJECTED_CARD_BYTES,
    enforce_ast_audit: bool = True,
    forbidden_tokens: Iterable[str] | None = None,
    w1_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Method-specific zero-LLM L0 smoke validation inside sandboxed builtins (parity with _worker.py & service.py)."""
    violations: list[str] = []
    warnings: list[str] = []
    checked_symbols: list[str] = []
    executed_smokes: list[dict[str, Any]] = []

    try:
        digest, manifest = compute_extension_bundle_digest(bundle_dir)
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        return {
            "passed": False,
            "bundle_digest": None,
            "violations": [f"bundle_integrity_error:{type(exc).__name__}:{exc}"],
            "warnings": [],
            "checked_symbols": [],
            "executed_smokes": [],
        }

    class _FallbackCtx:
        def __init__(self) -> None:
            self._instance_extensions: dict[str, Any] = {}

    eff_ctx = ctx if ctx is not None else _FallbackCtx()
    usage_sink: dict[str, Any] = {}
    sink_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink_buf):
            proxy: ExtensionRegistryProxy = bind_research_extension_bundle(
                eff_ctx,
                bundle_dir=bundle_dir,
                expected_bundle_digest=digest,
                usage_sink=usage_sink,
                enforce_ast_audit=enforce_ast_audit,
                restricted_builtins=_make_card_safe_builtins(),
            )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        return {
            "passed": False,
            "bundle_digest": digest,
            "violations": [f"bundle_load_error:{type(exc).__name__}:{exc}"],
            "warnings": [],
            "checked_symbols": [],
            "executed_smokes": [],
        }

    help_doc = proxy.help()
    methods_info = help_doc.get("methods") or {}
    for short_sym, _meta in sorted(methods_info.items()):
        checked_symbols.append(f"ctx.ext.{short_sym}")
        mod_name, fn_name = short_sym.split(".", 1)
        bound_fn = getattr(getattr(proxy, mod_name), fn_name)
        try:
            inspect.signature(bound_fn)
        except Exception as exc:
            violations.append(f"uninspectable_signature:{short_sym}:{exc}")

    # Audit all non-code textual deliverables (A1_CARD.json, *.md, *.json, *.txt, etc.) for Red-Line #1 & anti-cheat
    forb_smoke = frozenset(forbidden_tokens or ())
    nc_smoke_aud = audit_deliverable_bundle_non_code(
        bundle_dir,
        forbidden_case_tokens=forb_smoke,
    )
    if not nc_smoke_aud["ok"]:
        violations.extend(nc_smoke_aud["violations"])
    sk_smoke_aud = audit_skills_bundle(
        bundle_dir,
        w1_dir=w1_dir,
        forbidden_case_tokens=forb_smoke,
    )
    if not sk_smoke_aud["ok"]:
        violations.extend(sk_smoke_aud["violations"])

    # Validate explicit A1_CARD.json if present
    card_path = Path(bundle_dir).resolve() / "A1_CARD.json"
    if card_path.exists():
        if card_path.is_symlink():
            violations.append("A1_CARD.json must not be a symlink")
        else:
            try:
                card_doc = json.loads(card_path.read_text(encoding="utf-8"))
            except Exception as exc:
                violations.append(f"A1_CARD.json invalid JSON: {exc}")
                card_doc = None
            if card_doc is not None and not isinstance(card_doc, Mapping):
                violations.append("A1_CARD.json must be a JSON object")
            elif isinstance(card_doc, Mapping):
                violations.extend(validate_machine_card_doc(card_doc, max_card_bytes=max_card_bytes))
                for _idx, entry in enumerate(card_doc.get("methods") or ()):
                    if not isinstance(entry, Mapping):
                        continue
                    short = _strip_ext_prefix(str(entry.get("symbol") or ""))
                    if short not in methods_info:
                        violations.append(f"card_symbol_not_found:{entry.get('symbol')!r}")
                        continue
                    if methods_info[short].get("binds_ctx"):
                        first_tok = _extract_leading_param_name(str(entry.get("signature") or ""))
                        if first_tok in ("ctx", "context"):
                            violations.append(
                                f"card_signature_includes_redundant_ctx:{entry.get('symbol')!r}: "
                                f"ctx.ext auto-binds ctx; omit leading {first_tok!r}"
                            )
                    if ctx is not None and ("smoke_args" in entry or "smoke_kwargs" in entry):
                        mod_name, fn_name = short.split(".", 1)
                        bound_fn = getattr(getattr(proxy, mod_name), fn_name)
                        s_args = list(entry.get("smoke_args") or ())
                        s_kwargs = dict(entry.get("smoke_kwargs") or {})
                        try:
                            with contextlib.redirect_stdout(sink_buf):
                                res = bound_fn(*s_args, **s_kwargs)
                            exp_keys = entry.get("expected_return_keys")
                            if isinstance(exp_keys, Sequence) and not isinstance(exp_keys, (str, bytes)):
                                if not isinstance(res, Mapping):
                                    violations.append(
                                        f"smoke_return_not_mapping:{short}:got_{type(res).__name__}"
                                    )
                                else:
                                    missing_k = [k for k in exp_keys if k not in res]
                                    if missing_k:
                                        violations.append(f"smoke_missing_return_keys:{short}:{missing_k}")
                            executed_smokes.append({"symbol": f"ctx.ext.{short}", "ok": True})
                        except BaseException as exc:
                            if isinstance(exc, KeyboardInterrupt):
                                raise
                            violations.append(f"smoke_execution_error:{short}:{type(exc).__name__}:{exc}")
                            executed_smokes.append({
                                "symbol": f"ctx.ext.{short}",
                                "ok": False,
                                "error": f"{type(exc).__name__}: {exc}",
                            })

    return {
        "passed": len(violations) == 0,
        "bundle_digest": digest,
        "violations": violations,
        "warnings": warnings,
        "checked_symbols": checked_symbols,
        "executed_smokes": executed_smokes,
        "manifest_file_count": len(manifest),
    }


__all__ = [
    "ALLOWED_CARD_TOP_KEYS",
    "ALLOWED_METHOD_KEYS",
    "ALLOWED_VISIBILITY_TIERS",
    "DEFAULT_MAX_INJECTED_CARD_BYTES",
    "MACHINE_CARD_SCHEMA",
    "build_compact_opening_card",
    "format_opening_ext_card_text",
    "run_extension_l0_smoke",
    "validate_machine_card_doc",
]
