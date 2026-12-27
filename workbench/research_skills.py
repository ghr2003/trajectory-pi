"""Ultra-thin read-only per-context physical-fingerprint skills registry (``ctx.skills``).

Design invariants (Research Lab V3.2):
- **ZERO edits to ``workbench/context.py``**: attaches via ``ctx._bind_instance_extension("skills", proxy)``
  following the exact isolation pattern of ``workbench/research_ext.py``.
- **Strictly read-only**: ``SkillsRegistryProxy(metaclass=_FrozenProxyMeta)`` exposes ONLY ``list()``,
  ``read(skill_id)``, and ``bundle_digest``.
- **Mode 1 on-demand retrieval & authoritative telemetry**: every ``list()`` and ``read(skill_id)`` call
  records structured telemetry directly into the worker's ``usage_sink`` (unknown ``skill_id`` logs into
  ``skills_read_errors`` and raises ``KeyError``).
- **Fail-closed audit**: ``bind_research_skills_bundle(..., enforce_audit=True)`` invokes SSOT
  ``harness.research.skill_audit.audit_skills_bundle`` before exposing any skill card.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from workbench.sandbox import _FrozenProxyMeta


def _record_skills_event(sink: dict[str, Any] | None, event: str, **payload: Any) -> None:
    if not isinstance(sink, dict):
        return
    if event == "list":
        sink["skills_listed"] = True
    elif event == "read_ok":
        sid = str(payload["skill_id"])
        sink.setdefault("skills_read", set()).add(sid)
        counts = sink.setdefault("skills_read_counts", {})
        counts[sid] = int(counts.get(sid, 0)) + 1
    elif event == "read_error":
        errs = sink.setdefault("skills_read_errors", [])
        if len(errs) < 32:
            errs.append({
                "skill_id": str(payload.get("skill_id") or ""),
                "error_type": str(payload.get("error_type") or "KeyError"),
                "error_msg": str(payload.get("error_msg") or "")[:240],
            })


class SkillsRegistryProxy(metaclass=_FrozenProxyMeta):
    """Per-context immutable read-only registry exposed as ``ctx.skills``."""

    def __init__(
        self,
        *,
        bundle_digest: str | None,
        cards: Mapping[str, Mapping[str, Any]],
        usage_sink: dict[str, Any] | None = None,
    ) -> None:
        frozen_cards: dict[str, dict[str, Any]] = {}
        for sid in sorted(cards.keys()):
            c = cards[sid]
            frozen_cards[str(sid)] = {
                "id": str(c["id"]),
                "fingerprint": str(c["fingerprint"]),
                "primitives": tuple(str(p) for p in (c.get("primitives") or ())),
                "body": str(c.get("body") or ""),
            }
        object.__setattr__(self, "_bundle_digest", bundle_digest)
        object.__setattr__(self, "_cards", frozen_cards)
        object.__setattr__(self, "_usage_sink", usage_sink)
        if isinstance(usage_sink, dict):
            usage_sink["skills_bundle_digest"] = bundle_digest

    @property
    def bundle_digest(self) -> str | None:
        return object.__getattribute__(self, "_bundle_digest")

    def list(self) -> tuple[dict[str, Any], ...]:
        """Return an immutable tuple of ``{id, fingerprint, primitives}`` skill summaries."""
        _record_skills_event(object.__getattribute__(self, "_usage_sink"), "list")
        cards = object.__getattribute__(self, "_cards")
        return tuple(
            {
                "id": c["id"],
                "fingerprint": c["fingerprint"],
                "primitives": list(c["primitives"]),
            }
            for c in cards.values()
        )

    def read(self, skill_id: str) -> dict[str, Any]:
        """Read one skill card by exact ``skill_id`` and record authoritative usage telemetry."""
        sid = str(skill_id or "").strip()
        cards = object.__getattribute__(self, "_cards")
        sink = object.__getattribute__(self, "_usage_sink")
        if sid not in cards:
            msg = f"Unknown skill_id {skill_id!r}; available={sorted(cards.keys())}"
            _record_skills_event(sink, "read_error", skill_id=sid, error_type="KeyError", error_msg=msg)
            raise KeyError(msg)
        c = cards[sid]
        _record_skills_event(sink, "read_ok", skill_id=sid)
        return {
            "id": c["id"],
            "fingerprint": c["fingerprint"],
            "primitives": list(c["primitives"]),
            "body": c["body"],
        }

    def __dir__(self) -> list[str]:
        return ["bundle_digest", "list", "read"]

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ctx.skills registry is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ctx.skills registry is read-only")

    def __repr__(self) -> str:
        dig = object.__getattribute__(self, "_bundle_digest")
        cards = object.__getattribute__(self, "_cards")
        return f"<SkillsRegistryProxy digest={str(dig)[:12] if dig else None} skills={sorted(cards.keys())}>"


def _attach_skills_proxy(ctx: Any, proxy: SkillsRegistryProxy) -> None:
    if callable(getattr(ctx, "_bind_instance_extension", None)):
        ctx._bind_instance_extension("skills", proxy)
    else:
        inst = ctx.__dict__.setdefault("_instance_extensions", {})
        inst["skills"] = proxy


def bind_empty_skills_registry(
    ctx: Any,
    *,
    usage_sink: dict[str, Any] | None = None,
) -> SkillsRegistryProxy:
    """Attach an empty per-context ``ctx.skills`` registry (Arm A / bundles without skills)."""
    proxy = SkillsRegistryProxy(
        bundle_digest=None,
        cards={},
        usage_sink=usage_sink,
    )
    _attach_skills_proxy(ctx, proxy)
    return proxy


def bind_research_skills_bundle(
    ctx: Any,
    *,
    bundle_dir: str | Path,
    w1_dir: str | Path | None = None,
    usage_sink: dict[str, Any] | None = None,
    enforce_audit: bool = True,
) -> SkillsRegistryProxy:
    """Audit (fail-closed when ``enforce_audit=True``) and bind read-only ``skills/*.md`` onto ``ctx.skills``."""
    from harness.research.skill_audit import (
        audit_skills_bundle,
        compute_skills_dir_digest,
        parse_skill_card_file,
    )

    raw_root = Path(bundle_dir)
    if raw_root.is_symlink():
        raise PermissionError(f"Symlink forbidden for skills bundle_dir: {raw_root}")
    root = raw_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Skills bundle_dir not found: {root}")

    if enforce_audit:
        audit = audit_skills_bundle(root, w1_dir=w1_dir)
        if not audit.get("ok"):
            raise PermissionError(f"Skills bundle failed audit: {audit.get('violations')}")
        digest = audit.get("skills_bundle_digest")
    else:
        digest = compute_skills_dir_digest(root / "skills")

    skills_dir = root / "skills"
    if skills_dir.is_symlink():
        raise PermissionError(f"Symlink forbidden for skills directory: {skills_dir}")

    cards: dict[str, dict[str, Any]] = {}
    if skills_dir.is_dir():
        for entry in sorted(skills_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file() or entry.suffix != ".md":
                continue
            parsed = parse_skill_card_file(entry)
            if parsed.get("ok") and parsed.get("id"):
                sid = str(parsed["id"])
                cards[sid] = {
                    "id": sid,
                    "fingerprint": str(parsed["fingerprint"]),
                    "primitives": list(parsed["primitives"]),
                    "body": str(parsed["body"]),
                }

    proxy = SkillsRegistryProxy(
        bundle_digest=digest,
        cards=cards,
        usage_sink=usage_sink,
    )
    _attach_skills_proxy(ctx, proxy)
    return proxy


__all__ = [
    "SkillsRegistryProxy",
    "bind_empty_skills_registry",
    "bind_research_skills_bundle",
]
