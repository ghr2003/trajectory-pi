"""Single Source of Truth (SSOT) for Python-side LLM provider/auth validation & secret redaction."""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any, Mapping

DEFAULT_PROVIDER = "openai-codex"
OPENAI_API_PROVIDER = "openai"
SUPPORTED_PROVIDERS: tuple[str, ...] = (DEFAULT_PROVIDER, OPENAI_API_PROVIDER)

# Known Codex subscription high-reasoning vision models (rejects fabricated IDs like gpt-6.9-unknown).
KNOWN_CODEX_CONTROLLER_MODELS: frozenset[str] = frozenset({
    "gpt-6-astra",
    "gpt-6.2-astra",
    "gpt-6.3-astra",
    "gpt-6.1-sol",
    "gpt-6.2-sol",
    "gpt-6-sol",
    "gpt-5.4",
    "gpt-5.3-codex",
    "gpt-5.2",
    "gpt-5.1",
    "gpt-5",
})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE),
    re.compile(r"(['\"]?)\b(OPENAI_API_KEY|api[_-]?key)\b\1\s*[:=]\s*(['\"]?)[A-Za-z0-9._\-+/=]{8,}\3", re.IGNORECASE),
)


def redact_secret_text(text: str) -> str:
    out = str(text or "")
    if not out:
        return out
    out = _SECRET_PATTERNS[2].sub(r"\2=[REDACTED]", out)
    out = _SECRET_PATTERNS[1].sub("Bearer [REDACTED]", out)
    out = _SECRET_PATTERNS[0].sub("[REDACTED]", out)
    return out


def normalize_provider(raw: Any, fallback: str = DEFAULT_PROVIDER) -> str:
    s = str(raw or "").strip()
    return s or fallback


def is_codex_subscription_provider(provider: Any) -> bool:
    return normalize_provider(provider) == DEFAULT_PROVIDER


def resolve_codex_credential_path(provider: Any, explicit: str | Path | None = None) -> str | None:
    """Resolve Codex OAuth auth.json ONLY for `openai-codex`; unconditionally None otherwise."""
    if not is_codex_subscription_provider(provider):
        return None
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return str(p) if p.is_file() else None
    env_p = os.environ.get("CODEX_AUTH_PATH", "").strip()
    if env_p:
        p = Path(env_p).expanduser().resolve()
        return str(p) if p.is_file() else None
    home_codex = Path.home() / ".codex" / "auth.json"
    if home_codex.is_file():
        return str(home_codex)
    return None


def default_transport_for_provider(provider: Any, explicit: str | None = None) -> str | None:
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    return "sse" if is_codex_subscription_provider(provider) else None


def validate_controller_model_config(
    model_cfg: Mapping[str, Any] | None,
    *,
    has_custom_models_path: bool = False,
) -> dict[str, Any]:
    """Validate generic Pass-2 controller model policy (SSOT across prepare_from_pass1 & tests).

    Allows both `openai-codex` (Codex subscription) and `openai` (API key / custom OpenAI-compatible
    relay via `base_url` / `OPENAI_BASE_URL` / `models.json`). Runtime dual capability gating
    (`image` + `getSupportedThinkingLevels`) is enforced by Pi `provider_auth.mjs`.
    """
    if not isinstance(model_cfg, Mapping):
        raise ValueError("Generic machine must declare a valid high-thinking controller model config")
    provider = normalize_provider(model_cfg.get("provider"), fallback="")
    model_id = str(model_cfg.get("id") or "").strip()
    thinking = str(model_cfg.get("thinking") or "").strip()
    retry = model_cfg.get("retry")
    if not provider or (provider not in SUPPORTED_PROVIDERS and not has_custom_models_path):
        raise ValueError(
            f"Unsupported controller provider {provider!r}; expected one of {SUPPORTED_PROVIDERS}"
        )
    if not model_id:
        raise ValueError("Generic machine must declare a non-empty controller model id")
    if is_codex_subscription_provider(provider) and model_id not in KNOWN_CODEX_CONTROLLER_MODELS:
        raise ValueError(
            f"Generic machine declares unknown openai-codex controller model {model_id!r}; "
            f"expected one of {sorted(KNOWN_CODEX_CONTROLLER_MODELS)}"
        )
    if thinking != "high" or retry != {"enabled": True, "maxRetries": 2}:
        raise ValueError(
            "Generic machine must declare a high-thinking controller with retry={enabled: true, maxRetries: 2}"
        )
    return {
        "provider": provider,
        "id": model_id,
        "thinking": thinking,
    }
