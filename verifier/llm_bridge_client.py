"""Unified dual-mode VLM bridge client (Node pi/llm_bridge.mjs + stdlib OpenAI-compatible HTTP fallback).

Supports:
  1. Local / Node-equipped hosts: invokes ``pi/llm_bridge.mjs`` via Node, supporting both
     ``openai-codex`` OAuth subscription credentials and ``openai`` API / custom relay configs.
  2. Node-less remote hosts (e.g. immutable GPU release packages without ``pi/node_modules``):
     when ``provider == "openai"``, falls back cleanly to Python stdlib ``urllib.request``
     against ``base_url`` / ``OPENAI_BASE_URL`` using ``OPENAI_API_KEY`` (honoring ``HTTPS_PROXY``),
     never hardcoding keys or models and always redacting secrets on errors.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

from verifier.provider_auth import (
    DEFAULT_PROVIDER,
    OPENAI_API_PROVIDER,
    is_codex_subscription_provider,
    normalize_provider,
    redact_secret_text,
    resolve_codex_credential_path,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_node_executable(explicit_node: str | Path | None = None) -> str:
    if explicit_node:
        p = Path(explicit_node).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise FileNotFoundError(f"Configured node binary is not executable: {p}")
    for key in ("NODE_BIN", "TRAJECTORY_NODE_BIN"):
        raw = os.environ.get(key, "").strip()
        if raw:
            p = Path(raw).expanduser().resolve()
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
            raise FileNotFoundError(f"{key} is not executable: {p}")
    found = shutil.which("node")
    if found and os.path.isfile(found) and os.access(found, os.X_OK):
        return os.path.abspath(found)
    raise FileNotFoundError("Could not locate an executable node binary via NODE_BIN or PATH")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a single JSON object from raw model output (handling fenced blocks cleanly)."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response text")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _FENCE_RE.search(text)
    if match:
        parsed = json.loads(match.group(1))
        if isinstance(parsed, dict):
            return parsed

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"LLM response did not contain a valid JSON object: {text[:200]!r}")


def _node_bridge_ready(
    bridge_path: Path,
    *,
    node_bin: str | Path | None = None,
) -> tuple[bool, str | None]:
    if not bridge_path.is_file():
        return False, f"bridge_script_missing:{bridge_path}"
    node_modules = bridge_path.parent / "node_modules"
    if not node_modules.is_dir():
        return False, f"pi_node_modules_missing:{node_modules}"
    try:
        resolve_node_executable(node_bin)
    except FileNotFoundError as exc:
        return False, f"node_missing:{exc}"
    return True, None


def _resolve_openai_http_config(
    *,
    base_url: str | None = None,
    auth_path: str | Path | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    api_key = (env.get("OPENAI_API_KEY") or "").strip() or None
    if not api_key and auth_path:
        ap = Path(auth_path).expanduser()
        if ap.is_file():
            try:
                doc = json.loads(ap.read_text(encoding="utf-8"))
                if isinstance(doc, Mapping):
                    ent = doc.get("openai")
                    if isinstance(ent, Mapping) and ent.get("key"):
                        api_key = str(ent["key"]).strip()
                    elif doc.get("apiKey"):
                        api_key = str(doc["apiKey"]).strip()
            except (OSError, json.JSONDecodeError):
                pass
    eff_base = (base_url or env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    return api_key, eff_base


def check_vlm_availability(
    *,
    provider: str = DEFAULT_PROVIDER,
    bridge_path: str | Path | None = None,
    node_bin: str | Path | None = None,
    credential_path: str | Path | None = None,
    auth_path: str | Path | None = None,
    base_url: str | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> tuple[bool, str | None, str | None]:
    """Check whether VLM invocation is possible on this host.

    Returns ``(available, transport_mode, unavailable_reason)`` where ``transport_mode`` is
    ``"node_bridge"`` or ``"python_openai_http"``.
    """
    prov = normalize_provider(provider)
    bpath = Path(bridge_path).resolve() if bridge_path else (default_repo_root() / "pi" / "llm_bridge.mjs")
    node_ok, node_reason = _node_bridge_ready(bpath, node_bin=node_bin)

    if is_codex_subscription_provider(prov):
        if not node_ok:
            return False, None, f"codex_subscription_requires_local_node_bridge:{node_reason}"
        cred = resolve_codex_credential_path(prov, credential_path)
        if not cred and not (auth_path and Path(auth_path).expanduser().is_file()):
            return False, None, "codex_oauth_credentials_missing"
        return True, "node_bridge", None

    if node_ok:
        return True, "node_bridge", None

    if prov == OPENAI_API_PROVIDER:
        api_key, _ = _resolve_openai_http_config(
            base_url=base_url,
            auth_path=auth_path,
            env_overrides=env_overrides,
        )
        if api_key:
            return True, "python_openai_http", None
        return False, None, f"openai_api_key_missing_and_{node_reason}"

    return False, None, f"unsupported_nodeless_provider:{prov}:{node_reason}"


def invoke_node_llm_bridge(
    payload: Mapping[str, Any],
    *,
    bridge_path: str | Path | None = None,
    node_bin: str | Path | None = None,
    timeout_s: float = 240.0,
    env_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Invoke ``pi/llm_bridge.mjs`` via Node subprocess with secret-redacted error handling."""
    bpath = Path(bridge_path).resolve() if bridge_path else (default_repo_root() / "pi" / "llm_bridge.mjs")
    if not bpath.is_file():
        raise FileNotFoundError(f"LLM bridge script missing: {bpath}")
    node_exe = resolve_node_executable(node_bin)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    if any(env.get(k) for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")):
        env.setdefault("NODE_USE_ENV_PROXY", "1")
    payload_json = json.dumps(dict(payload))
    proc = subprocess.run(
        [node_exe, str(bpath)],
        input=payload_json,
        capture_output=True,
        text=True,
        env=env,
        timeout=float(timeout_s),
        check=False,
    )
    if proc.returncode == 0:
        stdout = proc.stdout.strip()
        if not stdout:
            raise RuntimeError("llm_bridge produced empty stdout")
        return json.loads(stdout.splitlines()[-1])
    last_err = redact_secret_text(proc.stderr.strip() or proc.stdout.strip() or f"exit_code={proc.returncode}")
    raise RuntimeError(f"llm_bridge failed ({proc.returncode}): {last_err}")


def invoke_openai_compatible_http(
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 240.0,
    env_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Zero-dependency stdlib urllib client for OpenAI-compatible multimodal chat completions."""
    t0 = time.monotonic()
    api_key, base_url = _resolve_openai_http_config(
        base_url=payload.get("base_url"),
        auth_path=payload.get("auth_path"),
        env_overrides=env_overrides,
    )
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for python_openai_http VLM invocation")

    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("Explicit model id is required for python_openai_http VLM invocation")

    content_parts: list[dict[str, Any]] = []
    user_text = str(payload.get("user_text") or "")
    if user_text:
        content_parts.append({"type": "text", "text": user_text})

    for img_item in payload.get("images") or ():
        img_path = Path(str(img_item["path"])).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"VLM image attachment missing: {img_path}")
        mime, _ = mimetypes.guess_type(str(img_path))
        mime = mime or "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )

    messages: list[dict[str, Any]] = []
    sys_prompt = str(payload.get("system_prompt") or "").strip()
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": content_parts})

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    thinking = str(payload.get("thinking") or "").strip().lower()
    if thinking in ("low", "medium", "high"):
        body["reasoning_effort"] = thinking

    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else str(exc)
        raise RuntimeError(
            f"OpenAI HTTP error {exc.code}: {redact_secret_text(err_body[:600])}"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI HTTP connection error: {redact_secret_text(str(exc))}") from None

    doc = json.loads(raw_body)
    choices = doc.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI HTTP response contained no choices")
    msg = choices[0].get("message") or {}
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        text = "\n".join(str(p.get("text") or "") for p in raw_content if isinstance(p, Mapping))
    else:
        text = str(raw_content or "")
    usage_raw = doc.get("usage") if isinstance(doc.get("usage"), Mapping) else {}
    in_tok = int(usage_raw.get("prompt_tokens", 0) or 0)
    out_tok = int(usage_raw.get("completion_tokens", 0) or 0)
    tot_tok = int(usage_raw.get("total_tokens", in_tok + out_tok) or 0)
    return {
        "provider": OPENAI_API_PROVIDER,
        "model": str(doc.get("model") or model),
        "text": text,
        "stop_reason": str(choices[0].get("finish_reason") or "stop"),
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "usage": {
            "input": in_tok,
            "output": out_tok,
            "cacheRead": 0,
            "cacheWrite": 0,
            "totalTokens": tot_tok,
        },
    }


_NON_TRANSIENT_HTTP_STATUS_RE = re.compile(
    r"""\b(?:http(?:\s+error)?|status(?:_?code)?)\s*\\?["']?\s*[:=]?\s*\\?["']?(?:400|401|403|404|405|422)\b""",
    re.IGNORECASE,
)
_TRANSIENT_HTTP_STATUS_RE = re.compile(
    r"""\b(?:http(?:\s+error)?|status(?:_?code)?)\s*\\?["']?\s*[:=]?\s*\\?["']?(?:429|500|502|503|504)\b""",
    re.IGNORECASE,
)

_TRANSIENT_VLM_ERROR_MARKERS = (
    "fetch failed",
    "econnreset",
    "etimedout",
    "econnrefused",
    "enotfound",
    "eai_again",
    "ehostunreach",
    "socket hang up",
    "socket disconnected",
    "connection reset",
    "broken pipe",
    "http connection error",
    "urlopen error",
    "temporarily unavailable",
    "bad gateway",
    "gateway timeout",
    "overloaded",
    "timed out",
)

_NON_TRANSIENT_VLM_ERROR_MARKERS = (
    "invalid_api_key",
    "unauthorized",
    "forbidden",
    "not_found",
)


def _is_transient_vlm_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, subprocess.TimeoutExpired)):
        return True
    msg = str(exc)
    msg_l = msg.lower()
    if _NON_TRANSIENT_HTTP_STATUS_RE.search(msg) or any(m in msg_l for m in _NON_TRANSIENT_VLM_ERROR_MARKERS):
        return False
    if _TRANSIENT_HTTP_STATUS_RE.search(msg):
        return True
    return any(m in msg_l for m in _TRANSIENT_VLM_ERROR_MARKERS)


def invoke_vlm_request(
    payload: Mapping[str, Any],
    *,
    bridge_path: str | Path | None = None,
    node_bin: str | Path | None = None,
    timeout_s: float = 240.0,
    env_overrides: Mapping[str, str] | None = None,
    max_transient_retries: int = 2,
    retry_backoff_s: tuple[float, ...] = (1.5, 3.0),
) -> dict[str, Any]:
    """Dispatch a multimodal VLM request using Node bridge when available, else stdlib OpenAI HTTP.

    Automatically retries strictly transient transport/gateway failures (e.g., ``fetch failed``,
    ``ECONNRESET``, HTTP 429/502/503/504) with bounded backoff while failing fast on 4xx/auth errors.
    """
    prov = normalize_provider(payload.get("provider"))
    avail, mode, reason = check_vlm_availability(
        provider=prov,
        bridge_path=bridge_path,
        node_bin=node_bin,
        credential_path=payload.get("credential_path"),
        auth_path=payload.get("auth_path"),
        base_url=payload.get("base_url"),
        env_overrides=env_overrides,
    )
    if not avail:
        raise RuntimeError(f"VLM unavailable ({reason})")

    def _call_once() -> dict[str, Any]:
        if mode == "node_bridge":
            return invoke_node_llm_bridge(
                payload,
                bridge_path=bridge_path,
                node_bin=node_bin,
                timeout_s=timeout_s,
                env_overrides=env_overrides,
            )
        return invoke_openai_compatible_http(
            payload,
            timeout_s=timeout_s,
            env_overrides=env_overrides,
        )

    retries = max(0, int(max_transient_retries))
    for attempt in range(retries + 1):
        try:
            return _call_once()
        except Exception as exc:
            if attempt >= retries or not _is_transient_vlm_error(exc):
                raise
            delay = float(retry_backoff_s[min(attempt, len(retry_backoff_s) - 1)]) if retry_backoff_s else 1.5
            if delay > 0.0:
                time.sleep(delay)
    raise RuntimeError("Unreachable VLM retry exit")


__all__ = [
    "check_vlm_availability",
    "default_repo_root",
    "extract_json_object",
    "invoke_node_llm_bridge",
    "invoke_openai_compatible_http",
    "invoke_vlm_request",
    "resolve_node_executable",
]
