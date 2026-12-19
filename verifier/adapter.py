"""Independent Visual Verifier adapter implementing harness.verifier.VerifierAdapter."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable, Mapping

from harness.verifier import (
    VerificationBundle,
    VerifierAdapter,
    VerifierFinding,
    VerifierVerdict,
    validate_blind_bundle,
)
from verifier.prompts import VERIFIER_SYSTEM_PROMPT, build_verifier_user_prompt

_VALID_SEVERITIES = frozenset({"BLOCKING", "ADVISORY", "UNKNOWN"})
_VALID_STATUSES = frozenset({"PASS", "NEEDS_REVISION", "UNKNOWN"})
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_node_executable(explicit_node: str | Path | None = None) -> str:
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


def _resolve_credential_path(explicit: str | Path | None = None) -> str | None:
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


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("Empty verifier response text")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    m = _FENCE_RE.search(text)
    if m:
        parsed = json.loads(m.group(1))
        if isinstance(parsed, dict):
            return parsed

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Verifier response did not contain a valid JSON object: {text[:200]!r}")


def parse_verifier_response(
    raw_text: str,
    *,
    expected_anonymous_id: str,
    default_window_s: tuple[float, float],
    latency_s: float,
    token_usage: Mapping[str, int] | None = None,
) -> VerifierVerdict:
    """Parse and validate structured JSON response from the verifier model into VerifierVerdict."""
    doc = _extract_json_object(raw_text)
    raw_status = str(doc.get("overall_status", "")).strip().upper()
    if raw_status not in _VALID_STATUSES:
        raise ValueError(f"Unsupported overall_status in verifier response: {raw_status!r}")

    raw_findings = doc.get("findings")
    if raw_findings is None:
        raw_findings = []
    if not isinstance(raw_findings, list):
        raise ValueError("Verifier response 'findings' must be a JSON array")

    parsed_findings: list[VerifierFinding] = []
    t0_def, t1_def = float(default_window_s[0]), float(default_window_s[1])
    for item in raw_findings:
        if not isinstance(item, Mapping):
            raise ValueError(f"Finding entry must be an object, got {type(item).__name__}")
        sev = str(item.get("severity", "")).strip().upper()
        if sev not in _VALID_SEVERITIES:
            raise ValueError(f"Unsupported finding severity: {sev!r}")
        tr = item.get("time_range_s")
        if isinstance(tr, (list, tuple)) and len(tr) == 2:
            ts, te = float(tr[0]), float(tr[1])
            if not (math.isfinite(ts) and math.isfinite(te)):
                ts, te = t0_def, t1_def
            elif te < ts:
                ts, te = te, ts
        else:
            ts, te = t0_def, t1_def
        disc = str(item.get("objective_discrepancy") or "").strip()
        if not disc:
            raise ValueError("Finding objective_discrepancy must be non-empty")
        refs_raw = item.get("evidence_refs") or ()
        refs = tuple(str(r).strip() for r in refs_raw if str(r).strip()) if isinstance(refs_raw, (list, tuple)) else (str(refs_raw),)
        parsed_findings.append(
            VerifierFinding(
                time_range_s=(ts, te),
                objective_discrepancy=disc,
                evidence_refs=refs,
                severity=sev,  # type: ignore[arg-type]
            )
        )

    # Any verified BLOCKING defect forces NEEDS_REVISION (even if headline was PASS or UNKNOWN);
    # a PASS headline cannot override an unresolved UNKNOWN finding.
    final_status = raw_status
    severities = {f.severity for f in parsed_findings}
    if "BLOCKING" in severities:
        final_status = "NEEDS_REVISION"
    elif final_status == "PASS" and "UNKNOWN" in severities:
        final_status = "UNKNOWN"

    usage_norm = {
        "input_tokens": int((token_usage or {}).get("input_tokens", 0)),
        "output_tokens": int((token_usage or {}).get("output_tokens", 0)),
        "cache_read_tokens": int((token_usage or {}).get("cache_read_tokens", 0)),
        "cache_write_tokens": int((token_usage or {}).get("cache_write_tokens", 0)),
        "total_tokens": int((token_usage or {}).get("total_tokens", 0)),
    }
    return VerifierVerdict(
        anonymous_id=expected_anonymous_id,
        overall_status=final_status,  # type: ignore[arg-type]
        findings=tuple(parsed_findings),
        latency_s=float(latency_s),
        token_usage=usage_norm,
    )


class IndependentVisualVerifierAdapter:
    """Isolated sub-context visual/outcome verifier using pi/llm_bridge.mjs."""

    def __init__(
        self,
        *,
        provider: str = "openai-codex",
        model: str = "gpt-6.3-astra",
        thinking: str = "high",
        bridge_path: str | Path | None = None,
        node_bin: str | Path | None = None,
        credential_path: str | Path | None = None,
        auth_path: str | Path | None = None,
        models_path: str | Path | None = None,
        timeout_s: float = 240.0,
        env_overrides: Mapping[str, str] | None = None,
        bridge_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        fallback_unknown_on_error: bool = False,
    ) -> None:
        self.provider = str(provider)
        self.model = str(model)
        self.thinking = str(thinking)
        self.bridge_path = Path(bridge_path).resolve() if bridge_path else (_default_repo_root() / "pi" / "llm_bridge.mjs")
        self.node_bin = str(node_bin) if node_bin else None
        self.credential_path = _resolve_credential_path(credential_path)
        self.auth_path = str(Path(auth_path).resolve()) if auth_path else None
        self.models_path = str(Path(models_path).resolve()) if models_path else None
        self.timeout_s = float(timeout_s)
        self.env_overrides = dict(env_overrides or {})
        self.bridge_runner = bridge_runner
        self.fallback_unknown_on_error = bool(fallback_unknown_on_error)
        self.last_review_record: dict[str, Any] | None = None

    def _invoke_bridge_subprocess(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.bridge_path.is_file():
            raise FileNotFoundError(f"LLM bridge script missing: {self.bridge_path}")
        node_exe = _resolve_node_executable(self.node_bin)
        env = os.environ.copy()
        env.update(self.env_overrides)
        if any(env.get(k) for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")):
            env.setdefault("NODE_USE_ENV_PROXY", "1")
        proc = subprocess.run(
            [node_exe, str(self.bridge_path)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"exit_code={proc.returncode}"
            raise RuntimeError(f"llm_bridge failed ({proc.returncode}): {err_msg}")
        stdout = proc.stdout.strip()
        if not stdout:
            raise RuntimeError("llm_bridge produced empty stdout")
        return json.loads(stdout.splitlines()[-1])

    def review_candidate_with_metadata(self, bundle: VerificationBundle) -> tuple[VerifierVerdict, dict[str, Any]]:
        """Run an isolated review and return `(VerifierVerdict, raw_audit_metadata)`."""
        validate_blind_bundle(bundle)
        image_labels = tuple(f"image_{i + 1}" for i in range(len(bundle.composite_triptych_images)))
        user_text = build_verifier_user_prompt(bundle, image_labels=image_labels)

        t_start = time.monotonic()
        images_payload: list[dict[str, str]] = []
        try:
            if not bundle.composite_triptych_images:
                raise ValueError("Missing composite_triptych_images: visual verifier requires at least one image (fail-closed)")
            for img_p in bundle.composite_triptych_images:
                p = Path(str(img_p))
                if not p.is_file():
                    raise FileNotFoundError(f"Triptych image missing on disk: {p}")
                images_payload.append({"path": str(p.resolve())})

            request: dict[str, Any] = {
                "provider": self.provider,
                "model": self.model,
                "thinking": self.thinking,
                "system_prompt": VERIFIER_SYSTEM_PROMPT,
                "user_text": user_text,
                "images": images_payload,
            }
            if self.credential_path:
                request["credential_path"] = self.credential_path
            if self.auth_path:
                request["auth_path"] = self.auth_path
            if self.models_path:
                request["models_path"] = self.models_path

            raw_res = (
                self.bridge_runner(request)
                if self.bridge_runner is not None
                else self._invoke_bridge_subprocess(request)
            )
            wall_s = round(time.monotonic() - t_start, 4)
            usage = raw_res.get("usage") if isinstance(raw_res.get("usage"), Mapping) else {}
            token_usage = {
                "input_tokens": int(usage.get("input", 0) or 0),
                "output_tokens": int(usage.get("output", 0) or 0),
                "cache_read_tokens": int(usage.get("cacheRead", 0) or 0),
                "cache_write_tokens": int(usage.get("cacheWrite", 0) or 0),
                "total_tokens": int(usage.get("totalTokens", 0) or 0),
            }
            raw_text = str(raw_res.get("text") or "")
            verdict = parse_verifier_response(
                raw_text,
                expected_anonymous_id=bundle.anonymous_id,
                default_window_s=bundle.reference_window_s,
                latency_s=wall_s,
                token_usage=token_usage,
            )
            meta = {
                "anonymous_id": bundle.anonymous_id,
                "provider": str(raw_res.get("provider", self.provider)),
                "model": str(raw_res.get("model", self.model)),
                "thinking": self.thinking,
                "stop_reason": str(raw_res.get("stop_reason", "stop")),
                "bridge_latency_ms": float(raw_res.get("latency_ms", wall_s * 1000.0)),
                "wall_latency_s": wall_s,
                "image_count": len(images_payload),
                "token_usage": token_usage,
                "raw_text": raw_text,
                "error": None,
            }
            self.last_review_record = meta
            return verdict, meta
        except Exception as exc:
            wall_s = round(time.monotonic() - t_start, 4)
            if not self.fallback_unknown_on_error:
                raise
            verdict = VerifierVerdict(
                anonymous_id=bundle.anonymous_id,
                overall_status="UNKNOWN",
                findings=(
                    VerifierFinding(
                        time_range_s=(float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])),
                        objective_discrepancy=f"verifier_invocation_or_parse_error: {type(exc).__name__}: {exc}",
                        evidence_refs=image_labels,
                        severity="UNKNOWN",
                    ),
                ),
                latency_s=wall_s,
                token_usage={
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "total_tokens": 0,
                },
            )
            meta = {
                "anonymous_id": bundle.anonymous_id,
                "provider": self.provider,
                "model": self.model,
                "thinking": self.thinking,
                "stop_reason": "error",
                "bridge_latency_ms": wall_s * 1000.0,
                "wall_latency_s": wall_s,
                "image_count": len(images_payload),
                "token_usage": verdict.token_usage,
                "raw_text": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
            self.last_review_record = meta
            return verdict, meta

    def review_candidate(self, bundle: VerificationBundle) -> VerifierVerdict:
        verdict, _ = self.review_candidate_with_metadata(bundle)
        return verdict


assert isinstance(IndependentVisualVerifierAdapter(), VerifierAdapter)

__all__ = [
    "IndependentVisualVerifierAdapter",
    "parse_verifier_response",
]
