"""Pluggable independent visual verifier protocol and default human-review adapter."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

_FORBIDDEN_BLIND_WORDS_RE = re.compile(
    r"\b(?:curls?|spreads?|pinch(?:es|ing)?|approach(?:es|ing|ed)?|close_grasp|"
    r"thumb|index|middle|ring|pinky|digit_?\d+|"
    r"spoon|mug|cup|bowl|shadow[ _-]?hand|allegro[ _-]?hand|inspire[ _-]?hand)\b",
    re.IGNORECASE,
)
# Feedback-only return path preserves ordinary motion adjectives/verbs ("approaching/approached/approaches")
# while still blocking "approach" (hardware/action verb) and every hardware/anatomy/object identifier.
_FORBIDDEN_FEEDBACK_WORDS_RE = re.compile(
    r"\b(?:curls?|spreads?|pinch(?:es|ing)?|approach|close_grasp|"
    r"thumb|index|middle|ring|pinky|digit_?\d+|"
    r"spoon|mug|cup|bowl|shadow[ _-]?hand|allegro[ _-]?hand|inspire[ _-]?hand)\b",
    re.IGNORECASE,
)
_FORBIDDEN_BLIND_FINGER_COUNT_RE = re.compile(
    r"\b\d+\s*[- ]?\s*fingers?\b|\b(?:one|two|three|four|five)\s*[- ]?\s*fingers?\b",
    re.IGNORECASE,
)


def scrub_blind_text(text: Any, *, feedback: bool = False, replacement: str = "[REDACTED]") -> str:
    """SSOT blind text scrubber (strict on inputs; preserves ordinary motion words on feedback return paths)."""
    word_re = _FORBIDDEN_FEEDBACK_WORDS_RE if feedback else _FORBIDDEN_BLIND_WORDS_RE
    cleaned = word_re.sub(replacement, str(text))
    return _FORBIDDEN_BLIND_FINGER_COUNT_RE.sub(replacement, cleaned)
_LEAKAGE_KEYS = frozenset({
    "run_id",
    "version",
    "version_tag",
    "release_id",
    "solver_rationale",
    "solver_notes",
    "elapsed_s",
    "elapsed_time_s",
    "task_specific_rule",
    "method_name",
})


@dataclass(frozen=True)
class VerificationBundle:
    anonymous_id: str
    reference_window_s: tuple[float, float]
    composite_triptych_images: tuple[str, ...]
    kinematic_and_contact_facts: dict[str, Any]
    embodiment_proportions: dict[str, Any]


@dataclass(frozen=True)
class VerifierFinding:
    time_range_s: tuple[float, float]
    objective_discrepancy: str
    evidence_refs: tuple[str, ...]
    severity: Literal["BLOCKING", "ADVISORY", "UNKNOWN"]


@dataclass(frozen=True)
class VerifierVerdict:
    anonymous_id: str
    overall_status: Literal["PASS", "NEEDS_REVISION", "UNKNOWN"]
    findings: tuple[VerifierFinding, ...]
    latency_s: float
    token_usage: dict[str, int]


@runtime_checkable
class VerifierAdapter(Protocol):
    """Protocol implemented by independent candidate visual verifiers."""

    def review_candidate(self, bundle: VerificationBundle) -> VerifierVerdict:
        ...


def _scan_blind_value(value: Any, *, field_path: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_path} must be finite, got {value!r}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            ks = str(k)
            if ks.lower() in _LEAKAGE_KEYS:
                raise ValueError(f"{field_path}.{ks} leaks forbidden blinding metadata")
            _scan_blind_value(v, field_path=f"{field_path}.{ks}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for idx, item in enumerate(value):
            _scan_blind_value(item, field_path=f"{field_path}[{idx}]")
        return
    txt = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)
    match = _FORBIDDEN_BLIND_WORDS_RE.search(txt) or _FORBIDDEN_BLIND_FINGER_COUNT_RE.search(txt)
    if match:
        raise ValueError(
            f"{field_path} contains forbidden hardware/object/anatomy token {match.group(0)!r}"
        )


def validate_blind_bundle(bundle: VerificationBundle) -> VerificationBundle:
    """Verify blinding invariants and finite bounds on a VerificationBundle."""
    if not isinstance(bundle, VerificationBundle):
        raise TypeError(f"Expected VerificationBundle, got {type(bundle).__name__}")
    aid = str(bundle.anonymous_id or "").strip()
    if not aid:
        raise ValueError("VerificationBundle.anonymous_id must be non-empty")
    _scan_blind_value(aid, field_path="anonymous_id")
    if len(bundle.reference_window_s) != 2:
        raise ValueError("VerificationBundle.reference_window_s must be a 2-tuple (t0, t1)")
    t0, t1 = float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 >= t0):
        raise ValueError(f"Invalid VerificationBundle.reference_window_s={bundle.reference_window_s!r}")
    _scan_blind_value(bundle.kinematic_and_contact_facts, field_path="kinematic_and_contact_facts")
    _scan_blind_value(bundle.embodiment_proportions, field_path="embodiment_proportions")
    return bundle


def verdict_to_demo_fidelity_verdict(verdict: VerifierVerdict) -> str:
    """Map VerifierVerdict.overall_status to authoritative Goal.demo_fidelity_verdict."""
    status = str(verdict.overall_status or "").strip()
    if status == "PASS":
        return "demo_fidelity_verified"
    if status == "NEEDS_REVISION":
        return "rejected"
    if status == "UNKNOWN":
        return "pending_independent_review"
    raise ValueError(f"Unsupported VerifierVerdict.overall_status={status!r}")


class HumanReviewAdapter:
    """Default VerifierAdapter returning pending independent review (UNKNOWN)."""

    def review_candidate(self, bundle: VerificationBundle) -> VerifierVerdict:
        validate_blind_bundle(bundle)
        finding = VerifierFinding(
            time_range_s=(float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])),
            objective_discrepancy="pending_independent_review",
            evidence_refs=tuple(str(p) for p in bundle.composite_triptych_images),
            severity="UNKNOWN",
        )
        return VerifierVerdict(
            anonymous_id=bundle.anonymous_id,
            overall_status="UNKNOWN",
            findings=(finding,),
            latency_s=0.0,
            token_usage={"input_tokens": 0, "output_tokens": 0},
        )


__all__ = [
    "HumanReviewAdapter",
    "VerificationBundle",
    "VerifierAdapter",
    "VerifierFinding",
    "VerifierVerdict",
    "scrub_blind_text",
    "validate_blind_bundle",
    "verdict_to_demo_fidelity_verdict",
]
