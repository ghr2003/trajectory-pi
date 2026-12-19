"""M10-A independent demonstration-fidelity dual eligibility gate for motor memory."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

POOL_POSITIVE = 'positive'
POOL_DIAGNOSTIC = 'diagnostic'
POOL_NEGATIVE = 'negative'
POOL_QUARANTINE = 'quarantine'

VALID_POOLS: tuple[str, ...] = (POOL_POSITIVE, POOL_DIAGNOSTIC, POOL_NEGATIVE, POOL_QUARANTINE)

# Strictest-source permission precedence (higher = stricter)
POOL_STRICTNESS_ORDER: dict[str, int] = {
    POOL_POSITIVE: 0,
    POOL_DIAGNOSTIC: 1,
    POOL_QUARANTINE: 2,
    POOL_NEGATIVE: 3,
}

_FORBIDDEN_SELF_REVIEWERS = frozenset({
    '',
    'self',
    'solver',
    'memory_agent',
    'motor_memory',
    'advisor',
    'auto_self',
})


class SelfVerificationForbiddenError(PermissionError):
    """Raised when solver or Memory Agent attempts to self-verify demo fidelity."""


@dataclass(frozen=True)
class EligibilityDecision:
    """Authoritative M10-A gate decision determining storage pool & control permissions."""

    pool: str
    physics_status: str
    demo_fidelity_status: str
    verified_time_range: tuple[float, float] | None
    reviewer_identity: str
    evidence_refs: tuple[str, ...]
    controls_allowed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            'pool': self.pool,
            'physics_status': self.physics_status,
            'demo_fidelity_status': self.demo_fidelity_status,
            'verified_time_range': list(self.verified_time_range) if self.verified_time_range is not None else None,
            'reviewer_identity': self.reviewer_identity,
            'evidence_refs': list(self.evidence_refs),
            'controls_allowed': self.controls_allowed,
            'reason': self.reason,
        }


def _norm_window(win: Any) -> tuple[float, float] | None:
    if not isinstance(win, (list, tuple)) or len(win) != 2:
        return None
    try:
        t0, t1 = float(win[0]), float(win[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 >= t0):
        return None
    return (t0, t1)


def _windows_cover_same_interval(
    physics_win: tuple[float, float] | None,
    demo_win: tuple[float, float] | None,
    *,
    tol_s: float = 1e-3,
) -> tuple[bool, tuple[float, float] | None]:
    if physics_win is None or demo_win is None:
        return False, None
    ov0 = max(physics_win[0], demo_win[0])
    ov1 = min(physics_win[1], demo_win[1])
    if ov1 < ov0 - tol_s:
        return False, None
    # Require demo verification to cover the evaluated physics window (within tol_s)
    if demo_win[0] <= physics_win[0] + tol_s and demo_win[1] >= physics_win[1] - tol_s:
        return True, (round(physics_win[0], 6), round(physics_win[1], 6))
    return False, None


def _normalize_demo_status(raw: Any) -> str:
    s = str(raw or '').strip().lower()
    if s in ('verified', 'demo_fidelity_verified', 'pass', 'passed'):
        return 'verified'
    if s in ('rejected', 'conflict', 'needs_revision', 'failed', 'demo_conflict'):
        return 'rejected'
    if s in ('pending', 'pending_independent_review', ''):
        return 'pending'
    return 'unknown'


def _normalize_physics_status(raw: Any) -> str:
    s = str(raw or '').strip().lower()
    if s in ('passed', 'pass', 'qualified', 'true'):
        return 'passed'
    if s in ('failed', 'fail', 'false', 'rejected'):
        return 'failed'
    return 'unknown'


def assert_independent_reviewer(reviewer_identity: str | None) -> str:
    """Reject empty or self-assigned reviewer identities (Memory Agent / Solver)."""
    rev = str(reviewer_identity or '').strip()
    if rev.lower() in _FORBIDDEN_SELF_REVIEWERS:
        raise SelfVerificationForbiddenError(
            f'Reviewer identity {reviewer_identity!r} cannot self-verify demonstration fidelity'
        )
    return rev


def evaluate_eligibility(
    *,
    physics_status: str,
    demo_fidelity_status: str,
    physics_window_s: Sequence[float] | None,
    demo_window_s: Sequence[float] | None,
    reviewer_identity: str | None = None,
    evidence_refs: Sequence[str] = (),
    source_video_family_id: str | None = None,
    caller_role: str = 'harness',
) -> EligibilityDecision:
    """Apply M10-A dual gate before admitting any bundle to episodic/snapshot pools.

    Rules:
    - Memory Agent / Solver can NEVER self-verify ``demo_fidelity_status == 'verified'``.
    - Missing or `'unknown'` ``source_video_family_id`` forces ``quarantine``.
    - ``positive`` ONLY when ``physics_status == 'passed'`` AND ``demo_fidelity_status == 'verified'``
      in the same verified time window with independent reviewer & evidence refs.
    - ``physics_status == 'passed'`` + ``demo_fidelity_status == 'rejected'`` -> ``negative`` counterexample.
    - ``physics_status == 'failed'`` + ``demo_fidelity_status == 'verified'`` in same window -> ``diagnostic``.
    - Unverified / missing / mismatched window -> ``quarantine``.
    """
    p_stat = _normalize_physics_status(physics_status)
    d_stat = _normalize_demo_status(demo_fidelity_status)
    role_low = str(caller_role or '').strip().lower()
    if role_low in ('memory_agent', 'solver', 'advisor') and d_stat == 'verified':
        raise SelfVerificationForbiddenError(
            f'Caller role {caller_role!r} is strictly forbidden from certifying demo_fidelity_status=verified'
        )

    refs = tuple(str(r).strip() for r in (evidence_refs or ()) if str(r).strip())
    rev = str(reviewer_identity or '').strip()
    if d_stat == 'verified':
        rev = assert_independent_reviewer(rev)

    fam = str(source_video_family_id or '').strip()
    if not fam or fam.lower() in ('unknown', 'none', 'null', 'missing'):
        return EligibilityDecision(
            pool=POOL_QUARANTINE,
            physics_status=p_stat,
            demo_fidelity_status=d_stat,
            verified_time_range=None,
            reviewer_identity=rev or 'unknown',
            evidence_refs=refs,
            controls_allowed=False,
            reason='missing_or_unknown_source_video_family_id',
        )

    p_win = _norm_window(physics_window_s)
    d_win = _norm_window(demo_window_s)
    same_win, verified_win = _windows_cover_same_interval(p_win, d_win)

    if p_stat == 'passed' and d_stat == 'rejected':
        return EligibilityDecision(
            pool=POOL_NEGATIVE,
            physics_status=p_stat,
            demo_fidelity_status=d_stat,
            verified_time_range=verified_win or d_win,
            reviewer_identity=rev or 'independent_reviewer',
            evidence_refs=refs,
            controls_allowed=False,
            reason='physics_passed_but_demo_fidelity_rejected_counterexample',
        )

    if p_stat == 'failed' and d_stat == 'rejected':
        return EligibilityDecision(
            pool=POOL_NEGATIVE,
            physics_status=p_stat,
            demo_fidelity_status=d_stat,
            verified_time_range=verified_win or d_win,
            reviewer_identity=rev or 'independent_reviewer',
            evidence_refs=refs,
            controls_allowed=False,
            reason='physics_failed_and_demo_fidelity_rejected',
        )

    if p_stat == 'passed' and d_stat == 'verified':
        if not same_win or not refs:
            return EligibilityDecision(
                pool=POOL_QUARANTINE,
                physics_status=p_stat,
                demo_fidelity_status=d_stat,
                verified_time_range=None,
                reviewer_identity=rev,
                evidence_refs=refs,
                controls_allowed=False,
                reason='missing_evidence_refs_or_window_mismatch',
            )
        return EligibilityDecision(
            pool=POOL_POSITIVE,
            physics_status=p_stat,
            demo_fidelity_status=d_stat,
            verified_time_range=verified_win,
            reviewer_identity=rev,
            evidence_refs=refs,
            controls_allowed=True,
            reason='m10a_dual_gate_passed_and_demo_verified',
        )

    if p_stat == 'failed' and d_stat == 'verified' and same_win and refs:
        return EligibilityDecision(
            pool=POOL_DIAGNOSTIC,
            physics_status=p_stat,
            demo_fidelity_status=d_stat,
            verified_time_range=verified_win,
            reviewer_identity=rev,
            evidence_refs=refs,
            controls_allowed=False,
            reason='verified_intent_physics_failure_diagnostic',
        )

    return EligibilityDecision(
        pool=POOL_QUARANTINE,
        physics_status=p_stat,
        demo_fidelity_status=d_stat,
        verified_time_range=None,
        reviewer_identity=rev or 'pending',
        evidence_refs=refs,
        controls_allowed=False,
        reason='unverified_demo_fidelity_or_incomplete_window',
    )


def eligibility_from_goal_record(
    goal_entry: Mapping[str, Any],
    *,
    physics_passed: bool,
    bundle_window_s: Sequence[float] | None,
    source_video_family_id: str | None,
    caller_role: str = 'harness',
) -> EligibilityDecision:
    """Derive ``EligibilityDecision`` directly from an authoritative M2 Goal entry."""
    review = goal_entry.get('demo_fidelity_review') if isinstance(goal_entry.get('demo_fidelity_review'), Mapping) else {}
    verdict_raw = goal_entry.get('demo_fidelity_verdict') or review.get('verdict') or 'pending_independent_review'
    reviewer_id = review.get('reviewer_id') or ''
    evidence_refs = list(review.get('evidence_refs') or ())
    demo_win = goal_entry.get('reference_time_range') or goal_entry.get('physics_covered_range_s') or bundle_window_s
    phys_win = goal_entry.get('physics_covered_range_s') or bundle_window_s
    return evaluate_eligibility(
        physics_status='passed' if physics_passed else 'failed',
        demo_fidelity_status=str(verdict_raw),
        physics_window_s=phys_win,
        demo_window_s=demo_win,
        reviewer_identity=str(reviewer_id),
        evidence_refs=evidence_refs,
        source_video_family_id=source_video_family_id,
        caller_role=caller_role,
    )


def strictest_pool(pools: Sequence[str]) -> str:
    """Return the strictest permission pool across all contributing sources."""
    if not pools:
        return POOL_QUARANTINE
    best = POOL_POSITIVE
    best_rank = -1
    for p in pools:
        norm = str(p or POOL_QUARANTINE).strip().lower()
        rank = POOL_STRICTNESS_ORDER.get(norm, POOL_STRICTNESS_ORDER[POOL_QUARANTINE])
        if rank > best_rank:
            best_rank = rank
            best = norm if norm in VALID_POOLS else POOL_QUARANTINE
    return best


__all__ = [
    'EligibilityDecision',
    'POOL_DIAGNOSTIC',
    'POOL_NEGATIVE',
    'POOL_POSITIVE',
    'POOL_QUARANTINE',
    'POOL_STRICTNESS_ORDER',
    'SelfVerificationForbiddenError',
    'VALID_POOLS',
    'assert_independent_reviewer',
    'eligibility_from_goal_record',
    'evaluate_eligibility',
    'strictest_pool',
]
