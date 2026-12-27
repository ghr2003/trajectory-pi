"""Runtime extension adoption, API friction, and candidate-conversion telemetry from authoritative TRIALS.jsonl.

Anti-Goodhart invariant (V5.1, Codex-audited):
- ``ADOPTION_WEIGHT_IN_PROMOTION = 0.0``: extension adoption metrics are strictly diagnostic feedback
  for the Researcher (discovering unused modules, API friction errors, and candidate conversion rates),
  NEVER part of formal A/B pass verdicts or promotion scores.
- Grounded in runtime ``usage_trace`` events emitted directly by ``harness/research/_worker.py`` into
  ``TRIALS.jsonl`` (never relying solely on AST regex over truncated 8192-char transcript previews).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence


ADOPTION_WEIGHT_IN_PROMOTION: float = 0.0


def summarize_extension_adoption(
    trials_jsonl_path: str | Path | None,
    *,
    session_id_filter: str | None = None,
    delivered_a1_files: Sequence[str] = (),
) -> dict[str, Any]:
    """Aggregate runtime ``ctx.ext`` discovery, invocation, friction, and candidate conversion from ``TRIALS.jsonl``."""
    delivered_mods = sorted({
        Path(str(f)).stem
        for f in delivered_a1_files
        if str(f).endswith(".py") and "/" not in str(f) and not Path(str(f)).stem.startswith("_")
    })
    delivered_skills = sorted({
        Path(str(f)).stem
        for f in delivered_a1_files
        if str(f).startswith("skills/") and str(f).count("/") == 1 and str(f).endswith(".md")
    })
    out: dict[str, Any] = {
        "observable": False,
        "adoption_weight_in_promotion": ADOPTION_WEIGHT_IN_PROMOTION,
        "ext_bundle_digest": None,
        "ext_discovered": False,
        "ext_listed": False,
        "ext_methods_called": [],
        "ext_call_counts": {},
        "ext_total_calls": 0,
        "ext_call_error_count": 0,
        "ext_call_errors": [],
        "ext_candidates_produced": 0,
        "ext_candidates_evaluated": 0,
        "ext_candidates_submitted": 0,
        "ext_load_error": None,
        "first_physics_pass_eval_seq": None,
        "delivered_modules": delivered_mods,
        "unused_delivered_modules": list(delivered_mods),
        "skills_bundle_digest": None,
        "skills_load_error": None,
        "skills_listed": False,
        "skills_read": [],
        "skills_read_counts": {},
        "skills_total_reads": 0,
        "skills_read_errors": [],
        "skills_read_error_count": 0,
        "delivered_skills": delivered_skills,
        "unused_delivered_skills": list(delivered_skills),
        "turns_observed": 0,
    }
    if not trials_jsonl_path:
        return out
    tp = Path(trials_jsonl_path)
    if not tp.is_file() or tp.is_symlink():
        return out

    methods_called: set[str] = set()
    call_counts: dict[str, int] = {}
    call_errors: list[dict[str, Any]] = []
    produced_digests: set[str] = set()
    all_evaluated_digests: set[str] = set()
    evaluated_ext_digests: set[str] = set()
    all_submitted_digests: set[str] = set()
    submitted_ext_count = 0
    first_pass_seq: int | None = None
    cumulative_evals = 0
    ext_listed = False
    bundle_digest: str | None = None
    ext_load_error: str | None = None
    skills_listed = False
    skills_read_set: set[str] = set()
    skills_read_counts: dict[str, int] = {}
    skills_read_errors: list[dict[str, Any]] = []
    skills_bundle_digest: str | None = None
    skills_load_error: str | None = None
    turns_obs = 0

    for line in tp.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if not isinstance(row, Mapping):
            continue
        if session_id_filter is not None and str(row.get("session_id") or "") != str(session_id_filter):
            continue
        res = row.get("result")
        if not isinstance(res, Mapping):
            continue
        ut = res.get("usage_trace")
        if not isinstance(ut, Mapping):
            continue
        turns_obs += 1
        if ut.get("ext_bundle_digest"):
            bundle_digest = str(ut["ext_bundle_digest"])
        if ut.get("ext_load_error"):
            ext_load_error = str(ut["ext_load_error"])
        if ut.get("ext_listed") is True:
            ext_listed = True
        if ut.get("skills_bundle_digest"):
            skills_bundle_digest = str(ut["skills_bundle_digest"])
        if ut.get("skills_load_error"):
            skills_load_error = str(ut["skills_load_error"])
        if ut.get("skills_listed") is True:
            skills_listed = True
        for sk in ut.get("skills_read") or ():
            skills_read_set.add(str(sk))
        raw_sk_counts = ut.get("skills_read_counts")
        if isinstance(raw_sk_counts, Mapping):
            for sk, cnt in raw_sk_counts.items():
                sk_s = str(sk)
                skills_read_counts[sk_s] = skills_read_counts.get(sk_s, 0) + int(cnt or 0)
                if int(cnt or 0) > 0:
                    skills_read_set.add(sk_s)
        for sk_err in ut.get("skills_read_errors") or ():
            if isinstance(sk_err, Mapping) and len(skills_read_errors) < 32:
                skills_read_errors.append(dict(sk_err))
        for sym in ut.get("ext_methods_called") or ():
            methods_called.add(str(sym))
        raw_counts = ut.get("ext_call_counts")
        if isinstance(raw_counts, Mapping):
            for sym, cnt in raw_counts.items():
                call_counts[str(sym)] = call_counts.get(str(sym), 0) + int(cnt or 0)
        for err in ut.get("ext_call_errors") or ():
            if isinstance(err, Mapping) and len(call_errors) < 32:
                call_errors.append(dict(err))
        for dig in ut.get("ext_candidate_digests_produced") or ():
            produced_digests.add(str(dig))
        for dig in ut.get("ext_candidate_digests_evaluated") or ():
            evaluated_ext_digests.add(str(dig))
        for dig in ut.get("evaluated_candidate_digests") or ():
            all_evaluated_digests.add(str(dig))
        for dig in ut.get("submitted_candidate_digests") or ():
            all_submitted_digests.add(str(dig))
        submitted_ext_count += int(ut.get("ext_candidate_submitted_count") or 0)

        turn_first_pass = ut.get("first_physics_pass_eval_seq")
        if first_pass_seq is None and isinstance(turn_first_pass, int) and not isinstance(turn_first_pass, bool) and turn_first_pass >= 1:
            first_pass_seq = cumulative_evals + turn_first_pass
        cumulative_evals += int(ut.get("candidates_evaluated") or 0)

    if turns_obs == 0:
        return out

    # Cross-turn digest intersection catches multi-turn workflows and deduplicates repeated identical submits (P2-2)
    cross_turn_evaluated = evaluated_ext_digests | (produced_digests & all_evaluated_digests)
    if all_submitted_digests:
        eff_submitted_ext = len(produced_digests & all_submitted_digests)
    else:
        eff_submitted_ext = min(submitted_ext_count, len(produced_digests)) if produced_digests else submitted_ext_count

    used_mods = {sym.split(".", 1)[0] for sym in methods_called if "." in sym}
    unused_mods = [m for m in delivered_mods if m not in used_mods]
    unused_skills = [s for s in delivered_skills if s not in skills_read_set]

    out.update({
        "observable": True,
        "ext_bundle_digest": bundle_digest,
        "ext_load_error": ext_load_error,
        "ext_discovered": bool(ext_listed or methods_called),
        "ext_listed": bool(ext_listed),
        "ext_methods_called": sorted(methods_called),
        "ext_call_counts": dict(sorted(call_counts.items())),
        "ext_total_calls": sum(call_counts.values()),
        "ext_call_error_count": len(call_errors),
        "ext_call_errors": call_errors,
        "ext_candidates_produced": len(produced_digests),
        "ext_candidates_evaluated": len(cross_turn_evaluated),
        "ext_candidates_submitted": eff_submitted_ext,
        "first_physics_pass_eval_seq": first_pass_seq,
        "unused_delivered_modules": unused_mods,
        "skills_bundle_digest": skills_bundle_digest,
        "skills_load_error": skills_load_error,
        "skills_listed": bool(skills_listed),
        "skills_read": sorted(skills_read_set),
        "skills_read_counts": dict(sorted(skills_read_counts.items())),
        "skills_total_reads": sum(skills_read_counts.values()),
        "skills_read_errors": skills_read_errors,
        "skills_read_error_count": len(skills_read_errors),
        "unused_delivered_skills": unused_skills,
        "turns_observed": turns_obs,
    })
    return out


__all__ = [
    "ADOPTION_WEIGHT_IN_PROMOTION",
    "summarize_extension_adoption",
]
