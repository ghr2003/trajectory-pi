"""Independent Visual Verifier package (`verifier/`)."""
from __future__ import annotations

from verifier.adapter import IndependentVisualVerifierAdapter, parse_verifier_response
from verifier.blind_runner import (
    BlindSampleSpec,
    load_blind_manifest,
    run_blind_evaluation,
    score_blind_results,
    verdict_to_dict,
)
from verifier.evidence_pack import (
    build_blind_bundle,
    build_composite_triptych_images,
    build_entity_anonymizer,
    build_region_anonymizer,
    compute_embodiment_proportions,
    extract_kinematic_and_contact_facts,
    make_anonymous_id,
    sanitize_blind_mapping,
)
from verifier.prompts import VERIFIER_SYSTEM_PROMPT, build_verifier_user_prompt

__all__ = [
    "BlindSampleSpec",
    "IndependentVisualVerifierAdapter",
    "VERIFIER_SYSTEM_PROMPT",
    "build_blind_bundle",
    "build_composite_triptych_images",
    "build_entity_anonymizer",
    "build_region_anonymizer",
    "build_verifier_user_prompt",
    "compute_embodiment_proportions",
    "extract_kinematic_and_contact_facts",
    "load_blind_manifest",
    "make_anonymous_id",
    "parse_verifier_response",
    "run_blind_evaluation",
    "sanitize_blind_mapping",
    "score_blind_results",
    "verdict_to_dict",
]
