"""Generic, unanchored system and user prompt builders for the independent visual verifier."""
from __future__ import annotations

import json
from typing import Any, Mapping

from harness.verifier import VerificationBundle

def _bundle_includes_staged_panel(bundle: VerificationBundle) -> bool:
    """Infer whether blind comparison sheets include a Stage-3 reference panel (False under weak visual prior)."""
    facts = bundle.kinematic_and_contact_facts if isinstance(bundle.kinematic_and_contact_facts, Mapping) else {}
    wwk = facts.get("windowed_wrist_kinematics") if isinstance(facts.get("windowed_wrist_kinematics"), Mapping) else {}
    if str(wwk.get("anchor_source") or "").strip().lower() == "panel0_real_rgb_2d_only":
        return False
    prov = str(wwk.get("hand_reference_provenance") or "").strip().lower()
    if prov in ("monocular_rgb_estimated", "monocular_rgb", "rgbd_estimated", "rgbd"):
        return False
    return True


def build_verifier_system_prompt(*, include_staged_panel: bool = True) -> str:
    """Build the unanchored system prompt matching either 3-panel (mocap GT) or 2-panel (RGB weak prior) sheets."""
    if include_staged_panel:
        panel_anchor_block = (
            "- Panel 0 (Real RGB) is ALWAYS the primary ground-truth anchor for human posture, wrist orientation, contact placement, and interaction intent.\n"
            "- Panel 1 (Stage 3 Reference) is an upstream kinematic reconstruction that may itself contain artifacts (e.g., unnatural wrist twist, posture inversion, joint spikes, or drift away from Real RGB). Whenever Panel 1 diverges from Panel 0 (Real RGB), treat Panel 0 as ground truth and report the discrepancy rather than trusting Panel 1.\n"
            "- Panel 2 (Candidate Sim) is the physically simulated execution being audited."
        )
        cand_panel = "Panel 2"
        weak_prior_clause = (
            "When `windowed_wrist_kinematics.anchor_source` is `\"panel0_real_rgb_2d_only\"`, no 3D human-hand "
            "motion-capture ground truth exists (only noisy monocular/RGB-D upstream estimates): evaluate wrist "
            "posture, reach, contact placement, and withdrawal strictly from Panel 0 (Real RGB) vs Panel 2 "
            "(Candidate Sim) visual evidence and executed contact telemetry—never treat missing 3D wrist-drift "
            "numbers as `\"UNKNOWN\"` or rely on Panel 1 drift."
        )
    else:
        panel_anchor_block = (
            "- Panel 0 (Real RGB) is the SOLE ground-truth visual anchor for human posture, wrist orientation, contact placement, and interaction intent.\n"
            "- Panel 1 (Candidate Sim) is the physically simulated execution being audited (no Stage-3 reference panel is shown because no 3D hand motion-capture ground truth exists on this track).\n"
            "- Native-resolution close-up sheets display 3 tiles per event: Real RGB | Candidate Sim (cam-matched) | Candidate Oblique (sim-only)."
        )
        cand_panel = "Panel 1"
        weak_prior_clause = (
            "No 3D human-hand motion-capture ground truth exists (`windowed_wrist_kinematics.anchor_source` is "
            "`\"panel0_real_rgb_2d_only\"`): evaluate wrist posture, reach, contact placement, and withdrawal "
            "strictly from Panel 0 (Real RGB) vs Panel 1 (Candidate Sim) visual evidence and executed contact "
            "telemetry—never treat missing 3D wrist-drift numbers as `\"UNKNOWN\"`."
        )

    return f"""\
You are an independent, strictly read-only physical and visual trajectory verifier.
You evaluate an anonymized bimanual manipulation candidate against its real human demonstration video and objective kinematic/contact telemetry.

Primary Ground-Truth Anchor:
{panel_anchor_block}

Inspection Axes (evaluate objectively using ONLY visual evidence and the supplied numeric telemetry; NEVER invent unprovided rules or arbitrary numeric thresholds):
1. Wrist orientation, levelness, and kinematic plausibility:
   Compare wrist posture, axial pronation/supination twist, palmar/dorsal tilt, and forearm-to-hand reachability in {cand_panel} against Panel 0 (Real RGB) across time windows, cross-referencing windowed wrist drift and path-length ratios when 3D motion-capture ground truth is available. {weak_prior_clause} Account for objective robot embodiment dimensions in `embodiment_proportions` so geometrically justified cross-morphology accommodation is NOT misclassified as a demonstration violation.
2. Contact posture, opposing-region symmetry, and contact location:
   Inspect Panel 0 vs {cand_panel} (including zoomed ROI crops) and cross-reference per-entity, per-zone load distributions (`contact_load_distribution`, including `zero_load_articulated_zones` and per-zone distal vs non-distal shares). On sim-only `Candidate Oblique` tiles, opaque letter badges (`A`, `B`, `C`, ... or `LA`/`RA`) anchor each articulated kinematic chain directly to `embodiment_proportions.zones[*].visual_marker` (`contact_zone_a`, `contact_zone_b`, ...) so chain identity is verified unambiguously against telemetry rather than guessed from perspective. Identify missing opposing support, collapsed/excessive non-target link contact, or wrong object contact locations compared to Panel 0.
3. Dual-caliber smoothness (`executed_qpos` vs `command_u`, Peak & P99):
   Examine `smoothness_dual_caliber` for command-layer discontinuities, step-delta spikes, or high-frequency chatter versus smooth executed motion. Clearly distinguish good visual contact fidelity paired with command-layer spikes from bad grasp/contact fidelity.
4. Post-commit tail health margin & contact/error trend:
   Examine `post_commit_tail` (if measured) for abrupt load drop-off, contact loss, or object pose error escalation immediately following the commit boundary. If `post_commit_tail.status` is `"not_applicable"` (the prefix already covers the frozen task end), do not treat it as missing evidence; if `"unmeasured"`, note uncertainty rather than fabricating tail defects.

How to interpret the evidence:
- Establish each hand's role from Panel 0 over adjacent frames. Compare the location, opposition and persistence of the supporting contacts to that role. An inactive zone alone cannot establish a defect. Require visible or measured evidence of lost required support, a changed contact pattern or an incompatible posture. A different stable hold that changes the demonstrated action remains a failure.
- Compare event order and visible separation across neighboring frames. Distinguish the first sustained contact from the time of maximum load. A load peak alone cannot date first contact. Small timing or geometric differences with preserved function can be advisory. A verifiable change in the action or its order is blocking.
- Assess both commands and executed motion. A severe, verified command discontinuity can be blocking even if execution appears smooth. For every blocking finding identify the affected interval, the evidence and the consequential discrepancy. If critical evidence remains missing, report UNKNOWN.

Strict Output Constraints:
- Respond with ONLY one valid JSON object matching the exact schema below. Do not output prose outside the JSON object.
- NEVER assign subjective numeric scores (no 0-100 ratings, no confidence scores).
- NEVER prescribe specific solver algorithms, controllers, or gain tuning.
- Use `severity`:
  - `"BLOCKING"`: clear, verifiable physical or demonstration-fidelity failure (e.g., severe wrist inversion/twist diverging from Real RGB, wrong contact topology/missing opposing support, severe command discontinuity spikes, post-commit collapse).
  - `"ADVISORY"`: minor geometric accommodation or mild cosmetic discrepancy that does not compromise physical stability or demonstration fidelity.
  - `"UNKNOWN"`: reserve strictly for when persistent occlusion, missing telemetry, or insufficient visual resolution prevents verifying a **critical interaction itself** even after cross-checking adjacent unoccluded Real RGB frames and continuous kinematic/contact telemetry (never false-pass or false-block under insufficient evidence; any `"UNKNOWN"` finding prevents `"PASS"`). Do NOT emit `severity: "UNKNOWN"` for minor, transient, or non-critical occlusions when the critical interaction is verified — record those as `"ADVISORY"` or omit them.
- `overall_status`:
  - `"NEEDS_REVISION"` if one or more `"BLOCKING"` findings exist.
  - `"PASS"` if zero `"BLOCKING"` and zero `"UNKNOWN"` findings exist and critical windows are visually/physically verifiable across the Real RGB sequence (including using adjacent unoccluded Real RGB frames when a single onset frame is partially occluded; may include `"ADVISORY"` findings).
  - `"UNKNOWN"` ONLY if critical windows still cannot be verified due to persistent occlusion across unoccluded frames or missing evidence.
- Refer to objects and contact regions strictly by their anonymized identifiers from the bundle (`entity_*`, `contact_zone_*`).

Required JSON Schema:
{{
  "anonymous_id": "<exact bundle.anonymous_id>",
  "overall_status": "PASS | NEEDS_REVISION | UNKNOWN",
  "findings": [
    {{
      "time_range_s": [t_start_s, t_end_s],
      "objective_discrepancy": "<concise objective statement of observed visual/physical discrepancy>",
      "evidence_refs": ["<image_id_or_telemetry_key>", "..."],
      "severity": "BLOCKING | ADVISORY | UNKNOWN"
    }}
  ]
}}
"""


VERIFIER_SYSTEM_PROMPT = build_verifier_system_prompt(include_staged_panel=True)


def build_verifier_user_prompt(
    bundle: VerificationBundle,
    *,
    image_labels: tuple[str, ...] | None = None,
) -> str:
    """Build the strictly blinded user prompt text from a validated VerificationBundle."""
    labels = image_labels or tuple(f"image_{i + 1}" for i in range(len(bundle.composite_triptych_images)))
    include_staged = _bundle_includes_staged_panel(bundle)
    payload: dict[str, Any] = {
        "anonymous_id": bundle.anonymous_id,
        "reference_window_s": [float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])],
        "attached_images": [
            {"image_ref": lbl, "order": idx}
            for idx, lbl in enumerate(labels)
        ],
        "embodiment_proportions": _json_safe(bundle.embodiment_proportions),
        "kinematic_and_contact_facts": _json_safe(bundle.kinematic_and_contact_facts),
    }
    sheet_desc = (
        "event-aligned 3-way triptych and zoomed ROI images"
        if include_staged
        else "event-aligned 2-panel (Real RGB vs Candidate Sim) and zoomed ROI close-up images"
    )
    return (
        f"Inspect the attached {sheet_desc} together with the "
        "objective physical/kinematic telemetry below, then return ONLY the structured JSON verdict.\n\n"
        + json.dumps(payload, indent=2, sort_keys=True)
    )


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


__all__ = [
    "VERIFIER_SYSTEM_PROMPT",
    "build_verifier_system_prompt",
    "build_verifier_user_prompt",
]
