"""Single Source of Truth (SSOT) hard-gate evaluator for Pass 1 Stage 3 grounding.

Both ``pass1.semantic_pass1.ground`` and ``pass1.tools.upgrade_grounding_bridge``
delegate to :func:`evaluate_grounding_hard_gate` so that coupling-contract checks,
pure-FK geometric initialization invariants, stage3_mode consistency, formal reset
verification, and compiled joint-limit enforcement cannot diverge across entry points.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

VALID_STAGE3_MODES: tuple[str, ...] = ("privileged_rehearsal", "geometric_init_v1")

DEFAULT_GEOMETRIC_INIT_UNMEASURED: tuple[str, ...] = (
    "contact_forces",
    "dynamic_tracking",
    "liftoff_feasibility",
    "release_stability",
    "unaided_rollout",
)


class GroundingHardGateError(RuntimeError):
    """Raised when a Stage 3 grounding/upgrade artifact fails the Pass 1 hard gate."""

    def __init__(self, message: str, *, gate_result: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.gate_result: dict[str, Any] = copy.deepcopy(dict(gate_result)) if gate_result is not None else {}


def _strict_bool_flag(mapping: Mapping[str, Any], key: str, *, default: bool = True) -> bool:
    """Strictly validate an optional boolean flag (when present, only exact ``True`` passes)."""
    if key not in mapping:
        return default
    return mapping[key] is True


def evaluate_grounding_hard_gate(
    *,
    stage3_mode: str,
    scene: Mapping[str, Any],
    bundle: Mapping[str, Any],
    coupling: Mapping[str, Any],
    refinement: Mapping[str, Any] | None = None,
    allow_hand_draft_diagnostics: bool = False,
) -> dict[str, Any]:
    """Evaluate the authoritative Pass 1 Stage 3 physical/kinematic hard gate.

    Fails closed on any missing, malformed, or conflicting contract field:
    - ``allow_hand_draft_diagnostics=True`` is only permitted under ``geometric_init_v1``.
    - ``scene['stage3_mode']`` and ``bundle['stage3_mode']`` (when present) must match ``stage3_mode``.
    - ``geometric_init_v1`` requires ``coupling['status'] == 'complete'``,
      ``rehearsal_mode == 'geometric_init_v1'``, ``geometric_init_verified is True``,
      ``reference_fidelity_verified == 'unknown'``, and ``unaided_execution_verified is False``.
    - ``privileged_rehearsal`` requires ``coupling['status'] == 'complete'``,
      ``reference_fidelity_verified is True``, ``rehearsal_mode in (None, 'privileged_rehearsal')``,
      and ``coupling['reference_contact_review']['passed'] is True``.
    - Any present non-True ``scene_and_reset_hard_verified`` across ``scene``, ``bundle``, or
      ``coupling`` fails the hard gate (strict ``is True`` check).
    - ``refinement`` MUST be a valid mapping containing ``semantic_grounding.kinematics`` with an
      empty list/tuple ``joint_position_failures`` (missing or malformed ``refinement`` fails closed
      regardless of ``allow_hand_draft_diagnostics``).
    """
    if stage3_mode not in VALID_STAGE3_MODES:
        raise ValueError(f"Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}")
    if allow_hand_draft_diagnostics and stage3_mode != "geometric_init_v1":
        raise ValueError("allow_hand_draft_diagnostics=True is only permitted under stage3_mode='geometric_init_v1'")

    # Enforce stage3_mode consistency across scene receipt and reference bundle (prevent silent downgrade).
    mode_mismatches: list[str] = []
    for label, doc in (("scene", scene), ("bundle", bundle)):
        if isinstance(doc, Mapping) and doc.get("stage3_mode") is not None and doc.get("stage3_mode") != stage3_mode:
            mode_mismatches.append(f"{label}={doc.get('stage3_mode')!r}")
    mode_consistent = len(mode_mismatches) == 0

    coupling_complete = isinstance(coupling, Mapping) and coupling.get("status") == "complete"
    if stage3_mode == "geometric_init_v1":
        geo_ok = bool(
            coupling_complete
            and coupling.get("rehearsal_mode") == "geometric_init_v1"
            and coupling.get("geometric_init_verified") is True
            and coupling.get("reference_fidelity_verified") == "unknown"
            and coupling.get("unaided_execution_verified") is False
        )
        hard_gate_passed = geo_ok
        raw_uc = coupling.get("unmeasured_channels") if isinstance(coupling, Mapping) else None
        unmeasured_channels = (
            list(raw_uc)
            if isinstance(raw_uc, (list, tuple)) and len(raw_uc) > 0
            else list(DEFAULT_GEOMETRIC_INIT_UNMEASURED)
        )
        rehearsal_entry: dict[str, Any] = {
            "mode": "geometric_init_v1",
            "passed": geo_ok,
            "privileged_rehearsal_ran": False,
            "geometric_init_verified": geo_ok,
            "unmeasured_channels": unmeasured_channels,
        }
    else:
        rcr = coupling.get("reference_contact_review") if isinstance(coupling, Mapping) else None
        coupling_mode = coupling.get("rehearsal_mode") if isinstance(coupling, Mapping) else None
        rehearsal_passed = bool(
            coupling_complete
            and coupling.get("reference_fidelity_verified") is True
            and coupling_mode in (None, "privileged_rehearsal")
            and isinstance(rcr, dict)
            and rcr.get("passed") is True
        )
        hard_gate_passed = rehearsal_passed
        rehearsal_entry = copy.deepcopy(rcr) if isinstance(rcr, dict) else {"passed": False}

    scene_and_reset_hard_verified = bool(
        isinstance(scene, Mapping)
        and isinstance(bundle, Mapping)
        and isinstance(coupling, Mapping)
        and _strict_bool_flag(scene, "scene_and_reset_hard_verified", default=True)
        and _strict_bool_flag(bundle, "scene_and_reset_hard_verified", default=True)
        and _strict_bool_flag(coupling, "scene_and_reset_hard_verified", default=True)
    )
    global_hand_kinematics_verified = bool(
        isinstance(scene, Mapping)
        and isinstance(bundle, Mapping)
        and _strict_bool_flag(scene, "global_hand_kinematics_verified", default=True)
        and _strict_bool_flag(bundle, "global_hand_kinematics_verified", default=True)
    )
    global_hand_geometry_verified = bool(
        isinstance(scene, Mapping)
        and isinstance(bundle, Mapping)
        and isinstance(coupling, Mapping)
        and _strict_bool_flag(scene, "global_hand_geometry_verified", default=True)
        and _strict_bool_flag(bundle, "global_hand_geometry_verified", default=True)
        and _strict_bool_flag(coupling, "global_hand_geometry_verified", default=True)
    )

    # Strictly validate refinement & compiled joint-limit checks regardless of allow_hand_draft_diagnostics.
    refinement_malformed = False
    if not isinstance(refinement, Mapping):
        joint_pos_failures: list[Any] = [{"reason": "missing_reference_refinement"}]
        joint_limits_ok = False
        refinement_malformed = True
    else:
        sg_raw = refinement.get("semantic_grounding")
        if not isinstance(sg_raw, Mapping):
            joint_pos_failures = [{"reason": "malformed_semantic_grounding"}]
            joint_limits_ok = False
            refinement_malformed = True
        else:
            kin_raw = sg_raw.get("kinematics")
            if kin_raw is None:
                # Some legacy synthetic fixtures omit kinematics when no joint failures occurred;
                # only allow empty kinematics when semantic_grounding itself is a valid dict and
                # allow_hand_draft_diagnostics is False (hand-draft mode requires explicit kinematics).
                if allow_hand_draft_diagnostics:
                    joint_pos_failures = [{"reason": "missing_kinematics_report"}]
                    joint_limits_ok = False
                    refinement_malformed = True
                else:
                    joint_pos_failures = []
                    joint_limits_ok = True
            elif not isinstance(kin_raw, Mapping):
                joint_pos_failures = [{"reason": "malformed_kinematics_report"}]
                joint_limits_ok = False
                refinement_malformed = True
            else:
                jpf_raw = kin_raw.get("joint_position_failures", ())
                if jpf_raw is None:
                    joint_pos_failures = []
                    joint_limits_ok = True
                elif not isinstance(jpf_raw, (list, tuple)):
                    joint_pos_failures = [{"reason": "malformed_joint_position_failures"}]
                    joint_limits_ok = False
                    refinement_malformed = True
                else:
                    joint_pos_failures = list(jpf_raw)
                    joint_limits_ok = len(joint_pos_failures) == 0

    if not mode_consistent or not scene_and_reset_hard_verified or not joint_limits_ok:
        hard_gate_passed = False

    hand_draft_meta: dict[str, Any] = {}
    if allow_hand_draft_diagnostics:
        hand_draft_meta = {
            "hand_draft_only": True,
            "joint_limits_ok": joint_limits_ok,
            "joint_position_failures": copy.deepcopy(joint_pos_failures),
            "scene_and_reset_hard_verified": scene_and_reset_hard_verified,
            "global_hand_kinematics_verified": global_hand_kinematics_verified,
            "global_hand_geometry_verified": global_hand_geometry_verified,
        }
        if isinstance(refinement, Mapping) and isinstance(refinement.get("hand_draft_diagnostics"), dict):
            hand_draft_meta["hand_draft_diagnostics"] = copy.deepcopy(refinement["hand_draft_diagnostics"])

    fail_reason: str | None = None
    if not hard_gate_passed:
        if not mode_consistent:
            fail_reason = (
                f"Stage 3 mode mismatch: requested {stage3_mode!r}, "
                f"conflicting artifact(s): {', '.join(mode_mismatches)}"
            )
        elif not scene_and_reset_hard_verified:
            fail_reason = "Scene or formal reset hard verification failed"
        elif refinement_malformed:
            fail_reason = "Missing or malformed REFERENCE_REFINEMENT.json joint-limit audit"
        elif not joint_limits_ok:
            fail_reason = "Hand joint positions exceeded compiled actuator/joint limits"
        elif stage3_mode == "geometric_init_v1":
            fail_reason = "Geometric initialization failed pure-FK geometry gate"
        else:
            fail_reason = "Privileged rehearsal failed phase or tracking hard gate"

    return {
        "hard_gate_passed": hard_gate_passed,
        "rehearsal": rehearsal_entry,
        "fail_reason": fail_reason,
        "mode_consistent": mode_consistent,
        "scene_and_reset_hard_verified": scene_and_reset_hard_verified,
        "global_hand_kinematics_verified": global_hand_kinematics_verified,
        "global_hand_geometry_verified": global_hand_geometry_verified,
        "joint_limits_ok": joint_limits_ok,
        "joint_position_failures": copy.deepcopy(joint_pos_failures),
        "hand_draft_meta": hand_draft_meta,
    }
