"""Minimal schema registry for Core and frozen modules."""
from .commands import CLOCK_SCHEMA, COMMAND_SCHEMA, NUMERIC_POLICY_SCHEMA, PARAMETERS_SCHEMA, B, I, N, NONNEG, P, POS, SHA, mapping, nullable
from .generators import PREDICATE, REF, S, V3, WINDOW, arr, obj

def record(name, fields, required=None):
    return obj(dict(schema={"const": name}, **fields), ["schema", *(fields if required is None else required)])

LOCAL_REF = obj(dict(path=S, sha256=SHA, schema=S), ("path", "sha256"))
START = obj(dict(
    kind={"enum": ["formal_reset", "executed_checkpoint", "predicted_internal_state", "privileged_diagnostic"]},
    artifact_ref=REF, state_sha256=SHA, clock_sha256=SHA, scene_identity=S, native_step=I, actual_time_s=N,
    reference_time_s=N, parent_attempt_id=S, parent_command_ref=REF, interventions=arr(S),
    checkpoint_file_ref=obj(dict(path=S, sha256=SHA), ("path", "sha256")),
), ("kind",))
BINDING = obj(dict(
    task_id=S, run_id=S, release_id=S, scene_identity=S, physics_identity=S, experiment_protocol_ref=REF,
    task_target_ref=REF, budget_account_id=S, reference_intent_ref=REF, evaluation_contract_ref=REF,
    start_ref=START, base_command_ref=nullable(REF), command_compiler_version=S, observer_version=S,
    dependency_manifest_ref=REF, start_state_digest=SHA,
), ("task_id", "run_id", "release_id", "scene_identity", "physics_identity", "experiment_protocol_ref",
    "task_target_ref", "budget_account_id", "reference_intent_ref", "evaluation_contract_ref", "start_ref",
    "base_command_ref", "command_compiler_version", "observer_version", "dependency_manifest_ref"))
PREDICATE_RESULT = obj(dict(
    metric=S, status={"enum": ["known", "unknown", "not_observed"]}, value=nullable(N), unit=S,
    coverage_fraction=N, comparison={"enum": ["lt", "le", "gt", "ge", "eq"]}, threshold=N,
    passed=nullable(B), sampling=S, backend=S, predicate_digest=S, predicate_index=I, threshold_source=S,
    satisfied_duration_s=N, observed_duration_s=N, window_duration_s=N, unknown_duration_s=N,
    integral=N, longest_contiguous_duration=N,
), ("metric", "status", "value", "unit", "coverage_fraction", "comparison", "threshold", "passed", "sampling", "backend"))

SCHEMAS = {
    "ArtifactRef": REF, "StartRef": START, "Binding": BINDING,
    "trajectory.predicate.v2": PREDICATE,
    "trajectory.command_plan.v2": COMMAND_SCHEMA,
    "trajectory.clock_plan.v2": CLOCK_SCHEMA,
    "NumericPolicy": NUMERIC_POLICY_SCHEMA,
    "FamilyParameters": PARAMETERS_SCHEMA,
    "BudgetPolicy": {"type": "object"},
    "trajectory.final_review.v1": record("trajectory.final_review.v1", dict(
        experiment_protocol_ref=REF, task_target_ref=REF, evaluation_contract_ref=REF, replay_ref=REF,
        objective_outcome={"enum": ["passed", "unknown", "failed"]}, full_reference_coverage=B,
        duration_within_bounds=B, tracking_qualified=B, conditions=arr(PREDICATE_RESULT),
        physics_profile_ref=REF, physical_scope=S, wrist_wrench=mapping({"type": "object"}),
        auxiliary_forces={"const": False}, human_review_status={"enum": ["pending", "not_required"]},
        model_assessment={"type": "null"},
        observation_scope=obj(dict(stage={"const": "final_replay"}, backend={"const": "native"}, trace_ref=LOCAL_REF),
                              ("stage", "backend", "trace_ref")),
    )),
    "trajectory.blind_review_packet.v1": record("trajectory.blind_review_packet.v1", dict(
        anonymous_id=S, task_description=S, media=arr(obj(dict(file=S, sha256=SHA), ("file", "sha256")), 1),
        status={"const": "pending"}, objective_result_disclosed={"const": False}, method_identity_disclosed={"const": False},
    )),
    "trajectory.blind_review_mapping.v1": record("trajectory.blind_review_mapping.v1", dict(
        anonymous_id=S, experiment_protocol_ref=REF, objective_report_ref=REF,
        media=arr(obj(dict(file=S, source_artifact_id=S), ("file", "source_artifact_id")), 1),
    )),
    "trajectory.experiment_protocol.v1": record("trajectory.experiment_protocol.v1", dict(
        experiment_id=S, protocol_revision=P, episode_set_ref=REF, task_target_ref=REF,
        evaluation_contract_ref=REF, initial_motion_prior_ref=REF, numerical_policy_ref=REF,
        physics_profile_ref=REF, controller_policy_ref=REF, allowed_changes_ref=REF,
        budget_account_policy_ref=REF, selection_policy_ref=REF, final_review_policy_ref=REF, source_manifest_ref=REF,
    )),
    "trajectory.experiment_sources.v1": record("trajectory.experiment_sources.v1", dict(
        release_id=S, scene_identity=S, physics_identity=S, initial_state_sha256=SHA,
        asset_refs=arr(REF), dependency_lock_ref=REF, measurement_definition_refs=arr(REF, 1), source_provenance_ref=REF,
    )),
    "trajectory.evaluation_contract.v3": {"type": "object"},
    "trajectory.task_target.v1": record("trajectory.task_target.v1", dict(
        task_description=S, published_request_ref=REF, source_evidence_refs=arr(REF, 1), quality_review_ref=REF,
    )),
    "trajectory.physics_profile.v1": record("trajectory.physics_profile.v1", dict(
        physics_identity=S, mode={"enum": ["floating_wrist_unlimited", "floating_wrist_bounded", "limited_actuator"]},
        limit_source_refs=arr(REF), wrist_limit_metrics=arr(S),
        wrench_quantiles=arr(dict(N, minimum=0, maximum=1), 1), scope_statement=S,
    )),
    "trajectory.final_review_policy.v1": record("trajectory.final_review_policy.v1", dict(
        human_review_required=B, blind_review=B, objective_independent={"const": True},
    )),
    "trajectory.controller_policy.v1": record("trajectory.controller_policy.v1", dict(
        mode={"enum": ["agent", "rule"]}, tool_allowlist=arr(S, 1), model_config={"type": "object"},
        context_config={"type": "object"}, policy_provenance_ref=REF,
    )),
    "trajectory.selection_policy.v1": {"type": "object"},
    "trajectory.allowed_changes.v1": {"type": "object"},
    "trajectory.reference_intent.v2": {"type": "object"},
    "trajectory.budget_account_policy.v1": {"type": "object"},
}
