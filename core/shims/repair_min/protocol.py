"""Minimal frozen authority resolver for final_review.py."""
from trajectory_protocol.bindings import digest
from trajectory_protocol.errors import require
from trajectory_protocol.metrics import validate_predicate
from trajectory_protocol.validation import validate
from .files import read


def authority(service):
    cfg = service.tools.config["repair"]
    ref = cfg.get("experiment_protocol_ref")
    require(ref, "protocol_draft", "Missing externally frozen experiment protocol")
    pref = service.resolve_ref(ref)
    proto = read(service.tools.resolve(pref["artifact_id"]))
    validate(proto, "trajectory.experiment_protocol.v1")
    refs = {k: service.resolve_ref(v) for k, v in proto.items() if k.endswith("_ref")}
    sources = read(service.tools.resolve(refs["source_manifest_ref"]["artifact_id"]))
    validate(sources, "trajectory.experiment_sources.v1")
    if getattr(service, "release_id", None):
        require(sources["release_id"] == service.release_id, "binding_mismatch", "Release mismatch")
    for r in [*sources["asset_refs"], *sources["measurement_definition_refs"], sources["dependency_lock_ref"], sources["source_provenance_ref"]]:
        service.resolve_ref(r)
    ev = read(service.tools.resolve(refs["evaluation_contract_ref"]["artifact_id"]))
    validate(ev, "trajectory.evaluation_contract.v3")
    require(ev["contract_digest"] == digest({k: v for k, v in ev.items() if k != "contract_digest"}), "binding_mismatch", "Evaluation digest differs")
    require(service.resolve_ref(ev["task_target_ref"]) == refs["task_target_ref"], "binding_mismatch", "Evaluation target differs")
    native = read(service.tools.resolve(service.resolve_ref(ev["native_contract_ref"])["artifact_id"]))
    from library.reference_tracking import validate as validate_tracking
    validate_tracking(native)
    require(set(native["entities"]) == set(ev["entities"]), "binding_mismatch", "Target entities differ")
    for pred in [*ev["task_conditions"], *ev["physical_limits"]]:
        validate_predicate(pred)
    allowed = read(service.tools.resolve(refs["allowed_changes_ref"]["artifact_id"]))
    target = read(service.tools.resolve(refs["task_target_ref"]["artifact_id"]))
    bp = read(service.tools.resolve(refs["budget_account_policy_ref"]["artifact_id"]))
    validate(target, "trajectory.task_target.v1")
    validate(allowed, "trajectory.allowed_changes.v1")
    for r in [target["published_request_ref"], target["quality_review_ref"], *target["source_evidence_refs"], *allowed["published_motion_prior_refs"]]:
        service.resolve_ref(r)
    validate(read(service.tools.resolve(refs["initial_motion_prior_ref"]["artifact_id"])), "trajectory.reference_intent.v2")
    num = read(service.tools.resolve(refs["numerical_policy_ref"]["artifact_id"]))
    require(cfg.get("budget") == num, "binding_mismatch", "Numerical policy differs")
    validate(read(service.tools.resolve(refs["physics_profile_ref"]["artifact_id"])), "trajectory.physics_profile.v1")
    ctrl = read(service.tools.resolve(refs["controller_policy_ref"]["artifact_id"]))
    validate(ctrl, "trajectory.controller_policy.v1")
    require(cfg.get("tool_allowlist") == ctrl["tool_allowlist"], "binding_mismatch", "Configured tools differ")
    validate(read(service.tools.resolve(refs["selection_policy_ref"]["artifact_id"])), "trajectory.selection_policy.v1")
    validate(read(service.tools.resolve(refs["final_review_policy_ref"]["artifact_id"])), "trajectory.final_review_policy.v1")
    validate(bp, "trajectory.budget_account_policy.v1")
    require(cfg.get("budget_account") == bp, "binding_mismatch", "Run account differs")
    return dict(protocol_ref=pref, protocol=proto, refs=refs, evaluation=ev, native=native, allowed=allowed, target=target, budget_policy=bp, sources=sources)
