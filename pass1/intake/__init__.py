"""Unified three-track Pass-1 intake, capability inspection, two-level fidelity routing, and canonical export (SSOT)."""
from __future__ import annotations

from .canonical_exporter import (
    RECON_PROVENANCE_SCHEMA,
    build_semantic_spec_and_state_from_frontend,
    export_canonical_frontend_from_recon,
    run_ssot_free_replay_probe,
)
from .cli import run_intake
from .inspect import (
    DexYCBCaptureAdapter,
    InputCapabilities,
    RGBDCaptureAdapter,
    StandardRGBDDirAdapter,
    inspect_input,
    list_rgbd_adapters,
    register_rgbd_adapter,
)
from .policy import (
    DEFAULT_RECON_POLICY,
    PhysicsGateParams,
    ReconPolicyConfig,
    resolve_physics_gate_params_from_deployment,
)
from .router import (
    HANDOFF_ROUTES,
    INTAKE_RECEIPT_SCHEMA,
    TRACK_NAMES,
    HandoffDecision,
    IntakeContractError,
    TrackDecision,
    evaluate_pass2_handoff,
    resolve_pass1_track,
)

__all__ = [
    "DEFAULT_RECON_POLICY",
    "DexYCBCaptureAdapter",
    "HANDOFF_ROUTES",
    "INTAKE_RECEIPT_SCHEMA",
    "InputCapabilities",
    "IntakeContractError",
    "PhysicsGateParams",
    "RECON_PROVENANCE_SCHEMA",
    "RGBDCaptureAdapter",
    "ReconPolicyConfig",
    "StandardRGBDDirAdapter",
    "TRACK_NAMES",
    "HandoffDecision",
    "TrackDecision",
    "build_semantic_spec_and_state_from_frontend",
    "evaluate_pass2_handoff",
    "export_canonical_frontend_from_recon",
    "inspect_input",
    "list_rgbd_adapters",
    "register_rgbd_adapter",
    "resolve_pass1_track",
    "resolve_physics_gate_params_from_deployment",
    "run_intake",
    "run_ssot_free_replay_probe",
]
