"""Modular white-box Trajectory Workbench & Single-Truth Telemetry package."""
from __future__ import annotations

from . import kinematics_math
from ._primitives import EditOutcome, PrimitiveOutcome
from .candidate import UNMEASURED, BatchResult, Candidate, RolloutResult, apply_tail_policy
from .contact_diff import compute_contact_plan_digest, diff_contacts, normalize_contact_plan
from .context import (
    GoalAccessor,
    WorkbenchContext,
    register_context_extension,
    run_workbench_python,
    unregister_context_extension,
)
from .native_eval import (
    admit_candidate,
    clear_base_plan_cache,
    eval_native_batch,
    get_base_plan_cache_stats,
    get_or_compile_base_prefix_plan,
    load_batch,
    load_candidate_controls,
    register_worker_trace_compressor,
    register_worker_trace_compressor_spec,
    register_worker_trace_result_handler,
    unregister_worker_trace_compressor,
    unregister_worker_trace_compressor_spec,
    unregister_worker_trace_result_handler,
)
from .renderer import PersistentEglRenderer, PersistentRenderer, ShowReceipt
from .sandbox import clone_readonly_model, execute_sandboxed, model_physics_fingerprint, validate_code
from .telemetry import (
    HandContactAccumulator,
    HandReferenceTrack,
    build_candidate_step_series,
    build_contact_lookup,
    compute_segment_telemetry,
    detect_slice_phase_transitions_and_extrema,
    load_step_series,
    sample_hand_reference_track,
    save_step_series_npz,
    slice_step_series_and_compute_telemetry,
)
from .workspace import FlatWorkspace

__all__ = [
    'BatchResult',
    'Candidate',
    'EditOutcome',
    'FlatWorkspace',
    'GoalAccessor',
    'HandContactAccumulator',
    'HandReferenceTrack',
    'PersistentEglRenderer',
    'PersistentRenderer',
    'PrimitiveOutcome',
    'RolloutResult',
    'ShowReceipt',
    'UNMEASURED',
    'WorkbenchContext',
    'admit_candidate',
    'apply_tail_policy',
    'build_candidate_step_series',
    'build_contact_lookup',
    'clear_base_plan_cache',
    'clone_readonly_model',
    'compute_contact_plan_digest',
    'compute_segment_telemetry',
    'detect_slice_phase_transitions_and_extrema',
    'diff_contacts',
    'eval_native_batch',
    'execute_sandboxed',
    'get_base_plan_cache_stats',
    'get_or_compile_base_prefix_plan',
    'kinematics_math',
    'load_batch',
    'load_candidate_controls',
    'load_step_series',
    'model_physics_fingerprint',
    'normalize_contact_plan',
    'register_context_extension',
    'register_worker_trace_compressor',
    'register_worker_trace_compressor_spec',
    'register_worker_trace_result_handler',
    'run_workbench_python',
    'sample_hand_reference_track',
    'save_step_series_npz',
    'slice_step_series_and_compute_telemetry',
    'unregister_context_extension',
    'unregister_worker_trace_compressor',
    'unregister_worker_trace_compressor_spec',
    'unregister_worker_trace_result_handler',
    'validate_code',
]
