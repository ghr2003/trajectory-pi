"""Isolated adapters for pass1/stage3_*.py and pass1/tools/rebuild_isolated_start.py.

Routes through core.sim (and harness when loaded) rather than deleted
wb_compile / wb_native_eval / window_workbench modules.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trajectory_protocol.commands import B, I, N, P, POS, SHA, S, nullable, obj

LOOP_POLICY = obj(
    dict(
        auto_advance=B, window_span_s=POS, rolling_buffer_s=POS,
        commit_fraction={"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
        beam_width=P, branch_retry_limit=P, diversity_position_scale_m=POS,
        diversity_rotation_scale_rad=POS, diversity_joint_scale_rad=POS,
        contact_disagreement_weight=POS, minimum_diversity_distance=POS,
        rewind_before_onset_s=POS, pre_onset_lead_s=POS, pre_failure_margin_s=POS,
        min_partial_advance_s=POS, checkpoint_grid_s=POS,
        continuation_horizon_s={"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
        receding_advance_target_s=POS, polish_generations_after_admissible={"type": "integer", "minimum": 0, "maximum": 1},
        spline_native_chunk_size=nullable(I), spline_stop_on_clean_chunk=B,
        spline_clean_chunk_target=P, spline_clean_chunk_max_cost=nullable(N),
        spline_stop_job_on_clean_chunk=B,
    ),
    ("auto_advance", "window_span_s", "rolling_buffer_s", "commit_fraction", "beam_width", "branch_retry_limit",
     "diversity_position_scale_m", "diversity_rotation_scale_rad", "diversity_joint_scale_rad",
     "contact_disagreement_weight", "minimum_diversity_distance", "rewind_before_onset_s"),
)


def _harness_mod(name: str):
    import importlib
    return importlib.import_module(name)


def committed_start(service):
    try:
        return _harness_mod("harness.service").committed_start(service)
    except ImportError as exc:
        raise RuntimeError("committed_start requires harness.service (M2)") from exc


def restore_start(service, start_ref):
    try:
        return _harness_mod("harness.service").restore_start(service, start_ref)
    except ImportError as exc:
        raise RuntimeError("restore_start requires harness.service (M2)") from exc


def resolve_qualified_suffix_for_checkpoint(*args, **kwargs):
    raise RuntimeError("verified_commit requires full harness ledger (M2)")


def load_verified_parent_plan_for_suffix(*args, **kwargs):
    raise RuntimeError("verified_commit requires full harness ledger (M2)")


def load_committed_end_observation_for_checkpoint(*args, **kwargs):
    return None


def _decode_trace_in_worker(*args, **kwargs):
    from workbench.native_eval import decode_trace_in_worker
    return decode_trace_in_worker(*args, **kwargs)


def _write_native_admission_fast(*args, **kwargs):
    from workbench.native_eval import write_native_admission_fast
    return write_native_admission_fast(*args, **kwargs)


def _native_checkpoint_options(*args, **kwargs):
    from workbench.native_eval import native_checkpoint_options
    return native_checkpoint_options(*args, **kwargs)


class DomainTools:
    """Thin adapter delegating to harness.service.DomainTools when M2 is loaded."""
    def __init__(self, *args, **kwargs):
        self._impl = _harness_mod("harness.service").DomainTools(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._impl, item)
