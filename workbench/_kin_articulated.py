"""Thin public facade for white-box 1-DoF articulated mechanism workbench primitives.

Implementation is cleanly factored into three single-responsibility submodules:
- ``_kin_articulated_core``: discovery, constraint-free RNE generalized demand, planar support balance,
  and polygonal Coulomb friction-cone counterexample diagnosis.
- ``_kin_articulated_inspect``: read-only demand profile sweep, compiled body surface frame, and
  materialized rollout mechanism auditor for cold-start LLMs.
- ``_kin_articulated_drive``: unilateral 1-DoF drive allocation, base stabilization, and multi-knot drive compiler.
"""
from __future__ import annotations

from ._kin_articulated_core import (
    diagnose_wrench_counterexample,
    discover_passive_mechanisms,
    effective_pair_friction,
    evaluate_planar_support,
    inspect_body_load_scope,
    mechanism_generalized_demand,
    support_balance_for_entity,
)
from ._kin_articulated_drive import (
    compile_mechanism_drive,
    solve_base_stabilization,
    solve_mechanism_drive,
)
from ._kin_articulated_inspect import (
    audit_mechanism_rollout,
    body_local_surface_frame,
    mechanism_demand_profile,
)

__all__ = [
    'audit_mechanism_rollout',
    'body_local_surface_frame',
    'compile_mechanism_drive',
    'diagnose_wrench_counterexample',
    'discover_passive_mechanisms',
    'effective_pair_friction',
    'evaluate_planar_support',
    'inspect_body_load_scope',
    'mechanism_demand_profile',
    'mechanism_generalized_demand',
    'solve_base_stabilization',
    'solve_mechanism_drive',
    'support_balance_for_entity',
]
