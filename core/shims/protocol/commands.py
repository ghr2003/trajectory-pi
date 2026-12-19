"""Closed, dependency-free canonical command and clock wire contracts."""
from .generators import N, REF, S, TRAJECTORY_MODE, V3, WINDOW, arr, obj

I = {"type": "integer", "minimum": 0}
P = {"type": "integer", "minimum": 1}
B = {"type": "boolean"}
SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
NONNEG = {"type": "number", "minimum": 0}
POS = {"type": "number", "exclusiveMinimum": 0}
def nullable(value): return {"anyOf": [value, {"type": "null"}]}
def mapping(value): return {"type": "object", "additionalProperties": value}
def vector(n): return dict(arr(N, n), maxItems=n)
FILE_REF = obj(dict(path=S, sha256=SHA, schema=S), ("path", "sha256"))
HASH_REF = obj(dict(sha256=SHA), ("sha256",))
REFERENCE = {"anyOf": [REF, FILE_REF]}
NUMERIC_POLICY = dict(control_dtype="float32", quaternion_dtype="float32", time_dtype="float64",
                      normalization_version="unit-adjacent-sign-v1", quantization_version="ieee754-nearest-even-v1", byte_order="little")
NUMERIC_POLICY_SCHEMA = obj({k: {"const": v} for k, v in NUMERIC_POLICY.items()}, tuple(NUMERIC_POLICY))
CLOCK_SEGMENT = obj(dict(actual_start_s=NONNEG, actual_end_s=NONNEG, reference_start_s=NONNEG, reference_end_s=NONNEG),
                    ("actual_start_s", "actual_end_s", "reference_start_s", "reference_end_s"))
CLOCK_SCHEMA = obj(
    dict(schema={"const": "trajectory.clock_plan.v2"}, clock_id=S, parent_clock_ref=nullable(HASH_REF),
         frozen_prefix_end_actual_s=NONNEG, frozen_prefix_end_reference_s=NONNEG, segments=arr(CLOCK_SEGMENT, 1),
         duration_bounds=obj(dict(min_s=NONNEG, max_s=NONNEG), ("min_s", "max_s")),
         interpolation={"const": "piecewise_linear"}, rounding_version={"const": "floor-start-ceil-end-tolerance-1e-10-v1"}, digest=SHA),
    ("schema", "clock_id", "parent_clock_ref", "frozen_prefix_end_actual_s", "frozen_prefix_end_reference_s",
     "segments", "duration_bounds", "interpolation", "rounding_version", "digest"),
)
BOUNDARY_SCHEMA = obj(dict(
    previous_actuator_target=arr(N), previous_wrist_position_world_m=arr(V3), previous_wrist_quaternion_wxyz=arr(vector(4)),
    max_joint_velocity={"anyOf": [NONNEG, arr(NONNEG)]}, max_joint_acceleration={"anyOf": [NONNEG, arr(NONNEG)]},
    max_wrist_speed_m_s=NONNEG, max_wrist_angular_speed_rad_s=NONNEG, max_position_jump_m=NONNEG,
    max_rotation_jump_rad=NONNEG, max_joint_jump_rad=NONNEG, exit_actuator_target=arr(N),
    exit_wrist_position_world_m=arr(V3), exit_tolerance=NONNEG, source=S,
))
PARAMETERS_SCHEMA = obj(
    dict(schema={"const": "trajectory.family_parameters.v1"}, family_id=S, generator_id=S, parameters=mapping(N),
         requested_parameters=mapping(N),
         timing_realization=obj(dict(requested_duration_s=N, realized_duration_s=N, requested_pause_s=N, realized_pause_s=N, pause_at_reference_s=N),
                                ("requested_duration_s", "realized_duration_s", "requested_pause_s", "realized_pause_s", "pause_at_reference_s")),
         representation_artifact_ref=FILE_REF, representation_spec={"type": "object"}, joint_basis_refs=mapping(FILE_REF),
         base_compiled_digest=SHA, rotation_composition={"enum": ["world_left", "object_left"]},
         interpolation={"enum": ["linear", "quintic_smoothstep"]}, trajectory_mode=TRAJECTORY_MODE,
         control_times_s=arr(N, 2), basis_version=S),
    ("schema", "family_id", "generator_id", "parameters", "base_compiled_digest", "rotation_composition", "interpolation"),
)
PAIR_PROVENANCE = dict(constraint_source={"enum": ["native_dynamic", "native_explicit", "explicit_user_avoid"]},
                       native_collision_eligible=B, native_filter_reason=nullable(S))
GEOM_ID = {"anyOf": [S, I]}
MEASUREMENT_PAIR = obj(dict(pair_id=S, geom_a=GEOM_ID, geom_b=GEOM_ID), ("pair_id", "geom_a", "geom_b"))
GEOMETRY_REQUIREMENT = obj(dict(pair_id=S, geom_a=GEOM_ID, geom_b=GEOM_ID, clearance_m=N, allowed_penetration_m=NONNEG, reference_window=WINDOW, **PAIR_PROVENANCE),
                           ("pair_id", "geom_a", "geom_b", "clearance_m", "allowed_penetration_m"))
OFFSET = obj(dict(channel={"enum": ["joint", "wrist_translation_world_m", "wrist_rotation_world_rad"]},
                  side={"enum": ["left", "right"]}, joint=S, clock={"enum": ["native_step", "reference_s"]},
                  knots=arr(dict(arr({"anyOf": [N, arr(N, 3)]}, 2), maxItems=2), 2)), ("channel", "side", "knots"))
SLOWDOWN = obj(dict(start_s=NONNEG, end_s=NONNEG, duration_scale={"type": "number", "minimum": 1}), ("start_s", "end_s", "duration_scale"))
STAGE3_DRAFT_FIELDS = dict(
    draft_id={"type": "string", "pattern": "^[0-9a-f]{16}$"}, draft_sha256=SHA, window_index=I,
    window_frames=dict(arr(I, 2), maxItems=2), core_window_frames=dict(arr(I, 2), maxItems=2),
    coverage_reference_s=dict(arr(NONNEG, 2), maxItems=2), core_coverage_reference_s=dict(arr(NONNEG, 2), maxItems=2),
    verification_status={"enum": ["verified", "partial"]}, state_ref=SHA, frozen_object_state_ref=SHA,
    real_end_state_sha256=nullable(SHA), real_end_reference_time_s=nullable(NONNEG), real_end_actual_time_s=nullable(NONNEG),
)
STAGE3_DRAFT_SCHEMA = obj(STAGE3_DRAFT_FIELDS, tuple(STAGE3_DRAFT_FIELDS))
PROVENANCE_SCHEMA = obj(dict(
    stage3_local_draft=STAGE3_DRAFT_SCHEMA, family_id=S, generator_id=S, candidate_id=S,
    parameter_ref={"anyOf": [PARAMETERS_SCHEMA, REFERENCE]}, projection_ref={"anyOf": [{"type": "object"}, REFERENCE]},
    measurement_pairs=arr(MEASUREMENT_PAIR), native_geometry_requirements=arr(GEOMETRY_REQUIREMENT),
    old_schema={"const": "bimanual.query.v1"}, composition_order={"const": "world_left"},
    original_branch=obj(dict(offsets=arr(OFFSET), slowdowns=arr(SLOWDOWN))), source=S, not_actual_state=B,
    parent_compiled_digest=SHA, parent_range=dict(arr(I, 2), maxItems=2), base_compiled_digest=SHA,
    retained_tail_digest=SHA, join_index=I, tail_state_not_imported=B,
    continuation={"const": "boundary_anchored_reference"}, committed_prefix_steps=I,
    rejoin_reference_schedules=mapping(obj(dict(start_s=NONNEG, end_s=NONNEG), ("start_s", "end_s"))),
))
COMMAND_SCHEMA = obj(
    dict(schema={"const": "trajectory.command_plan.v2"}, plan_id=S, revision=P, binding={"$ref": "Binding"},
         encoding={"enum": ["reference_residual", "local_absolute", "dense"]}, base_plan_ref=nullable(REF),
         reference_prior_ref=nullable(REF), hand_order=arr({"enum": ["left", "right"]}, 1),
         joint_names=arr(S, 1), actuator_names=arr(S, 1),
         coordinate_convention=obj(dict(position={"const": "world_m"}, quaternion={"const": "world_wxyz"}, rotation_residual={"const": "world_left"}),
                                   ("position", "quaternion", "rotation_residual")),
         actual_start_step=I, dt_s=POS, command_steps=I, boundary_conditions=BOUNDARY_SCHEMA,
         representation_ref=nullable({"anyOf": [PARAMETERS_SCHEMA, REFERENCE]}), compiled_payload_ref=nullable(FILE_REF),
         clock_plan=CLOCK_SCHEMA, clock_plan_ref=HASH_REF, numeric_policy=NUMERIC_POLICY_SCHEMA,
         compiler_version={"const": "canonical-controls-v2.1"}, provenance=PROVENANCE_SCHEMA, compiled_digest=SHA),
    ("schema", "plan_id", "revision", "binding", "encoding", "base_plan_ref", "reference_prior_ref", "hand_order",
     "joint_names", "actuator_names", "coordinate_convention", "actual_start_step", "dt_s", "command_steps",
     "boundary_conditions", "representation_ref", "compiled_payload_ref", "clock_plan", "clock_plan_ref",
     "numeric_policy", "compiler_version", "provenance", "compiled_digest"),
)
