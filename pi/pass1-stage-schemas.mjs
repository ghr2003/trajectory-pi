/**
 * OpenAI-strict-compatible dynamic schemas, single-branch discriminator validators,
 * and alias normalizers for the 3-stage Pass 1 authoring pipeline.
 *
 * IMPORTANT: Never use Type.Record(...) or Type.Tuple(...) here:
 * - Current TypeBox emits `patternProperties` for Type.Record, which OpenAI's
 *   `openai/lib/transform.mjs` strips as an unsupported keyword, blinding the model.
 * - Type.Tuple emits Draft-7 array `items: [...]` + `additionalItems: false`.
 * Instead, always use standard Type.Array(..., { minItems, maxItems }) and explicit
 * Type.Object(...) built dynamically from `stage_status` entity/hand IDs.
 */
import { Type } from 'typebox';

export const digestSchema = Type.String({ pattern: '^[a-f0-9]{64}$' });
export const candidateRefSchema = Type.String({ pattern: '^cand_[a-f0-9]{16}$' });
export const objectCandidateRefSchema = Type.String({
  pattern: '^ocand_[a-f0-9]{16}$',
  description: 'Persisted Stage 2 object candidate_ref (ocand_<16 hex>) returned by compare_object_local_candidates.',
});
export const enums = (...values) => Type.Union(values.map(value => Type.Literal(value)));
export const regionSchema = enums('thumb', 'index', 'middle', 'ring', 'pinky', 'palm');
export const nonEmptyString = Type.String({ minLength: 1 });
export const sourceFrameSchema = Type.Integer({ minimum: 0 });
export const positiveNumber = Type.Number({ exclusiveMinimum: 0 });

// Standard OpenAI-compatible fixed-length arrays (NO Type.Tuple).
export const vec3Schema = Type.Array(Type.Number(), { minItems: 3, maxItems: 3 });
export const intervalSchema = Type.Array(Type.Number(), { minItems: 2, maxItems: 2 });
export const boxSchema = Type.Array(intervalSchema, { minItems: 3, maxItems: 3 });
export const frameRangeSchema = Type.Array(sourceFrameSchema, { minItems: 2, maxItems: 2 });
export const cropUvBoxSchema = Type.Array(Type.Number(), { minItems: 4, maxItems: 4 });
export const framesSchema = Type.Array(sourceFrameSchema, { minItems: 1, maxItems: 8 });
export const axisSchema = Type.Union([Type.Integer({ minimum: 0, maximum: 2 }), enums('x', 'y', 'z')]);

export const viewEnumSchema = enums(
  'rgb_solid_overlay',
  'entity_ortho_rulers',
  'collision_parts_ortho',
  'ortho_front',
  'ortho_side',
  'ortho_top',
  'synchronized_review',
);

export const viewFieldsSchema = {
  frames: Type.Optional(framesSchema),
  focus_entity: Type.Optional(nonEmptyString),
  views: Type.Optional(Type.Array(viewEnumSchema, { minItems: 1 })),
};

export const previewReceiptSchema = Type.Object({
  path: Type.String({ minLength: 1, maxLength: 4096 }),
  sha256: digestSchema,
}, { additionalProperties: false });

export const taskCriterionKindSchema = enums(
  'pair_contact_and_slide',
  'relative_pose_alignment',
  'support_stability',
  'impact_or_impulse_event',
  'sustained_transport_clearance',
);

export const taskCriteriaReviewedFrameSchema = Type.Object({
  frame_index: Type.Optional(sourceFrameSchema),
  time_s: Type.Optional(Type.Number({ minimum: 0 })),
  observation: nonEmptyString,
}, { additionalProperties: false });

export const taskCriterionThresholdsSchema = Type.Object({
  // pair_contact_and_slide
  min_contact_force_coverage: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
  min_longest_contact_s: Type.Optional(Type.Number({ minimum: 0 })),
  min_force_slide_mm: Type.Optional(Type.Number({ minimum: 0 })),
  min_force_slide_ratio: Type.Optional(Type.Number({ minimum: 0 })),
  min_debounced_loaded_reversals: Type.Optional(Type.Number({ minimum: 0 })),
  max_p90_gap_mm: Type.Optional(Type.Number({ minimum: 0 })),
  max_median_gap_mm: Type.Optional(Type.Number({ minimum: 0 })),
  min_working_region_load_fraction: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
  // relative_pose_alignment
  max_min_horizontal_dist_m: Type.Optional(Type.Number({ minimum: 0 })),
  max_min_3d_dist_m: Type.Optional(Type.Number({ minimum: 0 })),
  min_height_above_b_m: Type.Optional(Type.Number()),
  max_height_above_b_m: Type.Optional(Type.Number()),
  min_mean_height_above_b_m: Type.Optional(Type.Number()),
  max_mean_height_above_b_m: Type.Optional(Type.Number()),
  min_tilt_from_vertical_rad: Type.Optional(Type.Number({ minimum: 0 })),
  max_tilt_from_vertical_rad: Type.Optional(Type.Number({ minimum: 0 })),
  max_rel_pos_err_m: Type.Optional(Type.Number({ minimum: 0 })),
  max_rel_rot_err_rad: Type.Optional(Type.Number({ minimum: 0 })),
  // support_stability
  max_pos_err_m: Type.Optional(Type.Number({ minimum: 0 })),
  max_rot_err_rad: Type.Optional(Type.Number({ minimum: 0 })),
  max_angvel_rad_s: Type.Optional(Type.Number({ minimum: 0 })),
  max_linvel_m_s: Type.Optional(Type.Number({ minimum: 0 })),
  max_support_normal_force_n: Type.Optional(Type.Number({ minimum: 0 })),
  max_support_force_weight_ratio: Type.Optional(Type.Number({ minimum: 0 })),
  min_hand_contact_fraction: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
  entity_weight_n: Type.Optional(positiveNumber),
  // impact_or_impulse_event
  min_peak_contact_force_n: Type.Optional(Type.Number({ minimum: 0 })),
  min_contact_event_count: Type.Optional(Type.Number({ minimum: 0 })),
  min_total_normal_impulse_ns: Type.Optional(Type.Number({ minimum: 0 })),
  max_min_gap_mm: Type.Optional(Type.Number({ minimum: 0 })),
  // sustained_transport_clearance
  max_support_contact_fraction: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
  max_support_contact_force_n: Type.Optional(Type.Number({ minimum: 0 })),
  min_height_above_support_m: Type.Optional(Type.Number()),
}, { additionalProperties: false });

export const taskCriterionBaselineSchema = Type.Object({
  support_entity: Type.Optional(nonEmptyString),
  support_entities: Type.Optional(Type.Array(nonEmptyString, { minItems: 1 })),
  working_geom_ids: Type.Optional(Type.Array(Type.Integer({ minimum: 0 }), { minItems: 1 })),
  working_geom_names: Type.Optional(Type.Array(nonEmptyString, { minItems: 1 })),
  extra_json: Type.Optional(Type.String({
    minLength: 2,
    description: 'Optional JSON object string for additional structured reference_baseline entries (e.g. reference_pose or baseline measurements).',
  })),
}, { additionalProperties: false });

export const taskCriterionSchema = Type.Object({
  criterion_id: nonEmptyString,
  kind: taskCriterionKindSchema,
  window_s: intervalSchema,
  entities: Type.Array(nonEmptyString, { minItems: 1, maxItems: 2 }),
  thresholds: taskCriterionThresholdsSchema,
  source_frame_evidence: Type.Array(Type.Union([sourceFrameSchema, nonEmptyString]), { minItems: 1 }),
  rationale: nonEmptyString,
  required: Type.Optional(Type.Boolean()),
  working_region: Type.Optional(nonEmptyString),
  reference_baseline: Type.Optional(taskCriterionBaselineSchema),
}, { additionalProperties: false });

export const taskCriteriaSchema = Type.Object({
  schema: Type.Literal('pass1.task_criteria.v1'),
  reviewed_rgb_frames: Type.Array(taskCriteriaReviewedFrameSchema, { minItems: 1 }),
  criteria: Type.Array(taskCriterionSchema, { minItems: 1 }),
  reference_summary: Type.Optional(nonEmptyString),
  author_notes: Type.Optional(nonEmptyString),
}, { additionalProperties: false });

export const taskCriteriaRevisionSchema = Type.Object({
  rationale: Type.String({
    minLength: 1,
    description: 'Objective physical explanation of the framing discrepancy identified in Stage 2 frozen task_criteria.',
  }),
  source_frame_evidence: Type.Array(Type.Union([sourceFrameSchema, nonEmptyString]), {
    minItems: 1,
    description: 'Source RGB frame indices or frame-cited observations supporting this revision.',
  }),
  task_criteria: taskCriteriaSchema,
}, {
  additionalProperties: false,
  description: "ONLY if Stage 3 physical inspection reveals an objective framing error in Stage 2's frozen criteria; Stage 2's frozen contract is ALWAYS preserved unchanged and both are scored side-by-side in shadow evaluation.",
});

export const loadGroupsSchema = Type.Array(Type.Array(regionSchema, { minItems: 1 }), { minItems: 1 });

export const posKnotSchema = Type.Object({
  frame: sourceFrameSchema,
  translation_m: Type.Optional(vec3Schema),
  rotvec_rad: Type.Optional(vec3Schema),
}, { additionalProperties: false });

export const deltaKnotSchema = Type.Object({
  frame: sourceFrameSchema,
  delta_rad: Type.Array(Type.Number(), { minItems: 1 }),
}, { additionalProperties: false });

export const pass1SkillKindSchema = enums('diagnose', 'propose_candidates', 'subspace_prior', 'repair_loop');
export const pass1SkillInitialMaturitySchema = enums('diagnostic', 'prototype', 'local_verified');
export const pass1SkillMaturitySchema = enums('prototype', 'diagnostic', 'local_verified', 'cross_task_verified');
export const pass1SkillOutcomeSchema = enums('effective', 'partial', 'failed_transfer', 'inconclusive');
export const pass1SkillOutcomeFilterSchema = enums('all', 'effective', 'partial', 'failed_transfer', 'inconclusive');
export const pass1SkillGroundTruthBasisSchema = enums('native_replay', 'visual_review', 'both');

export const pass1SkillOutcomeCaseSchema = Type.Object({
  verdict_id: Type.Optional(nonEmptyString),
  task_id: Type.Optional(nonEmptyString),
  run_id: Type.Optional(nonEmptyString),
  window_s: Type.Optional(intervalSchema),
  outcome: pass1SkillOutcomeSchema,
  ground_truth_basis: pass1SkillGroundTruthBasisSchema,
  before_summary: nonEmptyString,
  after_summary: nonEmptyString,
  failure_mode: Type.Optional(nonEmptyString),
  binding_used: Type.Optional(Type.String({
    minLength: 2,
    description: 'Optional JSON object string recording scene-specific binding values used when evaluating this skill.',
  })),
  executed: Type.Optional(Type.Boolean()),
  evidence_artifact_ids: Type.Array(nonEmptyString, { minItems: 1 }),
}, { additionalProperties: false });

export const densityWeightSchema = Type.Number({ minimum: 0.01, maximum: 100.0 });
export const surfaceFrictionScaleSchema = Type.Number({ minimum: 0.1, maximum: 1.0 });
export const compliantContactSchema = Type.Object({
  enabled: Type.Optional(Type.Boolean()),
  soft_layer_thickness_m: Type.Optional(Type.Number({ minimum: 0.0005, maximum: 0.005 })),
  time_constant_s: Type.Optional(Type.Number({ minimum: 0.004, maximum: 0.25 })),
  damping_ratio: Type.Optional(Type.Number({ minimum: 0.5, maximum: 4.0 })),
  impedance: Type.Optional(Type.Array(Type.Number(), { minItems: 5, maxItems: 5 })),
  margin_m: Type.Optional(Type.Number({ minimum: 0.0, maximum: 0.005 })),
  gap_m: Type.Optional(Type.Number({ minimum: 0.0, maximum: 0.005 })),
}, { additionalProperties: false });
export const optionalCompliantContactSchema = Type.Optional(compliantContactSchema);
export const carrierPartWeightSchema = Type.Object({
  part: nonEmptyString,
  density_weight: Type.Optional(densityWeightSchema),
  surface_friction_scale: Type.Optional(surfaceFrictionScaleSchema),
  compliant_contact: optionalCompliantContactSchema,
}, { additionalProperties: false });
export const carrierMaterialZoneSchema = Type.Object({
  bounds_m: boxSchema,
  density_weight: Type.Optional(densityWeightSchema),
  surface_friction_scale: Type.Optional(surfaceFrictionScaleSchema),
  compliant_contact: optionalCompliantContactSchema,
}, { additionalProperties: false });

// Flat single-object operation schemas (avoid multi-branch Ajv Union misdirection while exposing every inner field).
export const meshOperationSchema = Type.Object({
  op: enums('prune_disconnected', 'anchored_scale', 'scoped_box_scale', 'hinge_bend', 'set_carrier_material'),
  // prune_disconnected
  min_volume_fraction: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
  max_distance_m: Type.Optional(Type.Number({ minimum: 0 })),
  // anchored_scale (scalar) or scoped_box_scale uniform scalar alias (use scale_xyz for [sx,sy,sz])
  axis: Type.Optional(axisSchema),
  scale: Type.Optional(positiveNumber),
  anchor: Type.Optional(Type.Union([enums('min', 'max', 'center'), Type.Number()])),
  // scoped_box_scale
  bounds_m: Type.Optional(boxSchema),
  scale_xyz: Type.Optional(vec3Schema),
  anchor_m: Type.Optional(vec3Schema),
  // scoped_box_scale & hinge_bend
  blend_m: Type.Optional(positiveNumber),
  // hinge_bend
  pivot_m: Type.Optional(vec3Schema),
  along_axis: Type.Optional(axisSchema),
  bend_axis: Type.Optional(axisSchema),
  angle_rad: Type.Optional(Type.Number()),
  // set_carrier_material
  mass_kg: Type.Optional(Type.Number({ minimum: 0.02, maximum: 5.0 })),
  default_density_weight: Type.Optional(densityWeightSchema),
  default_surface_friction_scale: Type.Optional(surfaceFrictionScaleSchema),
  default_compliant_contact: optionalCompliantContactSchema,
  part_weights: Type.Optional(Type.Array(carrierPartWeightSchema, { minItems: 1 })),
  zones: Type.Optional(Type.Array(carrierMaterialZoneSchema, { minItems: 1 })),
  source_basis: Type.Optional(nonEmptyString),
});

export const objectEditSchema = Type.Object({
  op: enums('pose_holds', 'pose_interpolations', 'pose_offsets', 'pose_smooth', 'pose_kinematic_project'),
  start_frame: sourceFrameSchema,
  end_frame: sourceFrameSchema,
  // pose_holds
  anchor_frame: Type.Optional(sourceFrameSchema),
  // pose_holds, pose_offsets & pose_smooth
  blend_frames: Type.Optional(sourceFrameSchema),
  // pose_smooth & pose_kinematic_project
  sigma_frames: Type.Optional(positiveNumber),
  channels: Type.Optional(enums('both', 'translation', 'rotation')),
  // pose_kinematic_project
  safety_margin: Type.Optional(Type.Number({ minimum: 0.5, maximum: 1.0 })),
  fix_endpoints: Type.Optional(Type.Boolean()),
  characteristic_radius_m: Type.Optional(Type.Number({ exclusiveMinimum: 0, maximum: 2.0 })),
  frame: Type.Optional(enums('camera_ray', 'world', 'palm_local', 'object_local', 'target_entity')),
  relative_to_entity: Type.Optional(nonEmptyString),
  // pose_offsets
  edge: Type.Optional(enums('zero', 'hold')),
  knots: Type.Optional(Type.Array(posKnotSchema, { minItems: 1 })),
});

export const handEditSchema = Type.Object({
  op: enums('wrist_offsets', 'finger_offsets', 'hand_holds', 'hand_interpolations', 'hand_smooth', 'clear_window'),
  start_frame: sourceFrameSchema,
  end_frame: sourceFrameSchema,
  blend_frames: Type.Optional(sourceFrameSchema),
  edge: Type.Optional(enums('zero', 'hold')),
  // hand_smooth
  sigma_frames: Type.Optional(positiveNumber),
  smooth_wrist: Type.Optional(Type.Boolean()),
  smooth_joints: Type.Optional(Type.Boolean()),
  // wrist_offsets & hand_holds
  frame: Type.Optional(enums('camera_ray', 'world', 'palm_local', 'object_local', 'target_entity')),
  relative_to_entity: Type.Optional(nonEmptyString),
  anchor_frame: Type.Optional(sourceFrameSchema),
  replace_overlapping: Type.Optional(Type.Boolean()),
  replace_overlapping_window: Type.Optional(Type.Boolean()),
  // finger_offsets
  joints: Type.Optional(Type.Array(nonEmptyString, { minItems: 1 })),
  finger_groups: Type.Optional(loadGroupsSchema),
  // wrist_offsets (posKnot) or finger_offsets (deltaKnot)
  knots: Type.Optional(Type.Array(Type.Object({
    frame: sourceFrameSchema,
    translation_m: Type.Optional(vec3Schema),
    rotvec_rad: Type.Optional(vec3Schema),
    delta_rad: Type.Optional(Type.Array(Type.Number(), { minItems: 1 })),
  }), { minItems: 1 })),
});

export const phaseSchema = Type.Object({
  source_frames: frameRangeSchema,
  support_entities: Type.Array(nonEmptyString),
  stationary: Type.Boolean(),
  ballistic: Type.Boolean(),
  hand_interactions: Type.Array(Type.Object({
    hand: nonEmptyString,
    role: enums('grasp', 'contact', 'support', 'bimanual_grasp', 'regrasp'),
    load_groups: loadGroupsSchema,
  }, { additionalProperties: false })),
}, { additionalProperties: false });

export const entityPhasesSchema = Type.Object({
  phases: Type.Array(phaseSchema, { minItems: 1 }),
}, { additionalProperties: false });

export const objectClearanceRequestSchema = Type.Object({
  kind: enums('propose_clearance', 'propose_support_settle', 'propose_kinematic_projection', 'query_mesh_surface'),
  entity: nonEmptyString,
  // propose_clearance / propose_support_settle / propose_kinematic_projection
  frames: Type.Optional(frameRangeSchema),
  // propose_clearance
  against_entities: Type.Optional(Type.Array(nonEmptyString, { minItems: 1 })),
  target_clearance_m: Type.Optional(Type.Number({ minimum: 0 })),
  allow_rotation: Type.Optional(Type.Boolean()),
  // propose_support_settle
  anchor_frame: Type.Optional(sourceFrameSchema),
  blend_frames: Type.Optional(sourceFrameSchema),
  // propose_kinematic_projection
  channels: Type.Optional(enums('both', 'translation', 'rotation')),
  safety_margin: Type.Optional(Type.Number({ minimum: 0.5, maximum: 1.0 })),
  fix_endpoints: Type.Optional(Type.Boolean()),
  characteristic_radius_m: Type.Optional(Type.Number({ exclusiveMinimum: 0, maximum: 2.0 })),
  // query_mesh_surface (read-only)
  local_box_m: Type.Optional(boxSchema),
  direction_local: Type.Optional(vec3Schema),
});

/**
 * Build an explicit Type.Object map from known dynamic keys (zero patternProperties).
 * Falls back to `{ type: 'object', additionalProperties: valueSchema }` only when no keys are known (e.g. offline --check).
 */
export function explicitKeyedObject(keys, valueSchema, { required = false } = {}) {
  const unique = Array.isArray(keys) ? Array.from(new Set(keys.filter(k => typeof k === 'string' && k.length > 0))) : [];
  if (!unique.length) {
    return Type.Object({}, { additionalProperties: valueSchema });
  }
  const props = Object.fromEntries(unique.map(k => [k, required ? valueSchema : Type.Optional(valueSchema)]));
  return Type.Object(props, { additionalProperties: false });
}

export function extractDynamicTargets(status) {
  const entitiesObj = status?.entities && typeof status.entities === 'object' ? status.entities : {};
  const allEntities = Object.keys(entitiesObj);
  const freeEntities = allEntities.filter(name => {
    const meta = entitiesObj[name];
    return !meta || typeof meta !== 'object' || meta.kind === 'free' || meta.kind === undefined;
  });
  const hands = Array.isArray(status?.hands) ? status.hands.filter(h => typeof h === 'string' && h.length > 0) : [];
  return { allEntities, freeEntities, hands };
}

export const exportWindowDraftSchema = Type.Object({
  summary: Type.String({
    minLength: 1,
    description: 'Concise physical summary of hand edits, clearance/contact repairs, and local rollout observations for this Stage-3 window.',
  }),
  state_ref: Type.Optional(Type.String({
    pattern: '^[a-f0-9]{64}$',
    description: 'Optional Stage-3 state_ref to export; defaults to the currently selected state when omitted.',
  })),
  run_local_rollout: Type.Optional(Type.Boolean({
    description: 'Run window-scoped dual privileged + unaided MuJoCo rollout over [start_frame, end_frame] before exporting WINDOW_DRAFT.json (defaults true).',
  })),
  allow_partial: Type.Optional(Type.Boolean({
    description: 'Optional soft-handoff flag (defaults false): if true and residual errors remain after targeted refinement, still writes WINDOW_DRAFT.json honestly tagged verification_status="partial" with full residual details.',
  })),
}, { additionalProperties: false });

export function buildStageParameterSchemas(stageName, status = null) {
  const { allEntities, freeEntities, hands } = extractDynamicTargets(status);

  const annotationRegionSchema = Type.Object({
    name: nonEmptyString,
    anchor_local_m: Type.Optional(vec3Schema),
    box_local_m: Type.Optional(boxSchema),
    note: Type.Optional(nonEmptyString),
  }, { additionalProperties: false });

  const entityAnnotationSchema = Type.Object({
    note: Type.Optional(nonEmptyString),
    regions: Type.Optional(Type.Array(annotationRegionSchema)),
  }, { additionalProperties: false });

  const sceneAnnotationsSchema = Type.Object({
    entities: Type.Optional(explicitKeyedObject(allEntities, entityAnnotationSchema)),
    interactions: Type.Optional(Type.Array(Type.Object({
      note: nonEmptyString,
      entities: Type.Optional(Type.Array(nonEmptyString)),
    }, { additionalProperties: false }))),
  }, { additionalProperties: false });

  const rgbFrames = Type.Object({
    frames: Type.Optional(framesSchema),
    crop_uv_box: Type.Optional(cropUvBoxSchema),
  }, { additionalProperties: false });

  const stageStatus = Type.Object({}, { additionalProperties: false });

  const inspectScenePython = Type.Object({
    code: Type.String({
      minLength: 1,
      description: 'Short read-only Python snippet (<= 20s, <= 6KB stdout, <= 1200 steps) using pre-injected ctx (call ctx.help() or ctx.help("<method_name>") for auto-generated signatures—no __doc__ needed: model, data, entities, hands, hand_models, hand_wrists, hand_q, original_unedited_hand_wrists, original_unedited_hand_q, video_hand_wrists, video_hand_q, hand_confidence, raw_poses, authored_poses, last_rehearsal, last_rehearsal_failures, set_frame, geom_distance, region_distance, jac_geom, contacts, grasp_wrench, solve_hand_ik, solve_hand_window_ik, run_physical_probe, rollout_window [returns init_source, init_state_origin, evidence_limitations & init_note], rollout_candidates [supports "original_unedited" frozen pre-edit control, mode="unaided_object_pd"|"privileged_object_pd"|"dual_privileged_and_unaided", init_from="auto"|"unaided_prefix_replay"|"rehearsal_state"|"reference_pose"|"formal_reset", explicit baseline_sha256/original_unedited_baseline_sha256/init_state_origin/evidence_limitations/warning], step, render_closeup).',
    }),
    state_ref: Type.Optional(Type.String({
      description: 'Optional state_ref to inspect; defaults to active stage state_ref.',
    })),
  }, { additionalProperties: false });

  if (stageName === 'mesh') {
    return {
      rgb_frames: rgbFrames,
      stage_status: stageStatus,
      inspect_scene_python: inspectScenePython,
      preview_mesh: Type.Object({ state_ref: Type.Optional(digestSchema), ...viewFieldsSchema }, { additionalProperties: false }),
      apply_mesh_edits: Type.Object({
        mesh_edits: explicitKeyedObject(freeEntities, Type.Array(meshOperationSchema)),
        ...viewFieldsSchema,
      }, { additionalProperties: false }),
      commit_mesh_stage: Type.Object({
        state_ref: digestSchema,
        multi_component_justifications: Type.Optional(
          explicitKeyedObject(freeEntities, Type.String({ minLength: 8 })),
        ),
        scene_annotations: Type.Optional(sceneAnnotationsSchema),
      }, { additionalProperties: false }),
    };
  }

  if (stageName === 'object_semantic') {
    const localPoseResidualSchema = Type.Object({
      entity: freeEntities.length ? enums(...freeEntities) : nonEmptyString,
      start_frame: sourceFrameSchema,
      end_frame: sourceFrameSchema,
      frame: Type.Optional(enums('world', 'camera_ray', 'object_local', 'target_entity')),
      relative_to_entity: Type.Optional(nonEmptyString),
      blend_frames: Type.Optional(sourceFrameSchema),
      edge: Type.Optional(enums('zero', 'hold')),
      knots: Type.Array(posKnotSchema, { minItems: 1 }),
    }, {
      additionalProperties: false,
      description: 'Shorthand local pose residual over [start_frame, end_frame], compiled canonically to a pose_offsets op on entity.',
    });

    const objectLocalCandidateSchema = Type.Object({
      label: Type.Optional(Type.String({
        minLength: 1,
        maxLength: 64,
        description: 'Optional distinct label for side-by-side comparison (defaults to "c1".."c4").',
      })),
      mode: Type.Optional(enums('append', 'replace_entity')),
      object_edits: Type.Optional(explicitKeyedObject(freeEntities, Type.Array(objectEditSchema))),
      local_pose_residuals: Type.Optional(Type.Array(localPoseResidualSchema, { minItems: 1 })),
      note: Type.Optional(Type.String({ minLength: 1, maxLength: 400 })),
    }, {
      additionalProperties: false,
      description: 'One independent local object pose variant derived from base_state_ref. mode="append" (default) appends ops onto base_state_ref; mode="replace_entity" replaces ops only for entities listed in this candidate. Unmodified entities and semantic_spec are inherited automatically.',
    });

    return {
      rgb_frames: rgbFrames,
      stage_status: stageStatus,
      inspect_scene_python: inspectScenePython,
      preview_objects: Type.Object({ state_ref: Type.Optional(digestSchema), ...viewFieldsSchema }, { additionalProperties: false }),
      propose_object_clearance: Type.Object({
        state_ref: digestSchema,
        frames: Type.Optional(framesSchema),
        request: objectClearanceRequestSchema,
      }, { additionalProperties: false }),
      compare_object_local_candidates: Type.Object({
        base_state_ref: Type.String({
          pattern: '^[a-f0-9]{64}$',
          description: 'Stage 2 base state_ref; all candidates inherit its full semantic_spec and unmodified entities automatically.',
        }),
        candidates: Type.Array(objectLocalCandidateSchema, {
          minItems: 1,
          maxItems: 4,
          description: '1 to 4 independent local object pose candidates compiled from base_state_ref without mutating active state. Returns per-candidate ocand_... refs, min object-static/object-object clearances, effective tangential stroke, reversals, grasped kinematics, 7-gate status, and changed_frames_vs_base.',
        }),
      }, { additionalProperties: false }),
      apply_object_candidate: Type.Object({
        candidate_ref: objectCandidateRefSchema,
        scene_annotations: Type.Optional(sceneAnnotationsSchema),
        ...viewFieldsSchema,
      }, { additionalProperties: false }),
      apply_object_and_semantic_spec: Type.Object({
        object_edits: explicitKeyedObject(freeEntities, Type.Array(objectEditSchema)),
        semantic_spec: Type.Object({
          entities: explicitKeyedObject(freeEntities, entityPhasesSchema, { required: freeEntities.length > 0 }),
        }, { additionalProperties: false }),
        scene_annotations: Type.Optional(sceneAnnotationsSchema),
        ...viewFieldsSchema,
      }, { additionalProperties: false }),
      return_to_stage: Type.Object({
        target_stage: Type.Literal('mesh'),
        physical_reason: Type.String({ minLength: 8 }),
        state_ref: Type.Optional(digestSchema),
      }, { additionalProperties: false }),
      commit_object_stage: Type.Object({
        state_ref: digestSchema,
        scene_annotations: Type.Optional(sceneAnnotationsSchema),
        task_criteria: Type.Optional(taskCriteriaSchema),
      }, { additionalProperties: false }),
    };
  }

  return {
    rgb_frames: rgbFrames,
    stage_status: stageStatus,
    inspect_scene_python: inspectScenePython,
    preview_hands: Type.Object({ state_ref: Type.Optional(digestSchema), ...viewFieldsSchema }, { additionalProperties: false }),
    synthesize_hand_candidate_python: Type.Object({
      code: Type.String({
        minLength: 1,
        description: 'Python snippet (<= 25s, <= 1600 steps) using ctx (call ctx.help() or ctx.help("<method_name>") for exact signatures—no __doc__ needed): ctx.hand_models, ctx.hand_wrists, ctx.hand_q, ctx.original_unedited_hand_wrists, ctx.original_unedited_hand_q, ctx.video_hand_wrists, ctx.video_hand_q, ctx.hand_confidence, ctx.last_rehearsal_failures, ctx.jac_geom, ctx.region_distance, ctx.grasp_wrench, ctx.solve_hand_ik, ctx.solve_hand_window_ik(hand, entity, frames, targets, *, wrist_mode="full"|"translate_only"|"lock", movable_groups=..., avoid_entities=..., target_gap_m=...), ctx.run_physical_probe(start_time_s=..., duration_s=..., entity=..., hands=..., wrist_deltas=..., joint_deltas=..., torque_origin="com"), ctx.rollout_window(start_frame, end_frame, mode="kinematic_object_pd"|"unaided_object_pd", init_from="auto"|"unaided_prefix_replay"|"rehearsal_state"|"reference_pose"|"formal_reset") [explicitly returns init_source, init_state_origin, evidence_limitations & init_note], and ctx.rollout_candidates(["original_unedited", ...], start_frame=..., end_frame=..., mode="unaided_object_pd"|"dual_privileged_and_unaided", init_from=...) [frozen pre-edit control + honest start-state provenance]. Call ctx.emit_hand_candidate(hand, start_frame, end_frame, wrist_poses=..., q_commands=..., reference_entity=..., blend_frames=..., replace_overlapping=..., label="v1", note=...) 1 to 4 times per script. Every emitted candidate is compiled independently from the same base_state_ref, verified on core+blend replay (encoding_deviation, window_diagnosis, delta_vs_base, video_fidelity including withdrawal path_ratio & end_pose), persisted with its own candidate_ref, and returned side-by-side in candidates + comparison_table (single emit keeps all legacy top-level fields).',
      }),
      state_ref: Type.Optional(digestSchema),
      rollout_window: Type.Optional(frameRangeSchema),
      rollout_mode: Type.Optional(enums('dual_privileged_and_unaided', 'privileged', 'unaided')),
      ...viewFieldsSchema,
    }, { additionalProperties: false }),
    apply_hand_edits: Type.Object({
      mode: Type.Optional(Type.Union([Type.Literal('merge'), Type.Literal('replace')], {
        description: 'Defaults to "merge" when omitted (use mode="merge" for local window updates and candidate_ref + local edits; pass explicit mode="replace" ONLY for intentional full-track replacement).',
      })),
      apply_candidate_refs: Type.Optional(Type.Array(candidateRefSchema, { minItems: 1 })),
      import_hands_from_state: Type.Optional(Type.Object({
        state_ref: digestSchema,
        hands: Type.Array(hands.length ? enums(...hands) : nonEmptyString, { minItems: 1 }),
      }, { additionalProperties: false })),
      hand_edits: Type.Optional(explicitKeyedObject(hands, Type.Array(handEditSchema))),
      ...viewFieldsSchema,
    }, { additionalProperties: false }),
    revert_hand_state: Type.Object({
      state_ref: digestSchema,
    }, { additionalProperties: false }),
    return_to_stage: Type.Object({
      target_stage: enums('object_semantic', 'mesh'),
      physical_reason: Type.String({ minLength: 8 }),
      state_ref: Type.Optional(digestSchema),
    }, { additionalProperties: false }),
    rehearse_and_verify: Type.Object({
      state_ref: Type.String({
        pattern: '^[a-f0-9]{64}$',
        description: 'Exact Stage 3 state_ref to verify with native physical gates and privileged rehearsal. Returns a compact decision-first receipt (< 12 KB) leading with first_independent_failure, failure_summary, delta_vs_previous, and persisted_evidence_refs (full unmodified arrays stay on disk). Subsequent passing runs automatically include comparison_vs_first_passing (use revert_hand_state to restore first_passing_state_ref anytime); unaided_rollout_diagnostic preserves all raw numbers and annotates downstream phases after first exceed with cascaded_after_first_exceed and first_exceed_ref_s.',
      }),
      frames: Type.Optional(framesSchema),
    }, { additionalProperties: false }),
    pass1_skill_search: Type.Object({
      query: Type.Optional(Type.String({
        description: 'Physical mechanism, hand-repair symptom, or keyword query.',
      })),
      mechanism_tags: Type.Optional(Type.Array(nonEmptyString)),
      kind: Type.Optional(pass1SkillKindSchema),
      maturity: Type.Optional(pass1SkillMaturitySchema),
      skill_id: Type.Optional(nonEmptyString),
      include_code: Type.Optional(Type.Boolean({
        description: 'Include white-box Python source (defaults false when browsing, true when fetching a specific skill_id).',
      })),
      include_failures: Type.Optional(Type.Boolean()),
      outcome_filter: Type.Optional(pass1SkillOutcomeFilterSchema),
      code_offset: Type.Optional(Type.Integer({ minimum: 0 })),
      max_items: Type.Optional(Type.Integer({ minimum: 1, maximum: 32 })),
      max_response_bytes: Type.Optional(Type.Integer({ minimum: 1024, maximum: 32768 })),
    }, { additionalProperties: false }),
    pass1_skill_record: Type.Object({
      name: nonEmptyString,
      summary: nonEmptyString,
      kind: pass1SkillKindSchema,
      when_to_use: nonEmptyString,
      mechanism_tags: Type.Array(nonEmptyString, { minItems: 1 }),
      binding_schema: Type.String({
        minLength: 2,
        description: 'Non-empty JSON object string declaring task-agnostic parameters to re-bind per scene (e.g. \'{"hand":"left|right","entity":"target_entity","frames":"[start,end]"}\').',
      }),
      outputs: nonEmptyString,
      required_observations: Type.Array(nonEmptyString, { minItems: 1 }),
      code: Type.String({
        minLength: 1,
        description: 'White-box AST-validated Python source defining top-level `def run(ctx, binding, ...)`.',
      }),
      limitations: Type.Optional(Type.Array(nonEmptyString)),
      supersedes_id: Type.Optional(nonEmptyString),
      initial_maturity: Type.Optional(pass1SkillInitialMaturitySchema),
      outcome_cases: Type.Optional(Type.Array(pass1SkillOutcomeCaseSchema)),
    }, { additionalProperties: false }),
    pass1_skill_verdict: Type.Object({
      skill_id: nonEmptyString,
      outcome_cases: Type.Array(pass1SkillOutcomeCaseSchema, { minItems: 1 }),
    }, { additionalProperties: false }),
    export_window_draft: exportWindowDraftSchema,
    submit_pass1: Type.Object({
      state_ref: digestSchema,
      semantic_sha256: digestSchema,
      preview: Type.Optional(previewReceiptSchema),
      grounding_receipt: Type.Optional(previewReceiptSchema),
      review_token: digestSchema,
      task_criteria_revision: Type.Optional(taskCriteriaRevisionSchema),
      strategy_handoff: Type.Optional(Type.Object({
        must_preserve_demo_effects: Type.Optional(Type.Array(nonEmptyString)),
        preferred_target_hand_hypotheses: Type.Optional(Type.Array(nonEmptyString)),
        refutation_native_evidence: Type.Optional(Type.Array(nonEmptyString, {
          description: 'Optional observed native-physics refutation notes (e.g. failing short-window frames, init_state_origin/evidence_limitations, and native contact evidence when no zero-assistance candidate succeeded cleanly in geometric_init_v1).',
        })),
      }, {
        additionalProperties: false,
        description: 'Optional advisory-only cross-morphology strategy handoff written out-of-band to STRATEGY_HANDOFF.json for Pass 2 (zero mutation of formal evaluation contract).',
      })),
    }, { additionalProperties: false }),
  };
}

// ---------- Single-Branch Discriminator Validators & Alias Normalizers ----------

const isFiniteNum = v => typeof v === 'number' && Number.isFinite(v);
const isIntFrame = v => Number.isInteger(v) && v >= 0;
const isVec3 = v => Array.isArray(v) && v.length === 3 && v.every(isFiniteNum);
const isBox = v => Array.isArray(v) && v.length === 3 && v.every(row => Array.isArray(row) && row.length === 2 && row.every(isFiniteNum) && row[0] < row[1]);
const isAxis = v => (Number.isInteger(v) && v >= 0 && v <= 2) || v === 'x' || v === 'y' || v === 'z';
const isFrameRange = v => Array.isArray(v) && v.length === 2 && v.every(isIntFrame) && v[0] <= v[1];

function checkAllowedKeys(obj, allowed, context) {
  const extras = Object.keys(obj).filter(k => !allowed.includes(k));
  if (extras.length) {
    throw new Error(`${context}: unexpected field(s) ${extras.join(', ')}; allowed fields are [${allowed.join(', ')}]`);
  }
}

function normalizeOptionalCompliantContact(value, ctx) {
  if (value === null) return null;
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(`${ctx}: expected a non-empty compliant_contact object or null`);
  }
  const allowed = ['enabled', 'soft_layer_thickness_m', 'time_constant_s', 'damping_ratio', 'impedance', 'margin_m', 'gap_m'];
  checkAllowedKeys(value, allowed, ctx);
  const keys = Object.keys(value);
  if (!keys.length) {
    throw new Error(`${ctx}: expected a non-empty compliant_contact object or null`);
  }
  if (value.enabled !== undefined) {
    if (typeof value.enabled !== 'boolean') {
      throw new Error(`${ctx}: enabled must be a boolean`);
    }
    if (value.enabled === false) {
      if (keys.length > 1) {
        throw new Error(`${ctx}: when enabled=false, omit other compliant_contact fields`);
      }
      return null;
    }
  }
  const hasThickness = value.soft_layer_thickness_m !== undefined;
  const out = {};
  if (hasThickness) {
    if (!isFiniteNum(value.soft_layer_thickness_m) || value.soft_layer_thickness_m < 0.0005 || value.soft_layer_thickness_m > 0.005) {
      throw new Error(`${ctx}: soft_layer_thickness_m must be a finite number in [0.0005, 0.005]`);
    }
    out.soft_layer_thickness_m = value.soft_layer_thickness_m;
  } else {
    const missing = ['time_constant_s', 'damping_ratio', 'impedance'].filter(k => value[k] === undefined);
    if (missing.length) {
      throw new Error(`${ctx}: specify soft_layer_thickness_m or all of time_constant_s, damping_ratio, impedance (missing: ${missing.join(', ')})`);
    }
  }
  if (value.time_constant_s !== undefined) {
    if (!isFiniteNum(value.time_constant_s) || value.time_constant_s < 0.004 || value.time_constant_s > 0.25) {
      throw new Error(`${ctx}: time_constant_s must be a finite number in [0.004, 0.25]`);
    }
    out.time_constant_s = value.time_constant_s;
  }
  if (value.damping_ratio !== undefined) {
    if (!isFiniteNum(value.damping_ratio) || value.damping_ratio < 0.5 || value.damping_ratio > 4.0) {
      throw new Error(`${ctx}: damping_ratio must be a finite number in [0.5, 4.0]`);
    }
    out.damping_ratio = value.damping_ratio;
  }
  if (value.impedance !== undefined) {
    if (!Array.isArray(value.impedance) || value.impedance.length !== 5 || value.impedance.some(v => !isFiniteNum(v))) {
      throw new Error(`${ctx}: impedance must be a 5-element finite array [dmin, dmax, width, midpoint, power]`);
    }
    const [dmin, dmax, width, midpoint, power] = value.impedance;
    if (!(0.05 <= dmin && dmin <= dmax && dmax <= 0.9999)) {
      throw new Error(`${ctx}: impedance[0:2] must satisfy 0.05 <= dmin <= dmax <= 0.9999`);
    }
    if (!(0.0002 <= width && width <= 0.05)) {
      throw new Error(`${ctx}: impedance[2] (width) must lie in [0.0002, 0.05]`);
    }
    if (!(0.0 < midpoint && midpoint < 1.0)) {
      throw new Error(`${ctx}: impedance[3] (midpoint) must lie strictly in (0, 1)`);
    }
    if (!(1.0 <= power && power <= 10.0)) {
      throw new Error(`${ctx}: impedance[4] (power) must lie in [1.0, 10.0]`);
    }
    out.impedance = [...value.impedance];
  }
  const margin = value.margin_m !== undefined ? value.margin_m : 0.0;
  if (value.margin_m !== undefined) {
    if (!isFiniteNum(value.margin_m) || value.margin_m < 0.0 || value.margin_m > 0.005) {
      throw new Error(`${ctx}: margin_m must be a finite number in [0.0, 0.005]`);
    }
    out.margin_m = value.margin_m;
  }
  if (value.gap_m !== undefined) {
    if (!isFiniteNum(value.gap_m) || value.gap_m < 0.0 || value.gap_m > margin) {
      throw new Error(`${ctx}: gap_m must be a finite number in [0.0, margin_m=${margin}]`);
    }
    out.gap_m = value.gap_m;
  }
  return out;
}

export function normalizeAndValidateMeshEdits(meshEdits) {
  if (!meshEdits || typeof meshEdits !== 'object' || Array.isArray(meshEdits)) {
    throw new Error('mesh_edits must be an object mapping entity IDs to lists of mesh operations');
  }
  const out = {};
  for (const [ent, ops] of Object.entries(meshEdits)) {
    if (!Array.isArray(ops)) throw new Error(`mesh_edits.${ent} must be an array of operations`);
    let seenMaterial = false;
    out[ent] = ops.map((raw, idx) => {
      if (!raw || typeof raw !== 'object') throw new Error(`mesh_edits.${ent}[${idx}] must be an object`);
      const op = raw.op;
      const ctx = `mesh_edits.${ent}[${idx}] (${String(op)})`;
      if (op === 'set_carrier_material') {
        if (seenMaterial) {
          throw new Error(`mesh_edits.${ent}: at most one set_carrier_material operation is permitted per entity`);
        }
        seenMaterial = true;
        checkAllowedKeys(
          raw,
          ['op', 'mass_kg', 'default_density_weight', 'default_surface_friction_scale', 'default_compliant_contact', 'part_weights', 'zones', 'source_basis'],
          ctx,
        );
        const hasMass = raw.mass_kg !== undefined;
        const hasParts = raw.part_weights !== undefined;
        const hasZones = raw.zones !== undefined;
        const hasDefaultFriction = raw.default_surface_friction_scale !== undefined;
        const hasDefaultCompliant = raw.default_compliant_contact !== undefined;
        if (!hasMass && !hasParts && !hasZones && !hasDefaultFriction && !hasDefaultCompliant) {
          throw new Error(`${ctx}: requires at least one of mass_kg, part_weights, or zones, default_surface_friction_scale, or default_compliant_contact`);
        }
        const normalized = { op: 'set_carrier_material' };
        let anyReducedFriction = false;
        let anyCompliantContact = false;
        if (hasMass) {
          if (!isFiniteNum(raw.mass_kg) || raw.mass_kg < 0.02 || raw.mass_kg > 5.0) {
            throw new Error(`${ctx}: mass_kg must be a finite number in [0.02, 5.0]`);
          }
          normalized.mass_kg = raw.mass_kg;
        }
        if (raw.default_density_weight !== undefined) {
          if (!isFiniteNum(raw.default_density_weight) || raw.default_density_weight < 0.01 || raw.default_density_weight > 100.0) {
            throw new Error(`${ctx}: default_density_weight must be a finite number in [0.01, 100.0]`);
          }
          normalized.default_density_weight = raw.default_density_weight;
        }
        if (hasDefaultFriction) {
          if (!isFiniteNum(raw.default_surface_friction_scale) || raw.default_surface_friction_scale < 0.1 || raw.default_surface_friction_scale > 1.0) {
            throw new Error(`${ctx}: default_surface_friction_scale must be a finite number in [0.1, 1.0]`);
          }
          normalized.default_surface_friction_scale = raw.default_surface_friction_scale;
          if (raw.default_surface_friction_scale < 1.0) {
            anyReducedFriction = true;
          }
        }
        if (hasDefaultCompliant) {
          const cleanCc = normalizeOptionalCompliantContact(raw.default_compliant_contact, `${ctx}.default_compliant_contact`);
          normalized.default_compliant_contact = cleanCc;
          if (cleanCc !== null) {
            anyCompliantContact = true;
          }
        }
        if (hasParts) {
          if (!Array.isArray(raw.part_weights) || !raw.part_weights.length) {
            throw new Error(`${ctx}: part_weights must be a non-empty array of {part, density_weight?, surface_friction_scale?, compliant_contact?}`);
          }
          const seenParts = new Set();
          normalized.part_weights = raw.part_weights.map((item, pi) => {
            const pctx = `${ctx}.part_weights[${pi}]`;
            if (!item || typeof item !== 'object' || Array.isArray(item)) {
              throw new Error(`${pctx}: must be an object with part and at least one of density_weight, surface_friction_scale, or compliant_contact`);
            }
            checkAllowedKeys(item, ['part', 'density_weight', 'surface_friction_scale', 'compliant_contact'], pctx);
            if (typeof item.part !== 'string' || !item.part.trim().length) {
              throw new Error(`${pctx}: part must be a non-empty string`);
            }
            if (seenParts.has(item.part)) {
              throw new Error(`${pctx}: duplicate part ${JSON.stringify(item.part)}`);
            }
            const hasDensity = item.density_weight !== undefined;
            const hasFriction = item.surface_friction_scale !== undefined;
            const hasCompliant = item.compliant_contact !== undefined;
            if (!hasDensity && !hasFriction && !hasCompliant) {
              throw new Error(`${pctx}: requires at least one of density_weight, surface_friction_scale, or compliant_contact`);
            }
            const cleanItem = { part: item.part };
            if (hasDensity) {
              if (!isFiniteNum(item.density_weight) || item.density_weight < 0.01 || item.density_weight > 100.0) {
                throw new Error(`${pctx}: density_weight must be a finite number in [0.01, 100.0]`);
              }
              cleanItem.density_weight = item.density_weight;
            }
            if (hasFriction) {
              if (!isFiniteNum(item.surface_friction_scale) || item.surface_friction_scale < 0.1 || item.surface_friction_scale > 1.0) {
                throw new Error(`${pctx}: surface_friction_scale must be a finite number in [0.1, 1.0]`);
              }
              cleanItem.surface_friction_scale = item.surface_friction_scale;
              if (item.surface_friction_scale < 1.0) {
                anyReducedFriction = true;
              }
            }
            if (hasCompliant) {
              const cleanCc = normalizeOptionalCompliantContact(item.compliant_contact, `${pctx}.compliant_contact`);
              cleanItem.compliant_contact = cleanCc;
              if (cleanCc !== null) {
                anyCompliantContact = true;
              }
            }
            seenParts.add(item.part);
            return cleanItem;
          });
        }
        if (hasZones) {
          if (!Array.isArray(raw.zones) || !raw.zones.length) {
            throw new Error(`${ctx}: zones must be a non-empty array of {bounds_m, density_weight?, surface_friction_scale?, compliant_contact?}`);
          }
          normalized.zones = raw.zones.map((item, zi) => {
            const zctx = `${ctx}.zones[${zi}]`;
            if (!item || typeof item !== 'object' || Array.isArray(item)) {
              throw new Error(`${zctx}: must be an object with bounds_m and at least one of density_weight, surface_friction_scale, or compliant_contact`);
            }
            checkAllowedKeys(item, ['bounds_m', 'density_weight', 'surface_friction_scale', 'compliant_contact'], zctx);
            if (!isBox(item.bounds_m)) {
              throw new Error(`${zctx}: bounds_m must be 3 ordered finite [lo, hi] intervals with lo < hi`);
            }
            const hasDensity = item.density_weight !== undefined;
            const hasFriction = item.surface_friction_scale !== undefined;
            const hasCompliant = item.compliant_contact !== undefined;
            if (!hasDensity && !hasFriction && !hasCompliant) {
              throw new Error(`${zctx}: requires at least one of density_weight, surface_friction_scale, or compliant_contact`);
            }
            const cleanItem = { bounds_m: item.bounds_m.map(axis => [axis[0], axis[1]]) };
            if (hasDensity) {
              if (!isFiniteNum(item.density_weight) || item.density_weight < 0.01 || item.density_weight > 100.0) {
                throw new Error(`${zctx}: density_weight must be a finite number in [0.01, 100.0]`);
              }
              cleanItem.density_weight = item.density_weight;
            }
            if (hasFriction) {
              if (!isFiniteNum(item.surface_friction_scale) || item.surface_friction_scale < 0.1 || item.surface_friction_scale > 1.0) {
                throw new Error(`${zctx}: surface_friction_scale must be a finite number in [0.1, 1.0]`);
              }
              cleanItem.surface_friction_scale = item.surface_friction_scale;
              if (item.surface_friction_scale < 1.0) {
                anyReducedFriction = true;
              }
            }
            if (hasCompliant) {
              const cleanCc = normalizeOptionalCompliantContact(item.compliant_contact, `${zctx}.compliant_contact`);
              cleanItem.compliant_contact = cleanCc;
              if (cleanCc !== null) {
                anyCompliantContact = true;
              }
            }
            return cleanItem;
          });
        }
        if (raw.source_basis !== undefined) {
          if (typeof raw.source_basis !== 'string' || !raw.source_basis.trim().length) {
            throw new Error(`${ctx}: source_basis must be a non-empty string`);
          }
          normalized.source_basis = raw.source_basis.trim();
        } else if (anyReducedFriction || anyCompliantContact) {
          throw new Error(`${ctx}: source_basis must be a non-empty string describing visual material evidence whenever any surface_friction_scale < 1.0 or compliant_contact is enabled`);
        }
        return normalized;
      }
      if (seenMaterial) {
        throw new Error(`${ctx}: set_carrier_material must be ordered after geometric mesh operations`);
      }
      if (op === 'prune_disconnected') {
        checkAllowedKeys(raw, ['op', 'min_volume_fraction', 'max_distance_m'], ctx);
        if (raw.min_volume_fraction !== undefined && (!isFiniteNum(raw.min_volume_fraction) || raw.min_volume_fraction < 0 || raw.min_volume_fraction > 1)) {
          throw new Error(`${ctx}: min_volume_fraction must be a number in [0, 1]`);
        }
        if (raw.max_distance_m !== undefined && (!isFiniteNum(raw.max_distance_m) || raw.max_distance_m < 0)) {
          throw new Error(`${ctx}: max_distance_m must be a nonnegative number`);
        }
        return { ...raw };
      }
      if (op === 'anchored_scale') {
        checkAllowedKeys(raw, ['op', 'axis', 'scale', 'anchor'], ctx);
        if (!isAxis(raw.axis)) throw new Error(`${ctx}: requires axis ("x"|"y"|"z"|0|1|2)`);
        if (!isFiniteNum(raw.scale) || raw.scale <= 0) throw new Error(`${ctx}: requires positive scalar scale`);
        const validAnchor = raw.anchor === 'min' || raw.anchor === 'max' || raw.anchor === 'center' || isFiniteNum(raw.anchor);
        if (!validAnchor) throw new Error(`${ctx}: requires anchor ("min"|"max"|"center"|number)`);
        return { ...raw };
      }
      if (op === 'scoped_box_scale') {
        const normalized = { ...raw };
        if (normalized.scale_xyz === undefined && normalized.scale !== undefined) {
          normalized.scale_xyz = isFiniteNum(normalized.scale)
            ? [normalized.scale, normalized.scale, normalized.scale]
            : normalized.scale;
          delete normalized.scale;
        }
        checkAllowedKeys(normalized, ['op', 'bounds_m', 'scale_xyz', 'anchor_m', 'blend_m'], ctx);
        const missing = ['bounds_m', 'scale_xyz', 'anchor_m', 'blend_m'].filter(k => normalized[k] === undefined);
        if (missing.length) {
          throw new Error(`${ctx}: missing required field(s) ${missing.join(', ')}; signature is {op:"scoped_box_scale", bounds_m:[[x0,x1],[y0,y1],[z0,z1]], scale_xyz:[sx,sy,sz], anchor_m:[ax,ay,az], blend_m:>0}`);
        }
        if (!isBox(normalized.bounds_m)) throw new Error(`${ctx}: bounds_m must be 3 [lo, hi] intervals with lo < hi`);
        if (!isVec3(normalized.scale_xyz) || !normalized.scale_xyz.every(v => v > 0)) {
          throw new Error(`${ctx}: scale_xyz must be 3 positive numbers [sx, sy, sz]`);
        }
        if (!isVec3(normalized.anchor_m)) throw new Error(`${ctx}: anchor_m must be 3 numbers [ax, ay, az]`);
        if (!isFiniteNum(normalized.blend_m) || normalized.blend_m <= 0) throw new Error(`${ctx}: blend_m must be > 0`);
        return normalized;
      }
      if (op === 'hinge_bend') {
        checkAllowedKeys(raw, ['op', 'pivot_m', 'along_axis', 'bend_axis', 'angle_rad', 'blend_m'], ctx);
        const missing = ['pivot_m', 'along_axis', 'bend_axis', 'angle_rad', 'blend_m'].filter(k => raw[k] === undefined);
        if (missing.length) {
          throw new Error(`${ctx}: missing required field(s) ${missing.join(', ')}; signature is {op:"hinge_bend", pivot_m:[x,y,z], along_axis, bend_axis, angle_rad, blend_m:>0}`);
        }
        if (!isVec3(raw.pivot_m)) throw new Error(`${ctx}: pivot_m must be 3 numbers`);
        if (!isAxis(raw.along_axis) || !isAxis(raw.bend_axis)) throw new Error(`${ctx}: along_axis and bend_axis must be "x"|"y"|"z"|0|1|2`);
        if (!isFiniteNum(raw.angle_rad)) throw new Error(`${ctx}: angle_rad must be finite`);
        if (!isFiniteNum(raw.blend_m) || raw.blend_m <= 0) throw new Error(`${ctx}: blend_m must be > 0`);
        return { ...raw };
      }
      throw new Error(`${ctx}: unknown mesh op; supported ops are prune_disconnected, anchored_scale, scoped_box_scale, hinge_bend, set_carrier_material`);
    });
  }
  return out;
}

export function normalizeAndValidateObjectEdits(objectEdits) {
  if (!objectEdits || typeof objectEdits !== 'object' || Array.isArray(objectEdits)) {
    throw new Error('object_edits must be an object mapping entity IDs to lists of object edits');
  }
  const out = {};
  for (const [ent, ops] of Object.entries(objectEdits)) {
    if (!Array.isArray(ops)) throw new Error(`object_edits.${ent} must be an array of operations`);
    out[ent] = ops.map((raw, idx) => {
      if (!raw || typeof raw !== 'object') throw new Error(`object_edits.${ent}[${idx}] must be an object`);
      const op = raw.op;
      const ctx = `object_edits.${ent}[${idx}] (${String(op)})`;
      if (!isIntFrame(raw.start_frame) || !isIntFrame(raw.end_frame) || raw.start_frame > raw.end_frame) {
        throw new Error(`${ctx}: requires integer start_frame <= end_frame`);
      }
      if (op === 'pose_holds') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'anchor_frame', 'blend_frames', 'frame', 'relative_to_entity'], ctx);
        if (!isIntFrame(raw.anchor_frame)) throw new Error(`${ctx}: pose_holds requires integer anchor_frame`);
        const normalized = { ...raw };
        if (typeof normalized.relative_to_entity === 'string' && normalized.relative_to_entity.length > 0) {
          if (normalized.frame !== undefined && !['object_local', 'target_entity', 'world'].includes(normalized.frame)) {
            throw new Error(`${ctx}: pose_holds with relative_to_entity accepts frame:"object_local"|"target_entity"|"world" or omitted`);
          }
          delete normalized.frame;
        } else if (normalized.frame !== undefined && normalized.frame !== 'world') {
          throw new Error(`${ctx}: pose_holds without relative_to_entity only supports frame:"world"`);
        }
        return normalized;
      }
      if (op === 'pose_interpolations') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame'], ctx);
        if (raw.start_frame >= raw.end_frame) throw new Error(`${ctx}: pose_interpolations requires start_frame < end_frame`);
        return { ...raw };
      }
      if (op === 'pose_offsets') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'frame', 'relative_to_entity', 'blend_frames', 'edge', 'knots'], ctx);
        if (raw.frame === 'palm_local') {
          throw new Error(`${ctx}: pose_offsets does not support frame:"palm_local" (hand-only)`);
        }
        if (raw.frame === 'target_entity' && !(typeof raw.relative_to_entity === 'string' && raw.relative_to_entity.length > 0)) {
          throw new Error(`${ctx}: pose_offsets with frame:"target_entity" requires a non-empty relative_to_entity`);
        }
        if (!Array.isArray(raw.knots) || !raw.knots.length) {
          throw new Error(`${ctx}: pose_offsets requires non-empty knots:[{frame, translation_m?:[x,y,z], rotvec_rad?:[rx,ry,rz]}]`);
        }
        return { ...raw };
      }
      if (op === 'pose_smooth') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'sigma_frames', 'blend_frames', 'channels'], ctx);
        if (raw.start_frame >= raw.end_frame) {
          throw new Error(`${ctx}: pose_smooth requires start_frame < end_frame`);
        }
        if (raw.sigma_frames !== undefined && (!isFiniteNum(raw.sigma_frames) || raw.sigma_frames <= 0 || raw.sigma_frames > 12)) {
          throw new Error(`${ctx}: pose_smooth sigma_frames must lie in (0, 12]`);
        }
        if (raw.channels !== undefined && !['both', 'translation', 'rotation'].includes(raw.channels)) {
          throw new Error(`${ctx}: pose_smooth channels must be "both", "translation", or "rotation"`);
        }
        if (raw.blend_frames !== undefined && !isIntFrame(raw.blend_frames)) {
          throw new Error(`${ctx}: pose_smooth blend_frames must be a nonnegative integer`);
        }
        return { ...raw };
      }
      if (op === 'pose_kinematic_project') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'channels', 'safety_margin', 'fix_endpoints', 'characteristic_radius_m'], ctx);
        if (raw.start_frame >= raw.end_frame) {
          throw new Error(`${ctx}: pose_kinematic_project requires start_frame < end_frame`);
        }
        if (raw.channels !== undefined && !['both', 'translation', 'rotation'].includes(raw.channels)) {
          throw new Error(`${ctx}: pose_kinematic_project channels must be "both", "translation", or "rotation"`);
        }
        if (raw.safety_margin !== undefined && (!isFiniteNum(raw.safety_margin) || raw.safety_margin < 0.5 || raw.safety_margin > 1.0)) {
          throw new Error(`${ctx}: pose_kinematic_project safety_margin must lie in [0.5, 1.0]`);
        }
        if (raw.fix_endpoints !== undefined && typeof raw.fix_endpoints !== 'boolean') {
          throw new Error(`${ctx}: pose_kinematic_project fix_endpoints must be a boolean`);
        }
        if (raw.characteristic_radius_m !== undefined && (!isFiniteNum(raw.characteristic_radius_m) || raw.characteristic_radius_m <= 0 || raw.characteristic_radius_m > 2.0)) {
          throw new Error(`${ctx}: pose_kinematic_project characteristic_radius_m must lie in (0, 2.0]`);
        }
        return { ...raw };
      }
      throw new Error(`${ctx}: unknown object op; supported ops are pose_holds, pose_interpolations, pose_offsets, pose_smooth, pose_kinematic_project`);
    });
  }
  return out;
}

export function normalizeAndValidateHandEdits(handEdits) {
  if (!handEdits || typeof handEdits !== 'object' || Array.isArray(handEdits)) {
    throw new Error('hand_edits must be an object mapping hand names to lists of hand edits');
  }
  const out = {};
  for (const [hand, ops] of Object.entries(handEdits)) {
    if (!Array.isArray(ops)) throw new Error(`hand_edits.${hand} must be an array of operations`);
    out[hand] = ops.map((raw, idx) => {
      if (!raw || typeof raw !== 'object') throw new Error(`hand_edits.${hand}[${idx}] must be an object`);
      const op = raw.op;
      const ctx = `hand_edits.${hand}[${idx}] (${String(op)})`;
      if (!isIntFrame(raw.start_frame) || !isIntFrame(raw.end_frame) || raw.start_frame > raw.end_frame) {
        throw new Error(`${ctx}: requires integer start_frame <= end_frame`);
      }
      if (op === 'wrist_offsets') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'frame', 'relative_to_entity', 'blend_frames', 'edge', 'knots', 'replace_overlapping', 'replace_overlapping_window'], ctx);
        if (raw.replace_overlapping_window !== undefined && typeof raw.replace_overlapping_window !== 'boolean') {
          throw new Error(`${ctx}: replace_overlapping_window must be a boolean`);
        }
        if ((raw.frame === 'object_local' || raw.frame === 'target_entity')
            && !(typeof raw.relative_to_entity === 'string' && raw.relative_to_entity.length > 0)) {
          throw new Error(`${ctx}: wrist_offsets with frame:${JSON.stringify(raw.frame)} requires a non-empty relative_to_entity`);
        }
        if (!Array.isArray(raw.knots) || !raw.knots.length) {
          throw new Error(`${ctx}: wrist_offsets requires non-empty knots:[{frame, translation_m?:[x,y,z], rotvec_rad?:[rx,ry,rz]}]`);
        }
        const cleanKnots = raw.knots.map((k, ki) => {
          checkAllowedKeys(k, ['frame', 'translation_m', 'rotvec_rad'], `${ctx}.knots[${ki}]`);
          return { ...k };
        });
        return { ...raw, knots: cleanKnots };
      }
      if (op === 'finger_offsets') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'blend_frames', 'edge', 'joints', 'finger_groups', 'knots', 'replace_overlapping', 'replace_overlapping_window'], ctx);
        if (raw.replace_overlapping_window !== undefined && typeof raw.replace_overlapping_window !== 'boolean') {
          throw new Error(`${ctx}: replace_overlapping_window must be a boolean`);
        }
        if (!raw.joints?.length && !raw.finger_groups?.length) {
          throw new Error(`${ctx}: finger_offsets requires joints:[...] or finger_groups:[[...]]`);
        }
        if (!Array.isArray(raw.knots) || !raw.knots.length) {
          throw new Error(`${ctx}: finger_offsets requires non-empty knots:[{frame, delta_rad:[...]}]`);
        }
        const cleanKnots = raw.knots.map((k, ki) => {
          checkAllowedKeys(k, ['frame', 'delta_rad'], `${ctx}.knots[${ki}]`);
          if (!Array.isArray(k.delta_rad) || !k.delta_rad.length || !k.delta_rad.every(isFiniteNum)) {
            throw new Error(`${ctx}.knots[${ki}]: requires numeric delta_rad array matching selected joint count`);
          }
          return { ...k };
        });
        return { ...raw, knots: cleanKnots };
      }
      if (op === 'hand_holds') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'anchor_frame', 'blend_frames', 'frame', 'relative_to_entity'], ctx);
        if (!isIntFrame(raw.anchor_frame)) throw new Error(`${ctx}: hand_holds requires integer anchor_frame`);
        const normalized = { ...raw };
        if (typeof normalized.relative_to_entity === 'string' && normalized.relative_to_entity.length > 0) {
          if (normalized.frame !== undefined && !['object_local', 'target_entity', 'world'].includes(normalized.frame)) {
            throw new Error(`${ctx}: hand_holds with relative_to_entity accepts frame:"object_local"|"target_entity"|"world" or omitted`);
          }
          delete normalized.frame;
        } else if (normalized.frame !== undefined && normalized.frame !== 'world') {
          throw new Error(`${ctx}: hand_holds without relative_to_entity only supports frame:"world"`);
        }
        return normalized;
      }
      if (op === 'hand_interpolations') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame'], ctx);
        if (raw.start_frame >= raw.end_frame) throw new Error(`${ctx}: hand_interpolations requires start_frame < end_frame`);
        return { ...raw };
      }
      if (op === 'hand_smooth') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame', 'sigma_frames', 'blend_frames', 'smooth_wrist', 'smooth_joints', 'replace_overlapping', 'replace_overlapping_window'], ctx);
        if (raw.replace_overlapping_window !== undefined && typeof raw.replace_overlapping_window !== 'boolean') {
          throw new Error(`${ctx}: replace_overlapping_window must be a boolean`);
        }
        if (raw.start_frame >= raw.end_frame) {
          throw new Error(`${ctx}: hand_smooth requires start_frame < end_frame`);
        }
        if (raw.sigma_frames !== undefined && (!isFiniteNum(raw.sigma_frames) || raw.sigma_frames <= 0 || raw.sigma_frames > 12)) {
          throw new Error(`${ctx}: hand_smooth sigma_frames must lie in (0, 12]`);
        }
        if (raw.blend_frames !== undefined && !isIntFrame(raw.blend_frames)) {
          throw new Error(`${ctx}: hand_smooth blend_frames must be a nonnegative integer`);
        }
        if (raw.smooth_wrist !== undefined && typeof raw.smooth_wrist !== 'boolean') {
          throw new Error(`${ctx}: hand_smooth smooth_wrist must be a boolean`);
        }
        if (raw.smooth_joints !== undefined && typeof raw.smooth_joints !== 'boolean') {
          throw new Error(`${ctx}: hand_smooth smooth_joints must be a boolean`);
        }
        return { ...raw };
      }
      if (op === 'clear_window') {
        checkAllowedKeys(raw, ['op', 'start_frame', 'end_frame'], ctx);
        return { op: 'clear_window', start_frame: raw.start_frame, end_frame: raw.end_frame };
      }
      throw new Error(`${ctx}: unknown hand op; supported ops are wrist_offsets, finger_offsets, hand_holds, hand_interpolations, hand_smooth, clear_window`);
    });
  }
  return out;
}

export function normalizeAndValidateProposalRequest(stageName, rawReq) {
  if (!rawReq || typeof rawReq !== 'object' || Array.isArray(rawReq)) {
    throw new Error('request must be an object with a valid kind');
  }
  const req = { ...rawReq };
  const kind = req.kind;
  const ctx = `request (${String(kind)})`;

  if (stageName !== 'object_semantic') {
    throw new Error(`${ctx}: proposal requests are only supported for Stage 2 (object_semantic / propose_object_clearance); stage ${JSON.stringify(stageName)} has no proposal tool`);
  }

  if (kind === 'propose_clearance') {
    checkAllowedKeys(req, ['kind', 'entity', 'frames', 'against_entities', 'target_clearance_m', 'allow_rotation'], ctx);
    const missing = ['entity', 'frames', 'against_entities', 'target_clearance_m'].filter(k => req[k] === undefined);
    if (missing.length) {
      throw new Error(`${ctx}: missing required field(s) ${missing.join(', ')}; signature is {kind:"propose_clearance", entity, frames:[s,e], against_entities:[...], target_clearance_m, allow_rotation?}`);
    }
    if (!isFrameRange(req.frames)) throw new Error(`${ctx}: frames must be [start_frame, end_frame] with start <= end`);
    return req;
  }
  if (kind === 'propose_support_settle') {
    checkAllowedKeys(req, ['kind', 'entity', 'frames', 'anchor_frame', 'blend_frames'], ctx);
    const missing = ['entity', 'frames'].filter(k => req[k] === undefined);
    if (missing.length) {
      throw new Error(`${ctx}: missing required field(s) ${missing.join(', ')}; signature is {kind:"propose_support_settle", entity, frames:[s,e], anchor_frame?, blend_frames?}`);
    }
    if (!isFrameRange(req.frames)) throw new Error(`${ctx}: frames must be [start_frame, end_frame] with start <= end`);
    if (req.anchor_frame !== undefined && !(Number.isInteger(req.anchor_frame) && req.anchor_frame >= 0)) {
      throw new Error(`${ctx}: anchor_frame must be a nonnegative integer`);
    }
    if (req.blend_frames !== undefined && !(Number.isInteger(req.blend_frames) && req.blend_frames >= 0)) {
      throw new Error(`${ctx}: blend_frames must be a nonnegative integer`);
    }
    return req;
  }
  if (kind === 'propose_kinematic_projection') {
    checkAllowedKeys(req, ['kind', 'entity', 'frames', 'channels', 'safety_margin', 'fix_endpoints', 'characteristic_radius_m'], ctx);
    if (typeof req.entity !== 'string' || !req.entity) throw new Error(`${ctx}: requires entity`);
    if (req.frames !== undefined && !isFrameRange(req.frames)) {
      throw new Error(`${ctx}: frames must be [start_frame, end_frame] with start <= end`);
    }
    if (req.channels !== undefined && !['both', 'translation', 'rotation'].includes(req.channels)) {
      throw new Error(`${ctx}: channels must be "both", "translation", or "rotation"`);
    }
    if (req.safety_margin !== undefined && (!isFiniteNum(req.safety_margin) || req.safety_margin < 0.5 || req.safety_margin > 1.0)) {
      throw new Error(`${ctx}: safety_margin must lie in [0.5, 1.0]`);
    }
    if (req.fix_endpoints !== undefined && typeof req.fix_endpoints !== 'boolean') {
      throw new Error(`${ctx}: fix_endpoints must be a boolean`);
    }
    if (req.characteristic_radius_m !== undefined && (!isFiniteNum(req.characteristic_radius_m) || req.characteristic_radius_m <= 0 || req.characteristic_radius_m > 2.0)) {
      throw new Error(`${ctx}: characteristic_radius_m must lie in (0, 2.0]`);
    }
    return req;
  }
  if (kind === 'query_mesh_surface') {
    checkAllowedKeys(req, ['kind', 'entity', 'local_box_m', 'direction_local'], ctx);
    if (typeof req.entity !== 'string' || !req.entity) throw new Error(`${ctx}: requires entity`);
    return req;
  }
  throw new Error(`${ctx}: Stage 2 only permits propose_clearance, propose_support_settle, propose_kinematic_projection, or query_mesh_surface`);
}

const CANDIDATE_REF_PATTERN = /^cand_[a-f0-9]{16}$/;
const OBJECT_CANDIDATE_REF_PATTERN = /^ocand_[a-f0-9]{16}$/;
const SHA256_PATTERN = /^[a-f0-9]{64}$/;

export function normalizeAndValidateCompareObjectCandidatesInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('compare_object_local_candidates requires an object input');
  }
  checkAllowedKeys(input, ['base_state_ref', 'candidates'], 'compare_object_local_candidates');
  if (typeof input.base_state_ref !== 'string' || !SHA256_PATTERN.test(input.base_state_ref)) {
    throw new Error('compare_object_local_candidates.base_state_ref must be a 64-char SHA-256 hex digest');
  }
  if (!Array.isArray(input.candidates) || input.candidates.length < 1 || input.candidates.length > 4) {
    throw new Error('compare_object_local_candidates.candidates must be an array of 1 to 4 candidates');
  }
  const seenLabels = new Set();
  const cleanCandidates = input.candidates.map((raw, idx) => {
    const ctx = `compare_object_local_candidates.candidates[${idx}]`;
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new Error(`${ctx}: must be an object`);
    }
    checkAllowedKeys(raw, ['label', 'mode', 'object_edits', 'local_pose_residuals', 'note'], ctx);
    const label = raw.label !== undefined ? String(raw.label).trim() : `c${idx + 1}`;
    if (!label.length || label.length > 64) {
      throw new Error(`${ctx}.label must be a non-empty string (<= 64 chars)`);
    }
    if (seenLabels.has(label)) {
      throw new Error(`${ctx}: duplicate candidate label ${JSON.stringify(label)}`);
    }
    seenLabels.add(label);
    const mode = raw.mode ?? 'append';
    if (mode !== 'append' && mode !== 'replace_entity') {
      throw new Error(`${ctx}.mode must be "append" or "replace_entity"`);
    }
    const hasEdits = raw.object_edits !== undefined;
    const hasResiduals = raw.local_pose_residuals !== undefined;
    if (!hasEdits && !hasResiduals) {
      throw new Error(`${ctx}: requires object_edits and/or local_pose_residuals`);
    }
    const clean = { label, mode };
    if (hasEdits) {
      clean.object_edits = normalizeAndValidateObjectEdits(raw.object_edits);
    }
    if (hasResiduals) {
      if (!Array.isArray(raw.local_pose_residuals) || !raw.local_pose_residuals.length) {
        throw new Error(`${ctx}.local_pose_residuals must be a non-empty array`);
      }
      clean.local_pose_residuals = raw.local_pose_residuals.map((res, ri) => {
        const rctx = `${ctx}.local_pose_residuals[${ri}]`;
        if (!res || typeof res !== 'object' || Array.isArray(res)) {
          throw new Error(`${rctx}: must be an object`);
        }
        checkAllowedKeys(res, ['entity', 'start_frame', 'end_frame', 'frame', 'relative_to_entity', 'blend_frames', 'edge', 'knots'], rctx);
        if (typeof res.entity !== 'string' || !res.entity.trim().length) {
          throw new Error(`${rctx}: requires non-empty entity`);
        }
        if (!isIntFrame(res.start_frame) || !isIntFrame(res.end_frame) || res.start_frame > res.end_frame) {
          throw new Error(`${rctx}: requires integer start_frame <= end_frame`);
        }
        if (res.frame !== undefined && !['world', 'camera_ray', 'object_local', 'target_entity'].includes(res.frame)) {
          throw new Error(`${rctx}: frame must be "world", "camera_ray", "object_local", or "target_entity"`);
        }
        if (res.frame === 'target_entity' && !(typeof res.relative_to_entity === 'string' && res.relative_to_entity.length > 0)) {
          throw new Error(`${rctx}: frame:"target_entity" requires a non-empty relative_to_entity`);
        }
        if (res.blend_frames !== undefined && !isIntFrame(res.blend_frames)) {
          throw new Error(`${rctx}: blend_frames must be a nonnegative integer`);
        }
        if (res.edge !== undefined && res.edge !== 'zero' && res.edge !== 'hold') {
          throw new Error(`${rctx}: edge must be "zero" or "hold"`);
        }
        if (!Array.isArray(res.knots) || !res.knots.length) {
          throw new Error(`${rctx}: requires non-empty knots:[{frame, translation_m?, rotvec_rad?}]`);
        }
        const cleanKnots = res.knots.map((k, ki) => {
          const kctx = `${rctx}.knots[${ki}]`;
          if (!k || typeof k !== 'object' || Array.isArray(k)) {
            throw new Error(`${kctx}: must be an object`);
          }
          checkAllowedKeys(k, ['frame', 'translation_m', 'rotvec_rad'], kctx);
          if (!isIntFrame(k.frame)) {
            throw new Error(`${kctx}: requires integer frame`);
          }
          if (k.translation_m !== undefined && !isVec3(k.translation_m)) {
            throw new Error(`${kctx}: translation_m must be a finite 3-vector`);
          }
          if (k.rotvec_rad !== undefined && !isVec3(k.rotvec_rad)) {
            throw new Error(`${kctx}: rotvec_rad must be a finite 3-vector`);
          }
          return { ...k };
        });
        return { ...res, knots: cleanKnots };
      });
    }
    if (raw.note !== undefined) {
      if (typeof raw.note !== 'string' || !raw.note.trim().length) {
        throw new Error(`${ctx}.note must be a non-empty string`);
      }
      clean.note = raw.note.trim();
    }
    return clean;
  });
  return { base_state_ref: input.base_state_ref, candidates: cleanCandidates };
}

export function normalizeAndValidateApplyObjectCandidateInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('apply_object_candidate requires an object input');
  }
  if (typeof input.candidate_ref !== 'string' || !OBJECT_CANDIDATE_REF_PATTERN.test(input.candidate_ref)) {
    throw new Error(`Invalid Stage 2 candidate_ref ${JSON.stringify(input.candidate_ref)}; expected ocand_<16 hex chars>`);
  }
  return { ...input };
}

export function normalizeAndValidateApplyHandEditsInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('apply_hand_edits requires an object input');
  }
  const hasExplicitMode = input.mode !== undefined && input.mode !== null;
  if (hasExplicitMode && input.mode !== 'merge' && input.mode !== 'replace') {
    throw new Error('apply_hand_edits mode must be "merge" or "replace"');
  }
  const hasCandidates = input.apply_candidate_refs !== undefined && input.apply_candidate_refs !== null;
  const hasImport = input.import_hands_from_state !== undefined && input.import_hands_from_state !== null;
  const hasHandEdits = input.hand_edits !== undefined && input.hand_edits !== null;
  if (!hasCandidates && !hasImport && !hasHandEdits) {
    throw new Error('apply_hand_edits requires apply_candidate_refs, import_hands_from_state, and/or hand_edits');
  }
  const normalized = { ...input, mode: hasExplicitMode ? input.mode : 'merge' };
  for (const optKey of ['apply_candidate_refs', 'import_hands_from_state', 'hand_edits', 'frames', 'views', 'focus_entity']) {
    if (normalized[optKey] === null || normalized[optKey] === undefined) {
      delete normalized[optKey];
    }
  }
  if (hasImport) {
    const imp = input.import_hands_from_state;
    if (!imp || typeof imp !== 'object' || Array.isArray(imp)) {
      throw new Error('import_hands_from_state must be an object {state_ref, hands:[...]}');
    }
    checkAllowedKeys(imp, ['state_ref', 'hands'], 'import_hands_from_state');
    if (typeof imp.state_ref !== 'string' || !/^[a-f0-9]{64}$/.test(imp.state_ref)) {
      throw new Error('import_hands_from_state.state_ref must be a 64-char SHA-256 hex digest');
    }
    if (!Array.isArray(imp.hands) || !imp.hands.length || !imp.hands.every(h => typeof h === 'string' && h.length > 0)) {
      throw new Error('import_hands_from_state.hands must be a non-empty array of hand names');
    }
    if (new Set(imp.hands).size !== imp.hands.length) {
      throw new Error('import_hands_from_state.hands must not contain duplicate hand names');
    }
  }
  if (hasCandidates) {
    if (!Array.isArray(input.apply_candidate_refs) || !input.apply_candidate_refs.length) {
      throw new Error('apply_candidate_refs must be a non-empty array of candidate_ref strings');
    }
    const seen = new Set();
    for (const ref of input.apply_candidate_refs) {
      if (typeof ref !== 'string' || !CANDIDATE_REF_PATTERN.test(ref)) {
        throw new Error(`Invalid candidate_ref ${JSON.stringify(ref)}; expected cand_<16 hex chars>`);
      }
      if (seen.has(ref)) {
        throw new Error(`Duplicate candidate_ref ${ref} in apply_candidate_refs`);
      }
      seen.add(ref);
    }
  }
  if (hasHandEdits) {
    normalized.hand_edits = normalizeAndValidateHandEdits(input.hand_edits);
  }
  return normalized;
}

const TASK_CRITERIA_SCHEMA_ID = 'pass1.task_criteria.v1';
const TASK_CRITERIA_KINDS = new Set([
  'pair_contact_and_slide',
  'relative_pose_alignment',
  'support_stability',
  'impact_or_impulse_event',
  'sustained_transport_clearance',
]);
const TASK_CRITERIA_PAIR_KINDS = new Set([
  'pair_contact_and_slide',
  'relative_pose_alignment',
  'impact_or_impulse_event',
]);
const TASK_CRITERIA_SINGLE_KINDS = new Set([
  'support_stability',
  'sustained_transport_clearance',
]);
const TASK_CRITERIA_THRESHOLD_KEYS = {
  pair_contact_and_slide: new Set([
    'min_contact_force_coverage',
    'min_longest_contact_s',
    'min_force_slide_mm',
    'min_force_slide_ratio',
    'min_debounced_loaded_reversals',
    'max_p90_gap_mm',
    'max_median_gap_mm',
    'min_working_region_load_fraction',
  ]),
  relative_pose_alignment: new Set([
    'max_min_horizontal_dist_m',
    'max_min_3d_dist_m',
    'min_height_above_b_m',
    'max_height_above_b_m',
    'min_mean_height_above_b_m',
    'max_mean_height_above_b_m',
    'min_tilt_from_vertical_rad',
    'max_tilt_from_vertical_rad',
    'max_rel_pos_err_m',
    'max_rel_rot_err_rad',
  ]),
  support_stability: new Set([
    'max_pos_err_m',
    'max_rot_err_rad',
    'max_angvel_rad_s',
    'max_linvel_m_s',
    'max_support_normal_force_n',
    'max_support_force_weight_ratio',
    'min_hand_contact_fraction',
  ]),
  impact_or_impulse_event: new Set([
    'min_peak_contact_force_n',
    'min_contact_event_count',
    'min_total_normal_impulse_ns',
    'max_min_gap_mm',
  ]),
  sustained_transport_clearance: new Set([
    'max_support_contact_fraction',
    'max_support_contact_force_n',
    'min_height_above_support_m',
  ]),
};
const TASK_CRITERIA_THRESHOLD_PARAM_KEYS = {
  support_stability: new Set(['entity_weight_n']),
};

function assertFiniteJsonTree(value, ctx) {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error(`${ctx}: numeric value must be finite`);
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((v, i) => assertFiniteJsonTree(v, `${ctx}[${i}]`));
    return;
  }
  if (typeof value === 'object') {
    for (const [k, v] of Object.entries(value)) {
      assertFiniteJsonTree(v, `${ctx}.${k}`);
    }
    return;
  }
  throw new Error(`${ctx}: unsupported JSON value`);
}

export function normalizeAndValidateTaskCriteria(raw) {
  let doc = raw;
  if (typeof doc === 'string') {
    try {
      doc = JSON.parse(doc);
    } catch (err) {
      throw new Error(`task_criteria JSON string is invalid: ${err.message}`);
    }
  }
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
    throw new Error('task_criteria must be a JSON object or JSON string encoding pass1.task_criteria.v1');
  }
  if (doc.schema !== TASK_CRITERIA_SCHEMA_ID) {
    throw new Error(`task_criteria.schema must equal "${TASK_CRITERIA_SCHEMA_ID}"`);
  }
  if (!Array.isArray(doc.reviewed_rgb_frames) || !doc.reviewed_rgb_frames.length) {
    throw new Error('task_criteria.reviewed_rgb_frames must be a non-empty array of frame observations');
  }
  const cleanFrames = doc.reviewed_rgb_frames.map((entry, idx) => {
    const fctx = `task_criteria.reviewed_rgb_frames[${idx}]`;
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
      throw new Error(`${fctx} must be an object with frame_index/time_s and observation`);
    }
    const hasFi = entry.frame_index !== undefined && entry.frame_index !== null;
    const hasTs = entry.time_s !== undefined && entry.time_s !== null;
    if (!hasFi && !hasTs) {
      throw new Error(`${fctx} must include frame_index or time_s`);
    }
    const normEntry = {};
    for (const [k, v] of Object.entries(entry)) {
      if (v !== null && v !== undefined) normEntry[k] = v;
    }
    if (hasFi) {
      if (!isIntFrame(entry.frame_index)) {
        throw new Error(`${fctx}.frame_index must be a non-negative integer`);
      }
      normEntry.frame_index = entry.frame_index;
    }
    if (hasTs) {
      if (!isFiniteNum(entry.time_s) || entry.time_s < 0) {
        throw new Error(`${fctx}.time_s must be a non-negative finite number`);
      }
      normEntry.time_s = Number(entry.time_s);
    }
    if (typeof entry.observation !== 'string' || !entry.observation.trim().length) {
      throw new Error(`${fctx}.observation must be a non-empty string`);
    }
    normEntry.observation = entry.observation.trim();
    return normEntry;
  });

  if (!Array.isArray(doc.criteria) || !doc.criteria.length) {
    throw new Error('task_criteria.criteria must be a non-empty array of criterion objects');
  }
  const seenIds = new Set();
  const cleanCriteria = doc.criteria.map((rawItem, idx) => {
    const ctx = `task_criteria.criteria[${idx}]`;
    if (!rawItem || typeof rawItem !== 'object' || Array.isArray(rawItem)) {
      throw new Error(`${ctx}: must be an object`);
    }
    if (typeof rawItem.criterion_id !== 'string' || !rawItem.criterion_id.trim().length) {
      throw new Error(`${ctx}.criterion_id must be a non-empty string`);
    }
    const criterionId = rawItem.criterion_id.trim();
    if (seenIds.has(criterionId)) {
      throw new Error(`${ctx}.criterion_id duplicate id ${JSON.stringify(criterionId)}`);
    }
    seenIds.add(criterionId);

    if (!TASK_CRITERIA_KINDS.has(rawItem.kind)) {
      throw new Error(`${ctx}.kind must be one of [${Array.from(TASK_CRITERIA_KINDS).join(', ')}]`);
    }
    if (
      !Array.isArray(rawItem.window_s)
      || rawItem.window_s.length !== 2
      || !rawItem.window_s.every(isFiniteNum)
      || rawItem.window_s[1] <= rawItem.window_s[0]
    ) {
      throw new Error(`${ctx}.window_s must be [start_s, end_s] with end_s > start_s`);
    }
    if (
      !Array.isArray(rawItem.entities)
      || !rawItem.entities.length
      || !rawItem.entities.every(e => typeof e === 'string' && e.trim().length > 0)
    ) {
      throw new Error(`${ctx}.entities must be a non-empty array of entity ID strings`);
    }
    const cleanEntities = rawItem.entities.map(e => e.trim());
    if (TASK_CRITERIA_PAIR_KINDS.has(rawItem.kind) && cleanEntities.length !== 2) {
      throw new Error(`${ctx}: kind=${rawItem.kind} requires exactly 2 entities`);
    }
    if (TASK_CRITERIA_SINGLE_KINDS.has(rawItem.kind) && cleanEntities.length !== 1) {
      throw new Error(`${ctx}: kind=${rawItem.kind} requires exactly 1 entity`);
    }

    let rawThresholds = rawItem.thresholds;
    if (typeof rawThresholds === 'string') {
      try {
        rawThresholds = JSON.parse(rawThresholds);
      } catch (err) {
        throw new Error(`${ctx}.thresholds JSON string is invalid: ${err.message}`);
      }
    }
    if (!rawThresholds || typeof rawThresholds !== 'object' || Array.isArray(rawThresholds)) {
      throw new Error(`${ctx}.thresholds must be a non-empty object`);
    }
    const allowedChecks = TASK_CRITERIA_THRESHOLD_KEYS[rawItem.kind];
    const allowedParams = TASK_CRITERIA_THRESHOLD_PARAM_KEYS[rawItem.kind] ?? new Set();
    const cleanThresholds = {};
    let checkKeyCount = 0;
    for (const [tk, tv] of Object.entries(rawThresholds)) {
      if (tv === null || tv === undefined) continue;
      if (!allowedChecks.has(tk) && !allowedParams.has(tk)) {
        throw new Error(`${ctx}.thresholds.${tk} is not supported for kind=${rawItem.kind}`);
      }
      if (!isFiniteNum(tv)) {
        throw new Error(`${ctx}.thresholds.${tk} must be a finite number`);
      }
      if (tk === 'entity_weight_n' && tv <= 0) {
        throw new Error(`${ctx}.thresholds.entity_weight_n must be positive`);
      }
      if (allowedChecks.has(tk)) checkKeyCount += 1;
      cleanThresholds[tk] = Number(tv);
    }
    if (checkKeyCount === 0) {
      throw new Error(`${ctx}.thresholds must include at least one checkable threshold key`);
    }

    const sfe = rawItem.source_frame_evidence;
    let cleanSfe;
    if (typeof sfe === 'string') {
      if (!sfe.trim().length) throw new Error(`${ctx}.source_frame_evidence must be non-empty`);
      cleanSfe = sfe.trim();
    } else if (Array.isArray(sfe) && sfe.length > 0) {
      cleanSfe = sfe.map((evItem, evI) => {
        if (typeof evItem === 'string') {
          if (!evItem.trim().length) throw new Error(`${ctx}.source_frame_evidence[${evI}] must not be empty`);
          return evItem.trim();
        }
        if (isIntFrame(evItem)) return evItem;
        if (evItem && typeof evItem === 'object' && !Array.isArray(evItem) && Object.keys(evItem).length > 0) {
          assertFiniteJsonTree(evItem, `${ctx}.source_frame_evidence[${evI}]`);
          return evItem;
        }
        throw new Error(`${ctx}.source_frame_evidence[${evI}] must be a non-empty string, non-negative int, or non-empty object`);
      });
    } else {
      throw new Error(`${ctx}.source_frame_evidence must be a non-empty string or non-empty list`);
    }

    if (typeof rawItem.rationale !== 'string' || !rawItem.rationale.trim().length) {
      throw new Error(`${ctx}.rationale must be a non-empty string`);
    }

    const reqFlag = rawItem.required === undefined || rawItem.required === null ? true : rawItem.required;
    if (typeof reqFlag !== 'boolean') {
      throw new Error(`${ctx}.required must be a boolean`);
    }

    const cleanItem = {
      criterion_id: criterionId,
      kind: rawItem.kind,
      window_s: [Number(rawItem.window_s[0]), Number(rawItem.window_s[1])],
      entities: cleanEntities,
      thresholds: cleanThresholds,
      source_frame_evidence: cleanSfe,
      rationale: rawItem.rationale.trim(),
      required: reqFlag,
    };

    if (rawItem.working_region !== undefined && rawItem.working_region !== null) {
      if (typeof rawItem.working_region !== 'string' || !rawItem.working_region.trim().length) {
        throw new Error(`${ctx}.working_region must be a non-empty string`);
      }
      cleanItem.working_region = rawItem.working_region.trim();
    }

    if (rawItem.reference_baseline !== undefined && rawItem.reference_baseline !== null) {
      let rb = rawItem.reference_baseline;
      if (typeof rb === 'string') {
        try {
          rb = JSON.parse(rb);
        } catch (err) {
          throw new Error(`${ctx}.reference_baseline JSON string is invalid: ${err.message}`);
        }
      }
      if (!rb || typeof rb !== 'object' || Array.isArray(rb)) {
        throw new Error(`${ctx}.reference_baseline must be an object when provided`);
      }
      const cleanRb = {};
      for (const [k, v] of Object.entries(rb)) {
        if (v === null || v === undefined) continue;
        if (k === 'extra_json') {
          if (typeof v !== 'string') throw new Error(`${ctx}.reference_baseline.extra_json must be a JSON string`);
          let extra;
          try {
            extra = JSON.parse(v);
          } catch (err) {
            throw new Error(`${ctx}.reference_baseline.extra_json is invalid JSON: ${err.message}`);
          }
          if (!extra || typeof extra !== 'object' || Array.isArray(extra)) {
            throw new Error(`${ctx}.reference_baseline.extra_json must decode to a JSON object`);
          }
          Object.assign(cleanRb, extra);
        } else {
          cleanRb[k] = v;
        }
      }
      assertFiniteJsonTree(cleanRb, `${ctx}.reference_baseline`);
      if (Object.keys(cleanRb).length > 0) {
        cleanItem.reference_baseline = cleanRb;
      }
    }
    return cleanItem;
  });

  const out = {
    schema: TASK_CRITERIA_SCHEMA_ID,
    reviewed_rgb_frames: cleanFrames,
    criteria: cleanCriteria,
  };
  if (doc.reference_summary !== undefined && doc.reference_summary !== null) {
    if (typeof doc.reference_summary !== 'string' && (typeof doc.reference_summary !== 'object' || Array.isArray(doc.reference_summary))) {
      throw new Error('task_criteria.reference_summary must be a string, object, or null');
    }
    out.reference_summary = doc.reference_summary;
  }
  if (doc.author_notes !== undefined && doc.author_notes !== null) {
    if (typeof doc.author_notes !== 'string') {
      throw new Error('task_criteria.author_notes must be a string or null');
    }
    out.author_notes = doc.author_notes;
  }
  assertFiniteJsonTree(out, 'task_criteria');
  return out;
}

export function normalizeAndValidateTaskCriteriaRevision(raw) {
  let doc = raw;
  if (typeof doc === 'string') {
    try {
      doc = JSON.parse(doc);
    } catch (err) {
      throw new Error(`task_criteria_revision JSON string is invalid: ${err.message}`);
    }
  }
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
    throw new Error('task_criteria_revision must be an object with {rationale, source_frame_evidence, task_criteria}');
  }
  const nonNullDoc = {};
  for (const [k, v] of Object.entries(doc)) {
    if (v !== null && v !== undefined) nonNullDoc[k] = v;
  }
  checkAllowedKeys(nonNullDoc, ['rationale', 'source_frame_evidence', 'task_criteria'], 'task_criteria_revision');
  if (typeof nonNullDoc.rationale !== 'string' || !nonNullDoc.rationale.trim().length) {
    throw new Error('task_criteria_revision.rationale must be a non-empty string explaining the objective framing discrepancy');
  }
  const sfe = nonNullDoc.source_frame_evidence;
  let cleanSfe;
  if (typeof sfe === 'string') {
    if (!sfe.trim().length) throw new Error('task_criteria_revision.source_frame_evidence must be non-empty');
    cleanSfe = sfe.trim();
  } else if (Array.isArray(sfe) && sfe.length > 0) {
    cleanSfe = sfe.map((evItem, evI) => {
      if (typeof evItem === 'string') {
        if (!evItem.trim().length) throw new Error(`task_criteria_revision.source_frame_evidence[${evI}] must not be empty`);
        return evItem.trim();
      }
      if (isIntFrame(evItem)) return evItem;
      if (evItem && typeof evItem === 'object' && !Array.isArray(evItem) && Object.keys(evItem).length > 0) {
        assertFiniteJsonTree(evItem, `task_criteria_revision.source_frame_evidence[${evI}]`);
        return evItem;
      }
      throw new Error(`task_criteria_revision.source_frame_evidence[${evI}] must be a non-empty string, non-negative int, or non-empty object`);
    });
  } else {
    throw new Error('task_criteria_revision.source_frame_evidence must be a non-empty string or non-empty list');
  }
  if (nonNullDoc.task_criteria === undefined) {
    throw new Error('task_criteria_revision.task_criteria is required');
  }
  const cleanCriteria = normalizeAndValidateTaskCriteria(nonNullDoc.task_criteria);
  return {
    rationale: nonNullDoc.rationale.trim(),
    source_frame_evidence: cleanSfe,
    task_criteria: cleanCriteria,
  };
}

export function normalizeCommitObjectStageInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('commit_object_stage requires an object input');
  }
  const normalized = { ...input };
  if (input.task_criteria !== undefined && input.task_criteria !== null) {
    normalized.task_criteria = normalizeAndValidateTaskCriteria(input.task_criteria);
  } else {
    delete normalized.task_criteria;
  }
  return normalized;
}

export function normalizeSubmitPass1Input(input) {
  const receipt = input?.preview ?? input?.grounding_receipt;
  if (!receipt || typeof receipt !== 'object' || typeof receipt.path !== 'string' || typeof receipt.sha256 !== 'string') {
    throw new Error('submit_pass1 requires grounding_receipt (or preview) with {path, sha256}');
  }
  if (input?.task_criteria !== undefined && input?.task_criteria !== null) {
    throw new Error(
      "submit_pass1 does not accept task_criteria: Stage 2's frozen TASK_CRITERIA.json is published automatically unchanged. " +
      'Omit task_criteria, or provide optional task_criteria_revision:{rationale, source_frame_evidence, task_criteria} ONLY if Stage 3 discovered an objective framing error.',
    );
  }
  const normalized = {
    state_ref: input.state_ref,
    semantic_sha256: input.semantic_sha256,
    preview: receipt,
    review_token: input.review_token,
  };
  if (input.task_criteria_revision !== undefined && input.task_criteria_revision !== null) {
    normalized.task_criteria_revision = normalizeAndValidateTaskCriteriaRevision(input.task_criteria_revision);
  }
  if (input.strategy_handoff !== undefined && input.strategy_handoff !== null) {
    if (typeof input.strategy_handoff !== 'object' || Array.isArray(input.strategy_handoff)) {
      throw new Error('submit_pass1.strategy_handoff must be an object');
    }
    const allowedKeys = [
      'schema',
      'advisory_only',
      'binding',
      'must_verify_with_native_replay',
      'must_preserve_demo_effects',
      'preferred_target_hand_hypotheses',
      'refutation_native_evidence',
    ];
    checkAllowedKeys(input.strategy_handoff, allowedKeys, 'submit_pass1.strategy_handoff');
    const cleanList = (key) => {
      const raw = input.strategy_handoff[key];
      if (raw === undefined || raw === null) return [];
      if (!Array.isArray(raw)) {
        throw new Error(`submit_pass1.strategy_handoff.${key} must be an array of strings`);
      }
      const out = [];
      for (const item of raw) {
        if (typeof item !== 'string') {
          throw new Error(`submit_pass1.strategy_handoff.${key} entries must be strings`);
        }
        const trimmed = item.trim();
        if (trimmed && !out.includes(trimmed)) out.push(trimmed);
      }
      return out.slice(0, 8);
    };
    const effects = cleanList('must_preserve_demo_effects');
    const hypotheses = cleanList('preferred_target_hand_hypotheses');
    const refutations = cleanList('refutation_native_evidence');
    if (effects.length || hypotheses.length || refutations.length) {
      normalized.strategy_handoff = {
        schema: 'pass1.cross_morphology_strategy_handoff.v1',
        advisory_only: true,
        binding: false,
        must_verify_with_native_replay: true,
        must_preserve_demo_effects: effects,
        preferred_target_hand_hypotheses: hypotheses,
        refutation_native_evidence: refutations,
      };
    }
  }
  return normalized;
}

function parseJsonObjectField(value, fieldName) {
  let obj = value;
  if (typeof obj === 'string') {
    try {
      obj = JSON.parse(obj);
    } catch (err) {
      throw new Error(`${fieldName}: invalid JSON object string (${err.message})`);
    }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
    throw new Error(`${fieldName}: expected a JSON object or JSON object string`);
  }
  assertFiniteJsonTree(obj, fieldName);
  return obj;
}

function stripNullishKeys(obj) {
  const out = {};
  for (const [k, v] of Object.entries(obj || {})) {
    if (v !== null && v !== undefined) out[k] = v;
  }
  return out;
}

function normalizePass1SkillOutcomeCases(rawCases, ctxPrefix) {
  if (!Array.isArray(rawCases)) {
    throw new Error(`${ctxPrefix}: outcome_cases must be an array`);
  }
  return rawCases.map((raw, idx) => {
    const cctx = `${ctxPrefix}[${idx}]`;
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new Error(`${cctx}: expected an outcome case object`);
    }
    const clean = stripNullishKeys(raw);
    if (clean.binding_used !== undefined) {
      clean.binding_used = parseJsonObjectField(clean.binding_used, `${cctx}.binding_used`);
    }
    return clean;
  });
}

export function normalizePass1SkillSearchInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return {};
  }
  return stripNullishKeys(input);
}

export function normalizePass1SkillRecordInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('pass1_skill_record requires an object input');
  }
  const clean = stripNullishKeys(input);
  if (clean.binding_schema === undefined) {
    throw new Error('pass1_skill_record: binding_schema is required');
  }
  clean.binding_schema = parseJsonObjectField(clean.binding_schema, 'pass1_skill_record.binding_schema');
  if (!Object.keys(clean.binding_schema).length) {
    throw new Error('pass1_skill_record.binding_schema must be a non-empty JSON object');
  }
  if (clean.outcome_cases !== undefined) {
    clean.outcome_cases = normalizePass1SkillOutcomeCases(clean.outcome_cases, 'pass1_skill_record.outcome_cases');
  }
  return clean;
}

export function normalizePass1SkillVerdictInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('pass1_skill_verdict requires an object input');
  }
  const clean = stripNullishKeys(input);
  if (typeof clean.skill_id !== 'string' || !clean.skill_id.trim()) {
    throw new Error('pass1_skill_verdict: skill_id must be a non-empty string');
  }
  clean.skill_id = clean.skill_id.trim();
  clean.outcome_cases = normalizePass1SkillOutcomeCases(clean.outcome_cases, 'pass1_skill_verdict.outcome_cases');
  if (!clean.outcome_cases.length) {
    throw new Error('pass1_skill_verdict.outcome_cases must contain at least one outcome case');
  }
  return clean;
}

export function normalizeExportWindowDraftInput(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new Error('export_window_draft requires an object input');
  }
  const clean = stripNullishKeys(input);
  checkAllowedKeys(clean, ['summary', 'state_ref', 'run_local_rollout', 'allow_partial'], 'export_window_draft');
  if (typeof clean.summary !== 'string' || !clean.summary.trim().length) {
    throw new Error('export_window_draft: summary must be a non-empty string');
  }
  const normalized = {
    summary: clean.summary.trim(),
    run_local_rollout: true,
  };
  if (clean.state_ref !== undefined) {
    if (typeof clean.state_ref !== 'string' || !/^[a-f0-9]{64}$/.test(clean.state_ref)) {
      throw new Error('export_window_draft: state_ref must be a 64-char SHA-256 hex digest');
    }
    normalized.state_ref = clean.state_ref;
  }
  if (clean.run_local_rollout !== undefined) {
    if (typeof clean.run_local_rollout !== 'boolean') {
      throw new Error('export_window_draft: run_local_rollout must be a boolean');
    }
    normalized.run_local_rollout = clean.run_local_rollout;
  }
  if (clean.allow_partial !== undefined) {
    if (typeof clean.allow_partial !== 'boolean') {
      throw new Error('export_window_draft: allow_partial must be a boolean');
    }
    normalized.allow_partial = clean.allow_partial;
  }
  return normalized;
}

export function parseStage3WindowArg(raw) {
  if (raw === undefined || raw === null) return null;
  let obj;
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) return null;
    if (trimmed.startsWith('{')) {
      try {
        obj = JSON.parse(trimmed);
      } catch (err) {
        throw new Error(`Invalid --stage3-window JSON: ${err.message}`);
      }
    } else {
      const m = /^(\d+)\s*:\s*(\d+)$/.exec(trimmed);
      if (!m) {
        throw new Error(`Invalid --stage3-window ${JSON.stringify(raw)}; expected "start:end" or a JSON object`);
      }
      obj = { start_frame: Number(m[1]), end_frame: Number(m[2]) };
    }
  } else if (typeof raw === 'object' && !Array.isArray(raw)) {
    obj = raw;
  } else {
    throw new Error('--stage3-window must be a "start:end" string or JSON object');
  }

  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
    throw new Error('--stage3-window JSON must decode to an object');
  }
  if (!isIntFrame(obj.start_frame) || !isIntFrame(obj.end_frame) || obj.start_frame > obj.end_frame) {
    throw new Error('--stage3-window requires non-negative integer start_frame <= end_frame');
  }
  const startFrame = obj.start_frame;
  const endFrame = obj.end_frame;
  const coreStart = obj.core_start_frame === undefined || obj.core_start_frame === null ? startFrame : obj.core_start_frame;
  const coreEnd = obj.core_end_frame === undefined || obj.core_end_frame === null ? endFrame : obj.core_end_frame;
  if (!isIntFrame(coreStart) || !isIntFrame(coreEnd) || !(startFrame <= coreStart && coreStart <= coreEnd && coreEnd <= endFrame)) {
    throw new Error('--stage3-window core_start_frame..core_end_frame must lie inside [start_frame, end_frame]');
  }
  const winIdx = obj.window_index === undefined || obj.window_index === null ? 0 : obj.window_index;
  if (!isIntFrame(winIdx)) {
    throw new Error('--stage3-window window_index must be a non-negative integer');
  }
  const parseOptRange = (val, name) => {
    if (val === undefined || val === null) return null;
    if (!isFrameRange(val)) {
      throw new Error(`--stage3-window ${name} must be [start_frame, end_frame] or null`);
    }
    return [val[0], val[1]];
  };
  const entryLoad = obj.entry_hand_load === undefined || obj.entry_hand_load === null ? {} : obj.entry_hand_load;
  const exitLoad = obj.exit_hand_load === undefined || obj.exit_hand_load === null ? {} : obj.exit_hand_load;
  if (typeof entryLoad !== 'object' || Array.isArray(entryLoad)) {
    throw new Error('--stage3-window entry_hand_load must be an object');
  }
  if (typeof exitLoad !== 'object' || Array.isArray(exitLoad)) {
    throw new Error('--stage3-window exit_hand_load must be an object');
  }
  const out = {
    start_frame: startFrame,
    end_frame: endFrame,
    core_start_frame: coreStart,
    core_end_frame: coreEnd,
    window_index: winIdx,
    overlap_with_prev_frames: parseOptRange(obj.overlap_with_prev_frames, 'overlap_with_prev_frames'),
    overlap_with_next_frames: parseOptRange(obj.overlap_with_next_frames, 'overlap_with_next_frames'),
    entry_hand_load: entryLoad,
    exit_hand_load: exitLoad,
  };
  for (const k of [
    'window_mode', 'window_s', 'core_window_s',
    'window_id', 'start_time_s', 'end_time_s', 'core_start_time_s', 'core_end_time_s',
    'cutpoint_reason', 'in_grasp_cutpoint_entry', 'in_grasp_cutpoint_exit',
  ]) {
    if (obj[k] !== undefined && obj[k] !== null) {
      out[k] = obj[k];
    }
  }
  assertFiniteJsonTree(out, '--stage3-window');
  return out;
}
