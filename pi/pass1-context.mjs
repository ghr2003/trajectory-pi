/** Structured Pass-1 working memory and epoch-checkpoint context reducer (Prefix KV Cache friendly). */
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { estimateTokens } from '@earendil-works/pi-coding-agent';
import { canonical } from './domain.mjs';
import { messageGroups } from './context.mjs';

export const MAX_TOOL_TEXT_BYTES = 73728;
export const MIN_EPOCH_FOLD_SAVED_TOKENS = 20000;

export const PASS1_CONTEXT_DEFAULTS = Object.freeze({
  softWatermarkTokens: 170000,
  effectiveInputLimitTokens: 225000,
  keepRecentTokens: 60000,
  minRecentImages: 8,
  foldTargetRatio: 0.70,
  minFoldSavedTokens: MIN_EPOCH_FOLD_SAVED_TOKENS,
});

export function estimatePass1MessageTokens(message) {
  if (!message || typeof message !== 'object') return 0;
  if (Array.isArray(message.content)) {
    let total = 0;
    const nonImageBlocks = [];
    for (const block of message.content) {
      if (block && block.type === 'image') {
        const b64Bytes = Buffer.byteLength(typeof block.data === 'string' ? block.data : '', 'utf8');
        total += Math.min(2000, Math.max(250, Math.ceil(b64Bytes * 0.0085)));
      } else {
        nonImageBlocks.push(block);
      }
    }
    if (nonImageBlocks.length) {
      try {
        total += Math.ceil(estimateTokens({ ...message, content: nonImageBlocks }) * 1.05);
      } catch {
        total += Math.ceil(Buffer.byteLength(JSON.stringify(nonImageBlocks), 'utf8') / 3.8);
      }
    }
    return total;
  }
  try {
    return Math.ceil(estimateTokens(message) * 1.05);
  } catch {
    return Math.ceil(Buffer.byteLength(JSON.stringify(message), 'utf8') / 3.8);
  }
}

const WORKING_SCHEMA = 'pass1.working_memory.v1';
const WORKING_CUSTOM_TYPE = 'pass1_working_memory';

const readJSON = (path, fallback) => (existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : fallback);
const atomicWrite = (path, value) => {
  const tmp = `${path}.${process.pid}.tmp`;
  writeFileSync(tmp, canonical(value) + '\n', { mode: 0o600 });
  renameSync(tmp, path);
};

function compactStage3BaselineTriageForGuard(triage) {
  if (!triage || typeof triage !== 'object') return null;
  const out = {
    schema: triage.schema ?? 'stage3_baseline_triage.v1',
    status: triage.status ?? 'ok',
    baseline_state_ref: triage.baseline_state_ref ?? null,
    init_source: triage.init_source ?? 'reference_pose_fallback',
    region_binding_status: triage.region_binding_status,
    probe_coverage: triage.probe_coverage ?? null,
    flagged_issues: Array.isArray(triage.flagged_issues) ? triage.flagged_issues.slice(0, 6) : [],
    triage_cache_path: triage.triage_cache_path ?? null,
    truncated_for_guardrail: true,
  };
  if (triage.hand_regions_error) out.hand_regions_error = triage.hand_regions_error;
  if (Array.isArray(triage.tight_neighbor_clearances) && triage.tight_neighbor_clearances.length) {
    out.tight_neighbor_clearances = triage.tight_neighbor_clearances.slice(0, 4);
  }
  return out;
}

function compactTaskCriteriaForGuard(tc) {
  if (!tc || typeof tc !== 'object') return tc;
  const out = {};
  for (const key of ['schema', 'path', 'sha256', 'stage2_task_criteria_sha256', 'criteria_count']) {
    if (Object.hasOwn(tc, key) && tc[key] !== undefined) out[key] = tc[key];
  }
  if (Array.isArray(tc.reviewed_rgb_frames)) {
    out.reviewed_rgb_frames = tc.reviewed_rgb_frames.slice(0, 16);
  }
  if (Array.isArray(tc.criteria)) {
    out.criteria_count = tc.criteria.length;
    out.criterion_ids = tc.criteria
      .slice(0, 12)
      .map(c => (c && typeof c === 'object' ? c.criterion_id : null))
      .filter(Boolean);
    out.truncated_for_guardrail = true;
  }
  return Object.keys(out).length ? out : tc;
}

function compactTaskCriteriaRevisionForGuard(rev) {
  if (!rev || typeof rev !== 'object') return rev;
  const out = {};
  for (const key of ['schema', 'path', 'sha256', 'stage2_task_criteria_sha256', 'criteria_count']) {
    if (Object.hasOwn(rev, key) && rev[key] !== undefined) out[key] = rev[key];
  }
  if (typeof rev.rationale === 'string') {
    out.rationale = rev.rationale.length > 240 ? `${rev.rationale.slice(0, 237)}...` : rev.rationale;
  }
  if (rev.source_frame_evidence !== undefined) {
    out.source_frame_evidence = Array.isArray(rev.source_frame_evidence)
      ? rev.source_frame_evidence.slice(0, 8)
      : rev.source_frame_evidence;
  }
  if (rev.task_criteria && typeof rev.task_criteria === 'object') {
    out.task_criteria = compactTaskCriteriaForGuard(rev.task_criteria);
  }
  return Object.keys(out).length ? out : rev;
}

function compactScalarOrObjectForGuard(val, maxFieldBytes = 1024) {
  if (val === undefined || val === null) return val;
  const raw = JSON.stringify(val);
  if (Buffer.byteLength(raw, 'utf8') <= maxFieldBytes) return val;
  if (typeof val === 'object' && !Array.isArray(val)) {
    const slim = {};
    for (const [k, v] of Object.entries(val)) {
      if (v === null || typeof v === 'boolean' || typeof v === 'number') {
        slim[k] = v;
      } else if (typeof v === 'string') {
        slim[k] = v.length > 160 ? `${v.slice(0, 157)}...` : v;
      } else if (Array.isArray(v)) {
        slim[`${k}_count`] = v.length;
      }
      if (Buffer.byteLength(JSON.stringify(slim), 'utf8') > maxFieldBytes - 128) break;
    }
    slim.truncated_for_guardrail = true;
    return slim;
  }
  return { truncated_for_guardrail: true };
}

function compactPrivilegedAssistanceForGuard(pas) {
  if (!pas || typeof pas !== 'object') return pas;
  const slim = {};
  for (const [ent, erow] of Object.entries(pas)) {
    if (!erow || typeof erow !== 'object') continue;
    const c = {};
    for (const k of ['p90_force_n', 'peak_force_n', 'peak_force_weight_ratio', 'peak_torque_nm', 'p90_torque_nm']) {
      if (Object.hasOwn(erow, k) && erow[k] !== undefined) c[k] = erow[k];
    }
    slim[ent] = c;
  }
  return slim;
}

function compactRehearsalForGuard(rehearsal, { minimal = false } = {}) {
  if (!rehearsal || typeof rehearsal !== 'object') return rehearsal;
  const keepKeys = minimal
    ? [
        'passed', 'failures', 'failure_causal_timeline', 'load_vs_touch_summary',
        'probe_coverage', 'unaided_rollout_diagnostic', 'liftoff_feasibility', 'supported_contact_feasibility',
        'release_stability_feasibility', 'privileged_assistance_summary', 'handoff_risk_flags',
        'max_penetration_m', 'penetration_by_stage_m',
        'evidence_binding', 'health',
      ]
    : [
        'passed', 'failures', 'failure_causal_timeline', 'load_vs_touch_summary',
        'probe_coverage', 'unaided_rollout_diagnostic', 'liftoff_feasibility', 'supported_contact_feasibility',
        'release_stability_feasibility', 'privileged_assistance_summary', 'handoff_risk_flags',
        'hand_tracking', 'object_tracking', 'max_penetration_m', 'penetration_by_stage_m',
        'penetration_limits_m', 'warmup_penetration_limits_m', 'measured_native_samples',
        'evidence_binding', 'health',
      ];
  const out = {};
  for (const key of keepKeys) {
    if (Object.hasOwn(rehearsal, key) && rehearsal[key] !== undefined) {
      out[key] = rehearsal[key];
    }
  }
  if (minimal && rehearsal.hand_tracking && typeof rehearsal.hand_tracking === 'object') {
    const ht = rehearsal.hand_tracking;
    out.hand_tracking = {
      ...(ht.wrist_error_peak_m !== undefined ? { wrist_error_peak_m: ht.wrist_error_peak_m } : {}),
      ...(ht.joint_error_peak_rad !== undefined ? { joint_error_peak_rad: ht.joint_error_peak_rad } : {}),
      ...(Array.isArray(ht.dynamic_env_contacts) ? { dynamic_env_contacts: ht.dynamic_env_contacts.slice(0, 4) } : {}),
    };
  }
  if (!minimal && rehearsal.phase_interactions && typeof rehearsal.phase_interactions === 'object') {
    const { entities: _omitted, ...piRest } = rehearsal.phase_interactions;
    out.phase_interactions = {
      ...piRest,
      ...(_omitted !== undefined ? { entities_omitted_see_load_vs_touch_summary: true } : {}),
    };
  }
  return out;
}

/** Hard local guardrail on a single tool text payload; full authoritative receipts stay on disk. */
export function guardToolTextSummary(summary, maxBytes = MAX_TOOL_TEXT_BYTES) {
  const serialized = JSON.stringify(summary);
  const bytes = Buffer.byteLength(serialized, 'utf8');
  if (bytes <= maxBytes) {
    return { text: serialized, truncated: false, originalBytes: bytes };
  }

  // Tier 1: strip per-frame geometry.rows and geometry.pair_extrema first while preserving
  // proposal, initial_calibration, penetration_sweep, meshes, kinematics, rehearsal, and receipts intact.
  if (summary && typeof summary === 'object' && !Array.isArray(summary)) {
    const trimmed = { ...summary };
    const trimmedFields = [];
    if (trimmed.geometry && typeof trimmed.geometry === 'object') {
      const geom = { ...trimmed.geometry };
      if (Array.isArray(geom.rows)) {
        geom.rows_omitted_count = geom.rows.length;
        delete geom.rows;
        trimmedFields.push('geometry.rows');
      }
      if (Array.isArray(geom.pair_extrema)) {
        geom.pair_extrema_omitted_count = geom.pair_extrema.length;
        delete geom.pair_extrema;
        trimmedFields.push('geometry.pair_extrema');
      }
      trimmed.geometry = geom;
    }
    if (trimmedFields.length) {
      trimmed.truncated_oversized_tool_text = true;
      trimmed.trimmed_fields = trimmedFields;
      trimmed.original_text_bytes = bytes;
      trimmed.max_tool_text_bytes = maxBytes;
      const tier1Text = JSON.stringify(trimmed);
      if (Buffer.byteLength(tier1Text, 'utf8') <= maxBytes) {
        return { text: tier1Text, truncated: true, originalBytes: bytes };
      }
    }

    // Tier 1.5: also drop verbose mesh component breakdowns, echoed full spec, or redundant
    // rehearsal.phase_interactions.entities (summarized by load_vs_touch_summary) while keeping
    // proposal, rehearsal diagnostics, and gates intact.
    const tier15 = { ...trimmed };
    const tier15Fields = [...trimmedFields];
    if (tier15.rehearsal && typeof tier15.rehearsal === 'object' && tier15.rehearsal.phase_interactions?.entities !== undefined) {
      tier15.rehearsal = compactRehearsalForGuard(tier15.rehearsal, { minimal: false });
      tier15Fields.push('rehearsal.phase_interactions.entities');
    }
    if (tier15.geometry && typeof tier15.geometry === 'object' && tier15.geometry.meshes && typeof tier15.geometry.meshes === 'object') {
      const compactMeshes = {};
      for (const [name, info] of Object.entries(tier15.geometry.meshes)) {
        if (info && typeof info === 'object') {
          const { components_detail: _omitted, ...rest } = info;
          compactMeshes[name] = rest;
        } else {
          compactMeshes[name] = info;
        }
      }
      tier15.geometry = { ...tier15.geometry, meshes: compactMeshes };
      tier15Fields.push('geometry.meshes.components_detail');
    }
    if (Object.hasOwn(tier15, 'scene_authoring_spec')) {
      delete tier15.scene_authoring_spec;
      tier15Fields.push('scene_authoring_spec');
    }
    if (tier15Fields.length) {
      tier15.truncated_oversized_tool_text = true;
      tier15.trimmed_fields = tier15Fields;
      tier15.original_text_bytes = bytes;
      tier15.max_tool_text_bytes = maxBytes;
      const tier15Text = JSON.stringify(tier15);
      if (Buffer.byteLength(tier15Text, 'utf8') <= maxBytes) {
        return { text: tier15Text, truncated: true, originalBytes: bytes };
      }
    }
  }

  // Tier 2: minimal fallback guardrail while preserving decision-first failure/delta facts, rehearsal diagnostics, proposal, kinematics, and gates if they fit.
  const safeKeys = [
    'status', 'hard_gate_passed', 'reason', 'error', 'error_type',
    'state_ref', 'prev_state_ref', 'base_state_ref', 'source_state_ref', 'semantic_sha256', 'spec_path', 'spec_summary',
    'early_stop_event', 'first_independent_failure', 'measured_failures', 'unmeasured_after_early_stop',
    'failure_summary', 'handoff_risk_flags', 'delta_vs_previous', 'persisted_evidence_refs',
    'review_token', 'review_frames',
    'grounding_receipt', 'geometry_receipt', 'review_receipt', 'receipt',
    'compiled_model', 'preview_cache_hit', 'preview_wall_s', 'timing_s',
    'trajectory_request', 'run_status', 'image_receipts', 'proposal', 'kinematics',
    'hand_contact_dashboard', 'window_diagnosis', 'candidate_ref', 'applied_candidate_refs', 'applied_candidate_ref',
    'candidate_label', 'candidates', 'candidate_refs', 'candidate_count', 'comparison_table',
    'rollout_comparison', 'rollout_physics',
    'independent_same_base', 'semantic_spec_inherited', 'stage2_gates', 'tight_neighbor_clearances',
    'encoding_deviation', 'video_fidelity', 'load_vs_touch_summary', 'modified_scope', 'scope_violations', 'scope_violation_hint',
    'first_passing_state_ref', 'first_passing_recorded', 'comparison_vs_first_passing',
    'stage3_baseline_triage', 'probe_coverage', 'task_criteria', 'task_criteria_revision', 'evidence_binding', 'health',
    'implicit_replace_warning', 'auto_added_review_frames',
    'operations_summary', 'mesh_edits_summary', 'object_edits_summary', 'semantic_spec_summary', 'hand_edits_summary',
    'delta_vs_base', 'delta_vs_prev', 'clamped_joint_count', 'reverted',
  ];
  const guarded = {
    status: summary?.status ?? 'ok',
    truncated_oversized_tool_text: true,
    original_text_bytes: bytes,
    max_tool_text_bytes: maxBytes,
    warning: `Tool text summary (${bytes} bytes) exceeded the local guardrail (${maxBytes} bytes). Read scoped frames/views or inspect the persisted receipt on disk.`,
  };
  for (const key of safeKeys) {
    if (summary && Object.hasOwn(summary, key) && summary[key] !== undefined) {
      guarded[key] = summary[key];
    }
  }
  if (summary?.rehearsal && typeof summary.rehearsal === 'object') {
    guarded.rehearsal = compactRehearsalForGuard(summary.rehearsal, { minimal: false });
  }
  if (summary?.geometry && typeof summary.geometry === 'object') {
    const compactGeom = {
      ...(summary.geometry.initial_calibration !== undefined ? { initial_calibration: summary.geometry.initial_calibration } : {}),
      ...(summary.geometry.penetration_sweep !== undefined ? { penetration_sweep: summary.geometry.penetration_sweep } : {}),
    };
    const withGeom = { ...guarded, geometry: compactGeom };
    if (Buffer.byteLength(JSON.stringify(withGeom), 'utf8') <= maxBytes || !guarded.rehearsal) {
      guarded.geometry = compactGeom;
    } else {
      guarded.geometry_omitted_to_preserve_rehearsal = true;
    }
  }
  let text = JSON.stringify(guarded);
  if (Buffer.byteLength(text, 'utf8') > maxBytes) {
    const compactFallback = {
      status: guarded.status,
      truncated_oversized_tool_text: true,
      original_text_bytes: bytes,
      max_tool_text_bytes: maxBytes,
      warning: guarded.warning,
      state_ref: guarded.state_ref ?? null,
      ...(guarded.spec_path !== undefined ? { spec_path: guarded.spec_path } : {}),
      semantic_sha256: guarded.semantic_sha256,
      hard_gate_passed: guarded.hard_gate_passed,
      reason: guarded.reason,
      ...(guarded.early_stop_event !== undefined ? { early_stop_event: guarded.early_stop_event } : {}),
      ...(guarded.first_independent_failure !== undefined ? { first_independent_failure: guarded.first_independent_failure } : {}),
      ...(guarded.measured_failures !== undefined ? { measured_failures: guarded.measured_failures } : {}),
      ...(guarded.unmeasured_after_early_stop !== undefined ? { unmeasured_after_early_stop: guarded.unmeasured_after_early_stop } : {}),
      ...(guarded.failure_summary !== undefined ? { failure_summary: guarded.failure_summary } : {}),
      ...(guarded.rollout_comparison !== undefined ? { rollout_comparison: guarded.rollout_comparison } : {}),
      ...(guarded.handoff_risk_flags !== undefined ? { handoff_risk_flags: guarded.handoff_risk_flags } : {}),
      ...(guarded.delta_vs_previous !== undefined ? { delta_vs_previous: guarded.delta_vs_previous } : {}),
      ...(guarded.persisted_evidence_refs !== undefined ? { persisted_evidence_refs: guarded.persisted_evidence_refs } : {}),
      ...(guarded.scope_violation_hint !== undefined ? { scope_violation_hint: guarded.scope_violation_hint } : {}),
      review_token: guarded.review_token,
      review_frames: guarded.review_frames,
      geometry_receipt: guarded.geometry_receipt ?? null,
      grounding_receipt: guarded.grounding_receipt ?? null,
      ...(summary?.rehearsal && typeof summary.rehearsal === 'object'
        ? { rehearsal: compactRehearsalForGuard(summary.rehearsal, { minimal: true }) }
        : {}),
      ...(guarded.stage3_baseline_triage && typeof guarded.stage3_baseline_triage === 'object'
        ? { stage3_baseline_triage: compactStage3BaselineTriageForGuard(guarded.stage3_baseline_triage) }
        : {}),
      ...(guarded.first_passing_recorded !== undefined ? { first_passing_recorded: guarded.first_passing_recorded } : {}),
      ...(guarded.first_passing_state_ref !== undefined ? { first_passing_state_ref: guarded.first_passing_state_ref } : {}),
      ...(guarded.comparison_vs_first_passing !== undefined ? { comparison_vs_first_passing: guarded.comparison_vs_first_passing } : {}),
      ...(guarded.comparison_table !== undefined ? { comparison_table: guarded.comparison_table } : {}),
      ...(guarded.video_fidelity !== undefined ? { video_fidelity: guarded.video_fidelity } : {}),
      ...(guarded.proposal !== undefined ? { proposal: guarded.proposal } : {}),
      ...(guarded.task_criteria !== undefined ? { task_criteria: compactTaskCriteriaForGuard(guarded.task_criteria) } : {}),
      ...(guarded.task_criteria_revision !== undefined ? { task_criteria_revision: compactTaskCriteriaRevisionForGuard(guarded.task_criteria_revision) } : {}),
      ...(guarded.evidence_binding !== undefined ? { evidence_binding: compactScalarOrObjectForGuard(guarded.evidence_binding, 1024) } : {}),
      ...(guarded.health !== undefined ? { health: compactScalarOrObjectForGuard(guarded.health, 1024) } : {}),
    };
    text = JSON.stringify(compactFallback);
    if (Buffer.byteLength(text, 'utf8') > maxBytes) {
      delete compactFallback.video_fidelity;
      delete compactFallback.proposal;
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes && compactFallback.rehearsal) {
      const reh = compactFallback.rehearsal;
      compactFallback.rehearsal = {
        passed: reh.passed,
        ...(reh.privileged_assistance_summary !== undefined
          ? { privileged_assistance_summary: compactPrivilegedAssistanceForGuard(reh.privileged_assistance_summary) }
          : {}),
        ...(reh.handoff_risk_flags !== undefined ? { handoff_risk_flags: reh.handoff_risk_flags } : {}),
        ...(reh.probe_coverage !== undefined ? { probe_coverage: reh.probe_coverage } : {}),
        ...(Array.isArray(reh.failures) ? { failures: reh.failures.slice(0, 3) } : {}),
        truncated_for_guardrail: true,
      };
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes) {
      delete compactFallback.comparison_table;
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes && compactFallback.rehearsal) {
      const pasOnly = compactFallback.rehearsal.privileged_assistance_summary;
      if (pasOnly !== undefined) {
        compactFallback.rehearsal = {
          passed: compactFallback.rehearsal.passed,
          privileged_assistance_summary: pasOnly,
          truncated_for_guardrail: true,
        };
      } else {
        delete compactFallback.rehearsal;
      }
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes) {
      delete compactFallback.comparison_vs_first_passing;
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes) {
      delete compactFallback.rehearsal;
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes && compactFallback.stage3_baseline_triage) {
      compactFallback.stage3_baseline_triage = {
        baseline_state_ref: compactFallback.stage3_baseline_triage.baseline_state_ref ?? null,
        probe_coverage: compactFallback.stage3_baseline_triage.probe_coverage ?? null,
        top_flagged_issue: compactFallback.stage3_baseline_triage.flagged_issues?.[0] ?? null,
        triage_cache_path: compactFallback.stage3_baseline_triage.triage_cache_path ?? null,
        truncated_for_guardrail: true,
      };
      text = JSON.stringify(compactFallback);
    }
    if (Buffer.byteLength(text, 'utf8') > maxBytes) {
      if (compactFallback.failure_summary && typeof compactFallback.failure_summary === 'object') {
        compactFallback.failure_summary = {
          total_failures: compactFallback.failure_summary.total_failures ?? null,
          top_failing_frames: Array.isArray(compactFallback.failure_summary.top_failing_frames)
            ? compactFallback.failure_summary.top_failing_frames.slice(0, 3)
            : [],
          penetration_summary: compactFallback.failure_summary.penetration_summary ?? null,
          truncated_for_guardrail: true,
        };
      }
      if (compactFallback.task_criteria && typeof compactFallback.task_criteria === 'object') {
        compactFallback.task_criteria = {
          schema: compactFallback.task_criteria.schema ?? 'pass1.task_criteria.v1',
          path: compactFallback.task_criteria.path ?? null,
          sha256: compactFallback.task_criteria.sha256 ?? null,
          truncated_for_guardrail: true,
        };
      }
      if (compactFallback.task_criteria_revision && typeof compactFallback.task_criteria_revision === 'object') {
        compactFallback.task_criteria_revision = {
          schema: compactFallback.task_criteria_revision.schema ?? 'pass1.task_criteria.v1',
          path: compactFallback.task_criteria_revision.path ?? null,
          sha256: compactFallback.task_criteria_revision.sha256 ?? null,
          truncated_for_guardrail: true,
        };
      }
      if (compactFallback.health !== undefined) {
        compactFallback.health = compactScalarOrObjectForGuard(compactFallback.health, 256);
      }
      if (compactFallback.evidence_binding !== undefined) {
        compactFallback.evidence_binding = compactScalarOrObjectForGuard(compactFallback.evidence_binding, 256);
      }
      text = JSON.stringify(compactFallback);
    }
  }
  return { text, truncated: true, originalBytes: bytes };
}

export function formatToolResult(data, { maxTextBytes = MAX_TOOL_TEXT_BYTES } = {}) {
  const { images = [], ...summary } = data ?? {};
  const guarded = guardToolTextSummary(summary, maxTextBytes);
  const imageFrames = images.map(img => img?.frame).filter(f => Number.isInteger(f));
  const details = { ...summary, _image_frames: imageFrames, _text_truncated: guarded.truncated };
  return {
    content: [
      { type: 'text', text: guarded.text },
      ...images.flatMap(({ data: imgData, mimeType, ...index }) => [
        { type: 'text', text: JSON.stringify(index) },
        { type: 'image', data: imgData, mimeType },
      ]),
    ],
    details,
    isError: ['rejected', 'preview_failed', 'engineering_failed'].includes(summary.status),
  };
}

function summarizeGates(details) {
  const geom = details?.geometry;
  const kin = details?.kinematics ?? geom?.kinematics;
  const stage2Gates = details?.stage2_gates;
  const dashboard = details?.hand_contact_dashboard;
  if (!geom && !kin && !stage2Gates && !dashboard) return null;
  const cal = geom?.initial_calibration;
  const sweep = geom?.penetration_sweep;
  const gates = {};
  if (geom?.stage_scope === 'mesh' || (geom?.meshes && !cal && !stage2Gates)) {
    if (geom?.meshes && typeof geom.meshes === 'object') {
      const meshSummary = {};
      for (const [name, info] of Object.entries(geom.meshes)) {
        if (info && typeof info === 'object') {
          meshSummary[name] = {
            connected_components: info.connected_components ?? null,
            local_extents_m: info.local_extents_m ?? null,
          };
        }
      }
      if (Object.keys(meshSummary).length) gates.meshes = meshSummary;
    }
    if (geom?.object_settling_preview !== undefined) {
      gates.object_settling_preview = geom.object_settling_preview;
    }
  }
  if (stage2Gates && typeof stage2Gates === 'object') {
    gates.stage2_gates = stage2Gates;
  }
  if (cal && typeof cal === 'object') {
    gates.initial_calibration = {
      passed: Boolean(cal.passed),
      ...(cal.reason ? { reason: cal.reason } : {}),
      ...(cal.error ? { error: cal.error } : {}),
      ...(cal.geoms ? { geoms: cal.geoms } : {}),
      ...(cal.signed_gap_m !== undefined ? { signed_gap_m: cal.signed_gap_m } : {}),
      ...(cal.limit_m !== undefined ? { limit_m: cal.limit_m } : {}),
      ...(cal.final_max_penetration_m !== undefined ? { final_max_penetration_m: cal.final_max_penetration_m } : {}),
      ...(cal.object_settling_preview !== undefined ? { object_settling_preview: cal.object_settling_preview } : {}),
    };
  }
  if (sweep && typeof sweep === 'object') {
    const rawFailures = Array.isArray(sweep.failures) ? sweep.failures : [];
    gates.penetration_sweep = {
      passed: Boolean(sweep.passed),
      max_penetration_m: sweep.max_penetration_m ?? null,
      max_excess_m: sweep.max_excess_m ?? null,
      total_failure_pairs: sweep.total_failure_pairs ?? rawFailures.length,
      failures: rawFailures.slice(0, 15),
    };
  }
  if (kin && typeof kin === 'object') {
    const handFailures = {};
    for (const [side, row] of Object.entries(kin.hands ?? {})) {
      if (Array.isArray(row?.failures) && row.failures.length) {
        handFailures[side] = row.failures;
      }
    }
    gates.kinematics = {
      passed: Boolean(kin.passed),
      joint_position_failures: Array.isArray(kin.joint_position_failures) ? kin.joint_position_failures.slice(0, 10) : [],
      hand_failures: handFailures,
    };
  }
  if (dashboard && typeof dashboard === 'object') {
    gates.hand_contact_dashboard = dashboard;
  }
  return Object.keys(gates).length ? gates : null;
}

function summarizeRehearsalFailures(details) {
  const failures = [];
  const rehearsal = details?.rehearsal;
  if (Array.isArray(rehearsal?.failures)) {
    failures.push(...rehearsal.failures.slice(0, 12));
  }
  const sweepFailures = details?.geometry?.native_sweep?.failures;
  if (Array.isArray(sweepFailures)) {
    failures.push(...sweepFailures.slice(0, 8));
  }
  const cal = details?.geometry?.initial_calibration;
  if (cal && cal.passed === false) {
    failures.push({ stage: 'initial_calibration', error: cal.error ?? cal.reason, geoms: cal.geoms, signed_gap_m: cal.signed_gap_m });
  }
  if (!failures.length && details?.first_independent_failure && typeof details.first_independent_failure === 'object') {
    failures.push(details.first_independent_failure);
  }
  return failures;
}

export function emptyWorkingMemory(mode = 'authoring') {
  return {
    schema: WORKING_SCHEMA,
    mode,
    source_state_ref: null,
    committed_state_ref: null,
    committed_scene_authoring_spec: null,
    committed_gates: null,
    reviewed_rgb_frames: [],
    latest_rehearsal: null,
    epoch: 0,
    anchor_message_index: 0,
    active_epoch_card: null,
    archived_image_slots: {},
    archived_proposal_slots: {},
    archived_payload_slots: {},
    seen_compaction_count: 0,
    seen_compaction_fingerprint: null,
    usage_anchor_key: null,
    usage_archived_savings: 0,
  };
}

/** Update persistent Pass-1 working memory from a completed tool result without candidate contamination. */
export function reduceWorkingMemory(memory, toolName, details, isError) {
  if (!details || typeof details !== 'object') return false;
  let changed = false;

  if (toolName === 'rgb_frames' && !isError) {
    const incoming = Array.isArray(details._image_frames) ? details._image_frames : [];
    if (incoming.length) {
      const merged = Array.from(new Set([...(memory.reviewed_rgb_frames ?? []), ...incoming])).sort((a, b) => a - b);
      if (merged.length !== (memory.reviewed_rgb_frames ?? []).length) {
        memory.reviewed_rgb_frames = merged;
        changed = true;
      }
    }
    return changed;
  }

  if ((toolName === 'scene_overview' || toolName === 'stage_status') && !isError) {
    if (details.source_state_ref && memory.source_state_ref !== details.source_state_ref) {
      memory.source_state_ref = details.source_state_ref;
      changed = true;
    }
    if (Array.isArray(details.reviewed_rgb_frames) && details.reviewed_rgb_frames.length) {
      const merged = Array.from(new Set([...(memory.reviewed_rgb_frames ?? []), ...details.reviewed_rgb_frames])).sort((a, b) => a - b);
      if (merged.length !== (memory.reviewed_rgb_frames ?? []).length) {
        memory.reviewed_rgb_frames = merged;
        changed = true;
      }
    }
    if (details.state_ref && memory.committed_state_ref !== details.state_ref) {
      memory.committed_state_ref = details.state_ref;
      if (details.scene_authoring_spec) memory.committed_scene_authoring_spec = details.scene_authoring_spec;
      changed = true;
    } else if (details.scene_authoring_spec && !memory.committed_scene_authoring_spec) {
      memory.committed_scene_authoring_spec = details.scene_authoring_spec;
      changed = true;
    }
    return changed;
  }

  const commitWriteTools = new Set([
    'apply_authoring_spec',
    'apply_mesh_edits',
    'apply_object_and_semantic_spec',
    'apply_object_candidate',
    'apply_hand_edits',
    'revert_hand_state',
  ]);
  if (commitWriteTools.has(toolName) && !isError && details.status === 'ok') {
    if (details.state_ref) {
      memory.committed_state_ref = details.state_ref;
      changed = true;
    }
    if (details.scene_authoring_spec) {
      memory.committed_scene_authoring_spec = details.scene_authoring_spec;
      changed = true;
    } else if (
      details.mesh_edits || details.mesh_edits_summary ||
      details.object_edits || details.object_edits_summary ||
      details.semantic_spec || details.semantic_spec_summary ||
      details.hand_edits || details.hand_edits_summary ||
      details.spec_path
    ) {
      const prev = memory.committed_scene_authoring_spec ?? {
        schema: 'scene_authoring_spec.v1',
        mesh_edits: {},
        object_edits: {},
        hand_edits: {},
        semantic_spec: { entities: {} },
      };
      memory.committed_scene_authoring_spec = {
        ...prev,
        ...(details.spec_path ? { spec_path: details.spec_path } : {}),
        ...(details.mesh_edits
          ? { mesh_edits: details.mesh_edits }
          : (details.mesh_edits_summary ? { mesh_edits_summary: details.mesh_edits_summary } : {})),
        ...(details.object_edits
          ? { object_edits: details.object_edits }
          : (details.object_edits_summary ? { object_edits_summary: details.object_edits_summary } : {})),
        ...(details.semantic_spec
          ? { semantic_spec: details.semantic_spec }
          : (details.semantic_spec_summary ? { semantic_spec_summary: details.semantic_spec_summary } : {})),
        ...(details.hand_edits
          ? { hand_edits: details.hand_edits }
          : (details.hand_edits_summary ? { hand_edits_summary: details.hand_edits_summary } : {})),
      };
      changed = true;
    }
    const gates = summarizeGates(details);
    if (gates) {
      memory.committed_gates = gates;
      changed = true;
    }
    return changed;
  }

  const previewTools = new Set(['preview_scene', 'preview_mesh', 'preview_objects', 'preview_hands']);
  if (previewTools.has(toolName) && !isError && details.status === 'ok') {
    if (!memory.committed_state_ref && details.state_ref) {
      memory.committed_state_ref = details.state_ref;
      if (details.scene_authoring_spec) memory.committed_scene_authoring_spec = details.scene_authoring_spec;
      changed = true;
    }
    if (details.state_ref && details.state_ref === memory.committed_state_ref) {
      const gates = summarizeGates(details);
      if (gates) {
        memory.committed_gates = gates;
        changed = true;
      }
    }
    return changed;
  }

  // Proposal tools produce uncommitted candidates only; never overwrite committed_state_ref or committed spec/gates.
  if (PROPOSAL_TOOL_NAMES.has(toolName)) {
    return false;
  }

  if (toolName === 'rehearse_and_verify') {
    if (details.state_ref || details.semantic_sha256 || details.grounding_receipt) {
      memory.latest_rehearsal = {
        state_ref: details.state_ref ?? null,
        semantic_sha256: details.semantic_sha256 ?? null,
        hard_gate_passed: Boolean(details.hard_gate_passed),
        grounding_receipt: details.grounding_receipt ?? null,
        review_token: details.review_token ?? null,
        reason: details.reason ?? null,
        ...(details.early_stop_event !== undefined ? { early_stop_event: details.early_stop_event } : {}),
        first_independent_failure: details.first_independent_failure ?? null,
        ...(details.unmeasured_after_early_stop !== undefined ? { unmeasured_after_early_stop: details.unmeasured_after_early_stop } : {}),
        ...(details.handoff_risk_flags !== undefined ? { handoff_risk_flags: details.handoff_risk_flags } : {}),
        ...(details.first_passing_state_ref !== undefined ? { first_passing_state_ref: details.first_passing_state_ref } : {}),
        delta_vs_previous: details.delta_vs_previous ?? null,
        persisted_evidence_refs: details.persisted_evidence_refs ?? null,
        failures: summarizeRehearsalFailures(details),
      };
      changed = true;
    }
    return changed;
  }

  return changed;
}

export function buildWorkingMemoryCard(memory, memoryPath) {
  const snapshot = {
    schema: memory.schema,
    mode: memory.mode,
    epoch: memory.epoch,
    source_state_ref: memory.source_state_ref,
    committed_state_ref: memory.committed_state_ref,
    committed_scene_authoring_spec: memory.committed_scene_authoring_spec,
    committed_gates: memory.committed_gates,
    reviewed_rgb_frames: memory.reviewed_rgb_frames,
    latest_rehearsal: memory.latest_rehearsal,
  };
  return {
    role: 'custom',
    customType: WORKING_CUSTOM_TYPE,
    display: false,
    timestamp: 0,
    content:
      `Authoritative Pass-1 working memory checkpoint (epoch ${memory.epoch}, persisted at ${memoryPath}). ` +
      `Earlier exploratory turns were archived on disk to preserve context budget; committed_state_ref and committed_scene_authoring_spec below are exact.\n` +
      canonical(snapshot),
  };
}

function safeEstimateMessageTokens(message, estimator) {
  try {
    return estimator(message);
  } catch {
    return Math.ceil(Buffer.byteLength(JSON.stringify(message), 'utf8') / 4);
  }
}

function groupTokens(group, estimator) {
  return group.messages.reduce((sum, msg) => sum + safeEstimateMessageTokens(msg, estimator), 0);
}

function countMessageImages(message) {
  if (!Array.isArray(message?.content)) return 0;
  let count = 0;
  for (const block of message.content) {
    if (block?.type === 'image') count += 1;
  }
  return count;
}

function archiveMessageImages(message, maxToArchive = Infinity) {
  if (!Array.isArray(message?.content) || maxToArchive <= 0) return { message, archived: 0 };
  let archived = 0;
  let lastMeta = null;
  const nextContent = [];
  for (const block of message.content) {
    if (block?.type === 'text') {
      try {
        const parsed = JSON.parse(block.text);
        if (parsed && typeof parsed === 'object' && ('frame' in parsed || 'view' in parsed)) {
          lastMeta = parsed;
        }
      } catch {}
      nextContent.push(block);
    } else if (block?.type === 'image' && archived < maxToArchive) {
      archived += 1;
      const tool = message.toolName ?? 'tool';
      const frame = lastMeta?.frame ?? 'unknown';
      const view = lastMeta?.view ?? 'rgb';
      nextContent.push({ type: 'text', text: `[archived image: tool=${tool}, frame=${frame}, view=${view}]` });
    } else {
      nextContent.push(block);
    }
  }
  return archived ? { message: { ...message, content: nextContent }, archived } : { message, archived: 0 };
}

export const PROPOSAL_TOOL_NAMES = new Set([
  'propose_edit',
  'propose_object_clearance',
  'compare_object_local_candidates',
  'synthesize_hand_candidate_python',
]);

export const SLIMMABLE_STATE_TOOLS = new Set([
  'apply_mesh_edits',
  'apply_object_and_semantic_spec',
  'apply_object_candidate',
  'apply_hand_edits',
  'revert_hand_state',
  'apply_authoring_spec',
  'preview_mesh',
  'preview_objects',
  'preview_hands',
  'preview_scene',
  'stage_status',
  'scene_overview',
  ...PROPOSAL_TOOL_NAMES,
]);

const BULKY_EDIT_ARG_KEYS = ['hand_edits', 'object_edits', 'mesh_edits', 'semantic_spec', 'scene_authoring_spec'];
const BULKY_RESULT_KEYS = [
  'hand_edits',
  'object_edits',
  'mesh_edits',
  'semantic_spec',
  'scene_authoring_spec',
  'frozen_mesh_edits',
  'frozen_object_edits',
  'frozen_semantic_spec',
];

function summarizeBulkyArg(key, value) {
  if (!value || typeof value !== 'object') return `[archived ${key}]`;
  if (key === 'semantic_spec') {
    const ents = value.entities && typeof value.entities === 'object' ? Object.keys(value.entities) : [];
    return `[archived ${key}: entities=[${ents.join(',')}]]`;
  }
  if (key === 'scene_authoring_spec') {
    return '[archived scene_authoring_spec]';
  }
  const keys = Object.keys(value);
  const ops = keys.reduce((sum, k) => sum + (Array.isArray(value[k]) ? value[k].length : 0), 0);
  return `[archived ${key}: keys=[${keys.join(',')}], ops=${ops}]`;
}

function slimToolCallBlock(block) {
  if (!block || block.type !== 'toolCall' || !SLIMMABLE_STATE_TOOLS.has(block.name)) {
    return { block, archived: false };
  }
  const args = block.arguments;
  if (!args || typeof args !== 'object' || Array.isArray(args)) {
    return { block, archived: false };
  }
  const rawBytes = Buffer.byteLength(JSON.stringify(args), 'utf8');
  let changed = false;
  const nextArgs = { ...args };
  for (const key of BULKY_EDIT_ARG_KEYS) {
    if (!Object.hasOwn(nextArgs, key) || typeof nextArgs[key] !== 'object' || nextArgs[key] === null) continue;
    const fieldBytes = Buffer.byteLength(JSON.stringify(nextArgs[key]), 'utf8');
    if (fieldBytes > 256) {
      nextArgs[key] = summarizeBulkyArg(key, nextArgs[key]);
      changed = true;
    }
  }
  if (!changed) return { block, archived: false };
  const nextBytes = Buffer.byteLength(JSON.stringify(nextArgs), 'utf8');
  if (rawBytes - nextBytes < 120) return { block, archived: false };
  return { block: { ...block, arguments: nextArgs }, archived: true };
}

function slimGeometryPayload(geom) {
  if (!geom || typeof geom !== 'object' || Array.isArray(geom)) return geom;
  const slim = {};
  if (geom.stage_scope !== undefined) slim.stage_scope = geom.stage_scope;
  if (geom.initial_calibration && typeof geom.initial_calibration === 'object') {
    slim.initial_calibration = {
      passed: Boolean(geom.initial_calibration.passed),
      ...(geom.initial_calibration.reason ? { reason: geom.initial_calibration.reason } : {}),
      ...(geom.initial_calibration.error ? { error: geom.initial_calibration.error } : {}),
    };
  }
  if (geom.penetration_sweep && typeof geom.penetration_sweep === 'object') {
    const sw = geom.penetration_sweep;
    slim.penetration_sweep = {
      passed: Boolean(sw.passed),
      ...(sw.max_penetration_m !== undefined ? { max_penetration_m: sw.max_penetration_m } : {}),
      ...(sw.max_excess_m !== undefined ? { max_excess_m: sw.max_excess_m } : {}),
      ...(sw.total_failure_pairs !== undefined ? { total_failure_pairs: sw.total_failure_pairs } : {}),
      ...(sw.total_part_failures !== undefined ? { total_part_failures: sw.total_part_failures } : {}),
    };
  }
  for (const gateKey of ['object_settling_preview', 'stationary_phase_drift', 'grasped_object_kinematics', 'passive_support_settling']) {
    if (geom[gateKey] && typeof geom[gateKey] === 'object') {
      slim[gateKey] = { passed: Boolean(geom[gateKey].passed) };
    }
  }
  if (geom.video_deviation !== undefined) slim.video_deviation = geom.video_deviation;
  if (geom.near_field_interactions !== undefined) slim.near_field_interactions = geom.near_field_interactions;
  return slim;
}

function slimHistoricalToolResult(message) {
  if (message?.role !== 'toolResult' || !SLIMMABLE_STATE_TOOLS.has(message.toolName) || !Array.isArray(message.content)) {
    return { message, archived: false };
  }
  const textIdx = message.content.findIndex(b => b?.type === 'text' && typeof b.text === 'string');
  if (textIdx < 0) return { message, archived: false };
  const rawText = message.content[textIdx].text;
  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return { message, archived: false };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { message, archived: false };
  }

  const next = { ...parsed };
  let mutated = false;

  if (PROPOSAL_TOOL_NAMES.has(message.toolName) && next.proposal && typeof next.proposal === 'object') {
    const prop = next.proposal;
    const hasEdits = Array.isArray(prop.edits) && prop.edits.length > 0;
    const hasOps = Array.isArray(prop.operations) && prop.operations.length > 0;
    const hasResolvedHandEdits = Boolean(prop.resolved_hand_edits && typeof prop.resolved_hand_edits === 'object');
    if (hasEdits || hasOps || hasResolvedHandEdits) {
      const opCount = hasOps
        ? prop.operations.length
        : hasEdits
          ? prop.edits.reduce((sum, item) => sum + (Array.isArray(item?.operations) ? item.operations.length : 0), 0)
          : Object.values(prop.resolved_hand_edits).reduce((sum, list) => sum + (Array.isArray(list) ? list.length : 0), 0);
      const placeholder = `[archived proposal edits: tool=${message.toolName}, groups=${hasEdits ? prop.edits.length : 0}, ops=${opCount}; measurements retained]`;
      const nextProposal = { ...prop };
      if (hasEdits) nextProposal.edits = placeholder;
      if (hasOps) nextProposal.operations = placeholder;
      if (hasResolvedHandEdits) nextProposal.resolved_hand_edits = placeholder;
      next.proposal = nextProposal;
      mutated = true;
    }
  }

  for (const key of BULKY_RESULT_KEYS) {
    if (!Object.hasOwn(next, key) || typeof next[key] !== 'object' || next[key] === null) continue;
    const fieldBytes = Buffer.byteLength(JSON.stringify(next[key]), 'utf8');
    if (fieldBytes > 256) {
      next[key] = summarizeBulkyArg(key, next[key]);
      mutated = true;
    }
  }

  if (next.geometry && typeof next.geometry === 'object') {
    const beforeGeom = JSON.stringify(next.geometry);
    const slimmedGeom = slimGeometryPayload(next.geometry);
    if (Buffer.byteLength(beforeGeom, 'utf8') - Buffer.byteLength(JSON.stringify(slimmedGeom), 'utf8') >= 120) {
      next.geometry = slimmedGeom;
      mutated = true;
    }
  }

  if (next.kinematics && typeof next.kinematics === 'object' && !Array.isArray(next.kinematics)) {
    const beforeKin = JSON.stringify(next.kinematics);
    if (Buffer.byteLength(beforeKin, 'utf8') > 300) {
      const failureCounts = {};
      for (const [side, row] of Object.entries(next.kinematics.hands ?? {})) {
        failureCounts[side] = Array.isArray(row?.failures) ? row.failures.length : 0;
      }
      next.kinematics = {
        passed: Boolean(next.kinematics.passed),
        hand_failure_counts: failureCounts,
      };
      mutated = true;
    }
  }

  if (!mutated) return { message, archived: false };
  const nextText = JSON.stringify(next);
  if (Buffer.byteLength(rawText, 'utf8') - Buffer.byteLength(nextText, 'utf8') < 120) {
    return { message, archived: false };
  }
  const nextContent = message.content.slice();
  nextContent[textIdx] = { ...message.content[textIdx], text: nextText };
  return { message: { ...message, content: nextContent }, archived: true };
}

function applyArchivedPayloadSlots(messages, payloadSlots, legacyProposalSlots = null) {
  const hasPayload = Boolean(payloadSlots && typeof payloadSlots === 'object' && Object.keys(payloadSlots).length);
  const hasLegacy = Boolean(legacyProposalSlots && typeof legacyProposalSlots === 'object' && Object.keys(legacyProposalSlots).length);
  if (!hasPayload && !hasLegacy) return messages;
  return messages.map(msg => {
    if (msg?.role === 'assistant' && Array.isArray(msg.content) && hasPayload) {
      let changed = false;
      const nextContent = msg.content.map(block => {
        if (block?.type === 'toolCall' && block.id && payloadSlots[block.id]) {
          const res = slimToolCallBlock(block);
          if (res.archived) {
            changed = true;
            return res.block;
          }
        }
        return block;
      });
      return changed ? { ...msg, content: nextContent } : msg;
    }
    if (msg?.role === 'toolResult' && msg.toolCallId) {
      if ((hasPayload && payloadSlots[msg.toolCallId]) || (hasLegacy && legacyProposalSlots[msg.toolCallId])) {
        return slimHistoricalToolResult(msg).message;
      }
    }
    return msg;
  });
}

function applyArchivedImageSlots(messages, slots) {
  if (!slots || typeof slots !== 'object' || !Object.keys(slots).length) return messages;
  return messages.map(msg => {
    if (msg?.role !== 'toolResult' || !msg.toolCallId) return msg;
    const count = Number(slots[msg.toolCallId] ?? 0);
    if (count > 0) {
      return archiveMessageImages(msg, count).message;
    }
    return msg;
  });
}

function messageMentionsStateRef(message, stateRef) {
  if (!stateRef) return false;
  if (message?.details?.state_ref === stateRef) return true;
  if (Array.isArray(message?.content)) {
    const first = message.content.find(c => c?.type === 'text');
    if (first?.text?.includes(stateRef)) return true;
  }
  return false;
}

function extractUsageAnchorTokens(usage) {
  if (!usage || typeof usage !== 'object') return 0;
  const input = Number(usage.input) || 0;
  const cacheRead = Number(usage.cacheRead) || 0;
  const cacheWrite = Number(usage.cacheWrite) || 0;
  const output = Number(usage.output) || 0;
  const summed = input + cacheRead + cacheWrite + output;
  const reported = Number(usage.totalTokens) || 0;
  const anchor = Math.max(summed, reported);
  return Number.isFinite(anchor) && anchor > 0 ? Math.ceil(anchor) : 0;
}

function findLatestUsageAnchor(messages) {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg?.role !== 'assistant' || !msg.usage) continue;
    const tokens = extractUsageAnchorTokens(msg.usage);
    if (tokens > 0) {
      return { index: i, tokens, key: `${i}:${tokens}` };
    }
  }
  return null;
}

function compactionSummaryFingerprint(message) {
  if (!message || message.role !== 'compactionSummary') return null;
  const ts = message.timestamp ?? message.createdAt ?? '';
  const body = typeof message.content === 'string'
    ? message.content
    : (typeof message.summary === 'string' ? message.summary : canonical(message.content ?? null));
  const digest = createHash('sha256').update(String(ts)).update('\0').update(body).digest('hex');
  return `${String(ts)}:${digest}`;
}

/**
 * Full-text Pass-1 context reducer (Prefix KV Cache friendly):
 * - NEVER drops raw[0] or any historical text reasoning turn inside a stage session.
 * - Below softWatermarkTokens (155k): replays already-archived image & payload slots deterministically.
 * - Above softWatermarkTokens: archives oldest images (keeping >= minRecentImages) and slims historical
 *   non-latest-1 state/query payloads (both toolCall.arguments and toolResult bulky fields while preserving
 *   state_ref, gate summaries, and hand_contact_dashboard).
 * - Minimum net savings guard (minFoldSavedTokens = 4000): refuses to bump epoch or rewrite messages[0]
 *   when net savings are negligible, preventing Prefix KV Cache thrashing.
 */
export function reduceEpochContext(rawMessages, memory, {
  fixedTokens = 0,
  softWatermarkTokens = PASS1_CONTEXT_DEFAULTS.softWatermarkTokens,
  effectiveInputLimitTokens = PASS1_CONTEXT_DEFAULTS.effectiveInputLimitTokens,
  keepRecentTokens = PASS1_CONTEXT_DEFAULTS.keepRecentTokens,
  minRecentImages = PASS1_CONTEXT_DEFAULTS.minRecentImages,
  minFoldSavedTokens = undefined,
  memoryPath = 'AUTHORING_WORKING.json',
  estimator = estimatePass1MessageTokens,
} = {}) {
  void keepRecentTokens;
  const effectiveMinFoldSavedTokens = minFoldSavedTokens !== undefined
    ? minFoldSavedTokens
    : Math.min(PASS1_CONTEXT_DEFAULTS.minFoldSavedTokens, Math.max(1000, Math.floor(softWatermarkTokens * 0.12)));
  const compactionSummaries = rawMessages.filter(m => m.role === 'compactionSummary');
  const compactionCount = compactionSummaries.length;
  const hadCompactionSummary = compactionCount > 0;
  const latestCompactionFingerprint = compactionSummaryFingerprint(compactionSummaries.at(-1));
  const raw = rawMessages.filter(
    m => m.role !== 'compactionSummary'
      && m.customType !== WORKING_CUSTOM_TYPE
      && !(m.role === 'assistant' && m.stopReason === 'error')
  );
  const hasNewCompaction = Boolean(
    hadCompactionSummary && (
      (latestCompactionFingerprint && latestCompactionFingerprint !== (memory.seen_compaction_fingerprint ?? null))
      || compactionCount > (memory.seen_compaction_count ?? 0)
    )
  );
  if (hasNewCompaction) {
    memory.seen_compaction_count = Math.max(compactionCount, (memory.seen_compaction_count ?? 0) + 1);
    memory.seen_compaction_fingerprint = latestCompactionFingerprint;
    memory.anchor_message_index = 0;
    memory.archived_image_slots = {};
    memory.archived_proposal_slots = {};
    memory.archived_payload_slots = {};
    memory.usage_anchor_key = null;
    memory.usage_archived_savings = 0;
    if ((memory.epoch ?? 0) === 0) {
      memory.epoch = 1;
    }
    memory.active_epoch_card = buildWorkingMemoryCard(memory, memoryPath).content;
  }

  const slots = (memory.archived_image_slots && typeof memory.archived_image_slots === 'object')
    ? { ...memory.archived_image_slots }
    : {};
  const proposalSlots = (memory.archived_proposal_slots && typeof memory.archived_proposal_slots === 'object')
    ? { ...memory.archived_proposal_slots }
    : {};
  const payloadSlots = (memory.archived_payload_slots && typeof memory.archived_payload_slots === 'object')
    ? { ...memory.archived_payload_slots }
    : {};
  const workingMessages = applyArchivedPayloadSlots(
    applyArchivedImageSlots(raw, slots),
    payloadSlots,
    proposalSlots,
  );
  const currentCard = ((memory.epoch > 0 || hadCompactionSummary) && memory.active_epoch_card)
    ? { role: 'custom', customType: WORKING_CUSTOM_TYPE, display: false, timestamp: 0, content: memory.active_epoch_card }
    : null;
  const currentCandidate = currentCard ? [currentCard, ...workingMessages] : workingMessages;
  const localEstimated = fixedTokens + currentCandidate.reduce((n, m) => n + safeEstimateMessageTokens(m, estimator), 0);

  const usageAnchor = findLatestUsageAnchor(workingMessages);
  let usageEstimated = 0;
  if (usageAnchor) {
    if (memory.usage_anchor_key !== usageAnchor.key) {
      memory.usage_anchor_key = usageAnchor.key;
      memory.usage_archived_savings = 0;
    }
    let trailingDelta = 0;
    for (let i = usageAnchor.index + 1; i < workingMessages.length; i++) {
      trailingDelta += safeEstimateMessageTokens(workingMessages[i], estimator);
    }
    const postUsageSavings = Number(memory.usage_archived_savings) || 0;
    usageEstimated = Math.max(0, usageAnchor.tokens + trailingDelta - postUsageSavings);
  }
  const currentEstimated = Math.max(localEstimated, usageEstimated);

  if (currentEstimated <= softWatermarkTokens) {
    return {
      messages: currentCandidate,
      estimatedTokens: currentEstimated,
      folded: false,
      archivedImages: 0,
      archivedProposals: 0,
      archivedPayloads: 0,
      netSavedTokens: 0,
      epoch: memory.epoch,
      messagesBefore: rawMessages.length,
      messagesAfter: currentCandidate.length,
    };
  }

  // Soft watermark exceeded -> stage archives on a copy BEFORE mutating epoch or memory,
  // so Prefix KV Cache is NEVER busted unless net savings meet minFoldSavedTokens (or hard limit emergency).
  const foldRatio = PASS1_CONTEXT_DEFAULTS.foldTargetRatio ?? 0.70;
  const foldTarget = Math.min(effectiveInputLimitTokens, Math.floor(softWatermarkTokens * foldRatio));
  const nextMessages = [...workingMessages];
  let totalImagesLeft = nextMessages.reduce((sum, msg) => sum + countMessageImages(msg), 0);
  const candidateEpoch = (memory.epoch ?? 0) + 1;
  const candidateCard = buildWorkingMemoryCard({ ...memory, epoch: candidateEpoch }, memoryPath);
  const cardTokens = safeEstimateMessageTokens(candidateCard, estimator);
  const prevCardTokens = currentCard ? safeEstimateMessageTokens(currentCard, estimator) : 0;
  let totalEstimated = currentEstimated + Math.max(0, cardTokens - prevCardTokens);
  let archivedImages = 0;
  let archivedProposals = 0;
  let archivedPayloads = 0;
  let savedTokensThisTurn = 0;

  const archiveOneFrom = idx => {
    const msg = nextMessages[idx];
    if (msg?.role !== 'toolResult' || countMessageImages(msg) <= 0) return false;
    const beforeCost = safeEstimateMessageTokens(msg, estimator);
    const { message: nextMsg, archived } = archiveMessageImages(msg, 1);
    if (!archived) return false;
    nextMessages[idx] = nextMsg;
    archivedImages += archived;
    totalImagesLeft -= archived;
    if (msg.toolCallId) {
      slots[msg.toolCallId] = (slots[msg.toolCallId] ?? 0) + archived;
    }
    const delta = safeEstimateMessageTokens(nextMsg, estimator) - beforeCost;
    totalEstimated += delta;
    if (delta < 0) savedTokensThisTurn += -delta;
    return true;
  };

  // Pass 1: Archive oldest images (oldest -> newest) while preserving at least minRecentImages (12) latest images.
  const committedRef = memory.committed_state_ref;
  for (let i = 0; i < nextMessages.length && totalEstimated > foldTarget && totalImagesLeft > minRecentImages; i++) {
    const msg = nextMessages[i];
    if (msg?.role !== 'toolResult' || messageMentionsStateRef(msg, committedRef)) continue;
    while (totalEstimated > foldTarget && totalImagesLeft > minRecentImages && countMessageImages(nextMessages[i]) > 0) {
      if (!archiveOneFrom(i)) break;
    }
  }
  for (let i = 0; i < nextMessages.length && totalEstimated > foldTarget && totalImagesLeft > minRecentImages; i++) {
    while (totalEstimated > foldTarget && totalImagesLeft > minRecentImages && countMessageImages(nextMessages[i]) > 0) {
      if (!archiveOneFrom(i)) break;
    }
  }

  // Pass 1.5: Unified payload archiving for non-latest-1 turns of apply_*, propose_*, preview_*, stage_status.
  // Always keep the latest 1 call of each tool name intact; slim older toolCall.arguments AND toolResult payloads in-place.
  const latestCallIdByTool = new Map();
  const assistantIndexByCallId = new Map();
  for (let i = 0; i < nextMessages.length; i++) {
    const msg = nextMessages[i];
    if (msg?.role === 'assistant' && Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (block?.type === 'toolCall' && block.id && SLIMMABLE_STATE_TOOLS.has(block.name)) {
          assistantIndexByCallId.set(block.id, i);
          latestCallIdByTool.set(block.name, block.id);
        }
      }
    } else if (msg?.role === 'toolResult' && msg.toolCallId && SLIMMABLE_STATE_TOOLS.has(msg.toolName)) {
      latestCallIdByTool.set(msg.toolName, msg.toolCallId);
    }
  }
  const protectedCallIds = new Set(latestCallIdByTool.values());

  for (let i = 0; i < nextMessages.length && totalEstimated > foldTarget; i++) {
    const msg = nextMessages[i];
    if (msg?.role !== 'toolResult' || !SLIMMABLE_STATE_TOOLS.has(msg.toolName)) continue;
    const callId = msg.toolCallId;
    if (callId && protectedCallIds.has(callId)) continue;

    let slimmedAny = false;
    // 1. Slim matching assistant toolCall.arguments in-place if present.
    if (callId && assistantIndexByCallId.has(callId)) {
      const aIdx = assistantIndexByCallId.get(callId);
      const aMsg = nextMessages[aIdx];
      if (aMsg?.role === 'assistant' && Array.isArray(aMsg.content)) {
        const beforeCallCost = safeEstimateMessageTokens(aMsg, estimator);
        let callChanged = false;
        const nextContent = aMsg.content.map(block => {
          if (block?.type === 'toolCall' && block.id === callId) {
            const res = slimToolCallBlock(block);
            if (res.archived) {
              callChanged = true;
              return res.block;
            }
          }
          return block;
        });
        if (callChanged) {
          const nextAMsg = { ...aMsg, content: nextContent };
          nextMessages[aIdx] = nextAMsg;
          const delta = safeEstimateMessageTokens(nextAMsg, estimator) - beforeCallCost;
          totalEstimated += delta;
          if (delta < 0) savedTokensThisTurn += -delta;
          slimmedAny = true;
        }
      }
    }

    // 2. Slim bulky fields on the toolResult itself while retaining state_ref, gate summary, and hand_contact_dashboard.
    const beforeResCost = safeEstimateMessageTokens(msg, estimator);
    const { message: nextRes, archived: resArchived } = slimHistoricalToolResult(msg);
    if (resArchived) {
      nextMessages[i] = nextRes;
      const delta = safeEstimateMessageTokens(nextRes, estimator) - beforeResCost;
      totalEstimated += delta;
      if (delta < 0) savedTokensThisTurn += -delta;
      slimmedAny = true;
    }

    if (slimmedAny) {
      archivedPayloads += 1;
      if (PROPOSAL_TOOL_NAMES.has(msg.toolName)) {
        archivedProposals += 1;
        if (callId) proposalSlots[callId] = true;
      }
      if (callId) payloadSlots[callId] = true;
    }
  }

  // Pass 2: Only if STILL above softWatermarkTokens (e.g. a few huge images alone exceed the watermark),
  // continue archiving oldest images below minRecentImages down to >= 1 image while keeping 100% of text turns intact.
  const emergencyTarget = Math.min(effectiveInputLimitTokens, softWatermarkTokens);
  for (let i = 0; i < nextMessages.length && totalEstimated > emergencyTarget && totalImagesLeft > 1; i++) {
    const msg = nextMessages[i];
    if (msg?.role !== 'toolResult' || messageMentionsStateRef(msg, committedRef)) continue;
    while (totalEstimated > emergencyTarget && totalImagesLeft > 1 && countMessageImages(nextMessages[i]) > 0) {
      if (!archiveOneFrom(i)) break;
    }
  }
  for (let i = 0; i < nextMessages.length && totalEstimated > emergencyTarget && totalImagesLeft > 1; i++) {
    while (totalEstimated > emergencyTarget && totalImagesLeft > 1 && countMessageImages(nextMessages[i]) > 0) {
      if (!archiveOneFrom(i)) break;
    }
  }

  // Minimum net savings guard: never increment epoch or rewrite the prefix card for negligible token savings.
  const netSavedTokens = Math.max(0, currentEstimated - totalEstimated);
  const emergencyRelief = currentEstimated > effectiveInputLimitTokens && netSavedTokens > 0;
  if (netSavedTokens < effectiveMinFoldSavedTokens && !emergencyRelief) {
    return {
      messages: currentCandidate,
      estimatedTokens: currentEstimated,
      folded: false,
      archivedImages: 0,
      archivedProposals: 0,
      archivedPayloads: 0,
      netSavedTokens: 0,
      epoch: memory.epoch,
      messagesBefore: rawMessages.length,
      messagesAfter: currentCandidate.length,
    };
  }

  memory.epoch = candidateEpoch;
  memory.anchor_message_index = 0;
  memory.active_epoch_card = candidateCard.content;
  memory.archived_image_slots = slots;
  memory.archived_proposal_slots = proposalSlots;
  memory.archived_payload_slots = payloadSlots;
  if (usageAnchor && savedTokensThisTurn > 0) {
    memory.usage_anchor_key = usageAnchor.key;
    memory.usage_archived_savings = (Number(memory.usage_archived_savings) || 0) + savedTokensThisTurn;
  }

  const finalMessages = [candidateCard, ...nextMessages];
  return {
    messages: finalMessages,
    estimatedTokens: totalEstimated,
    folded: true,
    archivedImages,
    archivedProposals,
    archivedPayloads,
    netSavedTokens,
    epoch: memory.epoch,
    messagesBefore: rawMessages.length,
    messagesAfter: finalMessages.length,
  };
}

export function createPass1Context({
  directory,
  mode = 'authoring',
  tools = [],
  systemPrompt = '',
  model = null,
  limits = {},
  estimator = estimatePass1MessageTokens,
}) {
  mkdirSync(directory, { recursive: true, mode: 0o700 });
  const memoryPath = join(directory, 'AUTHORING_WORKING.json');
  const budgetLogPath = join(directory, 'CONTEXT_BUDGET.jsonl');

  const softWatermarkTokens = limits.softWatermarkTokens ?? PASS1_CONTEXT_DEFAULTS.softWatermarkTokens;
  const effectiveInputLimitTokens = limits.effectiveInputLimitTokens ?? PASS1_CONTEXT_DEFAULTS.effectiveInputLimitTokens;
  const keepRecentTokens = limits.keepRecentTokens ?? PASS1_CONTEXT_DEFAULTS.keepRecentTokens;
  const minRecentImages = limits.minRecentImages ?? PASS1_CONTEXT_DEFAULTS.minRecentImages;
  const minFoldSavedTokens = limits.minFoldSavedTokens ?? PASS1_CONTEXT_DEFAULTS.minFoldSavedTokens;

  const readMemory = () => {
    const loaded = readJSON(memoryPath, null);
    if (!loaded || loaded.schema !== WORKING_SCHEMA) return emptyWorkingMemory(mode);
    return loaded;
  };
  const saveMemory = memory => atomicWrite(memoryPath, memory);
  if (!existsSync(memoryPath)) saveMemory(emptyWorkingMemory(mode));

  const fixedTokens = safeEstimateMessageTokens({
    role: 'system',
    content: systemPrompt,
    toolsAdded: tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
  }, estimator);

  const compaction = {
    enabled: true,
    keepRecentTokens,
    reserveTokens: 16384,
  };

  const extension = pi => {
    pi.on('tool_result', async event => {
      const memory = readMemory();
      const changed = reduceWorkingMemory(memory, event.toolName, event.details, Boolean(event.isError));
      if (changed) saveMemory(memory);
    });

    pi.on('context', async event => {
      const memory = readMemory();
      const prevEpoch = memory.epoch;
      const prevAnchor = memory.anchor_message_index;
      const prevCard = memory.active_epoch_card;
      const prevSeenCompaction = memory.seen_compaction_count ?? 0;
      const prevSeenCompactionFp = memory.seen_compaction_fingerprint ?? null;
      const prevUsageKey = memory.usage_anchor_key ?? null;
      const prevUsageSavings = memory.usage_archived_savings ?? 0;
      const reduced = reduceEpochContext(event.messages, memory, {
        fixedTokens,
        softWatermarkTokens,
        effectiveInputLimitTokens,
        keepRecentTokens,
        minRecentImages,
        minFoldSavedTokens,
        memoryPath,
        estimator,
      });
      if (
        reduced.folded
        || memory.epoch !== prevEpoch
        || memory.anchor_message_index !== prevAnchor
        || memory.active_epoch_card !== prevCard
        || (memory.seen_compaction_count ?? 0) !== prevSeenCompaction
        || (memory.seen_compaction_fingerprint ?? null) !== prevSeenCompactionFp
        || (memory.usage_anchor_key ?? null) !== prevUsageKey
        || (memory.usage_archived_savings ?? 0) !== prevUsageSavings
      ) {
        saveMemory(memory);
      }
      appendFileSync(budgetLogPath, canonical({
        time: new Date().toISOString(),
        estimated_input_tokens: reduced.estimatedTokens,
        soft_watermark: softWatermarkTokens,
        hard_limit: effectiveInputLimitTokens,
        epoch: reduced.epoch,
        folded_this_turn: reduced.folded,
        archived_images_this_turn: reduced.archivedImages,
        archived_proposals_this_turn: reduced.archivedProposals ?? 0,
        archived_payloads_this_turn: reduced.archivedPayloads ?? 0,
        net_saved_tokens_this_turn: reduced.netSavedTokens ?? 0,
        messages_before: reduced.messagesBefore,
        messages_after: reduced.messagesAfter,
      }) + '\n', { mode: 0o600 });
      return { messages: reduced.messages };
    });

    pi.on('session_before_compact', async event => {
      const memory = readMemory();
      const card = buildWorkingMemoryCard(memory, memoryPath);
      return {
        compaction: {
          summary: card.content,
          firstKeptEntryId: event.preparation.firstKeptEntryId,
          tokensBefore: event.preparation.tokensBefore,
          details: {
            strategy: 'pass1_working_memory_v1',
            working_memory_path: memoryPath,
            epoch: memory.epoch,
            committed_state_ref: memory.committed_state_ref,
            unstructured_replacement_forbidden: true,
          },
        },
      };
    });
  };

  return { extension, compaction, memoryPath, budgetLogPath, readMemory, saveMemory };
}

/**
 * Defer hard turn-budget abort until `turn_end` (after the turn's tool batch completes),
 * so a valid final-turn commit/submit tool call is never killed mid-flight at `message_end`.
 */
export function createStageTurnBudgetHandler({
  stageName = null,
  maxTurns,
  isDone,
  onAbort,
} = {}) {
  let assistantTurns = 0;
  let aborted = false;
  return {
    get assistantTurns() { return assistantTurns; },
    get aborted() { return aborted; },
    onEvent(event) {
      if (!event || typeof event !== 'object') return false;
      if (event.type === 'message_end' && event.message?.role === 'assistant') {
        if (event.message.stopReason !== 'error') {
          assistantTurns += 1;
        }
        return false;
      }
      if (event.type === 'turn_end') {
        if (
          stageName
          && !aborted
          && assistantTurns >= maxTurns
          && !(typeof isDone === 'function' && isDone())
        ) {
          aborted = true;
          if (typeof onAbort === 'function') onAbort();
          return true;
        }
      }
      return false;
    },
  };
}
