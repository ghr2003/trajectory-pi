/** Server facts are authoritative. Pi keeps a bounded, reconstructible projection. */
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync, appendFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { estimateTokens } from '@earendil-works/pi-coding-agent';
import { canonical, digest, parseEnvelope } from './domain.mjs';

export const CONTEXT_FIELDS = Object.freeze([
  'maxInputTokens',
  'keepRecentTokens',
  'summaryReserveTokens',
  'outputReserveTokens',
  'safetyReserveTokens',
  'workingSetTargetTokens',
  'maxMemoryBytes',
  'historyReadChars',
  'historyPageSize',
  'historyPreviewChars',
]);
// Aligned with pyrua/configs/codex-config.toml (`tool_output_token_limit = 100000`, `project_doc_max_bytes = 1048576`):
// avoid premature hard image/message cutoffs that shatter KV-cache; only guard abnormal megabyte-scale single outputs
// and archive/compact near the model compaction ceiling.
export const DEFAULT_TOOL_OUTPUT_MAX_CHARS = 1048576;
export const DEFAULT_IMAGE_RETENTION_GROUPS = null;
export const DEFAULT_IMAGE_HIGH_WATERMARK = 16;
export const DEFAULT_IMAGE_LOW_WATERMARK = 6;

export function contextSettings(model, options = {}) {
  const config = { ...options };
  for (const key of CONTEXT_FIELDS) {
    if (!Number.isSafeInteger(config[key]) || config[key] <= 0) {
      throw new Error(`Frozen context.${key} must be a positive integer`);
    }
  }
  if (
    !Array.isArray(config.localToolAllowlist) ||
    config.localToolAllowlist.some(name => !['trajectory_memory', 'trajectory_context_history'].includes(name))
  ) {
    throw new Error('Frozen context local tool allowlist is required');
  }
  config.toolOutputMaxChars = config.toolOutputMaxChars ?? DEFAULT_TOOL_OUTPUT_MAX_CHARS;
  if (!Number.isSafeInteger(config.toolOutputMaxChars) || config.toolOutputMaxChars <= 0) {
    throw new Error('Frozen context.toolOutputMaxChars must be a positive integer');
  }
  const hasExplicitRetention = config.imageRetentionGroups !== undefined && config.imageRetentionGroups !== null;
  if (hasExplicitRetention) {
    if (!Number.isSafeInteger(config.imageRetentionGroups) || config.imageRetentionGroups < 0) {
      throw new Error('Frozen context.imageRetentionGroups must be a non-negative integer');
    }
  } else {
    config.imageRetentionGroups = null;
  }
  config.eagerImagePrune = Boolean(
    config.eagerImagePrune ?? (options.imageHighWatermark !== undefined || options.imageLowWatermark !== undefined)
  );
  config.imageHighWatermark = config.imageHighWatermark ?? DEFAULT_IMAGE_HIGH_WATERMARK;
  config.imageLowWatermark = config.imageLowWatermark ?? DEFAULT_IMAGE_LOW_WATERMARK;
  if (!Number.isSafeInteger(config.imageHighWatermark) || config.imageHighWatermark <= 0) {
    throw new Error('Frozen context.imageHighWatermark must be a positive integer');
  }
  if (!Number.isSafeInteger(config.imageLowWatermark) || config.imageLowWatermark <= 0) {
    throw new Error('Frozen context.imageLowWatermark must be a positive integer');
  }
  if (config.imageLowWatermark >= config.imageHighWatermark) {
    throw new Error('Frozen context.imageLowWatermark must be strictly less than context.imageHighWatermark');
  }
  config.modelContextWindow = model.contextWindow;
  config.outputReserveTokens = Math.min(config.outputReserveTokens, model.maxTokens ?? config.outputReserveTokens);
  config.effectiveInputTokens = Math.min(
    config.maxInputTokens,
    model.contextWindow - config.outputReserveTokens - config.safetyReserveTokens
  );
  if (config.effectiveInputTokens <= config.keepRecentTokens + config.summaryReserveTokens) {
    throw new Error('Context reserves leave no usable decision window');
  }
  config.workingSetTargetTokens = Math.min(config.workingSetTargetTokens, config.effectiveInputTokens);
  return {
    config,
    compaction: {
      enabled: true,
      keepRecentTokens: config.keepRecentTokens,
      reserveTokens: model.contextWindow - config.effectiveInputTokens,
    },
  };
}

const object = properties => ({ type: 'object', properties, additionalProperties: false });
const textResult = value => ({ content: [{ type: 'text', text: JSON.stringify(value) }], details: {} });
const partitions = ['facts', 'model_assessments', 'active_index'];
const readJSON = (path, fallback) => (existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : fallback);
const atomic = (path, value) => {
  writeFileSync(path + '.tmp', canonical(value) + '\n', { mode: 0o600 });
  renameSync(path + '.tmp', path);
};

export function validateReceipt(receipt, binding) {
  if (receipt?.schema !== 'trajectory.tool_receipt.v2') return false;
  for (const key of ['event_id', 'task_id', 'run_id', 'release_id']) {
    if (typeof receipt[key] !== 'string' || !receipt[key]) throw new Error(`Invalid ToolReceipt ${key}`);
  }
  for (const key of ['ledger_revision', 'expected_previous_revision', 'head_revision']) {
    if (!Number.isSafeInteger(receipt[key]) || receipt[key] < 0) throw new Error(`Invalid ToolReceipt ${key}`);
  }
  for (const key of ['task_id', 'run_id', 'release_id']) {
    if (binding[key] && receipt[key] !== binding[key]) throw new Error(`ToolReceipt ${key} mismatch`);
  }
  for (const field of ['cache_delta', 'cache_snapshot']) {
    if (receipt[field]) {
      if (Array.isArray(receipt[field]) || Object.keys(receipt[field]).some(key => !partitions.includes(key))) {
        throw new Error('Invalid projection partition');
      }
      for (const part of partitions) {
        if (receipt[field][part] && (typeof receipt[field][part] !== 'object' || Array.isArray(receipt[field][part]))) {
          throw new Error('Invalid projection payload');
        }
      }
    }
  }
  if (receipt.execution_event_ref) {
    const event = receipt.execution_event;
    if (
      !event ||
      event.schema !== 'trajectory.execution_receipt_event.v1' ||
      typeof receipt.execution_event_json !== 'string' ||
      createHash('sha256').update(receipt.execution_event_json).digest('hex') !== receipt.execution_event_ref.sha256 ||
      canonical(JSON.parse(receipt.execution_event_json)) !== canonical(event)
    ) {
      throw new Error('Execution event is absent or its exact serialized digest differs');
    }
    for (const key of ['task_id', 'run_id', 'release_id']) {
      if (event[key] !== receipt[key]) throw new Error(`Execution ${key} mismatch`);
    }
    if (
      event.head_revision !== receipt.head_revision ||
      !event.end_artifact_id ||
      !event.receipt_artifact_id ||
      event.actual_end?.kind !== 'executed_checkpoint'
    ) {
      throw new Error('Invalid actual execution head');
    }
  }
  return true;
}

/** A durable rejected call is not a server state transition or physics fact. */
export function validateValidationReceipt(saved, binding, event) {
  const receipt = saved?.receipt;
  if (receipt?.schema !== 'trajectory.validation_receipt.v1') return false;
  if (receipt.status !== 'completed_rejected' || receipt.execution_evidence !== false || receipt.business_state !== 'not_asserted') {
    throw new Error('Invalid validation completion semantics');
  }
  if (
    typeof saved.receipt_json !== 'string' ||
    !saved.receipt_ref?.path ||
    createHash('sha256').update(saved.receipt_json).digest('hex') !== saved.receipt_ref.sha256 ||
    canonical(JSON.parse(saved.receipt_json)) !== canonical(receipt)
  ) {
    throw new Error('Validation receipt digest differs');
  }
  for (const key of ['task_id', 'run_id', 'release_id']) {
    if (binding[key] && receipt[key] !== binding[key]) throw new Error(`Validation receipt ${key} mismatch`);
  }
  const call = event.toolCallId ?? event.callId;
  if (
    !call ||
    receipt.call_id !== call ||
    receipt.tool_name !== event.toolName ||
    !receipt.receipt_id ||
    typeof receipt.request_sha256 !== 'string' ||
    !/^[0-9a-f]{64}$/.test(receipt.request_sha256)
  ) {
    throw new Error('Validation receipt call identity differs');
  }
  return true;
}

/** A durable persisted workbench prediction report is archivable without mutating authoritative WORKING.json. */
export function validatePersistedPredictionReport(value, event) {
  if (event?.isError) return false;
  const payload =
    value && typeof value === 'object' && !Array.isArray(value)
      ? value
      : event?.details && typeof event.details === 'object' && !Array.isArray(event.details)
        ? event.details
        : null;
  if (!payload) return false;
  const isV1 = payload.schema === 'trajectory.window_workbench_result.v1';
  const isV2 = payload.schema === 'trajectory.workbench_v2_result.v1';
  if (!isV1 && !isV2) return false;
  if (isV1 && (payload.prediction_only !== true || payload.execution_head_mutated !== false)) return false;
  if (isV2 && (payload.prediction_only === false || payload.execution_head_mutated === true)) return false;
  const call = event?.toolCallId ?? event?.callId;
  if (typeof call !== 'string' || !call) return false;
  if (typeof payload.result_artifact_id !== 'string' || !payload.result_artifact_id) return false;
  if (typeof payload.start_state_digest !== 'string' || !/^[0-9a-f]{64}$/.test(payload.start_state_digest)) return false;
  return true;
}

function compactCommitHookEntry(entry) {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return entry ?? null;
  const out = {};
  for (const key of [
    'committed',
    'decision_kind',
    'head_revision',
    'candidate_id',
    'candidate_handle',
    'batch_ref',
    'compiled_digest',
    'checkpoint_id',
    'requested_prefix_steps',
    'qualified_progress_s',
    'worst_error_ratio',
    'artifact_id',
    'receipt_artifact_id',
  ]) {
    if (Object.hasOwn(entry, key) && entry[key] !== undefined) out[key] = entry[key];
  }
  if (entry.physical_facts && typeof entry.physical_facts === 'object' && !Array.isArray(entry.physical_facts)) {
    const compactFacts = {};
    for (const [k, v] of Object.entries(entry.physical_facts)) {
      if (v === null || typeof v === 'number' || typeof v === 'boolean' || (typeof v === 'string' && v.length <= 128)) {
        compactFacts[k] = v;
      }
    }
    if (Object.keys(compactFacts).length > 0) out.physical_facts = compactFacts;
  }
  return out;
}

function compactGoalStateForWorking(gs) {
  if (!gs || typeof gs !== 'object' || Array.isArray(gs)) return gs;
  const out = {};
  for (const key of [
    'schema',
    'head_revision',
    'physics_qualified_progress_s',
    'goal_evidence_progress',
    'delivery_status',
    'stop_target_s',
    'stop_target_reached',
    'ready_for_finish',
    'finished',
    'root_goal',
    'visual_evidence_digests',
    'positive_preaim_diff_digests',
    'negative_preaim_diff_digests',
    'falsified_hypotheses',
    'solver_hypotheses',
  ]) {
    if (Object.hasOwn(gs, key) && gs[key] !== undefined) out[key] = gs[key];
  }
  if (Array.isArray(gs.operational_goals)) {
    out.operational_goals = gs.operational_goals.slice(-32).map(g => {
      if (!g || typeof g !== 'object') return g;
      const item = {};
      for (const k of [
        'goal_id',
        'status',
        'physics_covered_range_s',
        'coverage_ratio',
        'physical_coverage',
        'tri_evidence_complete',
        'triad_status',
        'triad_complete',
        'triad_missing_parts',
        'plan_vs_actual_status',
        'demo_fidelity_verdict',
        'demo_consistency_verdict',
      ]) {
        if (Object.hasOwn(g, k) && g[k] !== undefined) item[k] = g[k];
      }
      return item;
    });
  }
  if (gs.committed_dynamics_summary && typeof gs.committed_dynamics_summary === 'object') {
    const cds = gs.committed_dynamics_summary;
    out.committed_dynamics_summary = {
      ...(cds.load_summary ? { load_summary: cds.load_summary } : {}),
      ...(cds.slice_mode ? { slice_mode: cds.slice_mode } : {}),
    };
  }
  if (gs.hook_state && typeof gs.hook_state === 'object') {
    const hs = gs.hook_state;
    const compactHs = {};
    if (Object.hasOwn(hs, 'last_commit')) compactHs.last_commit = compactCommitHookEntry(hs.last_commit);
    if (Object.hasOwn(hs, 'last_decision')) compactHs.last_decision = compactCommitHookEntry(hs.last_decision);
    if (hs.last_batch && typeof hs.last_batch === 'object') {
      compactHs.last_batch = {
        batch_ref: hs.last_batch.batch_ref ?? null,
        head_revision: hs.last_batch.head_revision ?? null,
        best_candidate_id: hs.last_batch.best_candidate_id ?? null,
        best_candidate_handle: hs.last_batch.best_candidate_handle ?? null,
        candidates: Array.isArray(hs.last_batch.candidates)
          ? hs.last_batch.candidates.slice(0, 8).map(c => ({
              candidate_id: c?.candidate_id ?? null,
              candidate_handle: c?.candidate_handle ?? null,
              compiled_digest: c?.compiled_digest ?? null,
              qualified_progress_s: c?.qualified_progress_s ?? null,
              worst_error_ratio: c?.worst_error_ratio ?? null,
              new_grasp_phase_review_pending: c?.new_grasp_phase_review_pending ?? false,
              has_3way_show_evidence: c?.has_3way_show_evidence ?? false,
              has_preaim_diff_evidence: c?.has_preaim_diff_evidence ?? false,
            }))
          : [],
      };
    }
    for (const k of ['prefinish_review_prompted', 'prefinish_review_state_key', 'stop_reminders_by_state']) {
      if (Object.hasOwn(hs, k) && hs[k] !== undefined) compactHs[k] = hs[k];
    }
    out.hook_state = compactHs;
  }
  return out;
}

function truncateOversizedValue(val, maxStringBytes = 256) {
  if (val === null || typeof val === 'boolean' || typeof val === 'number') return val;
  if (typeof val === 'string') {
    if (Buffer.byteLength(val, 'utf8') <= maxStringBytes) return val;
    return { _bounded: true, bytes: Buffer.byteLength(val, 'utf8'), preview: val.slice(0, 80) };
  }
  if (Array.isArray(val)) {
    const serialized = canonical(val);
    if (Buffer.byteLength(serialized, 'utf8') <= maxStringBytes * 2) return val;
    return val.slice(-4).map(item => truncateOversizedValue(item, maxStringBytes));
  }
  if (typeof val === 'object') {
    const serialized = canonical(val);
    if (Buffer.byteLength(serialized, 'utf8') <= maxStringBytes * 2) return val;
    const out = {};
    for (const [k, v] of Object.entries(val)) {
      out[k] = truncateOversizedValue(v, maxStringBytes);
    }
    return out;
  }
  return val;
}

/** Project WORKING.json strictly within maxMemoryBytes without ever throwing decision_context_requires_paging. */
export function projectBoundedWorkingMemory(memory, maxMemoryBytes = 131072, currentHeadRev = null) {
  if (!memory || typeof memory !== 'object') return memory;
  const maxBytes = Number.isSafeInteger(maxMemoryBytes) && maxMemoryBytes > 0 ? maxMemoryBytes : 131072;
  const headRev =
    Number.isSafeInteger(currentHeadRev)
      ? currentHeadRev
      : (memory?.facts?.execution_head?.revision ?? memory?.runtime?.head_revision ?? memory?.facts?.goal_state?.head_revision ?? 0);

  const clone = structuredClone(memory);
  if (clone.facts?.goal_state && typeof clone.facts.goal_state === 'object') {
    clone.facts.goal_state = compactGoalStateForWorking(clone.facts.goal_state);
  }
  if (Array.isArray(clone.receipt_ids) && clone.receipt_ids.length > 128) {
    clone.receipt_ids = clone.receipt_ids.slice(-128);
  }
  if (Array.isArray(clone.validation_failures) && clone.validation_failures.length > 6) {
    clone.validation_failures = clone.validation_failures.slice(-6);
  }

  const fits = doc => Buffer.byteLength(canonical(doc), 'utf8') <= maxBytes;
  if (fits(clone)) return clone;

  // Phase 1: trim stale hook keys for old revisions.
  const headTag = `${headRev}:`;
  if (Array.isArray(clone.precommit_review_prompted) && clone.precommit_review_prompted.length > 0) {
    clone.precommit_review_prompted = clone.precommit_review_prompted
      .filter(k => typeof k === 'string' && k.startsWith(headTag))
      .slice(-32);
    if (fits(clone)) return clone;
  }
  if (clone.stop_reminders_by_state && typeof clone.stop_reminders_by_state === 'object') {
    const entries = Object.entries(clone.stop_reminders_by_state).filter(
      ([k]) => k.includes(`:${headRev}:`) || k.startsWith(`goal:${headRev}:`) || k.startsWith(`pending_exec:${headRev}:`)
    );
    if (entries.length > 0) clone.stop_reminders_by_state = Object.fromEntries(entries.slice(-16));
    else delete clone.stop_reminders_by_state;
    if (fits(clone)) return clone;
  }

  // Phase 2: drop volatile auxiliary caches while preserving authoritative indices.
  if (Array.isArray(clone.precommit_review_prompted)) clone.precommit_review_prompted = [];
  delete clone.stop_reminders_by_state;
  clone.tool_knowledge = {};
  delete clone.generator_knowledge;
  clone.validation_failures = [];
  if (Array.isArray(clone.receipt_ids)) clone.receipt_ids = clone.receipt_ids.slice(-16);
  if (fits(clone)) return clone;

  // Phase 3: bound oversized arbitrary blobs inside facts/model_assessments/notes.
  clone.model_assessments = {};
  if (clone.notes && typeof clone.notes === 'object') {
    const g = typeof clone.notes.goal === 'string' ? clone.notes.goal.slice(0, 240) : '';
    clone.notes = g ? { goal: g } : {};
  }
  if (clone.facts && typeof clone.facts === 'object') {
    for (const [k, v] of Object.entries(clone.facts)) {
      if (k === 'execution_head' || k === 'goal_state') continue;
      clone.facts[k] = truncateOversizedValue(v, 256);
    }
    if (clone.facts.goal_state && typeof clone.facts.goal_state === 'object') {
      clone.facts.goal_state = truncateOversizedValue(clone.facts.goal_state, 256);
    }
  }
  clone.bounded_projection = true;
  if (fits(clone)) return clone;

  // Phase 4: strict authoritative index skeleton (guaranteed <= maxBytes for reasonable budgets).
  const gs = clone.facts?.goal_state;
  const eh = clone.facts?.execution_head;
  const skeleton = {
    schema: clone.schema ?? 'trajectory.pi_working_memory.v2',
    ledger_revision: clone.ledger_revision ?? 0,
    active_index: clone.active_index ?? {},
    runtime: {
      ...(Number.isSafeInteger(clone.runtime?.head_revision) ? { head_revision: clone.runtime.head_revision } : {}),
      ...(clone.runtime?.checkpoint_artifact_id ? { checkpoint_artifact_id: clone.runtime.checkpoint_artifact_id } : {}),
    },
    facts: {
      ...(eh && typeof eh === 'object'
        ? {
            execution_head: {
              revision: eh.revision ?? headRev,
              pending_execution: eh.pending_execution ?? null,
              ...(eh.start_ref ? { start_ref: eh.start_ref } : {}),
            },
          }
        : {}),
      ...(gs && typeof gs === 'object'
        ? {
            goal_state: {
              schema: gs.schema ?? 'trajectory.goal_state.v1',
              head_revision: gs.head_revision ?? headRev,
              ...(gs.physics_qualified_progress_s !== undefined
                ? { physics_qualified_progress_s: gs.physics_qualified_progress_s }
                : {}),
              ...(gs.delivery_status !== undefined ? { delivery_status: gs.delivery_status } : {}),
              ...(gs.goal_evidence_progress !== undefined ? { goal_evidence_progress: gs.goal_evidence_progress } : {}),
              ...(gs.stop_target_reached !== undefined ? { stop_target_reached: gs.stop_target_reached } : {}),
              ...(gs.ready_for_finish !== undefined ? { ready_for_finish: gs.ready_for_finish } : {}),
              ...(gs.finished !== undefined ? { finished: gs.finished } : {}),
            },
          }
        : {}),
    },
    receipt_ids: Array.isArray(clone.receipt_ids) ? clone.receipt_ids.slice(-4) : [],
    bounded_projection: true,
  };
  if (fits(skeleton)) return skeleton;

  // Ultra-tiny budget fallback (e.g., synthetic tests with tiny maxMemoryBytes).
  delete skeleton.facts.execution_head;
  skeleton.receipt_ids = [];
  if (fits(skeleton)) return skeleton;
  return {
    schema: clone.schema ?? 'trajectory.pi_working_memory.v2',
    ledger_revision: clone.ledger_revision ?? 0,
    active_index: clone.active_index ?? {},
    bounded_projection: true,
  };
}

/** Apply only ordered facts. Old results remain retrievable but cannot change active state. */
export function reduceReceipt(memory, receipt, binding) {
  if (!validateReceipt(receipt, binding)) return { applied: false, reason: 'not_typed' };
  if (memory.receipt_ids.includes(receipt.event_id)) return { applied: false, reason: 'duplicate' };
  if (receipt.ledger_revision < memory.ledger_revision) return { applied: false, reason: 'historical' };
  const snapshot = receipt.cache_snapshot;
  const queriedEpisode = snapshot?.active_index?.queried_episode_id;
  if (queriedEpisode && queriedEpisode !== snapshot.active_index.episode_id) {
    return { applied: false, reason: 'historical_episode', episode_id: queriedEpisode };
  }
  if (!snapshot && receipt.expected_previous_revision !== memory.ledger_revision && receipt.ledger_revision !== memory.ledger_revision) {
    return { applied: false, reason: 'gap', expected: memory.ledger_revision, observed: receipt.expected_previous_revision };
  }
  const currentEpisode = memory.active_index.episode_id;
  const delta = snapshot ?? receipt.cache_delta ?? {};
  const prevGoalState = memory.facts?.goal_state;
  if (snapshot) for (const part of partitions) memory[part] = {};
  const staleEpisode =
    !snapshot &&
    currentEpisode &&
    receipt.episode_id &&
    receipt.episode_id !== currentEpisode &&
    !Object.hasOwn(delta.active_index ?? {}, 'episode_id');
  for (const part of partitions) {
    if (staleEpisode && part !== 'model_assessments') continue;
    for (const [key, value] of Object.entries(delta[part] ?? {})) {
      if (value === null) delete memory[part][key];
      else memory[part][key] = value;
    }
  }
  if (snapshot && prevGoalState !== undefined && !Object.hasOwn(snapshot.facts ?? {}, 'goal_state') && !Object.hasOwn(memory.facts ?? {}, 'goal_state')) {
    memory.facts.goal_state = prevGoalState;
  }
  if (receipt.execution_event_ref) {
    const event = receipt.execution_event;
    if (event.head_revision > (memory.runtime.head_revision ?? 0)) {
      memory.runtime = {
        ...memory.runtime,
        head_revision: event.head_revision,
        actual_end: event.actual_end,
        last_execution_event_ref: receipt.execution_event_ref,
        checkpoint_artifact_id: event.end_artifact_id,
        receipt_artifact_id: event.receipt_artifact_id,
        continuation_artifact_id: event.continuation_artifact_id,
        command_ref: event.command_ref,
        evaluation_ref: event.evaluation_ref,
        superseded_tail_refs: event.superseded_tail_refs,
      };
    }
  } else {
    const headFact = memory.facts?.execution_head;
    if (headFact && Number.isSafeInteger(headFact.revision) && headFact.revision > (memory.runtime.head_revision ?? 0)) {
      memory.runtime = {
        ...memory.runtime,
        head_revision: headFact.revision,
        actual_end: headFact.start_ref ?? memory.runtime.actual_end,
        checkpoint_artifact_id: headFact.start_ref?.artifact_ref?.artifact_id ?? null,
        continuation_artifact_id: headFact.continuation_artifact_id ?? null,
        last_execution_event_ref: null,
        receipt_artifact_id: null,
        superseded_tail_refs: null,
      };
    }
  }
  memory.ledger_revision = receipt.ledger_revision;
  memory.receipt_ids = [...memory.receipt_ids, receipt.event_id].slice(-256);
  return { applied: true, stale_episode: Boolean(staleEpisode) };
}

export const DEFAULT_KEEP_RECENT_IMAGES = 12;
export const HARD_OVERFLOW_MIN_RECENT_IMAGES = 4;
export const CALIBRATION_FACTOR_MIN = 1.0;
export const CALIBRATION_FACTOR_MAX = 2.0;
export const CALIBRATION_EMA_ALPHA = 0.5;

export function defaultCalibrationState() {
  return {
    calibration_factor: 1.0,
    exact_provider_token_count: null,
    calibration_samples: 0,
    anchor_raw_tokens: null,
    anchor_valid: false,
  };
}

export function extractProviderInputTokens(usage) {
  if (!usage || typeof usage !== 'object') return null;
  let sawNumeric = false;
  let total = 0;
  for (const key of ['input', 'cacheRead', 'cacheWrite']) {
    const val = usage[key];
    if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
      total += val;
      sawNumeric = true;
    }
  }
  if (!sawNumeric) return null;
  const rounded = Math.round(total);
  return rounded > 0 ? rounded : null;
}

export function updateCalibrationState(prevState, actualInputTokens, rawEstimatedAtTurn = null) {
  const prev = { ...defaultCalibrationState(), ...(prevState && typeof prevState === 'object' ? prevState : {}) };
  if (!Number.isFinite(actualInputTokens) || actualInputTokens <= 0) return prev;
  const actualRounded = Math.round(actualInputTokens);
  let factor = Number.isFinite(prev.calibration_factor)
    ? Math.min(CALIBRATION_FACTOR_MAX, Math.max(CALIBRATION_FACTOR_MIN, prev.calibration_factor))
    : 1.0;
  let samples = Number.isSafeInteger(prev.calibration_samples) && prev.calibration_samples >= 0 ? prev.calibration_samples : 0;
  const hasRaw = Number.isFinite(rawEstimatedAtTurn) && rawEstimatedAtTurn > 0;
  if (hasRaw) {
    const rawRatio = actualRounded / rawEstimatedAtTurn;
    const clampedRatio = Math.min(CALIBRATION_FACTOR_MAX, Math.max(CALIBRATION_FACTOR_MIN, rawRatio));
    const blended = samples === 0 ? clampedRatio : CALIBRATION_EMA_ALPHA * clampedRatio + (1 - CALIBRATION_EMA_ALPHA) * factor;
    factor = Math.round(Math.min(CALIBRATION_FACTOR_MAX, Math.max(CALIBRATION_FACTOR_MIN, blended)) * 10000) / 10000;
    samples += 1;
  }
  return {
    calibration_factor: factor,
    exact_provider_token_count: actualRounded,
    calibration_samples: samples,
    anchor_raw_tokens: hasRaw ? Math.round(rawEstimatedAtTurn) : null,
    anchor_valid: hasRaw,
  };
}

export function computeCalibratedEstimate(rawEstimated, calState) {
  const safeRaw = Number.isFinite(rawEstimated) && rawEstimated >= 0 ? Math.round(rawEstimated) : 0;
  const factor = Number.isFinite(calState?.calibration_factor)
    ? Math.min(CALIBRATION_FACTOR_MAX, Math.max(CALIBRATION_FACTOR_MIN, calState.calibration_factor))
    : 1.0;
  const calibrated = Math.round(safeRaw * factor);
  let exactWithDelta = null;
  if (
    calState?.anchor_valid &&
    Number.isFinite(calState.exact_provider_token_count) &&
    calState.exact_provider_token_count > 0 &&
    Number.isFinite(calState.anchor_raw_tokens) &&
    calState.anchor_raw_tokens > 0 &&
    safeRaw >= calState.anchor_raw_tokens
  ) {
    const rawDelta = safeRaw - calState.anchor_raw_tokens;
    exactWithDelta = Math.round(calState.exact_provider_token_count + rawDelta * factor);
  }
  const estimated = exactWithDelta !== null ? Math.max(calibrated, exactWithDelta) : calibrated;
  return { raw: safeRaw, factor, calibrated, exactWithDelta, estimated };
}

function computePostArchiveCalibratedEstimate(candidateRaw, preRaw, preEstimate, calState) {
  const safeCandidateRaw = Number.isFinite(candidateRaw) && candidateRaw >= 0 ? Math.round(candidateRaw) : 0;
  const factor = Number.isFinite(calState?.calibration_factor)
    ? Math.min(CALIBRATION_FACTOR_MAX, Math.max(CALIBRATION_FACTOR_MIN, calState.calibration_factor))
    : 1.0;
  const candidateCalibrated = Math.round(safeCandidateRaw * factor);
  if (preEstimate?.exactWithDelta === null || preEstimate?.exactWithDelta === undefined) {
    return { raw: safeCandidateRaw, factor, calibrated: candidateCalibrated, estimated: candidateCalibrated };
  }
  const rawSavings = Math.max(0, preRaw - safeCandidateRaw);
  const candidateFromExact = Math.max(0, Math.round(preEstimate.exactWithDelta - rawSavings * factor));
  return {
    raw: safeCandidateRaw,
    factor,
    calibrated: candidateCalibrated,
    estimated: Math.max(candidateCalibrated, candidateFromExact),
  };
}

export function estimateMessageTokens(message) {
  try {
    const value = estimateTokens(message);
    if (Number.isFinite(value) && value >= 0) return value;
  } catch { /* fallback below */ }
  return Math.ceil(Buffer.byteLength(JSON.stringify(message), 'utf8') / 4);
}

/** True when a completed non-error toolResult is a formal finish/trajectory_finish delivery receipt. */
export function isFinishDeliveryResult(message) {
  if (message?.role !== 'toolResult' || message.isError) return false;
  if (message.toolName && message.toolName !== 'trajectory_finish' && message.toolName !== 'finish') return false;
  const first = Array.isArray(message.content) ? message.content.find(c => c?.type === 'text' && typeof c.text === 'string') : null;
  let value = null;
  if (first) {
    try { value = JSON.parse(first.text); } catch { value = null; }
  }
  if (!value && message.details && typeof message.details === 'object' && !Array.isArray(message.details)) {
    value = message.details;
  }
  return (
    value?.schema === 'trajectory_harness.pi_delivery.v1' &&
    typeof value.delivery_artifact_id === 'string' &&
    value.delivery_artifact_id.length > 0
  );
}

/** Defer one soft archive right after receiving a valid delivery receipt (never overrides hardOverflow). */
export function shouldDeferSoftArchiveAfterFinish(messages) {
  if (!Array.isArray(messages) || messages.length === 0) return false;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (!m || m.role === 'compactionSummary' || m.customType === 'trajectory_working_memory') continue;
    if (m.role === 'toolResult') {
      if (isFinishDeliveryResult(m)) return true;
      continue;
    }
    break;
  }
  return false;
}

function collectToolCallArgs(messages) {
  const byId = new Map();
  for (const m of messages ?? []) {
    if (m?.role !== 'assistant' || !Array.isArray(m.content)) continue;
    for (const block of m.content) {
      if (block?.type === 'toolCall' && block.id) {
        byId.set(block.id, block.arguments ?? null);
      }
    }
  }
  return byId;
}

export function extractFoldableImageRefs(message, callArgsById = null) {
  if (!Array.isArray(message?.content)) return [];
  if (message.role === 'user') {
    const refs = [];
    let imageOrdinal = 0;
    for (let blockIdx = 0; blockIdx < message.content.length; blockIdx++) {
      if (message.content[blockIdx]?.type !== 'image') continue;
      refs.push({
        key: `user#${blockIdx}#${imageOrdinal}`,
        blockIdx,
        imageOrdinal,
        artifactId: null,
        time_s: null,
        origin: 'user',
        role: 'user',
        pinned: true,
        summary: null,
        render_ms: null,
        png_bytes: null,
        source_artifact_id: null,
        crop: null,
      });
      imageOrdinal++;
    }
    return refs;
  }
  if (message.role !== 'toolResult' || message.isError || !message.toolCallId) {
    return [];
  }
  const totalImages = message.content.reduce((n, b) => n + (b?.type === 'image' ? 1 : 0), 0);
  if (totalImages === 0) return [];
  const callArgs = callArgsById?.get(message.toolCallId) ?? null;
  const crop = Array.isArray(callArgs?.crop) ? callArgs.crop : null;
  const sourceArtifactId =
    typeof message.details?.source_artifact_id === 'string' && message.details.source_artifact_id
      ? message.details.source_artifact_id
      : null;
  const detailArtifactId =
    totalImages === 1 && typeof message.details?.artifact_id === 'string' && message.details.artifact_id
      ? message.details.artifact_id
      : null;
  const detailImages = Array.isArray(message.details?.images) ? message.details.images : null;
  const refs = [];
  let imageOrdinal = 0;
  for (let blockIdx = 0; blockIdx < message.content.length; blockIdx++) {
    const block = message.content[blockIdx];
    if (block?.type !== 'image') continue;
    const prev = blockIdx > 0 ? message.content[blockIdx - 1] : null;
    const prevText = prev?.type === 'text' && typeof prev.text === 'string' ? prev.text : '';
    const headerLine = prevText.split(/\r?\n/, 1)[0] ?? '';
    const parseSource =
      /\bartifact_id=/.test(headerLine) || /\brole=/.test(headerLine) || /\bpinned=/.test(headerLine) ? headerLine : prevText;
    const aidMatch = parseSource.match(/\bartifact_id=([^\s,;]+)/);
    const metaFromDetails = detailImages
      ? detailImages[imageOrdinal] ?? (aidMatch?.[1] ? detailImages.find(im => im?.artifact_id === aidMatch[1]) : null)
      : null;
    const artifactId =
      aidMatch?.[1] ?? (typeof metaFromDetails?.artifact_id === 'string' ? metaFromDetails.artifact_id : null) ?? detailArtifactId;
    const timeMatch = parseSource.match(/\btime_s=([^\s,;]+)/);
    const originMatch = parseSource.match(/\borigin=([^\s,;]+)/);
    const roleMatch = parseSource.match(/\brole=([^\s,;]+)/);
    const pinnedMatch = parseSource.match(/\bpinned=(true|false)\b/i);
    const renderMsMatch = parseSource.match(/\brender_ms=([^\s,;]+)/);
    const pngBytesMatch = parseSource.match(/\bpng_bytes=([^\s,;]+)/);
    const role = roleMatch?.[1] ?? (typeof metaFromDetails?.role === 'string' ? metaFromDetails.role : null);
    const pinnedFromText = pinnedMatch ? pinnedMatch[1].toLowerCase() === 'true' : null;
    const pinnedFromDetails = typeof metaFromDetails?.pinned === 'boolean' ? metaFromDetails.pinned : null;
    const pinned = Boolean(pinnedFromText === true || pinnedFromDetails === true || role === 'overview');
    const rawPngBytes = pngBytesMatch?.[1] !== undefined ? Number(pngBytesMatch[1]) : metaFromDetails?.png_bytes;
    const rawSummary =
      typeof metaFromDetails?.summary === 'string' && metaFromDetails.summary.trim()
        ? metaFromDetails.summary.trim()
        : null;
    const summary = rawSummary ? (rawSummary.length <= 160 ? rawSummary : rawSummary.slice(0, 157) + '...') : null;
    refs.push({
      key: `${message.toolCallId}#${imageOrdinal}`,
      blockIdx,
      imageOrdinal,
      artifactId: artifactId || null,
      time_s: timeMatch?.[1] ?? (metaFromDetails?.time_s !== undefined && metaFromDetails?.time_s !== null ? String(metaFromDetails.time_s) : null),
      origin: originMatch?.[1] ?? (typeof metaFromDetails?.origin === 'string' ? metaFromDetails.origin : null),
      role: role || null,
      pinned,
      summary,
      render_ms:
        renderMsMatch?.[1] ?? (metaFromDetails?.render_ms !== undefined && metaFromDetails?.render_ms !== null ? String(metaFromDetails.render_ms) : null),
      png_bytes: Number.isFinite(rawPngBytes) ? rawPngBytes : null,
      source_artifact_id: sourceArtifactId,
      crop,
    });
    imageOrdinal++;
  }
  return refs;
}

function formatArchivedImageStub(message, ref) {
  const parts = [
    `artifact_id=${ref.artifactId}`,
    ...(ref.time_s ? [`time_s=${ref.time_s}`] : []),
    ...(ref.source_artifact_id ? [`source_artifact_id=${ref.source_artifact_id}`] : []),
    ...(ref.crop ? [`crop=${JSON.stringify(ref.crop)}`] : []),
    ...(ref.origin ? [`origin=${ref.origin}`] : []),
    ...(ref.summary ? [`summary=${JSON.stringify(ref.summary)}`] : []),
  ];
  return `[archived_image ${parts.join(', ')}; re-render via python ctx.show(...)]`;
}

function applyArchivedImagesToMessage(message, archivedImageKeys, callArgsById = null) {
  if (!archivedImageKeys || archivedImageKeys.size === 0 || message?.role !== 'toolResult' || !Array.isArray(message.content)) {
    return message;
  }
  const refs = extractFoldableImageRefs(message, callArgsById);
  if (refs.length === 0) return message;
  let changed = false;
  let nextContent = null;
  for (const ref of refs) {
    // Only user opening images are permanently pinned; ALL toolResult artifact images degrade when evicted!
    if (!ref.artifactId || !archivedImageKeys.has(ref.key)) continue;
    if (!nextContent) nextContent = [...message.content];
    nextContent[ref.blockIdx] = {
      type: 'text',
      text: formatArchivedImageStub(message, ref),
    };
    changed = true;
  }
  return changed ? { ...message, content: nextContent } : message;
}

function foldPersistedToolResult(message, meta, options = {}) {
  const stub = {
    archived_tool_result: true,
    completion_kind: meta?.completion_kind ?? 'ledger',
    tool_name: message.toolName ?? meta?.tool_name ?? null,
    call_id: message.toolCallId,
    ...(meta?.result_artifact_id ? { result_artifact_id: meta.result_artifact_id } : {}),
    ...(meta?.event_id ? { event_id: meta.event_id } : {}),
    ...(meta?.ledger_revision !== undefined ? { ledger_revision: meta.ledger_revision } : {}),
    ...(meta?.validation_receipt_id ? { validation_receipt_id: meta.validation_receipt_id } : {}),
    ...(Array.isArray(meta?.window_s) ? { window_s: meta.window_s } : {}),
    retrieve: {
      ...(meta?.result_artifact_id ? { result_artifact_id: meta.result_artifact_id } : {}),
      ...(options.hasLocalHistory !== false
        ? { history: { tool: 'trajectory_context_history', arguments: { call_id: message.toolCallId } } }
        : {}),
      note: 're-inspect or re-render via python ctx.show(...)',
    },
  };
  const refs = extractFoldableImageRefs(message, options.callArgsById);
  const archivedImagesSet = options.archivedImagesSet;
  const hasLiveRetainedImage = refs.some(ref => !ref.artifactId || !archivedImagesSet?.has(ref.key));
  if (!hasLiveRetainedImage && refs.length === 0) {
    return { ...message, content: [{ type: 'text', text: canonical(stub) }] };
  }
  if (!hasLiveRetainedImage) {
    // All images in this persisted result were evicted -> emit compact stub + archived_image lines.
    const nextContent = [{ type: 'text', text: canonical(stub) }];
    for (const ref of refs) {
      nextContent.push({ type: 'text', text: formatArchivedImageStub(message, ref, options) });
    }
    return { ...message, content: nextContent };
  }
  // Preserve live retained images (within the K rolling window) and their header text blocks.
  const refByBlockIdx = new Map(refs.map(ref => [ref.blockIdx, ref]));
  const protectedTextBlockIdxs = new Set();
  for (const ref of refs) {
    if ((!ref.artifactId || !archivedImagesSet?.has(ref.key)) && ref.blockIdx > 0 && message.content[ref.blockIdx - 1]?.type === 'text') {
      protectedTextBlockIdxs.add(ref.blockIdx - 1);
    }
  }
  const nextContent = [];
  let stubEmitted = false;
  for (let blockIdx = 0; blockIdx < message.content.length; blockIdx++) {
    const block = message.content[blockIdx];
    const ref = refByBlockIdx.get(blockIdx);
    if (ref) {
      if (ref.artifactId && archivedImagesSet?.has(ref.key)) {
        nextContent.push({ type: 'text', text: formatArchivedImageStub(message, ref, options) });
      } else {
        nextContent.push(block);
      }
      continue;
    }
    if (protectedTextBlockIdxs.has(blockIdx)) {
      nextContent.push(block);
      continue;
    }
    if (block?.type === 'text') {
      if (!stubEmitted) {
        nextContent.push({ type: 'text', text: canonical(stub) });
        stubEmitted = true;
      }
      continue;
    }
    nextContent.push(block);
  }
  if (!stubEmitted) {
    nextContent.unshift({ type: 'text', text: canonical(stub) });
  }
  return { ...message, content: nextContent };
}

function renderGroupMessages(group, { indexed, foldedSet, archivedImagesSet, callArgsById }) {
  return group.messages.map(msg => {
    if (msg?.role !== 'toolResult') return msg;
    if (foldedSet?.size > 0 && msg.toolCallId && foldedSet.has(msg.toolCallId) && indexed[msg.toolCallId]?.persisted) {
      return foldPersistedToolResult(msg, indexed[msg.toolCallId], { archivedImagesSet, callArgsById });
    }
    if (archivedImagesSet?.size > 0) {
      return applyArchivedImagesToMessage(msg, archivedImagesSet, callArgsById);
    }
    return msg;
  });
}

function countLiveImagesInMessage(message) {
  if (!Array.isArray(message?.content)) return 0;
  let n = 0;
  for (const b of message.content) if (b?.type === 'image') n++;
  return n;
}

/** Calls and all their results form indivisible groups; pending groups never disappear. */
export function messageGroups(messages) {
  const results = new Map(messages.filter(m => m.role === 'toolResult').map(m => [m.toolCallId, m]));
  const consumed = new Set();
  const groups = [];
  for (const message of messages) {
    if (message.role === 'toolResult' && consumed.has(message.toolCallId)) continue;
    const calls =
      message.role === 'assistant' && Array.isArray(message.content) ? message.content.filter(c => c.type === 'toolCall') : [];
    if (calls.length) {
      const response = calls.map(c => results.get(c.id)).filter(Boolean);
      response.forEach(r => consumed.add(r.toolCallId));
      groups.push({ messages: [message, ...response], call_ids: calls.map(c => c.id), pending: response.length !== calls.length });
    } else {
      groups.push({ messages: [message], call_ids: [], pending: false });
    }
  }
  return groups;
}

/** Bounded rolling retention over tool-result image groups (NEVER evicts initial user overview images). */
export function computeRollingToolImageEvictions(messages, options = {}) {
  const archivedImageKeys = new Set(options.archivedImageKeys ?? []);
  const retentionGroups =
    Number.isSafeInteger(options.imageRetentionGroups) && options.imageRetentionGroups >= 0
      ? options.imageRetentionGroups
      : DEFAULT_IMAGE_RETENTION_GROUPS;
  if (retentionGroups === null) {
    return {
      archivedImageKeys,
      activeToolImageGroups: 0,
      evictedGroupsCount: 0,
      evictedImagesCount: 0,
    };
  }
  const current = messages.filter(m => m.role !== 'compactionSummary' && m.customType !== 'trajectory_working_memory');
  const groups = messageGroups(current);
  const indexed = options.index?.tool_groups ?? {};
  const archivedCallIds = options.archivedCallIds instanceof Set ? options.archivedCallIds : new Set(options.archivedCallIds ?? []);
  const callArgsById = collectToolCallArgs(current);

  const liveToolImageGroups = [];
  for (const group of groups) {
    if (group.pending || group.messages.some(m => m.role === 'user')) continue;
    const allDurable = group.call_ids.length > 0 && group.call_ids.every(id => indexed[id]?.persisted);
    if (allDurable && group.call_ids.every(id => archivedCallIds.has(id))) continue;
    const keysInGroup = [];
    for (const msg of group.messages) {
      if (msg?.role !== 'toolResult') continue;
      for (const ref of extractFoldableImageRefs(msg, callArgsById)) {
        if (ref.artifactId && !archivedImageKeys.has(ref.key)) {
          keysInGroup.push(ref.key);
        }
      }
    }
    if (keysInGroup.length > 0) {
      liveToolImageGroups.push(keysInGroup);
    }
  }

  let evictedGroupsCount = 0;
  let evictedImagesCount = 0;
  if (liveToolImageGroups.length > retentionGroups) {
    const evictCutoff = liveToolImageGroups.length - retentionGroups;
    for (let i = 0; i < evictCutoff; i++) {
      evictedGroupsCount += 1;
      for (const key of liveToolImageGroups[i]) {
        if (!archivedImageKeys.has(key)) {
          archivedImageKeys.add(key);
          evictedImagesCount += 1;
        }
      }
    }
  }

  return {
    archivedImageKeys,
    activeToolImageGroups: Math.min(liveToolImageGroups.length, retentionGroups),
    evictedGroupsCount,
    evictedImagesCount,
  };
}

export function decisionMessages(messages, entries, memory, options = {}) {
  const current = messages.filter(m => m.role !== 'compactionSummary' && m.customType !== 'trajectory_working_memory');
  const groups = messageGroups(current);
  const indexed = options.index?.tool_groups ?? {};
  const archived = options.archivedCallIds instanceof Set ? options.archivedCallIds : null;
  const foldedSet = options.foldedCallIds instanceof Set ? options.foldedCallIds : null;
  const archivedImagesSet = options.archivedImageKeys instanceof Set ? options.archivedImageKeys : null;
  const callArgsById = collectToolCallArgs(current);
  if (archived) {
    const retained = [];
    for (const group of groups) {
      const durable = group.call_ids.length && group.call_ids.every(id => indexed[id]?.persisted);
      const isArchived = durable && group.call_ids.every(id => archived.has(id));
      // User messages are NEVER evicted; tool-result groups follow bounded rolling retention & archival.
      const required = group.pending || group.messages.some(m => m.role === 'user') || !isArchived;
      if (required) retained.push(...renderGroupMessages(group, { indexed, foldedSet, archivedImagesSet, callArgsById }));
    }
    return retained;
  }
  let recent = 0;
  const retained = [];
  for (const group of [...groups].reverse()) {
    const rendered = renderGroupMessages(group, { indexed, foldedSet, archivedImagesSet, callArgsById });
    const cost = rendered.reduce((n, m) => n + estimateMessageTokens(m), 0);
    const durable = group.call_ids.length && group.call_ids.every(id => indexed[id]?.persisted);
    const required = group.pending || group.messages.some(m => m.role === 'user') || !durable || recent < options.keepRecentTokens;
    if (required) {
      retained.push(rendered);
      recent += cost;
    }
  }
  return retained.reverse().flat();
}

export function planImageBatchPrune(messages, options = {}) {
  const current = messages.filter(m => m.role !== 'compactionSummary' && m.customType !== 'trajectory_working_memory');
  const groups = messageGroups(current);
  const indexed = options.index?.tool_groups ?? {};
  const archivedCallIds = options.archivedCallIds instanceof Set ? options.archivedCallIds : new Set(options.archivedCallIds ?? []);
  const foldedCallIds = options.foldedCallIds instanceof Set ? options.foldedCallIds : new Set(options.foldedCallIds ?? []);
  const archivedImageKeys = new Set(options.archivedImageKeys ?? []);
  const imageHighWatermark =
    Number.isSafeInteger(options.imageHighWatermark) && options.imageHighWatermark > 0
      ? options.imageHighWatermark
      : DEFAULT_IMAGE_HIGH_WATERMARK;
  const imageLowWatermark =
    Number.isSafeInteger(options.imageLowWatermark) && options.imageLowWatermark >= 0
      ? Math.min(options.imageLowWatermark, Math.max(0, imageHighWatermark - 1))
      : Math.min(DEFAULT_IMAGE_LOW_WATERMARK, Math.max(0, imageHighWatermark - 1));
  const forceTarget =
    Number.isSafeInteger(options.forceTargetUnpinnedImages) && options.forceTargetUnpinnedImages >= 0
      ? options.forceTargetUnpinnedImages
      : null;
  const callArgsById = collectToolCallArgs(current);

  let activeUnpinnedCount = 0;
  let activePinnedCount = 0;
  const foldableKeys = [];

  for (const group of groups) {
    const allDurable = group.call_ids.length > 0 && group.call_ids.every(id => indexed[id]?.persisted);
    const isArchived =
      !group.pending &&
      !group.messages.some(m => m.role === 'user') &&
      allDurable &&
      group.call_ids.every(id => archivedCallIds.has(id));
    if (isArchived) continue;
    const rendered = renderGroupMessages(group, {
      indexed,
      foldedSet: foldedCallIds,
      archivedImagesSet: archivedImageKeys,
      callArgsById,
    });
    for (let i = 0; i < rendered.length; i++) {
      const msg = rendered[i];
      const rawMsg = group.messages[i];
      const liveCount = countLiveImagesInMessage(msg);
      if (liveCount === 0) continue;
      const rawRefs = extractFoldableImageRefs(rawMsg, callArgsById);
      if (rawMsg?.role === 'user') {
        activePinnedCount += liveCount;
        continue;
      }
      let liveToolInMsg = 0;
      if (rawRefs.length > 0) {
        for (const ref of rawRefs) {
          const isAlreadyArchived = Boolean(ref.artifactId) && archivedImageKeys.has(ref.key);
          if (isAlreadyArchived) continue;
          liveToolInMsg += 1;
          if (!group.pending && msg?.role === 'toolResult' && ref.artifactId && !archivedImageKeys.has(ref.key)) {
            foldableKeys.push(ref.key);
          }
        }
        if (liveCount > liveToolInMsg) liveToolInMsg = liveCount;
      } else {
        liveToolInMsg = liveCount;
      }
      activeUnpinnedCount += liveToolInMsg;
    }
  }

  const target = forceTarget !== null ? forceTarget : imageLowWatermark;
  const shouldPrune = forceTarget !== null ? activeUnpinnedCount > forceTarget : activeUnpinnedCount > imageHighWatermark;

  let prunedCount = 0;
  if (shouldPrune) {
    for (const key of foldableKeys) {
      if (activeUnpinnedCount <= target) break;
      archivedImageKeys.add(key);
      activeUnpinnedCount -= 1;
      prunedCount += 1;
    }
  }

  return {
    archivedImageKeys,
    prunedCount,
    activeUnpinnedCount,
    activePinnedCount,
  };
}

export function planEpochArchive(messages, options = {}) {
  const current = messages.filter(m => m.role !== 'compactionSummary' && m.customType !== 'trajectory_working_memory');
  const groups = messageGroups(current);
  const indexed = options.index?.tool_groups ?? {};
  const archivedCallIds = new Set(options.archivedCallIds ?? []);
  const foldedCallIds = new Set(options.foldedCallIds ?? []);
  const archivedImageKeys = new Set(options.archivedImageKeys ?? []);
  const keepRecentTokens = options.keepRecentTokens ?? 0;
  const hasExplicitKeepImages = Number.isSafeInteger(options.keepRecentImages) && options.keepRecentImages >= 0;
  const callArgsById = collectToolCallArgs(current);

  // Step 1: Apply bounded rolling tool-result image retention first (never evicts user opening overview).
  const rolling = computeRollingToolImageEvictions(current, {
    index: options.index,
    archivedCallIds,
    archivedImageKeys,
    imageRetentionGroups: options.imageRetentionGroups,
  });
  for (const key of rolling.archivedImageKeys) archivedImageKeys.add(key);

  // Step 2: Archive older durable tool groups outside keepRecentTokens; NEVER drop user groups or pending calls.
  let recent = 0;
  for (const group of [...groups].reverse()) {
    const allDurable = group.call_ids.length > 0 && group.call_ids.every(id => indexed[id]?.persisted);
    const alreadyArchived = !group.messages.some(m => m.role === 'user') && allDurable && group.call_ids.every(id => archivedCallIds.has(id));
    if (alreadyArchived) continue;
    const rendered = renderGroupMessages(group, {
      indexed,
      foldedSet: foldedCallIds,
      archivedImagesSet: archivedImageKeys,
      callArgsById,
    });
    const cost = rendered.reduce((n, m) => n + estimateMessageTokens(m), 0);
    const protectedGroup = group.pending || group.messages.some(m => m.role === 'user') || recent < keepRecentTokens;
    if (protectedGroup) {
      recent += cost;
      continue;
    }
    if (allDurable) {
      for (const id of group.call_ids) {
        archivedCallIds.add(id);
        foldedCallIds.delete(id);
      }
      continue;
    }
    let foldedAny = false;
    for (const id of group.call_ids) {
      if (!indexed[id]?.persisted || foldedCallIds.has(id)) continue;
      foldedCallIds.add(id);
      foldedAny = true;
    }
    if (foldedAny) {
      const foldedRendered = renderGroupMessages(group, {
        indexed,
        foldedSet: foldedCallIds,
        archivedImagesSet: archivedImageKeys,
        callArgsById,
      });
      recent += foldedRendered.reduce((n, m) => n + estimateMessageTokens(m), 0);
    } else {
      recent += cost;
    }
  }

  // Step 3: Prune excess tool-result images above watermarks if needed.
  const imgPlan = planImageBatchPrune(current, {
    index: options.index,
    archivedCallIds,
    foldedCallIds,
    archivedImageKeys,
    imageHighWatermark: options.imageHighWatermark,
    imageLowWatermark: options.imageLowWatermark,
    forceTargetUnpinnedImages: hasExplicitKeepImages ? options.keepRecentImages : null,
  });

  return { archivedCallIds, foldedCallIds, archivedImageKeys: imgPlan.archivedImageKeys };
}

export function archiveDurableCallIds(messages, options = {}) {
  return planEpochArchive(messages, options).archivedCallIds;
}

export function visibleEntry(entry) {
  if (entry.type === 'compaction') {
    return { id: entry.id, type: entry.type, timestamp: entry.timestamp, summary: entry.summary, firstKeptEntryId: entry.firstKeptEntryId };
  }
  const m = entry.message;
  if (entry.type !== 'message' || !m || !['user', 'assistant', 'toolResult'].includes(m.role)) return null;
  const content =
    typeof m.content === 'string'
      ? m.content
      : (m.content ?? []).flatMap(c =>
          c.type === 'text'
            ? [{ type: 'text', text: c.text }]
            : c.type === 'toolCall'
              ? [{ type: 'toolCall', id: c.id, name: c.name, arguments: c.arguments }]
              : c.type === 'image'
                ? [{ type: 'image', mimeType: c.mimeType, storedInSession: true }]
                : []
        );
  return { id: entry.id, timestamp: entry.timestamp, role: m.role, toolName: m.toolName, toolCallId: m.toolCallId, isError: m.isError, content };
}

export function buildAuthoritativeCompactionBinding(memory) {
  const eh = memory?.facts?.execution_head ?? {};
  const gs = memory?.facts?.goal_state ?? {};
  const checkpointId =
    memory?.runtime?.checkpoint_artifact_id ??
    eh?.start_ref?.artifact_ref?.artifact_id ??
    memory?.runtime?.actual_end?.artifact_ref?.artifact_id ??
    null;
  const headRevision =
    (Number.isSafeInteger(eh?.revision) ? eh.revision : null) ??
    (Number.isSafeInteger(memory?.runtime?.head_revision) ? memory.runtime.head_revision : null) ??
    (Number.isSafeInteger(gs?.head_revision) ? gs.head_revision : 0);

  const lastCommit = gs?.hook_state?.last_commit ?? null;
  const lastBatch = gs?.hook_state?.last_batch ?? null;
  const bestBatchCand =
    Array.isArray(lastBatch?.candidates) && lastBatch?.best_candidate_id
      ? lastBatch.candidates.find(c => c?.candidate_id === lastBatch.best_candidate_id) ?? null
      : null;
  const rawBest = memory?.facts?.best_candidate ?? bestBatchCand ?? lastCommit ?? null;
  const bestCandidate =
    rawBest && typeof rawBest === 'object'
      ? {
          candidate_id: rawBest.candidate_id ?? null,
          candidate_handle: rawBest.candidate_handle ?? null,
          batch_ref: rawBest.batch_ref ?? lastBatch?.batch_ref ?? null,
          compiled_digest: rawBest.compiled_digest ?? null,
          qualified_progress_s: rawBest.qualified_progress_s ?? gs?.physics_qualified_progress_s ?? null,
          worst_error_ratio: rawBest.worst_error_ratio ?? null,
          ...(rawBest.physical_facts ? { physical_facts: rawBest.physical_facts } : {}),
        }
      : null;

  const rawHyps =
    (Array.isArray(gs?.falsified_hypotheses) && gs.falsified_hypotheses) ||
    (Array.isArray(gs?.solver_hypotheses) && gs.solver_hypotheses.filter(h => h?.status === 'falsified')) ||
    (Array.isArray(memory?.facts?.falsified_hypotheses) && memory.facts.falsified_hypotheses) ||
    (Array.isArray(memory?.notes?.falsified_hypotheses) && memory.notes.falsified_hypotheses) ||
    [];
  const falsifiedHypotheses = rawHyps.slice(-8).map(h => {
    if (typeof h === 'string') return { hypothesis: h.slice(0, 200), evidence_refs: [] };
    if (!h || typeof h !== 'object') return null;
    return {
      hypothesis: String(h.hypothesis ?? h.claim ?? h.summary ?? h.hypothesis_id ?? '').slice(0, 200),
      evidence_refs: Array.isArray(h.evidence_refs) ? h.evidence_refs.slice(0, 4) : [],
    };
  }).filter(h => h && h.hypothesis);

  return {
    checkpoint_id: checkpointId,
    head_revision: headRevision,
    physics_qualified_progress_s: gs?.physics_qualified_progress_s ?? null,
    delivery_status: gs?.delivery_status ?? null,
    best_candidate: bestCandidate,
    falsified_hypotheses: falsifiedHypotheses,
  };
}

export function trajectoryContext({ directory, config, goal, binding = {}, tools = [], systemPrompt = '', fetchSnapshot, chargeTool, onUsageObserved }) {
  mkdirSync(directory, { recursive: true });
  const memoryPath = join(directory, 'WORKING.json');
  const indexPath = join(directory, 'PROJECTION_INDEX.json');
  const empty = () => ({
    schema: 'trajectory.pi_working_memory.v2',
    notes: { goal: goal ?? '' },
    runtime: {},
    ledger_revision: 0,
    facts: {},
    model_assessments: {},
    active_index: {},
    receipt_ids: [],
    tool_knowledge: {},
    validation_failures: [],
    precommit_review_prompted: [],
  });
  const read = () => {
    try {
      return readJSON(memoryPath, empty());
    } catch {
      const preserved = memoryPath + '.corrupt';
      if (!existsSync(preserved)) writeFileSync(preserved, readFileSync(memoryPath), { mode: 0o600 });
      return { ...empty(), needs_rebuild: true, corruption_evidence: preserved };
    }
  };
  const index = () => readJSON(indexPath, { schema: 'trajectory.pi_projection_index.v1', tool_groups: {}, episodes: {} });
  const save = memory => {
    const headRev = memory?.facts?.execution_head?.revision ?? memory?.runtime?.head_revision ?? memory?.facts?.goal_state?.head_revision ?? 0;
    const bounded = projectBoundedWorkingMemory(memory, config.maxMemoryBytes, headRev);
    atomic(memoryPath, bounded);
    return bounded;
  };
  if (!existsSync(memoryPath)) save(read());
  else if (read().schema !== 'trajectory.pi_working_memory.v2') {
    throw new Error('Legacy working memory requires a new controller session and server decision snapshot');
  }
  const oldKnowledge = read();
  const schemaKeys = new Set(tools.map(t => `${t.name}:${digest(t.parameters)}:${binding.release_id}:${binding.tool_policy_digest}`));
  for (const key of Object.keys(oldKnowledge.tool_knowledge ?? {})) {
    if (!schemaKeys.has(key)) delete oldKnowledge.tool_knowledge[key];
  }
  delete oldKnowledge.generator_knowledge;
  save(oldKnowledge);

  const loadCalibration = idx => ({
    ...defaultCalibrationState(),
    ...(idx?.token_calibration && typeof idx.token_calibration === 'object' ? idx.token_calibration : {}),
  });
  let contextSeq = 0;
  let pendingTurnUsage = null;
  const initialCal = loadCalibration(index());
  let latestMetrics = {
    raw_estimated_input_tokens: 0,
    calibrated_estimated_input_tokens: 0,
    exact_provider_token_count: initialCal.exact_provider_token_count,
    calibration_factor: initialCal.calibration_factor,
  };

  const recordProviderUsage = (usage, { rawEstimatedAtTurn = null, force = false } = {}) => {
    const actualInputTokens = extractProviderInputTokens(usage);
    if (actualInputTokens === null) return loadCalibration(index());
    if (!force && rawEstimatedAtTurn === null && pendingTurnUsage?.consumed) {
      return loadCalibration(index());
    }
    const rawAtTurn =
      Number.isFinite(rawEstimatedAtTurn) && rawEstimatedAtTurn > 0
        ? rawEstimatedAtTurn
        : pendingTurnUsage && !pendingTurnUsage.consumed
          ? pendingTurnUsage.rawTokens
          : null;
    const idx = index();
    const nextCal = updateCalibrationState(loadCalibration(idx), actualInputTokens, rawAtTurn);
    idx.token_calibration = nextCal;
    atomic(indexPath, idx);
    if (pendingTurnUsage && rawEstimatedAtTurn === null) {
      pendingTurnUsage.consumed = true;
    }
    latestMetrics = {
      ...latestMetrics,
      exact_provider_token_count: nextCal.exact_provider_token_count,
      calibration_factor: nextCal.calibration_factor,
    };
    if (typeof onUsageObserved === 'function') {
      onUsageObserved({ ...nextCal, raw_estimated_at_turn: rawAtTurn });
    }
    return nextCal;
  };

  const extension = pi => {
    if (config.localToolAllowlist.includes('trajectory_memory')) {
      pi.registerTool({
        name: 'trajectory_memory',
        label: 'Decision notes',
        description:
          'Read/update operator notes only. Server facts, scoped counterevidence, assessments, execution identity and tool knowledge are preserved independently.',
        parameters: object({ value: { type: 'object' }, replace: { type: 'boolean' } }),
        async execute(_id, args) {
          await chargeTool(_id, 'trajectory_memory');
          const memory = read();
          if (args.value) {
            if (args.replace) memory.notes = { goal: goal ?? '' };
            for (const [key, value] of Object.entries(args.value)) {
              if (value === null) delete memory.notes[key];
              else memory.notes[key] = value;
            }
            save(memory);
          }
          return textResult({ path: memoryPath, ...memory });
        },
      });
    }
    if (config.localToolAllowlist.includes('trajectory_context_history')) {
      pi.registerTool({
        name: 'trajectory_context_history',
        label: 'Recall preserved history',
        description:
          'Read saved visible transcript, including archived episode/tool groups. This never replays a tool. Images are fetched by their original artifact IDs.',
        parameters: object({
          query: { type: 'string' },
          tool: { type: 'string' },
          entry_id: { type: 'string' },
          call_id: { type: 'string' },
          episode_id: { type: 'string' },
          offset: { type: 'integer', minimum: 0 },
          limit: { type: 'integer', minimum: 1, maximum: Math.max(config.historyReadChars, config.historyPageSize) },
        }),
        async execute(_id, args, _signal, _update, ctx) {
          await chargeTool(_id, 'trajectory_context_history');
          const source = ctx.sessionManager.getSessionFile();
          if (args.entry_id) {
            const entry = visibleEntry(ctx.sessionManager.getEntry(args.entry_id) ?? {});
            if (!entry) throw new Error('Unknown history entry');
            const raw = canonical(entry);
            const offset = args.offset ?? 0;
            const limit = Math.min(args.limit ?? config.historyReadChars, config.historyReadChars);
            return textResult({
              source,
              entry_id: args.entry_id,
              offset,
              text: raw.slice(offset, offset + limit),
              next_offset: offset + limit < raw.length ? offset + limit : null,
            });
          }
          const projection = index();
          const wanted = args.episode_id ? new Set(projection.episodes[args.episode_id]?.tool_call_ids ?? []) : null;
          const terms = (args.query ?? '').toLowerCase().split(/\s+/).filter(Boolean);
          const rows = ctx.sessionManager
            .getEntries()
            .map(visibleEntry)
            .filter(Boolean)
            .filter(entry => {
              const calls = Array.isArray(entry.content) ? entry.content.filter(c => c.type === 'toolCall') : [];
              return (
                terms.every(t => canonical(entry).toLowerCase().includes(t)) &&
                (!args.tool || entry.toolName === args.tool || calls.some(c => c.name === args.tool)) &&
                (!args.call_id || entry.toolCallId === args.call_id || calls.some(c => c.id === args.call_id)) &&
                (!wanted || wanted.has(entry.toolCallId) || calls.some(c => wanted.has(c.id)))
              );
            })
            .reverse();
          const offset = args.offset ?? 0;
          const limit = Math.min(args.limit ?? config.historyPageSize, config.historyPageSize);
          return textResult({
            source,
            total: rows.length,
            entries: rows.slice(offset, offset + limit).map(entry => ({
              id: entry.id,
              timestamp: entry.timestamp,
              role: entry.role ?? entry.type,
              tool: entry.toolName,
              preview: canonical(entry.content ?? entry.summary).slice(0, config.historyPreviewChars),
            })),
            next_offset: offset + limit < rows.length ? offset + limit : null,
          });
        },
      });
    }

    pi.on('tool_result', async event => {
      const envelope = { content: event.content, details: event.details, isError: event.isError };
      let { value, receipt } = parseEnvelope(envelope);
      if (!receipt && value?.tool_receipt?.schema === 'trajectory.tool_receipt.v2') receipt = value.tool_receipt;
      const validation = event.details?.validation_receipt;
      if (validation && validateValidationReceipt(validation, binding, event)) {
        const memory = read();
        const idx = index();
        const row = validation.receipt;
        const call = event.toolCallId ?? event.callId;
        const help = row.error?.contract_help ?? {};
        const summary = {
          receipt_id: row.receipt_id,
          tool_name: row.tool_name,
          call_id: call,
          request_sha256: row.request_sha256,
          error_code: row.error?.code ?? row.error?.kind,
          message: row.error?.message,
          issues: (help.issues ?? []).slice(0, 8),
          total_issues: help.total_issues ?? null,
          recovery_action: row.error?.recovery_action,
          receipt_ref: validation.receipt_ref,
          historical_only: true,
          business_state: 'not_asserted',
          retrieve: { tool: 'trajectory_context_history', arguments: { tool: row.tool_name, call_id: call } },
        };
        appendFileSync(join(directory, 'VALIDATION_RECEIPTS.jsonl'), canonical(validation) + '\n', { mode: 0o600 });
        memory.validation_failures = [...(memory.validation_failures ?? []).filter(v => v.receipt_id !== row.receipt_id), summary].slice(-8);
        idx.tool_groups[call] = {
          persisted: true,
          completion_kind: 'validation_rejection',
          validation_receipt_id: row.receipt_id,
          receipt_ref: validation.receipt_ref,
          episode_id: row.episode_id ?? null,
          historical: true,
        };
        if (row.episode_id) {
          const episode = idx.episodes[row.episode_id] ?? { tool_call_ids: [] };
          if (!episode.tool_call_ids.includes(call)) episode.tool_call_ids.push(call);
          idx.episodes[row.episode_id] = episode;
        }
        save(memory);
        atomic(indexPath, idx);
        if (!receipt) return;
      }
      const predictionReport =
        event.details?.schema === 'trajectory.workbench_v2_result.v1' ||
        event.details?.schema === 'trajectory.window_workbench_result.v1'
          ? event.details
          : value;
      if (!receipt && validatePersistedPredictionReport(predictionReport, event)) {
        const idx = index();
        const call = event.toolCallId ?? event.callId;
        const episode = idx.active_episode_id ?? 'global';
        idx.tool_groups[call] = {
          persisted: true,
          completion_kind: 'prediction_report',
          tool_name: event.toolName ?? null,
          result_artifact_id: predictionReport.result_artifact_id,
          start_state_digest: predictionReport.start_state_digest,
          window_s: Array.isArray(predictionReport.window_s) ? predictionReport.window_s : null,
          ...(Number.isSafeInteger(predictionReport.head_revision) ? { head_revision: predictionReport.head_revision } : {}),
          episode_id: episode,
          prediction_only: true,
          historical: true,
        };
        const row = idx.episodes[episode] ?? { tool_call_ids: [] };
        if (!row.tool_call_ids.includes(call)) row.tool_call_ids.push(call);
        idx.episodes[episode] = row;
        if (predictionReport.workbench_snapshot && typeof predictionReport.workbench_snapshot === 'object') {
          idx.workbench_snapshot = predictionReport.workbench_snapshot;
        }
        atomic(indexPath, idx);
        return;
      }
      if (!receipt) return;
      let memory = read();
      let applied = reduceReceipt(memory, receipt, binding);
      if (applied.reason === 'gap' && fetchSnapshot) {
        const snapshotResult = await fetchSnapshot({ episode_id: receipt.episode_id, job_id: value?.job_id });
        const snap = parseEnvelope(snapshotResult).receipt;
        if (!snap?.cache_snapshot) throw new Error('ledger_gap: authoritative compact snapshot unavailable; no facts were discarded');
        reduceReceipt(memory, snap, binding);
        applied = reduceReceipt(memory, receipt, binding);
      }
      if (applied.reason === 'gap') throw new Error('ledger_gap: repair_read status snapshot is required before using this result');
      const idx = index();
      const episode = receipt.episode_id ?? 'global';
      const call = event.toolCallId ?? event.callId;
      if (call) {
        idx.tool_groups[call] = {
          persisted: true,
          event_id: receipt.event_id,
          ledger_revision: receipt.ledger_revision,
          episode_id: episode,
          episode_revision: receipt.episode_revision,
          hypothesis_ids: value?.hypothesis_ids ?? [],
          attempt_ids: value?.attempt_ids ?? [],
          historical: !applied.applied,
        };
        const row = idx.episodes[episode] ?? { tool_call_ids: [] };
        if (!row.tool_call_ids.includes(call)) row.tool_call_ids.push(call);
        idx.episodes[episode] = row;
      }
      delete memory.generator_knowledge;
      if (applied.applied && value?.goal_state && typeof value.goal_state === 'object' && !Array.isArray(value.goal_state)) {
        const hasGoalFromDelta = Boolean(receipt.cache_snapshot?.facts?.goal_state || receipt.cache_delta?.facts?.goal_state);
        if (!hasGoalFromDelta) {
          memory.facts ??= {};
          const prevGs = memory.facts.goal_state;
          const nextGs = { ...value.goal_state };
          if (value?.committed === false && prevGs && typeof prevGs === 'object') {
            if (prevGs.hook_state?.last_commit && nextGs.hook_state?.last_commit?.committed === false) {
              nextGs.hook_state = { ...nextGs.hook_state, last_commit: prevGs.hook_state.last_commit };
            }
            if (prevGs.committed_dynamics_summary && !nextGs.committed_dynamics_summary) {
              nextGs.committed_dynamics_summary = prevGs.committed_dynamics_summary;
            }
          }
          memory.facts.goal_state = nextGs;
        }
      }
      if (memory.facts?.goal_state?.hook_state?.last_commit?.committed === false) {
        const hs = { ...memory.facts.goal_state.hook_state, last_commit: null };
        memory.facts.goal_state = { ...memory.facts.goal_state, hook_state: hs };
      }
      if (Array.isArray(memory.precommit_review_prompted)) {
        memory.precommit_review_prompted = [...new Set(memory.precommit_review_prompted.filter(k => typeof k === 'string' && k))].slice(-256);
      } else {
        memory.precommit_review_prompted = [];
      }
      appendFileSync(join(directory, 'RECEIPTS.jsonl'), canonical({ received_at: new Date().toISOString(), receipt, apply: applied }) + '\n', {
        mode: 0o600,
      });
      const frozen = receipt.cache_snapshot?.facts?.episode?.binding;
      if (frozen) {
        const key = digest({
          task_id: receipt.task_id,
          run_id: receipt.run_id,
          release_id: receipt.release_id,
          episode_id: receipt.episode_id,
          episode_revision: receipt.episode_revision,
          head_revision: receipt.head_revision,
          evaluation: frozen.evaluation_contract_ref,
          target: frozen.task_target_ref,
          prior: frozen.reference_intent_ref,
        });
        idx.snapshots ??= {};
        idx.snapshots[key] = {
          event_id: receipt.event_id,
          episode_id: receipt.episode_id,
          episode_revision: receipt.episode_revision,
          head_revision: receipt.head_revision,
          archive: 'RECEIPTS.jsonl',
          historical: !applied.applied,
        };
      }
      idx.active_episode_id = memory.active_index?.episode_id;
      save(memory);
      atomic(indexPath, idx);
    });

    pi.on('message_end', async event => {
      const msg = event?.message;
      if (msg?.role !== 'assistant') return;
      if (msg.stopReason === 'error' || msg.stopReason === 'aborted') return;
      if (!msg.usage) return;
      recordProviderUsage(msg.usage);
    });

    const imageRetentionGroups = Number.isSafeInteger(config.imageRetentionGroups) && config.imageRetentionGroups >= 0
      ? config.imageRetentionGroups
      : null;
    const eagerImagePrune = Boolean(config.eagerImagePrune);
    const imageHighWatermark =
      Number.isSafeInteger(config.imageHighWatermark) && config.imageHighWatermark > 0
        ? config.imageHighWatermark
        : DEFAULT_IMAGE_HIGH_WATERMARK;
    const imageLowWatermark =
      Number.isSafeInteger(config.imageLowWatermark) && config.imageLowWatermark > 0 && config.imageLowWatermark < imageHighWatermark
        ? config.imageLowWatermark
        : Math.min(DEFAULT_IMAGE_LOW_WATERMARK, Math.max(1, imageHighWatermark - 1));
    const maxSingleToolTextChars =
      Number.isSafeInteger(config.toolOutputMaxChars) && config.toolOutputMaxChars > 0
        ? config.toolOutputMaxChars
        : DEFAULT_TOOL_OUTPUT_MAX_CHARS;
    const STRUCTURED_PROTOCOL_TOOLS = new Set([
      'commit',
      'rewind',
      'finish',
      'trajectory_admit_and_commit',
      'trajectory_rewind',
      'trajectory_finish',
    ]);
    const guardAbnormalToolMessage = msg => {
      if (msg?.role !== 'toolResult' || !Array.isArray(msg.content)) return msg;
      if (STRUCTURED_PROTOCOL_TOOLS.has(msg.toolName)) return msg;
      let changed = false;
      const nextContent = msg.content.map(block => {
        if (block?.type === 'text' && typeof block.text === 'string' && block.text.length > maxSingleToolTextChars) {
          changed = true;
          const totalLen = block.text.length;
          const probeMarker = `\n\n[single_tool_output_guard: omitted ${totalLen} chars from abnormal oversized tool output (${totalLen} chars > ${maxSingleToolTextChars} char limit)]\n\n`;
          const avail = maxSingleToolTextChars - probeMarker.length;
          if (avail < 2) {
            return { ...block, text: block.text.slice(0, maxSingleToolTextChars) };
          }
          const head = Math.floor(avail / 2);
          const tail = avail - head;
          const omitted = totalLen - head - tail;
          if (omitted <= 0) {
            return { ...block, text: block.text.slice(0, maxSingleToolTextChars) };
          }
          const marker = `\n\n[single_tool_output_guard: omitted ${omitted} chars from abnormal oversized tool output (${totalLen} chars > ${maxSingleToolTextChars} char limit)]\n\n`;
          return {
            ...block,
            text: block.text.slice(0, head) + marker + block.text.slice(totalLen - tail),
          };
        }
        return block;
      });
      return changed ? { ...msg, content: nextContent } : msg;
    };

    const formatGoalProgressSummary = mem => {
      const gs = mem?.facts?.goal_state;
      const rawLastCommit = gs?.hook_state?.last_commit ?? gs?.last_commit ?? null;
      const lastCommit = rawLastCommit && typeof rawLastCommit === 'object' && rawLastCommit.committed !== false ? rawLastCommit : null;
      const rawLastDecision = gs?.hook_state?.last_decision ?? gs?.last_decision ?? null;
      const pf = lastCommit?.physical_facts ?? gs?.committed_dynamics_summary?.load_summary ?? mem?.facts?.checkpoint_physical_snapshot ?? null;
      if (!gs && !pf) return '';
      const parts = [];
      if (gs && typeof gs === 'object') {
        const physS = Number.isFinite(gs.physics_qualified_progress_s) ? `${gs.physics_qualified_progress_s.toFixed(3)}s` : 'unmeasured';
        const ge = gs.goal_evidence_progress && typeof gs.goal_evidence_progress === 'object' ? gs.goal_evidence_progress : {};
        const evN = Number.isFinite(ge.evidenced_goals) ? ge.evidenced_goals : 0;
        const totN = Number.isFinite(ge.total_operational_goals)
          ? ge.total_operational_goals
          : Array.isArray(gs.operational_goals)
            ? gs.operational_goals.length
            : 0;
        const ds = typeof gs.delivery_status === 'string' && gs.delivery_status ? gs.delivery_status : 'in_progress';
        parts.push(`physics_qualified_progress_s=${physS}`, `goal_evidence_progress=${evN}/${totN}`, `delivery_status=${ds}`);
        if (typeof gs.stop_target_reached === 'boolean' && (gs.stop_target_s != null || gs.root_goal?.stop_after_reference_s != null || gs.stop_target_reached)) {
          parts.push(`stop_target_reached=${gs.stop_target_reached}`);
        }
        if (typeof gs.ready_for_finish === 'boolean') {
          parts.push(`ready_for_finish=${gs.ready_for_finish}`);
        }
        if (lastCommit && Number.isSafeInteger(lastCommit.head_revision)) {
          parts.push(`last_commit_rev=${lastCommit.head_revision}`);
        }
        if (rawLastDecision && typeof rawLastDecision === 'object' && rawLastDecision.committed === false) {
          parts.push(`last_decision=${rawLastDecision.decision_kind || 'preview'}@rev${rawLastDecision.head_revision ?? '?'}`);
        }
        if (Array.isArray(gs.operational_goals) && gs.operational_goals.length > 0) {
          const unresolved = gs.operational_goals.filter(g => g?.status === 'unresolved').map(g => g.goal_id).filter(Boolean);
          if (unresolved.length > 0) parts.push(`unresolved=${unresolved.slice(0, 6).join(',')}`);
        }
      }
      if (pf && typeof pf === 'object') {
        const pfBits = [];
        for (const k of [
          'seam_wrist_lin_acc_m_s2',
          'seam_joint_step_delta_rad',
          'max_self_pen_mm',
          'max_obj_table_pen_mm',
          'wrist_max_force_n',
          'palm_table_max_force_n',
        ]) {
          const v = pf[k];
          if (typeof v === 'number' && Number.isFinite(v)) pfBits.push(`${k}=${Number(v.toFixed(4))}`);
        }
        if (pfBits.length > 0) parts.push(`physical_facts={${pfBits.join(', ')}}`);
      }
      if (parts.length === 0) return '';
      const line = `GoalProgress: ${parts.join(' | ')}`;
      return line.length <= 600 ? line : line.slice(0, 597) + '...';
    };

    const formatWorkbenchSnapshotSummary = curIdx => {
      const ws = curIdx?.workbench_snapshot;
      if (!ws || typeof ws !== 'object') return '';
      const parts = [];
      if (Array.isArray(ws.workspace_defs) && ws.workspace_defs.length > 0) {
        parts.push(`workspace_defs=[${ws.workspace_defs.slice(0, 16).join(', ')}]`);
      }
      if (Array.isArray(ws.workspace_keys) && ws.workspace_keys.length > 0) {
        parts.push(`workspace_keys=[${ws.workspace_keys.slice(0, 16).join(', ')}]`);
      }
      const bc = ws.best_candidate;
      if (bc && typeof bc === 'object' && bc.batch_ref && bc.cid) {
        const validStr = typeof bc.max_valid_time_s === 'number' ? `${bc.max_valid_time_s.toFixed(3)}s` : 'na';
        const driftStr = typeof bc.wrist_pos_drift_mm === 'number' ? `${bc.wrist_pos_drift_mm.toFixed(1)}mm` : 'na';
        parts.push(`best_cand=${bc.batch_ref}/${bc.cid}(qual=${Boolean(bc.qualified)},valid=${validStr},drift=${driftStr})`);
      }
      if (parts.length === 0) return '';
      const line = `WorkbenchState: ${parts.join(' | ')}`;
      return line.length <= 500 ? line : line.slice(0, 497) + '...';
    };

    const renderCardContent = (mem, curIdx = null) => {
      const prefix =
        'Authoritative server projection; facts do not imply causes. Actual head advances only by verified ExecutionReceiptEvent. Scoped counterevidence and unknowns remain valid until a model assessment changes their scope. Validation failures are completed-call history, never physics evidence or head changes. Re-render archived visuals on demand via python ctx.show(...); inspect local archives via trajectory_context_history when enabled.';
      const goalLine = formatGoalProgressSummary(mem);
      const wbLine = formatWorkbenchSnapshotSummary(curIdx);
      return [prefix, goalLine, wbLine, canonical(mem)].filter(Boolean).join('\n');
    };
    const makeCard = content => ({ role: 'custom', customType: 'trajectory_working_memory', display: false, timestamp: 0, content });

    pi.on('context', async (event, ctx) => {
      let memory = read();
      const idx = index();
      let rebuilt = false;
      if (memory.needs_rebuild) {
        if (!fetchSnapshot) {
          throw new Error('projection_rebuild_requires_snapshot: authoritative snapshot fetcher is unavailable; search is not repeated');
        }
        const snapshotQuery = idx.active_episode_id ? { episode_id: idx.active_episode_id } : {};
        const restored = parseEnvelope(await fetchSnapshot(snapshotQuery)).receipt;
        if (!restored?.cache_snapshot) throw new Error('Authoritative snapshot unavailable for cache recovery');
        reduceReceipt(memory, restored, binding);
        delete memory.needs_rebuild;
        memory = save(memory);
        rebuilt = true;
      }
      if (rebuilt || typeof idx.active_epoch_card !== 'string' || !idx.active_epoch_card) {
        idx.active_epoch_card = renderCardContent(memory, idx);
        atomic(indexPath, idx);
      }
      let card = makeCard(idx.active_epoch_card);
      const fixed = estimateTokens({
        role: 'system',
        content: systemPrompt,
        toolsAdded: tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
      });
      let cardTokens = estimateMessageTokens(card);
      let archivedSet = new Set(Array.isArray(idx.archived_call_ids) ? idx.archived_call_ids : []);
      let foldedSet = new Set(Array.isArray(idx.folded_call_ids) ? idx.folded_call_ids : []);
      let archivedImagesSet = new Set(Array.isArray(idx.archived_image_keys) ? idx.archived_image_keys : []);

      // Check finish delivery on raw messages first, then guard only abnormal oversized single
      // non-protocol tool outputs (PyRUA 1 MiB guard); normal turns stay 100% append-only for KV-cache.
      const deferSoftArchiveCheck = shouldDeferSoftArchiveAfterFinish(event.messages);
      const guardedMessages = event.messages.map(guardAbnormalToolMessage);
      let rollingPrunedCount = 0;
      if (imageRetentionGroups !== null) {
        const rollingCheck = computeRollingToolImageEvictions(guardedMessages, {
          index: idx,
          archivedCallIds: archivedSet,
          archivedImageKeys: archivedImagesSet,
          imageRetentionGroups,
        });
        if (!deferSoftArchiveCheck && rollingCheck.evictedImagesCount > 0) {
          archivedImagesSet = rollingCheck.archivedImageKeys;
          idx.archived_image_keys = [...archivedImagesSet].sort();
          if (idx.token_calibration && typeof idx.token_calibration === 'object') {
            idx.token_calibration = { ...loadCalibration(idx), anchor_valid: false, anchor_raw_tokens: null };
          }
          atomic(indexPath, idx);
          rollingPrunedCount = rollingCheck.evictedImagesCount;
        }
      }

      let selected = decisionMessages(guardedMessages, ctx.sessionManager.getBranch(), memory, {
        index: idx,
        keepRecentTokens: config.keepRecentTokens,
        archivedCallIds: archivedSet,
        foldedCallIds: foldedSet,
        archivedImageKeys: archivedImagesSet,
      });
      const calState = loadCalibration(idx);
      let rawEstimated = fixed + cardTokens + selected.reduce((n, message) => n + estimateMessageTokens(message), 0);
      const preEstimate = computeCalibratedEstimate(rawEstimated, calState);
      let estimated = preEstimate.estimated;
      const baseEpochWatermark =
        config.effectiveInputTokens >= 40000
          ? Math.min(config.effectiveInputTokens - 20000, Math.max(Math.round(config.effectiveInputTokens * 0.85), 155000))
          : Math.max(1, Math.round(config.effectiveInputTokens * 0.85));
      const minArchiveSavingsTokens = Math.min(
        Math.max(config.keepRecentTokens, Math.round(config.effectiveInputTokens * 0.1)),
        Math.max(1, Math.round(config.effectiveInputTokens * 0.25))
      );
      if (estimated <= baseEpochWatermark && Number.isSafeInteger(idx.next_epoch_watermark) && idx.next_epoch_watermark > baseEpochWatermark) {
        delete idx.next_epoch_watermark;
        atomic(indexPath, idx);
      }
      const storedWatermark = Number.isSafeInteger(idx.next_epoch_watermark) ? idx.next_epoch_watermark : baseEpochWatermark;
      const epochWatermark = Math.min(config.effectiveInputTokens, Math.max(baseEpochWatermark, storedWatermark));
      const hardOverflow = estimated > config.effectiveInputTokens;
      const deferSoftArchive = !hardOverflow && deferSoftArchiveCheck;
      let epochArchived = false;
      let epochArchiveSkippedReason = null;
      let epochArchiveNetSavings = null;
      let imageBatchPruned = rollingPrunedCount > 0;
      let imageBatchPrunedCount = rollingPrunedCount;

      if (deferSoftArchive && estimated > epochWatermark) {
        epochArchiveSkippedReason = 'deferred_after_finish_delivery';
      } else if (hardOverflow || estimated > epochWatermark) {
        const explicitKeepRecentImages =
          Number.isSafeInteger(config.keepRecentImages) && config.keepRecentImages >= 0 ? config.keepRecentImages : undefined;
        let plan = planEpochArchive(guardedMessages, {
          index: idx,
          keepRecentTokens: config.keepRecentTokens,
          ...(explicitKeepRecentImages !== undefined ? { keepRecentImages: explicitKeepRecentImages } : {}),
          imageRetentionGroups,
          imageHighWatermark,
          imageLowWatermark,
          archivedCallIds: archivedSet,
          foldedCallIds: foldedSet,
          archivedImageKeys: archivedImagesSet,
        });
        let candidateCardContent = renderCardContent(memory, idx);
        let candidateCard = makeCard(candidateCardContent);
        let candidateCardTokens = estimateMessageTokens(candidateCard);
        let candidateSelected = decisionMessages(guardedMessages, ctx.sessionManager.getBranch(), memory, {
          index: idx,
          keepRecentTokens: config.keepRecentTokens,
          archivedCallIds: plan.archivedCallIds,
          foldedCallIds: plan.foldedCallIds,
          archivedImageKeys: plan.archivedImageKeys,
        });
        let candidateRaw = fixed + candidateCardTokens + candidateSelected.reduce((n, message) => n + estimateMessageTokens(message), 0);
        let candidatePost = computePostArchiveCalibratedEstimate(candidateRaw, rawEstimated, preEstimate, calState);
        let candidateEstimated = candidatePost.estimated;
        if (hardOverflow && candidateEstimated > config.effectiveInputTokens) {
          plan = planEpochArchive(guardedMessages, {
            index: idx,
            keepRecentTokens: config.keepRecentTokens,
            keepRecentImages: HARD_OVERFLOW_MIN_RECENT_IMAGES,
            imageRetentionGroups,
            imageHighWatermark,
            imageLowWatermark,
            archivedCallIds: archivedSet,
            foldedCallIds: foldedSet,
            archivedImageKeys: archivedImagesSet,
          });
          candidateSelected = decisionMessages(guardedMessages, ctx.sessionManager.getBranch(), memory, {
            index: idx,
            keepRecentTokens: config.keepRecentTokens,
            archivedCallIds: plan.archivedCallIds,
            foldedCallIds: plan.foldedCallIds,
            archivedImageKeys: plan.archivedImageKeys,
          });
          candidateRaw = fixed + candidateCardTokens + candidateSelected.reduce((n, message) => n + estimateMessageTokens(message), 0);
          candidatePost = computePostArchiveCalibratedEstimate(candidateRaw, rawEstimated, preEstimate, calState);
          candidateEstimated = candidatePost.estimated;
        }
        const hasNewArchive =
          plan.archivedCallIds.size > archivedSet.size ||
          plan.foldedCallIds.size > foldedSet.size ||
          plan.archivedImageKeys.size > archivedImagesSet.size;
        if (hasNewArchive) {
          const netSavings = estimated - candidateEstimated;
          epochArchiveNetSavings = netSavings;
          const worthInvalidatingCache = hardOverflow ? netSavings > 0 : netSavings >= minArchiveSavingsTokens;
          if (worthInvalidatingCache) {
            const rearmWatermark = Math.min(config.effectiveInputTokens, Math.max(baseEpochWatermark, candidateEstimated + minArchiveSavingsTokens));
            idx.archived_call_ids = [...plan.archivedCallIds].sort();
            idx.folded_call_ids = [...plan.foldedCallIds].sort();
            idx.archived_image_keys = [...plan.archivedImageKeys].sort();
            idx.active_epoch_card = candidateCardContent;
            if (rearmWatermark > baseEpochWatermark) idx.next_epoch_watermark = rearmWatermark;
            else delete idx.next_epoch_watermark;
            if (idx.token_calibration && typeof idx.token_calibration === 'object') {
              idx.token_calibration = { ...calState, anchor_valid: false, anchor_raw_tokens: null };
            }
            atomic(indexPath, idx);
            archivedSet = plan.archivedCallIds;
            foldedSet = plan.foldedCallIds;
            archivedImagesSet = plan.archivedImageKeys;
            card = candidateCard;
            cardTokens = candidateCardTokens;
            selected = candidateSelected;
            rawEstimated = candidateRaw;
            estimated = candidateEstimated;
            epochArchived = true;
          } else {
            epochArchiveSkippedReason = netSavings <= 0 ? 'no_net_reduction' : 'below_min_savings';
          }
        }
      }

      // Independent High/Low Watermark Batch Image Pruning only when explicitly configured;
      // default preserves KV-cache until high-watermark epoch archive or hard overflow.
      const imgCheck = planImageBatchPrune(guardedMessages, {
        index: idx,
        archivedCallIds: archivedSet,
        foldedCallIds: foldedSet,
        archivedImageKeys: archivedImagesSet,
        imageHighWatermark,
        imageLowWatermark,
      });
      const didEagerImagePrune = eagerImagePrune && !epochArchived && !deferSoftArchive && imgCheck.prunedCount > 0;
      if (didEagerImagePrune) {
        const prePruneRaw = rawEstimated;
        const prePruneEst = computeCalibratedEstimate(prePruneRaw, calState);
        idx.archived_image_keys = [...imgCheck.archivedImageKeys].sort();
        if (idx.token_calibration && typeof idx.token_calibration === 'object') {
          idx.token_calibration = { ...loadCalibration(idx), anchor_valid: false, anchor_raw_tokens: null };
        }
        atomic(indexPath, idx);
        archivedImagesSet = imgCheck.archivedImageKeys;
        selected = decisionMessages(guardedMessages, ctx.sessionManager.getBranch(), memory, {
          index: idx,
          keepRecentTokens: config.keepRecentTokens,
          archivedCallIds: archivedSet,
          foldedCallIds: foldedSet,
          archivedImageKeys: archivedImagesSet,
        });
        rawEstimated = fixed + cardTokens + selected.reduce((n, message) => n + estimateMessageTokens(message), 0);
        estimated = computePostArchiveCalibratedEstimate(rawEstimated, prePruneRaw, prePruneEst, calState).estimated;
        imageBatchPruned = true;
        imageBatchPrunedCount += imgCheck.prunedCount;
      }

      contextSeq += 1;
      pendingTurnUsage = { seq: contextSeq, rawTokens: rawEstimated, consumed: false };
      latestMetrics = {
        raw_estimated_input_tokens: rawEstimated,
        calibrated_estimated_input_tokens: estimated,
        exact_provider_token_count: calState.exact_provider_token_count,
        calibration_factor: calState.calibration_factor,
      };
      const activeUnpinnedImagesCount = didEagerImagePrune
        ? imgCheck.activeUnpinnedCount
        : imgCheck.activeUnpinnedCount + imgCheck.prunedCount;
      const report = {
        time: new Date().toISOString(),
        estimator: 'pi_sdk_estimateTokens_calibrated',
        raw_estimated_input_tokens: rawEstimated,
        calibration_factor: calState.calibration_factor,
        estimated_input_tokens: estimated,
        exact_provider_token_count: calState.exact_provider_token_count,
        effective_input_limit: config.effectiveInputTokens,
        output_reserve: config.outputReserveTokens,
        soft_target: config.workingSetTargetTokens,
        base_epoch_watermark: baseEpochWatermark,
        epoch_watermark: epochWatermark,
        min_archive_savings_tokens: minArchiveSavingsTokens,
        epoch_archived: epochArchived,
        epoch_archive_skipped_reason: epochArchiveSkippedReason,
        epoch_archive_net_savings: epochArchiveNetSavings,
        image_retention_groups: imageRetentionGroups,
        image_high_watermark: imageHighWatermark,
        image_low_watermark: imageLowWatermark,
        image_batch_pruned: imageBatchPruned,
        image_batch_pruned_count: imageBatchPrunedCount,
        active_unpinned_images_count: activeUnpinnedImagesCount,
        active_pinned_images_count: imgCheck.activePinnedCount,
        folded_tool_results_count: foldedSet.size,
        archived_images_count: archivedImagesSet.size,
        messages_before: event.messages.length,
        messages_after: selected.length,
        archived_only_after_durable_receipt: true,
        durable_receipt_kinds: ['ledger', 'validation_rejection', 'prediction_report', 'artifact_image'],
        decision_packet_preserved: true,
        exceeded_soft_target: estimated > config.workingSetTargetTokens,
      };
      appendFileSync(join(directory, 'CONTEXT_BUDGET.jsonl'), canonical(report) + '\n', { mode: 0o600 });
      if (estimated > config.effectiveInputTokens) {
        throw new Error(
          'decision_context_requires_paging: mandatory evidence/tool groups exceed available model input; retrieve bounded evidence instead of truncating the current decision'
        );
      }
      return { messages: [card, ...selected] };
    });

    pi.on('session_before_compact', async event => {
      const memory = save(read());
      const idx = index();
      idx.active_epoch_card = renderCardContent(memory, idx);
      delete idx.next_epoch_watermark;
      if (idx.token_calibration && typeof idx.token_calibration === 'object') {
        idx.token_calibration = { ...loadCalibration(idx), anchor_valid: false, anchor_raw_tokens: null };
      }
      pendingTurnUsage = null;
      atomic(indexPath, idx);
      const compactBinding = buildAuthoritativeCompactionBinding(memory);
      return {
        compaction: {
          summary:
            `Server-authoritative decision projection is persisted at ${memoryPath}; ` +
            `checkpoint_id=${compactBinding.checkpoint_id ?? 'none'}, head_revision=${compactBinding.head_revision}. ` +
            `AuthoritativeCompactionBinding: ${canonical(compactBinding)}\n${canonical(memory)}`,
          firstKeptEntryId: event.preparation.firstKeptEntryId,
          tokensBefore: event.preparation.tokensBefore,
          details: {
            strategy: 'ledger_projection_v2',
            archive_index: indexPath,
            unstructured_replacement_forbidden: true,
            ...compactBinding,
          },
        },
      };
    });
  };
  extension.recordProviderUsage = recordProviderUsage;
  extension.getTokenMetrics = () => ({ ...latestMetrics });
  extension.getCalibrationState = () => loadCalibration(index());
  return extension;
}
