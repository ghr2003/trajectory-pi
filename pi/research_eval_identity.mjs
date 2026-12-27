/**
 * Single Source of Truth (SSOT) for paired evaluation cell identities, normalized plan digests,
 * and lossless visual-attempt cost aggregation across research_eval.mjs and research_loop.mjs.
 */
import { createHash } from 'node:crypto';

function canonicalSort(value) {
  if (Array.isArray(value)) return value.map(canonicalSort);
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.keys(value)
        .sort()
        .map(k => [k, canonicalSort(value[k])]),
    );
  }
  return value;
}

export function canonicalSha256(obj) {
  return createHash('sha256').update(JSON.stringify(canonicalSort(obj))).digest('hex');
}

export function normalizeSeed(raw, fallback = 0) {
  if (raw === null || raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n) || !Number.isInteger(n)) {
    throw new Error(`Invalid seed value ${JSON.stringify(raw)}: expected finite integer`);
  }
  return n;
}

export function normalizeAttempt(raw, fallback = 1) {
  if (raw === null || raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1) {
    throw new Error(`Invalid attempt value ${JSON.stringify(raw)}: expected positive integer >= 1`);
  }
  return n;
}

export function sanitizeSlugToken(raw) {
  const s = String(raw ?? '').trim().replace(/[^A-Za-z0-9._-]+/g, '_');
  if (!s) throw new Error(`Empty identifier token: ${JSON.stringify(raw)}`);
  return s;
}

export function canonicalPairCellId({ caseId, seed = 0 }) {
  return `${String(caseId)}:s${normalizeSeed(seed, 0)}`;
}

export function canonicalCellId({ group, caseId, seed = 0, attempt = 1 }) {
  const g = String(group || '').trim().toUpperCase();
  if (g !== 'A' && g !== 'B') {
    throw new Error(`Invalid arm group ${JSON.stringify(group)}: expected 'A' or 'B'`);
  }
  return `${g}:${String(caseId)}:s${normalizeSeed(seed, 0)}:a${normalizeAttempt(attempt, 1)}`;
}

export function canonicalCellSlug({ group, caseId, seed = 0, attempt = 1 }) {
  const g = String(group || '').trim().toUpperCase();
  if (g !== 'A' && g !== 'B') {
    throw new Error(`Invalid arm group ${JSON.stringify(group)}: expected 'A' or 'B'`);
  }
  return `${g}_${sanitizeSlugToken(caseId)}_s${normalizeSeed(seed, 0)}_a${normalizeAttempt(attempt, 1)}`;
}

/**
 * Expand and validate paired case specifications so every (case_id, seed) row carries
 * an explicit unique `pair_cell_id`, integer `seed`, and `repeat_index`.
 */
export function expandPlannedCaseSpecs(caseSpecs) {
  if (!Array.isArray(caseSpecs) || caseSpecs.length === 0) {
    throw new Error('Paired evaluation requires a non-empty caseSpecs array');
  }
  const seen = new Set();
  const repeatCountByCase = new Map();
  return caseSpecs.map((raw, idx) => {
    if (!raw || typeof raw !== 'object') {
      throw new Error(`Invalid caseSpec at index ${idx}`);
    }
    const cid = String(raw.case_id || '').trim();
    if (!cid) {
      throw new Error(`caseSpec at index ${idx} missing non-empty case_id`);
    }
    const seed = normalizeSeed(raw.seed, idx);
    const pairCellId = canonicalPairCellId({ caseId: cid, seed });
    if (seen.has(pairCellId)) {
      throw new Error(`Duplicate planned (case_id, seed) cell in caseSpecs: ${pairCellId}`);
    }
    seen.add(pairCellId);
    const repIdx = repeatCountByCase.get(cid) ?? 0;
    repeatCountByCase.set(cid, repIdx + 1);
    return {
      ...raw,
      case_id: cid,
      seed,
      repeat_index: repIdx,
      pair_cell_id: pairCellId,
    };
  });
}

/**
 * Compute a deterministic, versioned plan digest binding snapshot, expanded case/seed rows,
 * scope, code/A1 digests, solve budget, LLM settings, and protocol digest.
 */
export function computeNormalizedPlanDigest({
  snapshotId,
  caseSpecs = null,
  caseIds = null,
  scope,
  w1Sha = '',
  a1Sha = '',
  solveBudget = null,
  llmConfig = null,
  protocolDigest = '',
  evalTier = null,
  solveVisualCheck = null,
  earlyStopOnRegression = false,
}) {
  let normRows;
  if (Array.isArray(caseSpecs) && caseSpecs.length > 0) {
    normRows = expandPlannedCaseSpecs(caseSpecs)
      .map(c => ({
        case_id: c.case_id,
        seed: c.seed,
        start_state_sha256: c.start_state_sha256 || null,
        expected_clocks_sha256: c.expected_clocks_sha256 || null,
        evaluation_contract_sha256: c.evaluation_contract_sha256 || null,
      }))
      .sort((a, b) => (a.case_id === b.case_id ? a.seed - b.seed : a.case_id.localeCompare(b.case_id)));
  } else {
    normRows = [...new Set((caseIds || []).map(String))]
      .sort()
      .map((cid, idx) => ({ case_id: cid, seed: idx }));
  }

  const normLlm = llmConfig && typeof llmConfig === 'object'
    ? {
        provider: llmConfig.provider ?? null,
        model: llmConfig.model ?? null,
        thinking: llmConfig.thinking ?? null,
        ...(llmConfig.base_url ? { base_url: String(llmConfig.base_url) } : {}),
        ...(llmConfig.api ? { api: String(llmConfig.api) } : {}),
      }
    : null;

  return canonicalSha256({
    schema: 'trajectory.research_pair_plan_digest.v2',
    snapshot_id: String(snapshotId || ''),
    scope: String(scope || ''),
    eval_tier: evalTier ? String(evalTier) : null,
    protocol_digest: String(protocolDigest || ''),
    w1_tree_sha256: String(w1Sha || ''),
    a1_tree_sha256: String(a1Sha || ''),
    cases: normRows,
    solve_budget: solveBudget && typeof solveBudget === 'object' ? solveBudget : null,
    llm: normLlm,
    ...(solveVisualCheck && solveVisualCheck.enabled ? { solve_visual_check: solveVisualCheck } : {}),
    ...(earlyStopOnRegression && String(scope || '') === 'blind_val_loop' ? { early_stop_on_regression: true } : {}),
  });
}

/**
 * Aggregate all visual-judge attempts losslessly without dropping earlier failed/retried attempts.
 */
export function aggregateVisualAttempts(attempts) {
  const rows = Array.isArray(attempts) ? attempts.filter(a => a && typeof a === 'object') : [];
  if (rows.length === 0) {
    return {
      attempts: [],
      n_attempts: 0,
      total_tokens: 0,
      observed_total_tokens: 0,
      input_tokens: 0,
      output_tokens: 0,
      provider_cost_usd: 0,
      observed_provider_cost_usd: 0,
      provider_cost_complete: true,
      latency_ms: 0,
      usage_complete: true,
    };
  }
  const _finiteOpt = v => (v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null);
  let observedTotalTokens = 0;
  let observedInputTokens = 0;
  let observedOutputTokens = 0;
  let observedProviderCostUsd = 0;
  let anyProviderCostPresent = false;
  let providerCostComplete = true;
  let anyInputMissing = false;
  let anyOutputMissing = false;
  let latencyMs = 0;
  let usageComplete = true;
  for (const a of rows) {
    const lat = _finiteOpt(a.latency_ms);
    if (lat !== null && lat > 0) latencyMs += lat;
    const tTok = _finiteOpt(a.total_tokens);
    const iTok = _finiteOpt(a.input_tokens);
    const oTok = _finiteOpt(a.output_tokens);
    const cUsd = _finiteOpt(a.provider_cost_usd);
    if (cUsd !== null && cUsd >= 0) {
      observedProviderCostUsd += cUsd;
      anyProviderCostPresent = true;
    }
    if (a.provider_cost_complete === false) {
      providerCostComplete = false;
    }
    if (tTok !== null && tTok >= 0) {
      observedTotalTokens += tTok;
    } else if (iTok !== null && oTok !== null && iTok >= 0 && oTok >= 0) {
      observedTotalTokens += iTok + oTok;
    }
    if (a.usage_complete === false || tTok === null) {
      usageComplete = false;
    }
    if (iTok !== null && iTok >= 0) {
      observedInputTokens += iTok;
    } else {
      anyInputMissing = true;
    }
    if (oTok !== null && oTok >= 0) {
      observedOutputTokens += oTok;
    } else {
      anyOutputMissing = true;
    }
  }
  const obsCostRounded = Number(observedProviderCostUsd.toFixed(8));
  return {
    attempts: rows,
    n_attempts: rows.length,
    total_tokens: usageComplete ? observedTotalTokens : null,
    observed_total_tokens: observedTotalTokens,
    input_tokens: (usageComplete && !anyInputMissing) ? observedInputTokens : null,
    output_tokens: (usageComplete && !anyOutputMissing) ? observedOutputTokens : null,
    observed_input_tokens: observedInputTokens,
    observed_output_tokens: observedOutputTokens,
    provider_cost_usd: providerCostComplete ? (anyProviderCostPresent ? obsCostRounded : 0) : null,
    observed_provider_cost_usd: obsCostRounded,
    provider_cost_complete: providerCostComplete,
    latency_ms: Number(latencyMs.toFixed(3)),
    usage_complete: usageComplete,
  };
}
