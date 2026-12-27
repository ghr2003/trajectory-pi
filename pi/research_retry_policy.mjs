/**
 * Shared SSOT retry policy & infrastructure-outage error helpers for the research orchestrator.
 *
 * Keeps default retry behavior 100% backward-compatible with fast unit tests while allowing
 * live overnight configs (`config.llm.retry_delays_ms` / `config.llm.retry_max_attempts`)
 * to explicitly configure auditable backoff schedules that ride out brief proxy/network blips.
 */

// Legacy defaults preserved verbatim for backward-compatible unit test runtimes:
// - Turn LLM calls: 3 attempts (1s, 2s backoff) as in original runMultiTurnSession.
// - Visual judge calls: 2 attempts (1.5s backoff) as in original executePairedSnapshotEvaluation.
export const DEFAULT_RESEARCH_LLM_RETRY_POLICY = Object.freeze({
  max_attempts: 3,
  retry_delays_ms: Object.freeze([1000, 2000]),
});

export const DEFAULT_VISUAL_JUDGE_RETRY_POLICY = Object.freeze({
  max_attempts: 2,
  retry_delays_ms: Object.freeze([1500]),
});

// Auditable safety bounds against accidental misconfiguration (e.g. infinite retry loops or multi-hour sleeps):
// - 20 attempts caps worst-case per-turn call amplification under max_model_calls accounting.
// - 600_000 ms (10 min) caps any single backoff sleep below typical per-cell wall_timeout_s (1500s).
// - 30_000 ms caps default exponential growth when only retry_max_attempts is supplied, matching pass1-retry.mjs.
// - 2 consecutive cells with exhausted transient LLM outages trips the eval circuit breaker: a single isolated
//   cell transient error still yields a normal per-arm 'undecided' verdict (P0-2), while >= 2 back-to-back cells
//   proves a sustained outage rather than single-request noise.
export const MAX_ALLOWED_RETRY_ATTEMPTS = 20;
export const MAX_ALLOWED_RETRY_DELAY_MS = 600_000;
export const DEFAULT_MAX_EXPONENTIAL_DELAY_MS = 30_000;
export const DEFAULT_EVAL_CONSECUTIVE_OUTAGE_THRESHOLD = 2;

const MAX_PRIOR_OUTAGE_ATTEMPTS = 999_999;
const STRICT_EVAL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

function isStrictNonNegativeFiniteNumber(v) {
  return typeof v === 'number' && Number.isFinite(v) && v >= 0;
}

function isStrictPositiveSafeInt(v) {
  return typeof v === 'number' && Number.isSafeInteger(v) && v >= 1;
}

/**
 * Resolve & strictly validate transient LLM retry policy from `llmConfig`.
 * Rejects non-numeric/boolean/string/NaN/negative/sparse/prototype-inherited/out-of-range inputs fail-closed.
 */
export function resolveResearchLlmRetryPolicy(
  llmConfig = null,
  fallbackPolicy = DEFAULT_RESEARCH_LLM_RETRY_POLICY,
) {
  const cfg = llmConfig && typeof llmConfig === 'object' ? llmConfig : {};
  const hasDelays = Object.hasOwn(cfg, 'retry_delays_ms')
    && cfg.retry_delays_ms !== undefined
    && cfg.retry_delays_ms !== null;
  const hasMaxAttempts = Object.hasOwn(cfg, 'retry_max_attempts')
    && cfg.retry_max_attempts !== undefined
    && cfg.retry_max_attempts !== null;

  if (!hasDelays && !hasMaxAttempts) {
    return Object.freeze({
      max_attempts: fallbackPolicy.max_attempts,
      retry_delays_ms: Object.freeze([...fallbackPolicy.retry_delays_ms]),
    });
  }

  let validatedDelays = null;
  if (hasDelays) {
    if (!Array.isArray(cfg.retry_delays_ms)) {
      throw new Error(
        `Invalid llm.retry_delays_ms: expected array of non-negative finite numbers, got ${JSON.stringify(cfg.retry_delays_ms)}`,
      );
    }
    validatedDelays = [];
    for (let idx = 0; idx < cfg.retry_delays_ms.length; idx += 1) {
      if (!Object.hasOwn(cfg.retry_delays_ms, idx)) {
        throw new Error(`Invalid llm.retry_delays_ms[${idx}]: sparse array hole is not allowed`);
      }
      const v = cfg.retry_delays_ms[idx];
      if (!isStrictNonNegativeFiniteNumber(v) || v > MAX_ALLOWED_RETRY_DELAY_MS) {
        throw new Error(
          `Invalid llm.retry_delays_ms[${idx}]: expected finite number in [0, ${MAX_ALLOWED_RETRY_DELAY_MS}], got ${JSON.stringify(v)}`,
        );
      }
      validatedDelays.push(Math.floor(v));
    }
  }

  let maxAttempts;
  if (hasMaxAttempts) {
    if (!isStrictPositiveSafeInt(cfg.retry_max_attempts) || cfg.retry_max_attempts > MAX_ALLOWED_RETRY_ATTEMPTS) {
      throw new Error(
        `Invalid llm.retry_max_attempts: expected integer in [1, ${MAX_ALLOWED_RETRY_ATTEMPTS}], got ${JSON.stringify(cfg.retry_max_attempts)}`,
      );
    }
    maxAttempts = cfg.retry_max_attempts;
  } else {
    maxAttempts = validatedDelays.length + 1;
    if (maxAttempts > MAX_ALLOWED_RETRY_ATTEMPTS) {
      throw new Error(
        `Invalid llm.retry_delays_ms: length ${validatedDelays.length} implies ${maxAttempts} attempts > max ${MAX_ALLOWED_RETRY_ATTEMPTS}`,
      );
    }
  }

  const neededDelays = Math.max(0, maxAttempts - 1);
  if (neededDelays === 0) {
    return Object.freeze({ max_attempts: 1, retry_delays_ms: Object.freeze([]) });
  }

  if (validatedDelays !== null) {
    if (validatedDelays.length === 0) {
      throw new Error(
        `Invalid llm.retry_delays_ms: cannot be empty when retry_max_attempts=${maxAttempts} (> 1)`,
      );
    }
    const expanded = [];
    for (let i = 0; i < neededDelays; i += 1) {
      expanded.push(validatedDelays[Math.min(i, validatedDelays.length - 1)]);
    }
    return Object.freeze({ max_attempts: maxAttempts, retry_delays_ms: Object.freeze(expanded) });
  }

  // Only retry_max_attempts specified: start from fallback delays then double up to DEFAULT_MAX_EXPONENTIAL_DELAY_MS cap.
  const baseDelays = [...fallbackPolicy.retry_delays_ms];
  const expanded = [];
  for (let i = 0; i < neededDelays; i += 1) {
    if (i < baseDelays.length) {
      expanded.push(baseDelays[i]);
    } else {
      const prev = expanded.length > 0 ? expanded[expanded.length - 1] : 1000;
      expanded.push(Math.min(DEFAULT_MAX_EXPONENTIAL_DELAY_MS, Math.max(1000, prev * 2)));
    }
  }
  return Object.freeze({ max_attempts: maxAttempts, retry_delays_ms: Object.freeze(expanded) });
}

/**
 * Compute bounded backoff delay (ms) after 1-indexed failed `attempt`.
 * Fails closed to 0 when `remWallMs` is non-positive, NaN, null, -Infinity, or non-numeric.
 */
export function computeRetryDelayMs(policy, attempt, remWallMs = Infinity) {
  if (!policy || !Number.isInteger(attempt) || attempt < 1 || attempt >= policy.max_attempts) {
    return 0;
  }
  const delays = Array.isArray(policy.retry_delays_ms) ? policy.retry_delays_ms : [];
  if (delays.length === 0) return 0;
  const rawMs = Number(delays[Math.min(attempt - 1, delays.length - 1)] || 0);
  if (!Number.isFinite(rawMs) || rawMs <= 0) return 0;
  if (remWallMs === Infinity) {
    return Math.floor(rawMs);
  }
  if (typeof remWallMs !== 'number' || !Number.isFinite(remWallMs) || remWallMs <= 0) {
    return 0;
  }
  return Math.max(0, Math.min(Math.floor(rawMs), Math.floor(remWallMs)));
}

/**
 * Single source of truth (SSOT) classifier for transient LLM infrastructure outages across BOTH
 * `executePairedSnapshotEvaluation` (eval circuit breaker) and `stepResearchLoopOnce` (turn-0 wave recovery).
 * Covers BOTH `llm_error` AND `wall_budget_exhausted` caused by a hung/repeatedly-failing transient LLM request.
 */
export function isTransientLlmOutageError(err, isTransientFn = null) {
  if (!err || typeof err !== 'object') return false;
  const stopReason = String(err.stop_reason || 'infra_error');
  if (stopReason !== 'llm_error' && stopReason !== 'wall_budget_exhausted') {
    return false;
  }
  return Boolean(
    err.transient_llm_error === true
    || (typeof isTransientFn === 'function' && isTransientFn(err)),
  );
}

/**
 * Typed error raised by `executePairedSnapshotEvaluation` when a sustained transient
 * infrastructure outage trips the consecutive-cell circuit breaker, preventing silent
 * `evaluated_pairs` poisoning while preserving exact partial cost accounting.
 */
export function createEvalOutageAbortError(message, details = {}) {
  const err = new Error(String(message || 'Paired evaluation aborted due to sustained transient LLM infrastructure outage'));
  err.code = 'EVAL_INFRA_OUTAGE';
  err.eval_id = details.eval_id ?? null;
  err.eval_root = details.eval_root ?? null;
  err.pair_key = details.pair_key ?? null;
  err.aborted_after_cell = details.aborted_after_cell ?? null;
  err.consecutive_transient_outages = Number(details.consecutive_transient_outages || 0);
  err.partial_eval_summary = details.partial_eval_summary ?? { session_costs: {}, judge_results: [] };
  return err;
}

export function isEvalOutageAbortError(err) {
  return Boolean(err && typeof err === 'object' && err.code === 'EVAL_INFRA_OUTAGE');
}

/**
 * Typed error raised by `runResearchGatekeeper` when transient LLM retries exhaust.
 * Preserves exact partial cost accounting without writing a fake code `REJECT` verdict,
 * burning `consecutive_gatekeeper_rejections`, or wiping the Research Agent workspace.
 */
export function createGatekeeperOutageError(message, details = {}) {
  const err = new Error(String(message || 'Gatekeeper aborted due to transient LLM infrastructure outage'));
  err.code = 'GATEKEEPER_INFRA_OUTAGE';
  err.transient = true;
  err.snapshot_id = details.snapshot_id ?? null;
  err.task_id = details.task_id ?? null;
  err.abort_path = details.abort_path ?? null;
  err.outage_reason = String(details.outage_reason || err.message);
  err.cost = details.cost ?? {
    model_calls: 0,
    total_tokens: 0,
    input_tokens: 0,
    output_tokens: 0,
    provider_cost_usd: 0,
    provider_cost_complete: true,
    usage_complete: true,
    wall_s: 0,
  };
  return err;
}

export function isGatekeeperOutageError(err) {
  return Boolean(err && typeof err === 'object' && err.code === 'GATEKEEPER_INFRA_OUTAGE');
}

/**
 * Typed error raised by `runResearchGatekeeper` on non-transient infrastructure/auth errors
 * (e.g. HTTP 401/403, invalid API key, provider misconfiguration) so infra failures never
 * forge a false code `REJECT` verdict against the Research Agent.
 */
export function createGatekeeperInfraError(message, details = {}) {
  const err = new Error(String(message || 'Gatekeeper failed due to non-transient infrastructure or auth error'));
  err.code = 'GATEKEEPER_INFRA_ERROR';
  err.transient = false;
  err.snapshot_id = details.snapshot_id ?? null;
  err.task_id = details.task_id ?? null;
  err.abort_path = details.abort_path ?? null;
  err.infra_reason = String(details.infra_reason || err.message);
  err.cost = details.cost ?? {
    model_calls: 0,
    total_tokens: 0,
    input_tokens: 0,
    output_tokens: 0,
    provider_cost_usd: 0,
    provider_cost_complete: true,
    usage_complete: true,
    wall_s: 0,
  };
  return err;
}

export function isGatekeeperInfraError(err) {
  return Boolean(err && typeof err === 'object' && err.code === 'GATEKEEPER_INFRA_ERROR');
}

/**
 * Typed error raised by `runResearchGatekeeper` when remaining global turn budget cannot
 * satisfy a mandatory custom probe turn (`custom_probe_required === true && max_llm_turns < 2`).
 */
export function createGatekeeperBudgetError(message, details = {}) {
  const err = new Error(String(message || 'Insufficient remaining budget for mandatory Gatekeeper custom probe'));
  err.code = 'GATEKEEPER_BUDGET_INSUFFICIENT';
  err.snapshot_id = details.snapshot_id ?? null;
  err.task_id = details.task_id ?? null;
  err.reason = String(details.reason || 'budget_insufficient_for_gatekeeper_custom_probe');
  err.cost = details.cost ?? {
    model_calls: 0,
    total_tokens: 0,
    input_tokens: 0,
    output_tokens: 0,
    provider_cost_usd: 0,
    provider_cost_complete: true,
    usage_complete: true,
    wall_s: 0,
  };
  return err;
}

export function isGatekeeperBudgetError(err) {
  return Boolean(err && typeof err === 'object' && err.code === 'GATEKEEPER_BUDGET_INSUFFICIENT');
}

/**
 * Format deterministic, non-colliding eval_id (`<= 96` chars, valid under EVAL_ID_RE, zero `..`)
 * with `_r<N>` suffix for outage retries. Always preserves the 10-char `pairKey` prefix AND retry
 * suffix intact by truncating ONLY the `snapshotId` segment when needed.
 */
export function formatEvalAttemptId(snapshotId, pairKey, priorOutageAttempts = 0) {
  if (
    typeof priorOutageAttempts !== 'number'
    || !Number.isSafeInteger(priorOutageAttempts)
    || priorOutageAttempts < 0
    || priorOutageAttempts > MAX_PRIOR_OUTAGE_ATTEMPTS
  ) {
    throw new Error(
      `Invalid priorOutageAttempts: expected safe integer in [0, ${MAX_PRIOR_OUTAGE_ATTEMPTS}], got ${JSON.stringify(priorOutageAttempts)}`,
    );
  }
  const suffix = priorOutageAttempts > 0 ? `_r${priorOutageAttempts + 1}` : '';
  const pkPart = String(pairKey || '')
    .slice(0, 10)
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const pkSegment = pkPart ? `_${pkPart}` : '';

  const prefix = 'eval_';
  const maxSnapLen = Math.max(1, 96 - prefix.length - pkSegment.length - suffix.length);
  const cleanSnap = String(snapshotId || '')
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/\.{2,}/g, '_')
    .replace(/^[._-]+|[._-]+$/g, '')
    .slice(0, maxSnapLen)
    .replace(/[._-]+$/g, '') || 'snap';

  const out = `${prefix}${cleanSnap}${pkSegment}${suffix}`;
  if (!STRICT_EVAL_ID_RE.test(out) || out.includes('..')) {
    throw new Error(`formatEvalAttemptId produced invalid eval_id: ${JSON.stringify(out)}`);
  }
  return out;
}
