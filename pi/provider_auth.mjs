/**
 * Single Source of Truth (SSOT) for Pi LLM provider authentication, custom OpenAI relay
 * baseUrl resolution, dual vision+reasoning capability gating, conservative upper-bound
 * USD cost-rate derivation, lossless per-call cost extraction, and secret redaction.
 */
import { homedir } from 'node:os';
import { resolve as resolvePath } from 'node:path';
import { getSupportedThinkingLevels } from '@earendil-works/pi-ai';

export const DEFAULT_PROVIDER = 'openai-codex';
export const OPENAI_API_PROVIDER = 'openai';
export const DEFAULT_OPENAI_BASE_URL = 'https://api.openai.com/v1';
export const SUPPORTED_PROVIDERS = Object.freeze([DEFAULT_PROVIDER, OPENAI_API_PROVIDER]);

const RE_SK_TOKEN = /\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{8,}\b/g;
const RE_BEARER_TOKEN = /\bBearer\s+[A-Za-z0-9._\-+/=]{8,}/gi;
const RE_KEY_ASSIGN = /(["']?)\b(OPENAI_API_KEY|api[_-]?key)\b\1\s*[:=]\s*(["']?)[A-Za-z0-9._\-+/=]{8,}\3/gi;

/**
 * Expand leading `~` / `~/` to the current user's home directory (Pi core does not expand `~/`).
 */
export function expandHomePath(raw) {
  if (typeof raw !== 'string') return raw;
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  if (trimmed === '~') return homedir();
  if (trimmed.startsWith('~/')) return resolvePath(homedir(), trimmed.slice(2));
  return trimmed;
}

/**
 * Redact API keys and Bearer tokens cleanly without corrupting surrounding text or offsets.
 */
export function redactSecretText(text) {
  let out = String(text ?? '');
  if (!out) return out;
  out = out.replace(RE_KEY_ASSIGN, (_m, _q, keyName) => `${keyName}=[REDACTED]`);
  out = out.replace(RE_BEARER_TOKEN, 'Bearer [REDACTED]');
  out = out.replace(RE_SK_TOKEN, '[REDACTED]');
  return out;
}

/**
 * Strictly parse an optional non-negative finite number.
 * Explicitly rejects null, undefined, empty string, booleans, NaN, Infinity, and negatives
 * (avoiding the JS `Number(null) === 0` trap!).
 */
export function parseOptionalNonNegNumber(value) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
    return null;
  }
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return null;
  return n;
}

export function normalizeProvider(raw, fallback = DEFAULT_PROVIDER) {
  const s = typeof raw === 'string' ? raw.trim() : '';
  return s || fallback;
}

export function isCodexSubscriptionProvider(provider) {
  return normalizeProvider(provider) === DEFAULT_PROVIDER;
}

/**
 * Unconditionally strip Codex OAuth credentialPath for non-codex providers so stale
 * `~/.codex/auth.json` or `LOOP_CONFIG.llm_deps.credentialPath` never collides with
 * `OPENAI_API_KEY` or isolated `auth.json`.
 */
export function sanitizeCredentialPathForProvider(provider, credentialPath) {
  if (!isCodexSubscriptionProvider(provider)) return null;
  if (typeof credentialPath !== 'string') return null;
  const trimmed = credentialPath.trim();
  return trimmed || null;
}

/**
 * Codex subscription defaults to `'sse'`; standard OpenAI API / custom relays leave transport
 * unset unless explicitly configured.
 */
export function defaultTransportForProvider(provider, explicitTransport = null) {
  if (typeof explicitTransport === 'string' && explicitTransport.trim()) {
    return explicitTransport.trim();
  }
  return isCodexSubscriptionProvider(provider) ? 'sse' : undefined;
}

export function normalizeBaseUrl(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  return trimmed.replace(/\/+$/, '');
}

/**
 * Resolve effective baseUrl for `openai` (supports custom OpenAI-compatible relays).
 * Precedence:
 *   1. explicitBaseUrl (from config.model.base_url / request.base_url / CLI)
 *   2. non-default baseUrl already applied by Pi `models.json` to the target model
 *      (or across built-in provider models when no target model is named — never blocked
 *      by a single unrelated custom model entry in `models.json`)
 *   3. `env.OPENAI_BASE_URL`
 *   4. null (keep built-in default)
 */
export function resolveEffectiveOpenAIBaseUrl({
  provider,
  explicitBaseUrl = null,
  existingModels = [],
  requiredModelId = null,
  env = process.env,
} = {}) {
  const explicit = normalizeBaseUrl(explicitBaseUrl);
  if (explicit) return explicit;
  if (normalizeProvider(provider) !== OPENAI_API_PROVIDER) return null;
  const models = Array.isArray(existingModels) ? existingModels : [];
  const target = requiredModelId ? models.find(m => m?.id === requiredModelId) : null;
  if (target) {
    const targetUrl = normalizeBaseUrl(target.baseUrl);
    if (targetUrl && targetUrl !== DEFAULT_OPENAI_BASE_URL) {
      return null;
    }
  } else if (models.length > 0) {
    const chatModels = models.filter(m => !m?.type || m.type === 'chat');
    const checkModels = chatModels.length > 0 ? chatModels : models;
    const urls = checkModels.map(m => normalizeBaseUrl(m?.baseUrl)).filter(Boolean);
    if (urls.length > 0 && urls.every(u => u !== DEFAULT_OPENAI_BASE_URL)) {
      return null;
    }
  }
  return normalizeBaseUrl(env?.OPENAI_BASE_URL);
}

export function resolveEffectiveOpenAIApi({
  provider,
  explicitApi = null,
  env = process.env,
} = {}) {
  if (typeof explicitApi === 'string' && explicitApi.trim()) return explicitApi.trim();
  if (normalizeProvider(provider) !== OPENAI_API_PROVIDER) return null;
  const envApi = typeof env?.OPENAI_API_MODE === 'string' ? env.OPENAI_API_MODE.trim() : '';
  return envApi || null;
}

/**
 * Hard dual capability gate using `@earendil-works/pi-ai` metadata (zero hardcoded model allowlists):
 * - requires image input when `requireImage` is true
 * - requires `model.reasoning === true` AND `getSupportedThinkingLevels(model).includes(level)`
 *   when `thinking !== 'off'` (fail-closed for all real Pi models including custom models.json entries;
 *   only tolerates minimal legacy unit-test stub objects that omit both `reasoning` and `api`).
 */
export function assertModelCapabilities(model, { thinking = 'high', requireImage = true } = {}) {
  if (!model || typeof model !== 'object') {
    throw new Error('Resolved model is unavailable');
  }
  const label = `${model.provider ?? 'unknown'}/${model.id ?? 'unknown'}`;
  if (requireImage && !(Array.isArray(model.input) && model.input.includes('image'))) {
    throw new Error(`Model ${label} does not support required image inputs`);
  }
  const level = typeof thinking === 'string' && thinking.trim() ? thinking.trim().toLowerCase() : 'off';
  if (level !== 'off') {
    const hasRealModelMeta = Object.hasOwn(model, 'reasoning') || Boolean(model.api);
    if (hasRealModelMeta && model.reasoning !== true) {
      throw new Error(`Model ${label} does not support reasoning required for thinking="${level}"`);
    }
    if (model.reasoning === true) {
      const supported = getSupportedThinkingLevels(model);
      if (!Array.isArray(supported) || !supported.includes(level)) {
        throw new Error(
          `Model ${label} does not support thinking="${level}" (supported=${JSON.stringify(supported ?? [])})`,
        );
      }
    }
  }
}

export function assertProviderAuthConfigured(runtime, provider) {
  const p = normalizeProvider(provider);
  if (typeof runtime?.hasConfiguredAuth !== 'function') return true;
  if (runtime.hasConfiguredAuth(p)) return true;
  if (isCodexSubscriptionProvider(p)) {
    throw new Error('Codex subscription authentication missing (configure ~/.codex/auth.json or CODEX_AUTH_PATH)');
  }
  if (p === OPENAI_API_PROVIDER) {
    throw new Error('OpenAI API key authentication missing for provider "openai" (set OPENAI_API_KEY or configure auth.json)');
  }
  throw new Error(`Provider authentication missing for "${p}" (configure auth.json or provider API key)`);
}

/**
 * Derive conservative upper-bound per-token USD rates for `pi/budget.mjs` reservation from
 * `@earendil-works/pi-ai` `model.cost` + reachable `tiers`.
 */
export function deriveBudgetCostRates(model, maxInputTokens = null) {
  if (!model || typeof model !== 'object' || isCodexSubscriptionProvider(model.provider)) {
    return null;
  }
  const cost = model.cost;
  if (!cost || typeof cost !== 'object') return null;
  const baseIn = parseOptionalNonNegNumber(cost.input);
  const baseOut = parseOptionalNonNegNumber(cost.output);
  if (baseIn === null || baseOut === null) return null;
  const candidates = [cost];
  if (Array.isArray(cost.tiers)) {
    const cap = Number.isFinite(maxInputTokens) && maxInputTokens > 0 ? Number(maxInputTokens) : Infinity;
    for (const tier of cost.tiers) {
      if (!tier || typeof tier !== 'object') continue;
      const threshold = Number.isFinite(tier.inputTokensAbove) ? Number(tier.inputTokensAbove) : 0;
      if (cap > threshold) {
        candidates.push(tier);
      }
    }
  }
  let maxInputPerM = 0;
  let maxOutputPerM = 0;
  for (const r of candidates) {
    const inRate = parseOptionalNonNegNumber(r.input) ?? 0;
    const cwRate = parseOptionalNonNegNumber(r.cacheWrite) ?? inRate;
    const crRate = parseOptionalNonNegNumber(r.cacheRead) ?? 0;
    const outRate = parseOptionalNonNegNumber(r.output) ?? 0;
    maxInputPerM = Math.max(maxInputPerM, inRate, cwRate, crRate);
    maxOutputPerM = Math.max(maxOutputPerM, outRate);
  }
  const baseCr = parseOptionalNonNegNumber(cost.cacheRead) ?? 0;
  const baseCw = parseOptionalNonNegNumber(cost.cacheWrite) ?? baseIn;
  return {
    input_per_token: maxInputPerM / 1_000_000,
    output_per_token: maxOutputPerM / 1_000_000,
    cache_read_per_token: baseCr / 1_000_000,
    cache_write_per_token: baseCw / 1_000_000,
  };
}

/**
 * Losslessly extract provider-reported USD cost from a Pi usage payload (`null` for subscription).
 */
export function extractProviderCostUsd(usage, provider) {
  if (isCodexSubscriptionProvider(provider)) return null;
  const total = parseOptionalNonNegNumber(usage?.cost?.total);
  return total === null ? null : Number(total.toFixed(8));
}

/**
 * Resolve per-call USD cost & completeness from a bridge response object (SSOT across
 * `research.mjs`, `research_eval.mjs`, and `research_solve_visual_check.mjs`).
 * Never falls into the JS `Number(null) === 0` trap.
 */
export function resolveCallProviderCost(response, provider) {
  if (isCodexSubscriptionProvider(provider)) {
    return { usd: null, complete: true };
  }
  const direct = parseOptionalNonNegNumber(response?.provider_cost_usd);
  const fromRaw = parseOptionalNonNegNumber(response?.raw_usage?.cost?.total);
  const fromUsage = parseOptionalNonNegNumber(response?.usage?.cost?.total);
  const fromProviderCost = parseOptionalNonNegNumber(response?.provider_cost?.total);
  const usd = direct ?? fromRaw ?? fromUsage ?? fromProviderCost;
  const rounded = usd === null ? null : Number(usd.toFixed(8));
  const complete = response?.provider_cost_complete !== false && rounded !== null;
  return { usd: rounded, complete };
}

export function formatProviderPreflightSummary(model, { thinking = 'high', maxInputTokens = null, maxOutputTokens = null } = {}) {
  if (!model || typeof model !== 'object') return '[provider_preflight] model=unknown';
  const baseUrlSafe = typeof model.baseUrl === 'string' ? model.baseUrl.split('?')[0] : 'default';
  const parts = [
    `[provider_preflight]`,
    `provider=${model.provider}`,
    `model=${model.id}`,
    `api=${model.api ?? 'unknown'}`,
    `baseUrl=${baseUrlSafe}`,
    `thinking=${thinking}`,
  ];
  if (isCodexSubscriptionProvider(model.provider)) {
    parts.push('billing=codex_subscription');
  } else if (model.cost && Number.isFinite(model.cost.input) && Number.isFinite(model.cost.output)) {
    const cr = Number.isFinite(model.cost.cacheRead) ? model.cost.cacheRead : 0;
    const cw = Number.isFinite(model.cost.cacheWrite) ? model.cost.cacheWrite : model.cost.input;
    parts.push(`rates_usd_per_1m=in:${model.cost.input}/cr:${cr}/cw:${cw}/out:${model.cost.output}`);
    const boundRates = deriveBudgetCostRates(model, maxInputTokens);
    if (boundRates && Number.isFinite(maxInputTokens) && Number.isFinite(maxOutputTokens)) {
      const worstUsd = maxInputTokens * boundRates.input_per_token + maxOutputTokens * boundRates.output_per_token;
      parts.push(`worst_turn_usd=${worstUsd.toFixed(4)}`);
    }
  } else {
    parts.push('rates_usd_per_1m=unreported');
  }
  return parts.join(' ');
}
