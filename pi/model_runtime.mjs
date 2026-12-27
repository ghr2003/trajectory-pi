import { ModelRuntime } from '@earendil-works/pi-coding-agent';
import { codexSubscriptionCredentials } from './credentials.mjs';
import {
  DEFAULT_PROVIDER,
  OPENAI_API_PROVIDER,
  expandHomePath,
  isCodexSubscriptionProvider,
  normalizeProvider,
  resolveEffectiveOpenAIApi,
  resolveEffectiveOpenAIBaseUrl,
  sanitizeCredentialPathForProvider,
} from './provider_auth.mjs';

export const SUPPLEMENTAL_PROVIDER_MODELS = [
  { id: 'gpt-6.2-astra', name: 'GPT-6.2 Astra', templateId: 'gpt-6-astra', codexContextWindow: 272000 },
  { id: 'gpt-6.3-astra', name: 'GPT-6.3 Astra', templateId: 'gpt-6-astra', codexContextWindow: 272000 },
  { id: 'gpt-6.2-sol', name: 'GPT-6.2 Sol', templateId: 'gpt-6.1-sol', codexContextWindow: 500000 },
];

// Preserved alias for existing callers/tests.
export const SUPPLEMENTAL_CODEX_MODELS = SUPPLEMENTAL_PROVIDER_MODELS;

/**
 * Register supplemental GPT-6.* models (and optional custom relay baseUrl/api overrides)
 * for `provider` (`openai-codex` or `openai`), preserving each provider's own template
 * `api`, `contextWindow`, `cost`, and `models.json` overrides, and awaiting `runtime.refresh`
 * so there is never an unawaited background refresh race.
 */
export async function registerSupplementalProviderModels(
  runtime,
  specs = SUPPLEMENTAL_PROVIDER_MODELS,
  { provider = DEFAULT_PROVIDER, requiredModelId = null, baseUrl = null, api = null, env = process.env } = {},
) {
  const effProvider = normalizeProvider(provider);
  const allExisting = typeof runtime.getAllModels === 'function'
    ? runtime.getAllModels(effProvider)
    : runtime.getModels(effProvider);
  const existing = Array.isArray(allExisting) && allExisting.length > 0
    ? allExisting
    : runtime.getModels(effProvider);
  if (!Array.isArray(existing) || existing.length === 0) return runtime;

  const knownIds = new Set(existing.map(m => m.id));
  const lookupModelId = requiredModelId
    ? (knownIds.has(requiredModelId)
      ? requiredModelId
      : (specs.find(s => s.id === requiredModelId)?.templateId ?? requiredModelId))
    : null;
  const effBaseUrl = resolveEffectiveOpenAIBaseUrl({
    provider: effProvider,
    explicitBaseUrl: baseUrl,
    existingModels: existing,
    requiredModelId: lookupModelId,
    env,
  });
  const effApi = resolveEffectiveOpenAIApi({
    provider: effProvider,
    explicitApi: api,
    env,
  });

  const additions = [];
  const strictAll = specs.length === 1;
  const shouldRegisterSupplemental =
    effProvider === DEFAULT_PROVIDER
    || (effProvider === OPENAI_API_PROVIDER && (!requiredModelId || !knownIds.has(requiredModelId)));

  if (shouldRegisterSupplemental) {
    for (const spec of specs) {
      if (knownIds.has(spec.id)) continue;
      const template = runtime.getModel(effProvider, spec.templateId);
      if (!template) {
        if (strictAll || (requiredModelId && spec.id === requiredModelId)) {
          throw new Error(
            `Missing ${effProvider} template model "${spec.templateId}" required to register supplemental model "${spec.id}"`,
          );
        }
        continue;
      }
      // Inherit each provider's native template contextWindow (e.g. openai/gpt-6.1-sol is 272k vs codex 500k).
      const ctxWin = isCodexSubscriptionProvider(effProvider)
        ? (spec.codexContextWindow ?? spec.contextWindow ?? template.contextWindow)
        : template.contextWindow;
      additions.push({
        ...template,
        id: spec.id,
        name: spec.name,
        contextWindow: ctxWin,
        ...(effBaseUrl ? { baseUrl: effBaseUrl } : {}),
        ...(effApi ? { api: effApi } : {}),
      });
    }
  }

  const needsBaseOverride = Boolean(
    effBaseUrl && existing.some(m => (!m?.type || m.type === 'chat') && m?.baseUrl === 'https://api.openai.com/v1'),
  );
  const needsExplicitBaseOverride = Boolean(
    baseUrl && effBaseUrl && existing.some(m => m?.baseUrl !== effBaseUrl),
  );
  const needsApiOverride = Boolean(
    effApi && existing.some(m => (!m?.type || m.type === 'chat') && m?.api !== effApi),
  );

  if (additions.length > 0 || needsBaseOverride || needsExplicitBaseOverride || needsApiOverride) {
    const mergedModels = [
      ...existing.map(m => {
        const isChat = !m?.type || m.type === 'chat';
        const applyBase = Boolean(
          effBaseUrl && (needsExplicitBaseOverride || (isChat && m?.baseUrl === 'https://api.openai.com/v1')),
        );
        return {
          ...m,
          ...(applyBase ? { baseUrl: effBaseUrl } : {}),
          ...(effApi && isChat ? { api: effApi } : {}),
        };
      }),
      ...additions,
    ];
    const providerPatch = {
      ...(needsExplicitBaseOverride && effBaseUrl ? { baseUrl: effBaseUrl } : {}),
      ...(effApi ? { api: effApi } : {}),
      models: mergedModels,
    };
    runtime.registerProvider(effProvider, providerPatch);
    if (typeof runtime.refresh === 'function') {
      await runtime.refresh({ allowNetwork: false, providers: [effProvider] });
    }
  }
  return runtime;
}

// Synchronous/compatible helper for tests that call registerSupplementalCodexModels directly.
export function registerSupplementalCodexModels(
  runtime,
  specs = SUPPLEMENTAL_CODEX_MODELS,
  { requiredModelId = null } = {},
) {
  const existing = runtime.getModels('openai-codex');
  if (!Array.isArray(existing) || existing.length === 0) return runtime;
  const knownIds = new Set(existing.map(m => m.id));
  const additions = [];
  const strictAll = specs.length === 1;
  for (const spec of specs) {
    if (knownIds.has(spec.id)) continue;
    const template = runtime.getModel('openai-codex', spec.templateId);
    if (!template) {
      if (strictAll || (requiredModelId && spec.id === requiredModelId)) {
        throw new Error(
          `Missing openai-codex template model "${spec.templateId}" required to register supplemental model "${spec.id}"`,
        );
      }
      continue;
    }
    additions.push({
      ...template,
      id: spec.id,
      name: spec.name,
      contextWindow: spec.codexContextWindow ?? spec.contextWindow ?? template.contextWindow,
    });
  }
  if (additions.length > 0) {
    runtime.registerProvider('openai-codex', { models: [...existing, ...additions] });
  }
  return runtime;
}

export async function localModelRuntime({
  provider = DEFAULT_PROVIDER,
  credentialPath,
  authPath,
  modelsPath,
  requiredModelId,
  baseUrl = null,
  api = null,
  env = process.env,
} = {}) {
  const effProvider = normalizeProvider(provider);
  const safeCredPath = expandHomePath(sanitizeCredentialPathForProvider(effProvider, credentialPath));
  const resolvedAuthPath = expandHomePath(authPath);
  const resolvedModelsPath = expandHomePath(modelsPath);
  const runtime = await ModelRuntime.create({
    ...(safeCredPath ? { credentials: await codexSubscriptionCredentials(safeCredPath) } : {}),
    authPath: resolvedAuthPath,
    modelsPath: resolvedModelsPath,
  });
  await registerSupplementalProviderModels(runtime, SUPPLEMENTAL_PROVIDER_MODELS, {
    provider: effProvider,
    requiredModelId,
    baseUrl,
    api,
    env,
  });
  return runtime;
}
