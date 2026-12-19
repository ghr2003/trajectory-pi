import { ModelRuntime } from '@earendil-works/pi-coding-agent';
import { codexSubscriptionCredentials } from './credentials.mjs';

export const SUPPLEMENTAL_CODEX_MODELS = [
  { id: 'gpt-6.2-astra', name: 'GPT-6.2 Astra', templateId: 'gpt-6-astra', contextWindow: 272000 },
  { id: 'gpt-6.3-astra', name: 'GPT-6.3 Astra', templateId: 'gpt-6-astra', contextWindow: 272000 },
  { id: 'gpt-6.2-sol', name: 'GPT-6.2 Sol', templateId: 'gpt-6.1-sol', contextWindow: 500000 },
];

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
          `Missing openai-codex template model "${spec.templateId}" required to register supplemental model "${spec.id}"`
        );
      }
      continue;
    }
    additions.push({
      ...template,
      id: spec.id,
      name: spec.name,
      contextWindow: spec.contextWindow ?? template.contextWindow,
    });
  }
  if (additions.length > 0) {
    runtime.registerProvider('openai-codex', { models: [...existing, ...additions] });
  }
  return runtime;
}

export async function localModelRuntime({ credentialPath, authPath, modelsPath, requiredModelId }) {
  const runtime = await ModelRuntime.create({
    ...(credentialPath ? { credentials: await codexSubscriptionCredentials(credentialPath) } : {}),
    authPath,
    modelsPath,
  });
  return registerSupplementalCodexModels(runtime, SUPPLEMENTAL_CODEX_MODELS, { requiredModelId });
}
