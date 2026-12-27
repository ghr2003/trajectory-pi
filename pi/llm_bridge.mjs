#!/usr/bin/env node
/** Thin JSON-stdin/stdout CLI bridge over pi/model_runtime.mjs for isolated M4/M5 calls. */
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { localModelRuntime } from './model_runtime.mjs';
import {
  assertModelCapabilities,
  assertProviderAuthConfigured,
  defaultTransportForProvider,
  extractProviderCostUsd,
  isCodexSubscriptionProvider,
  normalizeProvider,
  redactSecretText,
  sanitizeCredentialPathForProvider,
} from './provider_auth.mjs';

export const DEFAULT_BRIDGE_PROVIDER = 'openai-codex';
export const DEFAULT_BRIDGE_MODEL = 'gpt-6.3-astra';
export const DEFAULT_BRIDGE_THINKING = 'high';

function inferMimeType(filePath, explicit = null) {
  if (typeof explicit === 'string' && explicit.trim()) return explicit.trim();
  if (/\.jpe?g$/i.test(filePath)) return 'image/jpeg';
  if (/\.webp$/i.test(filePath)) return 'image/webp';
  return 'image/png';
}

export async function normalizeBridgeImages(images = [], baseDir = process.cwd()) {
  if (!Array.isArray(images) || images.length === 0) return [];
  const blocks = [];
  for (const item of images) {
    if (typeof item === 'string' && item.trim()) {
      const fullPath = resolve(baseDir, item.trim());
      const buf = await readFile(fullPath);
      blocks.push({ type: 'image', mimeType: inferMimeType(fullPath), data: buf.toString('base64') });
      continue;
    }
    if (!item || typeof item !== 'object') {
      throw new TypeError('Bridge image entry must be a file path string or { path | data | base64 } object');
    }
    const rawB64 = typeof item.data === 'string' ? item.data : (typeof item.base64 === 'string' ? item.base64 : null);
    if (rawB64 && rawB64.trim()) {
      const hintPath = typeof item.source_path === 'string' ? item.source_path : (typeof item.path === 'string' ? item.path : '');
      blocks.push({
        type: 'image',
        mimeType: inferMimeType(hintPath, item.mimeType ?? item.mime_type),
        data: rawB64.trim(),
      });
      continue;
    }
    if (typeof item.path === 'string' && item.path.trim()) {
      const fullPath = resolve(baseDir, item.path.trim());
      const buf = await readFile(fullPath);
      blocks.push({
        type: 'image',
        mimeType: inferMimeType(fullPath, item.mimeType ?? item.mime_type),
        data: buf.toString('base64'),
      });
      continue;
    }
    throw new TypeError('Bridge image object requires non-empty path, data, or base64');
  }
  return blocks;
}

export function extractBridgeText(message) {
  if (!message || typeof message !== 'object') return '';
  if (typeof message.content === 'string') return message.content;
  if (!Array.isArray(message.content)) return '';
  return message.content
    .filter(block => block?.type === 'text' && typeof block.text === 'string')
    .map(block => block.text)
    .join('\n');
}

export function hasCompleteBridgeUsage(usage) {
  if (!usage || typeof usage !== 'object') return false;
  return (
    Number.isFinite(usage.totalTokens)
    || (Number.isFinite(usage.input) && Number.isFinite(usage.output))
  );
}

export function normalizeBridgeUsage(usage) {
  if (!usage || typeof usage !== 'object') {
    return { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 };
  }
  const input = Number.isFinite(usage.input) ? usage.input : 0;
  const output = Number.isFinite(usage.output) ? usage.output : 0;
  const cacheRead = Number.isFinite(usage.cacheRead) ? usage.cacheRead : 0;
  const cacheWrite = Number.isFinite(usage.cacheWrite) ? usage.cacheWrite : 0;
  const totalTokens = Number.isFinite(usage.totalTokens)
    ? usage.totalTokens
    : input + output + cacheRead + cacheWrite;
  return { input, output, cacheRead, cacheWrite, totalTokens };
}

export function extractBridgeToolCalls(message) {
  if (!message || typeof message !== 'object' || !Array.isArray(message.content)) return [];
  const calls = [];
  for (const blk of message.content) {
    if (blk?.type === 'toolCall' && typeof blk.name === 'string' && blk.name.trim()) {
      calls.push({
        id: String(blk.id || `call_${calls.length}`),
        name: blk.name.trim(),
        arguments: blk.arguments && typeof blk.arguments === 'object' && !Array.isArray(blk.arguments) ? blk.arguments : {},
        ...(blk.namespace ? { namespace: String(blk.namespace) } : {}),
        ...(blk.argumentsError ? { argumentsError: String(blk.argumentsError) } : {}),
        ...(blk.thoughtSignature ? { thoughtSignature: String(blk.thoughtSignature) } : {}),
      });
    }
  }
  return calls;
}

export async function invokeLlmBridge(request, deps = {}) {
  if (!request || typeof request !== 'object' || Array.isArray(request)) {
    throw new TypeError('LLM bridge request must be a JSON object');
  }
  const provider = normalizeProvider(request.provider || deps.provider, DEFAULT_BRIDGE_PROVIDER);
  const modelId = String(request.model || deps.model || DEFAULT_BRIDGE_MODEL);
  const thinking = String(request.thinking || deps.thinking || DEFAULT_BRIDGE_THINKING);
  const systemPrompt = String(request.system_prompt ?? request.systemPrompt ?? '');
  const userText = String(request.user_text ?? request.userText ?? '');
  const baseDir = request.base_dir ?? request.baseDir ?? deps.baseDir ?? process.cwd();
  const hasExplicitMessages = Array.isArray(request.messages) && request.messages.length > 0;
  const imageBlocks = hasExplicitMessages ? [] : await normalizeBridgeImages(request.images ?? [], baseDir);
  let normalizedMessages = null;
  if (hasExplicitMessages) {
    normalizedMessages = [];
    for (const msg of request.messages) {
      if (!msg || typeof msg !== 'object') continue;
      if (msg.role === 'toolResult') {
        const blocks = [];
        if (Array.isArray(msg.content)) {
          for (const blk of msg.content) {
            if (blk?.type === 'text' && typeof blk.text === 'string') {
              blocks.push({ type: 'text', text: blk.text });
            } else if (blk?.type === 'image') {
              const imgs = await normalizeBridgeImages([blk], baseDir);
              blocks.push(...imgs);
            }
          }
        } else if (typeof msg.content === 'string') {
          blocks.push({ type: 'text', text: msg.content });
        }
        if (blocks.length === 0) blocks.push({ type: 'text', text: '' });
        normalizedMessages.push({
          role: 'toolResult',
          toolCallId: String(msg.toolCallId || ''),
          toolName: String(msg.toolName || ''),
          content: blocks,
          isError: Boolean(msg.isError),
          timestamp: msg.timestamp ?? Date.now(),
        });
        continue;
      }
      const role = msg.role === 'assistant' ? 'assistant' : 'user';
      if (Array.isArray(msg.content)) {
        const blocks = [];
        for (const blk of msg.content) {
          if (blk?.type === 'text' && typeof blk.text === 'string') {
            blocks.push({
              type: 'text',
              text: blk.text,
              ...(blk.textSignature ? { textSignature: String(blk.textSignature) } : {}),
            });
          } else if (blk?.type === 'image') {
            const imgs = await normalizeBridgeImages([blk], baseDir);
            blocks.push(...imgs);
          } else if (role === 'assistant' && blk?.type === 'toolCall' && typeof blk.name === 'string' && blk.name.trim()) {
            blocks.push({
              type: 'toolCall',
              id: String(blk.id || ''),
              name: blk.name.trim(),
              arguments: blk.arguments && typeof blk.arguments === 'object' && !Array.isArray(blk.arguments) ? blk.arguments : {},
              ...(blk.namespace ? { namespace: String(blk.namespace) } : {}),
              ...(blk.thoughtSignature ? { thoughtSignature: String(blk.thoughtSignature) } : {}),
            });
          } else if (role === 'assistant' && blk?.type === 'thinking') {
            blocks.push({
              type: 'thinking',
              thinking: String(blk.thinking || ''),
              ...(blk.thinkingSignature ? { thinkingSignature: String(blk.thinkingSignature) } : {}),
              ...(blk.redacted ? { redacted: true } : {}),
            });
          }
        }
        normalizedMessages.push({
          role,
          content: blocks,
          ...(role === 'assistant' && msg.stopReason ? { stopReason: msg.stopReason } : {}),
          ...(role === 'assistant' && msg.api ? { api: msg.api } : {}),
          ...(role === 'assistant' && msg.provider ? { provider: msg.provider } : {}),
          ...(role === 'assistant' && msg.model ? { model: msg.model } : {}),
          ...(role === 'assistant' && msg.usage ? { usage: msg.usage } : {}),
          timestamp: msg.timestamp ?? Date.now(),
        });
      } else {
        const txt = String(msg.content ?? msg.text ?? '');
        const imgs = Array.isArray(msg.images) ? await normalizeBridgeImages(msg.images, baseDir) : [];
        const blocks = [];
        if (txt) blocks.push({ type: 'text', text: txt });
        blocks.push(...imgs);
        normalizedMessages.push({ role, content: blocks, timestamp: msg.timestamp ?? Date.now() });
      }
    }
    if (normalizedMessages.length === 0) {
      throw new Error('LLM bridge request messages must contain at least one valid turn');
    }
  } else if (!userText.trim() && imageBlocks.length === 0) {
    throw new Error('LLM bridge request requires user_text or at least one image');
  }

  const runtimeFactory = deps.runtimeFactory ?? localModelRuntime;
  const rawCredPath = request.credential_path ?? request.credentialPath ?? deps.credentialPath;
  const safeCredPath = sanitizeCredentialPathForProvider(provider, rawCredPath);
  const runtime = deps.runtime ?? await runtimeFactory({
    provider,
    credentialPath: safeCredPath,
    authPath: request.auth_path ?? request.authPath ?? deps.authPath,
    modelsPath: request.models_path ?? request.modelsPath ?? deps.modelsPath,
    requiredModelId: modelId,
    baseUrl: request.base_url ?? request.baseUrl ?? deps.baseUrl ?? null,
    api: request.api ?? deps.api ?? null,
  });

  const model = runtime.getModel(provider, modelId);
  if (!model) {
    throw new Error(`LLM bridge model unavailable: ${provider}/${modelId}`);
  }
  const defaultFallbackApi = isCodexSubscriptionProvider(provider) ? 'openai-codex-responses' : 'openai-responses';
  if (normalizedMessages) {
    for (const m of normalizedMessages) {
      if (m.role === 'assistant') {
        m.api = m.api ?? model.api ?? defaultFallbackApi;
        m.provider = m.provider ?? model.provider ?? provider;
        m.model = m.model ?? model.id ?? modelId;
        const hasToolCall = Array.isArray(m.content) && m.content.some(b => b?.type === 'toolCall');
        m.stopReason = m.stopReason ?? (hasToolCall ? 'toolUse' : 'stop');
        if (!m.usage || typeof m.usage !== 'object') {
          m.usage = {
            input: 0,
            output: 0,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: 0,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          };
        }
      }
    }
  }
  const anyImages = hasExplicitMessages
    ? normalizedMessages.some(m => Array.isArray(m.content) && m.content.some(b => b?.type === 'image'))
    : imageBlocks.length > 0;
  assertModelCapabilities(model, { thinking, requireImage: anyImages });
  assertProviderAuthConfigured(runtime, provider);

  const userContent = [];
  if (!hasExplicitMessages) {
    if (userText) userContent.push({ type: 'text', text: userText });
    userContent.push(...imageBlocks);
  }

  const reqTools = Array.isArray(request.tools) && request.tools.length > 0 ? request.tools : null;
  const context = {
    ...(systemPrompt ? { systemPrompt } : {}),
    ...(reqTools ? { tools: reqTools } : {}),
    messages: hasExplicitMessages
      ? normalizedMessages
      : [{ role: 'user', content: userContent, timestamp: Date.now() }],
  };
  const rawReqSignal = request.signal ?? deps.signal ?? null;
  const rawTimeoutMs = request.timeoutMs ?? request.timeout_ms ?? deps.timeoutMs;
  const timeoutSignal =
    typeof rawTimeoutMs === 'number' && Number.isFinite(rawTimeoutMs) && rawTimeoutMs > 0
      ? AbortSignal.timeout(rawTimeoutMs)
      : null;
  const effectiveSignal =
    rawReqSignal && timeoutSignal
      ? AbortSignal.any([rawReqSignal, timeoutSignal])
      : (rawReqSignal ?? timeoutSignal);
  const rawSessionId = request.session_id ?? request.sessionId ?? deps.sessionId;
  const sessionId = typeof rawSessionId === 'string' && rawSessionId.trim() ? rawSessionId.trim() : null;
  const transport = defaultTransportForProvider(provider, request.transport ?? deps.transport) ?? null;
  const streamOptions = {
    reasoning: thinking,
    ...(sessionId ? { sessionId } : {}),
    ...(transport ? { transport } : {}),
    ...(Number.isFinite(request.max_tokens ?? request.maxTokens)
      ? { maxTokens: Math.floor(request.max_tokens ?? request.maxTokens) }
      : {}),
    ...(Number.isFinite(request.temperature) ? { temperature: request.temperature } : {}),
    ...(effectiveSignal ? { signal: effectiveSignal } : {}),
  };

  const startedAt = performance.now();
  let assistant;
  try {
    assistant = await runtime.completeSimple(model, context, streamOptions);
  } catch (err) {
    const safeMsg = redactSecretText(err?.message ?? String(err));
    const safeErr = new Error(safeMsg);
    if (err && typeof err === 'object') {
      if (err.code !== undefined) safeErr.code = err.code;
      if (err.status !== undefined) safeErr.status = err.status;
      if (err.usage !== undefined) safeErr.usage = err.usage;
    }
    throw safeErr;
  }
  const latencyMs = Math.round((performance.now() - startedAt) * 1000) / 1000;

  if (assistant?.stopReason === 'error' || assistant?.stopReason === 'aborted') {
    throw new Error(redactSecretText(assistant.errorMessage || `LLM bridge request ended with ${assistant.stopReason}`));
  }

  const resolvedProvider = assistant?.provider ?? model.provider ?? provider;
  const usageComplete = hasCompleteBridgeUsage(assistant?.usage);
  const providerCostUsd = extractProviderCostUsd(assistant?.usage, resolvedProvider);
  const providerCostComplete = isCodexSubscriptionProvider(resolvedProvider)
    ? true
    : (usageComplete && providerCostUsd !== null);
  const toolCalls = extractBridgeToolCalls(assistant);
  return {
    text: extractBridgeText(assistant),
    tool_calls: toolCalls,
    assistant_message: assistant,
    usage: normalizeBridgeUsage(assistant?.usage),
    usage_complete: usageComplete,
    raw_usage: usageComplete ? assistant.usage : null,
    provider_cost: !isCodexSubscriptionProvider(resolvedProvider) && assistant?.usage?.cost ? assistant.usage.cost : null,
    provider_cost_usd: providerCostUsd,
    provider_cost_complete: providerCostComplete,
    latency_ms: latencyMs,
    model: assistant?.model ?? model.id ?? modelId,
    provider: resolvedProvider,
    stop_reason: assistant?.stopReason ?? 'stop',
  };
}

async function readStdinText() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function main() {
  const { values } = parseArgs({
    options: {
      'auth-path': { type: 'string' },
      'models-path': { type: 'string' },
      'credential-path': { type: 'string' },
      'base-url': { type: 'string' },
      api: { type: 'string' },
      provider: { type: 'string' },
      model: { type: 'string' },
      thinking: { type: 'string' },
    },
    strict: false,
  });
  const raw = (await readStdinText()).trim();
  if (!raw) throw new Error('LLM bridge expects JSON payload on stdin');
  const req = JSON.parse(raw);
  const result = await invokeLlmBridge(req, {
    authPath: values['auth-path'],
    modelsPath: values['models-path'],
    credentialPath: values['credential-path'],
    baseUrl: values['base-url'],
    api: values.api,
    provider: values.provider,
    model: values.model,
    thinking: values.thinking,
  });
  process.stdout.write(JSON.stringify(result) + '\n');
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (isMain) {
  main().catch(error => {
    process.stderr.write(JSON.stringify({ error: redactSecretText(error?.message ?? String(error)) }) + '\n');
    process.exitCode = 1;
  });
}
