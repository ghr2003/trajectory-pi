#!/usr/bin/env node
import { readFile, appendFile, writeFile } from 'node:fs/promises';
import { launchBinding } from './launch-binding.mjs';
import { resolve, dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { createTrajectorySession } from './session.mjs';
import { watchBudget } from './budget.mjs';
import { closeDomain, resolveUsageLogPath } from './domain.mjs';
import { maybeInjectOpeningSummary } from './opening_summary.mjs';
import { promptWithReconnect } from './controller-retry.mjs';
import { extractProviderCostUsd, isCodexSubscriptionProvider, redactSecretText } from './provider_auth.mjs';

const { values } = parseArgs({
  options: {
    'launch-receipt': { type: 'string' },
    config: { type: 'string' },
    prompt: { type: 'string' },
    'prompt-file': { type: 'string' },
    image: { type: 'string', multiple: true },
    resume: { type: 'boolean' },
    relay: { type: 'boolean' },
    check: { type: 'boolean' },
  },
});

if (!values.config) {
  throw new Error('Usage: node run.mjs --config CONFIG [--check | --prompt TEXT] [--resume] [--image IMAGE]');
}
const configPath = resolve(values.config);
const configBytes = await readFile(configPath);
const config = JSON.parse(configBytes.toString('utf8'));
let boundPrompt;
if (!values.check) {
  boundPrompt = (await launchBinding(values)).prompt;
  if (!boundPrompt.trim()) throw new Error('Launch prompt is empty');
}

let session = null;
let watchdog = null;
let shuttingDown = false;
const onSignal = signal => {
  if (shuttingDown) return;
  shuttingDown = true;
  process.stderr.write(`\n[run] received ${signal}, closing domain transport cleanly\n`);
  try { watchdog?.stop(); } catch {}
  try { session?.abort?.(); } catch {}
  Promise.resolve()
    .then(() => { try { session?.dispose?.(); } catch {} })
    .then(() => closeDomain(configPath))
    .catch(() => {})
    .finally(() => {
      process.exit(signal === 'SIGINT' ? 130 : 143);
    });
};
const onSigInt = () => onSignal('SIGINT');
const onSigTerm = () => onSignal('SIGTERM');
process.on('SIGINT', onSigInt);
process.on('SIGTERM', onSigTerm);

try {
  const created = await createTrajectorySession(config, configPath, { resume: values.resume });
  session = created.session;
  const { modelRuntime, sol, sessionManager, context, contextController, relayController } = created;
  watchdog = values.check ? null : watchBudget(config, configPath, () => session.abort());
  const provider = session.model.provider;
  const ready = modelRuntime.hasConfiguredAuth(provider);
  const status = {
    host: 'pi-sdk',
    model: session.model.id,
    provider,
    thinking: session.thinkingLevel,
    model_context_window: session.model.contextWindow,
    max_output_tokens: session.model.maxTokens,
    transport: config.transport ?? 'auto',
    image_input: session.model.input.includes('image'),
    authentication_configured: ready,
    tools: session.getActiveToolNames(),
    sol,
    context,
    session: sessionManager.getSessionFile(),
    blocker: ready ? null : `Pi provider authentication is missing for ${provider}. Use Pi /login or auth_path.`,
  };
  if (values.check) {
    console.log(JSON.stringify(status, null, 2));
    if (!ready) process.exitCode = 2;
  } else {
    if (!ready) throw new Error(status.blocker);
    await writeFile(
      resolve(dirname(configPath), 'CONTROLLER_READY.json'),
      JSON.stringify({
        schema: 'trajectory.controller_ready.v1',
        run_id: config.run_id,
        release_id: config.release.release_id,
        controller_pid: process.pid,
        guardian_pid: process.ppid,
        experiment_started: true,
        tools: session.getActiveToolNames(),
      }) + '\n'
    );
    let prompt = boundPrompt;
    if (!prompt) throw new Error('Provide --prompt or --prompt-file');
    const cliImages = values.image ?? [];
    const isRestoredOrRelay =
      Boolean(values.resume) ||
      Boolean(values.relay) ||
      config.restore_from_head === true ||
      String(config.restore_episode_id ?? '').trim().length > 0;
    const osRes = await maybeInjectOpeningSummary(config, configPath, prompt, {
      resume: Boolean(values.resume),
      relay: Boolean(values.relay),
      hasCliImages: cliImages.length > 0,
    });
    prompt = osRes.prompt;
    const images = await Promise.all(
      cliImages.map(async path => ({
        type: 'image',
        mimeType: /\.jpe?g$/i.test(path) ? 'image/jpeg' : /\.webp$/i.test(path) ? 'image/webp' : 'image/png',
        data: (await readFile(path)).toString('base64'),
      }))
    );
    if (osRes.overviewImage && images.length === 0 && !isRestoredOrRelay) {
      images.push({
        type: 'image',
        mimeType: osRes.overviewImage.mime_type || 'image/jpeg',
        data: osRes.overviewImage.base64_data,
      });
    }
    const usagePath = resolveUsageLogPath(config, configPath);
    let pendingWrites = Promise.resolve();
    session.subscribe(event => {
      if (event.type === 'tool_execution_start') process.stderr.write(`\n[${new Date().toISOString()}] ${event.toolName}\n`);
      if (event.type === 'tool_execution_end') process.stderr.write(`[${event.toolName}] ${event.isError ? 'failed' : 'done'}\n`);
      if (event.type === 'message_update' && event.assistantMessageEvent.type === 'text_delta') {
        process.stdout.write(event.assistantMessageEvent.delta);
      }
      if (event.type === 'message_end' && event.message.role === 'assistant') {
        const { cost, ...tokenUsage } = event.message.usage ?? {};
        if (event.message.stopReason !== 'error' && event.message.stopReason !== 'aborted') {
          contextController?.recordProviderUsage?.(event.message.usage);
        }
        const isCodexSub = isCodexSubscriptionProvider(event.message.provider);
        const costUsd = extractProviderCostUsd(event.message.usage, event.message.provider);
        const row = {
          time: new Date().toISOString(),
          model: event.message.model,
          provider: event.message.provider,
          thinking: session.thinkingLevel,
          usage: tokenUsage,
          provider_cost: !isCodexSub && cost && typeof cost === 'object' ? cost : null,
          provider_cost_usd: costUsd,
          subscription_usage: isCodexSub ? 'not_reported_by_provider' : 'not_applicable',
          stopReason: event.message.stopReason,
        };
        pendingWrites = pendingWrites.then(() => appendFile(usagePath, JSON.stringify(row) + '\n'));
      }
    });
    try {
      await promptWithReconnect(session, prompt, { images }, config, watchdog);
      if (relayController?.relayRequested && !relayController?.taskFinished) {
        const finalized = relayController.finalizeControllerReturn();
        process.stderr.write(
          `\n[session_relay] clean safe-point exit reason=${relayController.relayReason} turns=${relayController.sessionTurns} delta_s=${relayController.committedDeltaS.toFixed(2)} handoff=${finalized?.handoffPath ?? 'none'}\n`
        );
      } else if (relayController && !relayController.taskFinished) {
        const stopFinal = relayController.finalizeControllerReturn();
        if (stopFinal?.cleanStopReason) {
          process.stderr.write(
            `\n[session_stop] clean stop exit reason=${stopFinal.cleanStopReason} turns=${relayController.sessionTurns} delta_s=${relayController.committedDeltaS.toFixed(2)}\n`
          );
        }
      } else if (relayController?.taskFinished) {
        relayController.finalizeControllerReturn();
      }
    } finally {
      await pendingWrites;
    }
    process.stdout.write('\n');
  }
} catch (error) {
  const safeMsg = redactSecretText(error?.message ?? String(error));
  process.stderr.write(`[run] fatal error: ${safeMsg}\n`);
  process.exitCode = 1;
} finally {
  process.removeListener('SIGINT', onSigInt);
  process.removeListener('SIGTERM', onSigTerm);
  if (!shuttingDown) {
    watchdog?.stop();
    session?.dispose?.();
    await closeDomain(configPath);
  }
}
