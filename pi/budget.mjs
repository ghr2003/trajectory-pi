/** Host-only durable accounting; not a model tool and not a second budget store. */
import { randomUUID } from 'node:crypto';
import { mkdir, readdir, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { invokeDomain, parseEnvelope, digest, retryDomain, transientTransportFailure } from './domain.mjs';
import { deriveBudgetCostRates, isCodexSubscriptionProvider, redactSecretText } from './provider_auth.mjs';

async function atomicWriteJson(filePath, payload, mode = 0o600) {
  await mkdir(dirname(filePath), { recursive: true });
  const staging = `${filePath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
  await writeFile(staging, JSON.stringify(payload, null, 2) + '\n', { mode });
  await rename(staging, filePath);
}

function finiteEqual(expected, actual) {
  if (expected === null && actual === null) return true;
  if (typeof expected === 'number' && typeof actual === 'number' && Number.isFinite(expected) && Number.isFinite(actual)) {
    return Math.abs(expected - actual) <= 1e-9;
  }
  return false;
}

export function compareBudgetLimits(expectedLimits, actualLimits) {
  const mismatches = [];
  if (!expectedLimits || typeof expectedLimits !== 'object') return mismatches;
  if (!actualLimits || typeof actualLimits !== 'object') {
    for (const [meter, expected] of Object.entries(expectedLimits)) {
      if (expected !== undefined) mismatches.push({ meter, expected, actual: undefined });
    }
    return mismatches;
  }
  const keys = new Set([...Object.keys(expectedLimits), ...Object.keys(actualLimits)]);
  for (const meter of [...keys].sort()) {
    const hasExpected = Object.hasOwn(expectedLimits, meter) && expectedLimits[meter] !== undefined;
    const hasActual = Object.hasOwn(actualLimits, meter) && actualLimits[meter] !== undefined;
    if (!hasExpected) {
      if (hasActual && actualLimits[meter] !== null) {
        mismatches.push({ meter, expected: undefined, actual: actualLimits[meter] });
      }
      continue;
    }
    if (!hasActual || !finiteEqual(expectedLimits[meter], actualLimits[meter])) {
      mismatches.push({ meter, expected: expectedLimits[meter], actual: hasActual ? actualLimits[meter] : undefined });
    }
  }
  return mismatches;
}

export function isBudgetStatusExhausted(status) {
  if (!status || typeof status !== 'object') return false;
  if (status.stopped || status.exhausted) return true;
  if (
    status.elapsed_limit_s !== null &&
    status.elapsed_limit_s !== undefined &&
    Number.isFinite(status.elapsed_s) &&
    status.elapsed_s >= status.elapsed_limit_s
  ) {
    return true;
  }
  if (status.mode !== 'meter_only' && status.usage_bound_breached) return true;
  if (status.finite_usage_bound_breached) return true;
  if (Array.isArray(status.exceeded_meters) && status.exceeded_meters.length > 0) return true;
  if (status.limits && status.consumed) {
    for (const [meter, limit] of Object.entries(status.limits)) {
      if (limit === null || limit === undefined || meter === 'max_elapsed_s') continue;
      if ((status.consumed[meter] ?? 0) > limit) return true;
    }
  }
  return false;
}

function candidateRank(cand) {
  if (!cand || typeof cand !== 'object') return [-1, -1, -1, -Infinity, -Infinity, -Infinity];
  const admitted = cand.status === 'admitted' || cand.committed === true ? 1 : 0;
  const fullQual = cand.full_window_qualified === true ? 1 : 0;
  const adoptable = cand.spline_adoptable === true ? 1 : 0;
  const progress = Number.isFinite(cand.qualified_progress_s) ? cand.qualified_progress_s : -Infinity;
  const negErr = Number.isFinite(cand.worst_error_ratio) ? -cand.worst_error_ratio : -Infinity;
  const negCost = Number.isFinite(cand.total_cost) ? -cand.total_cost : -Infinity;
  return [admitted, fullQual, adoptable, progress, negErr, negCost];
}

function isBetterCandidate(a, b) {
  if (!a) return false;
  if (!b) return true;
  const ra = candidateRank(a);
  const rb = candidateRank(b);
  for (let i = 0; i < ra.length; i++) {
    if (ra[i] !== rb[i]) return ra[i] > rb[i];
  }
  return false;
}

function summarizeCandidate(raw, source, extra = {}) {
  if (!raw || typeof raw !== 'object') return null;
  const formal = raw.formal && typeof raw.formal === 'object' ? raw.formal : {};
  const metrics = (formal.metrics && typeof formal.metrics === 'object' ? formal.metrics : raw.metrics) ?? {};
  const cand = {
    source,
    candidate_handle: raw.candidate_handle ?? raw.handle ?? extra.candidate_handle ?? null,
    candidate_id: raw.candidate_id ?? extra.candidate_id ?? null,
    label: raw.label ?? extra.label ?? null,
    status: raw.status ?? extra.status ?? null,
    committed: raw.committed ?? extra.committed ?? null,
    qualified_progress_s: raw.qualified_progress_s ?? metrics.qualified_progress_s ?? extra.qualified_progress_s ?? null,
    full_window_qualified: raw.full_window_qualified ?? formal.full_window_qualified ?? extra.full_window_qualified ?? null,
    spline_adoptable: raw.spline_adoptable ?? extra.spline_adoptable ?? null,
    worst_error_ratio: raw.worst_error_ratio ?? metrics.worst_error_ratio ?? extra.worst_error_ratio ?? null,
    total_cost: raw.total_cost ?? metrics.total_cost ?? extra.total_cost ?? null,
    window_s: raw.window_s ?? extra.window_s ?? null,
    result_artifact_id: raw.result_artifact_id ?? extra.result_artifact_id ?? null,
  };
  if (!cand.candidate_handle && !cand.candidate_id) return null;
  return cand;
}

export async function collectRecoverySummary(config, configPath) {
  const runDir = resolve(dirname(configPath), config.run_root ?? '.');
  const agentDir = resolve(runDir, 'pi');
  const workingPath = resolve(agentDir, 'context', 'WORKING.json');
  const bindingPath = resolve(agentDir, 'BUDGET_BINDING.json');
  const localNotebookPath = resolve(runDir, 'repair', 'WORKBENCH_NOTEBOOK.json');
  const remoteDomainConfig = config.ssh?.config ?? null;
  let remoteNotebookPath = remoteDomainConfig ? `${dirname(remoteDomainConfig)}/repair/WORKBENCH_NOTEBOOK.json` : null;

  let workingMemoryPath = null;
  let executionHead = null;
  let activeIndex = null;
  let ledgerRevision = null;
  try {
    const working = JSON.parse(await readFile(workingPath, 'utf8'));
    workingMemoryPath = workingPath;
    executionHead = working.facts?.execution_head ?? null;
    activeIndex = working.active_index ?? null;
    ledgerRevision = working.ledger_revision ?? null;
  } catch { /* optional */ }

  let budgetBindingPath = null;
  try {
    await stat(bindingPath);
    budgetBindingPath = bindingPath;
  } catch { /* optional */ }

  let bestCandidate = null;
  let bestRegisteredCandidate = null;
  let notebookSummary = null;
  const registeredHandles = new Set();
  const keptHandles = new Set();
  const admittedHandles = new Set();

  const consider = (cand, isRegistered = false) => {
    if (!cand) return;
    if (cand.candidate_handle) registeredHandles.add(cand.candidate_handle);
    if (cand.status === 'kept' && cand.candidate_handle) keptHandles.add(cand.candidate_handle);
    if ((cand.status === 'admitted' || cand.committed === true) && cand.candidate_handle) admittedHandles.add(cand.candidate_handle);
    if (isBetterCandidate(cand, bestCandidate)) bestCandidate = cand;
    if ((isRegistered || cand.candidate_handle) && isBetterCandidate(cand, bestRegisteredCandidate)) {
      bestRegisteredCandidate = cand;
    }
  };

  try {
    const nb = JSON.parse(await readFile(localNotebookPath, 'utf8'));
    const cands = nb.candidates && typeof nb.candidates === 'object' ? nb.candidates : {};
    for (const [handle, row] of Object.entries(cands)) {
      consider(summarizeCandidate(row, 'local_notebook', { candidate_handle: handle }), true);
    }
    for (const h of nb.kept_handles ?? []) keptHandles.add(h);
    for (const h of nb.admitted_handles ?? []) admittedHandles.add(h);
    notebookSummary = {
      notebook_path: localNotebookPath,
      total_candidates: Object.keys(cands).length,
      kept_count: (nb.kept_handles ?? []).length,
      admitted_count: (nb.admitted_handles ?? []).length,
      failed_directions_count: Array.isArray(nb.failed_directions) ? nb.failed_directions.length : 0,
      kept_handles: [...keptHandles],
      admitted_handles: [...admittedHandles],
      registered_handles: [...registeredHandles],
    };
  } catch { /* remote or not created yet */ }

  let sessionJsonlPath = null;
  try {
    const sessionsDir = resolve(agentDir, 'sessions');
    const entries = (await readdir(sessionsDir)).filter(name => name.endsWith('.jsonl')).sort();
    if (entries.length > 0) {
      sessionJsonlPath = resolve(sessionsDir, entries[entries.length - 1]);
      const rawText = await readFile(sessionJsonlPath, 'utf8');
      for (const line of rawText.split('\n')) {
        if (!line.trim()) continue;
        let ev;
        try { ev = JSON.parse(line); } catch { continue; }
        const msg = ev?.message && typeof ev.message === 'object' ? ev.message : ev;
        if (msg?.role !== 'toolResult') continue;
        for (const block of msg.content ?? []) {
          if (block?.type !== 'text' || typeof block.text !== 'string') continue;
          let payload;
          try { payload = JSON.parse(block.text); } catch { continue; }
          if (!payload || typeof payload !== 'object') continue;
          if (payload.notebook_summary && typeof payload.notebook_summary === 'object') {
            const ns = payload.notebook_summary;
            if (ns.notebook_path && !remoteNotebookPath) remoteNotebookPath = ns.notebook_path;
            for (const h of ns.kept_handles ?? []) keptHandles.add(h);
            for (const h of ns.admitted_handles ?? []) admittedHandles.add(h);
            notebookSummary = {
              ...ns,
              kept_handles: [...keptHandles],
              admitted_handles: [...admittedHandles],
              registered_handles: [...registeredHandles],
            };
          }
          for (const rc of payload.registered_candidates ?? []) {
            consider(
              summarizeCandidate(rc, 'workbench_registered', {
                window_s: payload.window_s,
                result_artifact_id: payload.result_artifact_id,
              }),
              true
            );
          }
          for (const batch of payload.batches_summary ?? []) {
            for (const c of batch?.candidates ?? []) {
              consider(
                summarizeCandidate(c, 'workbench_batch', {
                  window_s: payload.window_s,
                  result_artifact_id: payload.result_artifact_id,
                }),
                Boolean(c?.candidate_handle)
              );
            }
            const bestId = batch?.best_candidate_id ?? batch?.brief?.best_feasible?.candidate_id ?? null;
            if (bestId) {
              consider(
                summarizeCandidate(
                  {
                    candidate_id: bestId,
                    qualified_progress_s: batch.best_progress_s ?? batch?.brief?.best_feasible?.qualified_progress_s,
                    full_window_qualified: batch.best_full_window_qualified ?? batch?.brief?.best_feasible?.full_window_qualified,
                    spline_adoptable: batch.best_spline_adoptable,
                    worst_error_ratio: batch.best_worst_error_ratio ?? batch?.brief?.best_feasible?.worst_error_ratio,
                    total_cost: batch.best_total_cost,
                  },
                  'workbench_batch_best',
                  { window_s: payload.window_s, result_artifact_id: payload.result_artifact_id }
                ),
                false
              );
            }
          }
          if (payload.candidate_handle) {
            consider(
              summarizeCandidate(payload, payload.committed ? 'admit_commit' : 'keep_candidate', {
                status: payload.committed ? 'admitted' : payload.status ?? 'kept',
              }),
              true
            );
          }
          const shortlist = payload.decision_packet?.shortlist ?? payload.shortlist ?? [];
          for (const row of shortlist) {
            consider(summarizeCandidate(row, 'repair_shortlist'), false);
          }
        }
      }
      if (notebookSummary) {
        notebookSummary.kept_handles = [...keptHandles];
        notebookSummary.admitted_handles = [...admittedHandles];
        notebookSummary.registered_handles = [...registeredHandles];
      }
    }
  } catch { /* best-effort only */ }

  return {
    recoverable: true,
    working_memory_path: workingMemoryPath,
    session_jsonl_path: sessionJsonlPath,
    budget_binding_path: budgetBindingPath,
    remote_domain_config: remoteDomainConfig,
    remote_notebook_path: remoteNotebookPath ?? (notebookSummary?.notebook_path ?? null),
    ledger_revision: ledgerRevision,
    execution_head: executionHead,
    active_index: activeIndex,
    best_candidate: bestCandidate,
    best_registered_candidate: bestRegisteredCandidate,
    notebook_summary: notebookSummary ?? {
      notebook_path: remoteNotebookPath,
      kept_handles: [...keptHandles],
      admitted_handles: [...admittedHandles],
      registered_handles: [...registeredHandles],
    },
  };
}

function resolveTriggerMeter(errorObj, budgetSnapshot) {
  const fromError = errorObj?.bound_inputs?.meter ?? errorObj?.meter;
  if (fromError) return fromError;
  if (Array.isArray(budgetSnapshot?.exceeded_meters) && budgetSnapshot.exceeded_meters.length > 0) {
    return budgetSnapshot.exceeded_meters[0];
  }
  if (
    budgetSnapshot &&
    budgetSnapshot.elapsed_limit_s !== null &&
    budgetSnapshot.elapsed_limit_s !== undefined &&
    budgetSnapshot.elapsed_s >= budgetSnapshot.elapsed_limit_s
  ) {
    return 'max_elapsed_s';
  }
  if (budgetSnapshot?.finite_usage_bound_breached || (budgetSnapshot?.mode !== 'meter_only' && budgetSnapshot?.usage_bound_breached)) {
    return 'usage_bound_breached';
  }
  if (budgetSnapshot?.stopped) return 'controller_stop';
  return 'budget_limit';
}

export async function budgetCall(config, configPath, request, options = {}) {
  const invoke = options.invoke ?? invokeDomain;
  const send = payload => retryDomain(config, () => invoke(config, configPath, payload, 'budget'));
  const reply = await send(request);
  const value = parseEnvelope(reply).value;
  if (reply.isError) {
    const errorObj = value?.error && typeof value.error === 'object' ? value.error : value;
    const errorCode = errorObj?.code ?? null;
    const isBudgetExhausted = !errorCode || errorCode === 'budget_exhausted';
    if (request.operation === 'reserve' && isBudgetExhausted) {
      await send({ operation: 'stop', operation_id: request.operation_id });
      let stopped;
      const pollMs = options.pollIntervalMs ?? config.domain.pollIntervalMs;
      do {
        const statusReply = await send({ operation: 'stop_status' });
        if (statusReply.isError) throw new Error(`budget_stop_transport_unknown: ${JSON.stringify(parseEnvelope(statusReply).value)}`);
        stopped = parseEnvelope(statusReply).value;
        if (stopped.status !== 'safe_boundary_saved') await new Promise(resolveWait => setTimeout(resolveWait, pollMs));
      } while (stopped.status !== 'safe_boundary_saved');

      let budgetSnapshot = null;
      try {
        const remReply = await send({ operation: 'remaining' });
        if (!remReply.isError) budgetSnapshot = parseEnvelope(remReply).value;
      } catch { /* best-effort */ }

      let recovery = null;
      try {
        recovery = await collectRecoverySummary(config, configPath);
      } catch { /* best-effort */ }

      const triggerMeter = resolveTriggerMeter(errorObj, budgetSnapshot);
      const stopReceipt = {
        ...stopped,
        stopped_at: new Date().toISOString(),
        run_id: config.run_id ?? null,
        task_id: config.task_id ?? null,
        stop_reason: {
          code: errorCode ?? 'budget_exhausted',
          meter: triggerMeter,
          message: errorObj?.message ?? 'Budget limit reached',
          operation_id: request.operation_id ?? null,
          requested_upper_bound: request.upper_bound ?? null,
        },
        budget_summary: budgetSnapshot
          ? {
              mode: budgetSnapshot.mode,
              policy_digest: budgetSnapshot.policy_digest ?? null,
              revision: budgetSnapshot.revision,
              started_unix_s: budgetSnapshot.started_unix_s ?? null,
              elapsed_s: budgetSnapshot.elapsed_s,
              elapsed_limit_s: budgetSnapshot.elapsed_limit_s,
              limits: budgetSnapshot.limits ?? null,
              consumed: budgetSnapshot.consumed ?? null,
              reserved: budgetSnapshot.reserved ?? null,
              remaining: budgetSnapshot.remaining ?? null,
              usage_bound_breached: Boolean(budgetSnapshot.usage_bound_breached),
              finite_usage_bound_breached: Boolean(budgetSnapshot.finite_usage_bound_breached),
              exceeded_meters: budgetSnapshot.exceeded_meters ?? [],
              depleted_meters: budgetSnapshot.depleted_meters ?? [],
            }
          : null,
        recovery,
      };
      const folder = resolve(dirname(configPath), config.run_root ?? '.', 'pi');
      const stopPath = resolve(folder, 'BUDGET_STOP.json');
      await atomicWriteJson(stopPath, stopReceipt);
      const bestDesc = recovery?.best_candidate
        ? `${recovery.best_candidate.candidate_handle ?? recovery.best_candidate.candidate_id} (progress_s=${recovery.best_candidate.qualified_progress_s})`
        : 'none';
      process.stderr.write(
        `[budget_stop] saved ${stopPath} meter=${triggerMeter} elapsed_s=${budgetSnapshot ? Number(budgetSnapshot.elapsed_s ?? 0).toFixed(1) : 'unknown'} best_candidate=${bestDesc}\n`
      );
    }
    throw new Error(`budget_gate: ${JSON.stringify(value)}; active numerical jobs were asked to stop at a saved boundary; no summary model call`);
  }
  return value;
}

export async function verifyBudgetBinding(config, configPath, options = {}) {
  const callBudget = options.callBudget ?? ((cfg, cfgPath, req) => budgetCall(cfg, cfgPath, req, options));
  const status = await callBudget(config, configPath, { operation: 'remaining' });
  const remoteLimits = status?.limits ?? null;
  const expectedLimits = config.budget_limits ?? null;

  const issues = [];
  if (expectedLimits && typeof expectedLimits === 'object') {
    if (!remoteLimits || typeof remoteLimits !== 'object') {
      for (const [meter, expected] of Object.entries(expectedLimits)) {
        if (expected === undefined) continue;
        if (meter === 'max_elapsed_s') {
          if (!finiteEqual(expected, status?.elapsed_limit_s ?? null)) {
            issues.push({ meter, expected, actual: status?.elapsed_limit_s ?? null });
          }
        } else if (expected !== null) {
          issues.push({ meter, expected, actual: 'unreported_by_remote_ledger' });
        }
      }
    } else {
      issues.push(...compareBudgetLimits(expectedLimits, remoteLimits));
    }
  }
  if (config.budget_mode && status?.mode !== config.budget_mode) {
    issues.push({ meter: 'mode', expected: config.budget_mode, actual: status?.mode ?? null });
  }
  if (config.budget_account_id && status?.account_id !== config.budget_account_id) {
    issues.push({ meter: 'account_id', expected: config.budget_account_id, actual: status?.account_id ?? null });
  }
  if (issues.length > 0) {
    throw new Error(
      `budget_binding_mismatch: SESSION.json expected budget policy differs from active remote ledger account ${status?.account_id ?? 'unknown'} (mode=${status?.mode ?? 'unknown'}): ${JSON.stringify(issues)}`
    );
  }

  const receipt = {
    schema: 'trajectory.budget_binding.v1',
    verified_at: new Date().toISOString(),
    run_id: config.run_id ?? null,
    task_id: config.task_id ?? null,
    account_id: status.account_id,
    mode: status.mode,
    policy_digest: status.policy_digest ?? null,
    initialized: status.initialized ?? true,
    expected_limits: expectedLimits,
    effective_limits: remoteLimits,
    consumed: status.consumed ?? null,
    remaining: status.remaining ?? null,
    elapsed_s: status.elapsed_s ?? 0,
    elapsed_limit_s: status.elapsed_limit_s ?? null,
    stopped: Boolean(status.stopped),
    exhausted: isBudgetStatusExhausted(status),
  };
  if (options.writeReceipt !== false) {
    const folder = resolve(dirname(configPath), config.run_root ?? '.', 'pi');
    await atomicWriteJson(resolve(folder, 'BUDGET_BINDING.json'), receipt);
  }
  return receipt;
}

export async function chargeTool(config, configPath, callId, name, options = {}) {
  const reservation = await budgetCall(config, configPath, { operation: 'reserve', operation_id: `tool:${callId}`, upper_bound: { max_tool_calls: 1 } }, options);
  await budgetCall(config, configPath, { operation: 'started', reservation }, options);
  await budgetCall(config, configPath, { operation: 'settle', reservation, measured_usage: { max_tool_calls: 1 }, evidence_ref: { tool: name, call_id: callId } }, options);
}

export function bindModelBudget(runtime, config, configPath, options = {}) {
  const original = runtime.streamSimple.bind(runtime);
  runtime.streamSimple = (model, context, streamOptions = {}) => {
    const pending = (async () => {
      const remaining = await budgetCall(config, configPath, { operation: 'remaining' }, options);
      const accountOutput = remaining.remaining.max_output_tokens;
      const providerOutput = Math.min(streamOptions.maxTokens ?? model.maxTokens, model.maxTokens);
      const maxTokens = accountOutput === null ? providerOutput : Math.min(providerOutput, Math.floor(accountOutput));
      if (maxTokens <= 0) {
        await budgetCall(config, configPath, { operation: 'reserve', operation_id: `model-exhausted:${randomUUID()}`, upper_bound: { max_output_tokens: 1 } }, options);
      }
      if (!Number.isFinite(maxTokens) || maxTokens <= 0 || !Number.isFinite(model.contextWindow)) {
        throw new Error('Provider must declare request context and output capacity');
      }
      const contextLimit = config.context?.maxInputTokens;
      if (!Number.isFinite(contextLimit) || contextLimit <= 0) {
        throw new Error('Externally frozen input context limit required');
      }
      const upper = { max_model_turns: 1, max_input_tokens: Math.min(model.contextWindow, contextLimit), max_output_tokens: maxTokens };
      const price = config.model?.budgetCostRates ?? deriveBudgetCostRates(model, upper.max_input_tokens);
      const hasLedgerCostMeter = Object.hasOwn(remaining?.limits ?? {}, 'max_provider_cost');
      const hasConfigCostMeter = Object.hasOwn(config.budget_limits ?? {}, 'max_provider_cost');
      if (hasLedgerCostMeter || hasConfigCostMeter) {
        const effectiveCostCap = hasLedgerCostMeter ? remaining.limits.max_provider_cost : config.budget_limits.max_provider_cost;
        const priced = price && !isCodexSubscriptionProvider(model.provider) && [price.input_per_token, price.output_per_token].every(x => Number.isFinite(x) && x >= 0);
        if (effectiveCostCap !== null && effectiveCostCap !== undefined && !priced) {
          throw new Error('Provider cost limit requires externally frozen or model-catalog API prices; subscription cost is unknown');
        }
        if (priced) upper.max_provider_cost = upper.max_input_tokens * price.input_per_token + upper.max_output_tokens * price.output_per_token;
      }
      const began = Date.now();
      const operationId = `model:${randomUUID()}`;
      const reservation = await budgetCall(config, configPath, { operation: 'reserve', operation_id: operationId, upper_bound: upper }, options);
      await budgetCall(config, configPath, { operation: 'started', reservation }, options);
      let response;
      try {
        response = await original(model, context, { ...streamOptions, maxTokens });
      } catch (error) {
        const safeErrText = redactSecretText(error?.message ?? String(error));
        await budgetCall(config, configPath, { operation: 'reconcile', reservation, recovery_evidence: { confirmed_not_started: false, error: safeErrText } }, options);
        const sanitized = new Error(safeErrText);
        if (error?.code !== undefined) sanitized.code = error.code;
        if (error?.status !== undefined) sanitized.status = error.status;
        throw sanitized;
      }
      let settled;
      const tokensUnbounded = remaining.mode === 'meter_only' && (remaining.limits?.max_input_tokens ?? null) === null && (remaining.limits?.max_output_tokens ?? null) === null;
      const settle = () =>
        (settled ??= (async () => {
          const message = await response.result();
          const usage = message.usage;
          const known = usage && ['input', 'output', 'cacheRead', 'cacheWrite'].every(k => Number.isFinite(usage[k]) && usage[k] >= 0);
          const measured = known
            ? { max_model_turns: 1, max_input_tokens: usage.input + usage.cacheRead + usage.cacheWrite, max_output_tokens: usage.output }
            : upper;
          if (Object.hasOwn(upper, 'max_provider_cost')) {
            measured.max_provider_cost = Number.isFinite(usage?.cost?.total) ? usage.cost.total : upper.max_provider_cost;
          }
          await budgetCall(
            config,
            configPath,
            {
              operation: 'settle',
              reservation,
              measured_usage: measured,
              usage_uncertain: !known || (Object.hasOwn(upper, 'max_provider_cost') && !Number.isFinite(usage?.cost?.total)),
              evidence_ref: {
                started_at: new Date(began).toISOString(),
                elapsed_ms: Date.now() - began,
                temperature: streamOptions.temperature ?? null,
                seed: streamOptions.seed ?? null,
                provider_capabilities: config.model?.capabilities ?? null,
                provider: model.provider,
                requested_model_id: model.id,
                returned_model_id: message.model,
                requested_thinking: config.model?.thinking,
                input_reservation_basis: 'frozen_context_estimate_limit_capped_by_provider_capacity',
                input_token_hard_limit_guaranteed: false,
                usage_bound_breach_policy: tokensUnbounded ? 'record_actual_usage_without_cumulative_stop' : 'record_actual_usage_and_stop_further_requests',
                prompt_sha256: digest(context),
                tool_policy_digest: config.tool_policy_digest,
                usage: usage ?? null,
                cost_status: Number.isFinite(usage?.cost?.total) && !isCodexSubscriptionProvider(model.provider) ? 'provider_reported' : 'unavailable',
                provider_cost: !isCodexSubscriptionProvider(model.provider) && Number.isFinite(usage?.cost?.total) ? usage.cost : null,
                output_limit_status: isCodexSubscriptionProvider(model.provider) ? 'subscription_hard_limit_not_guaranteed' : 'requested_provider_limit',
                stop_reason: message.stopReason,
              },
            },
            options
          );
          return message;
        })());
      return {
        async *[Symbol.asyncIterator]() {
          try {
            for await (const event of response) {
              if (event.type === 'done' || event.type === 'error') await settle();
              yield event;
            }
            await settle();
          } catch (error) {
            const safeErrText = redactSecretText(error?.message ?? String(error));
            if (!settled) {
              await budgetCall(config, configPath, { operation: 'reconcile', reservation, recovery_evidence: { confirmed_not_started: false, error: safeErrText } }, options);
            }
            const sanitized = new Error(safeErrText);
            if (error?.code !== undefined) sanitized.code = error.code;
            if (error?.status !== undefined) sanitized.status = error.status;
            throw sanitized;
          }
        },
        result: settle,
      };
    })();
    return {
      async *[Symbol.asyncIterator]() {
        yield* await pending;
      },
      result: async () => (await pending).result(),
    };
  };
}

export function watchBudget(config, configPath, abort, options = {}) {
  const state = { error: null };
  let busy = false;
  let closed = false;
  if (!Number.isFinite(config.domain?.pollIntervalMs) || config.domain.pollIntervalMs <= 0) {
    throw new Error('Externally configured controller polling interval is required');
  }
  const timer = setInterval(async () => {
    if (closed || busy) return;
    busy = true;
    try {
      const status = await budgetCall(config, configPath, { operation: 'remaining' }, options);
      if (isBudgetStatusExhausted(status)) {
        await budgetCall(config, configPath, { operation: 'reserve', operation_id: 'controller-watchdog:' + randomUUID(), upper_bound: {} }, options);
      }
    } catch (error) {
      if (transientTransportFailure(error)) {
        process.stderr.write(`[budget_transport_pending] ${error.message}\n`);
        return;
      }
      state.error = error;
      closed = true;
      clearInterval(timer);
      await abort(error);
    } finally {
      busy = false;
    }
  }, config.domain.pollIntervalMs);
  return {
    get error() { return state.error; },
    stop() { closed = true; clearInterval(timer); },
  };
}
