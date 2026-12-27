/**
 * Symmetric, metered pre-stop visual self-check for Research Lab `solve` sessions.
 *
 * Mirrors production `pi/session.mjs`'s `midrun_visual_check` and `pyrua-dex/core/checks.py`
 * while preserving 100% A/B fairness and post-hoc final blind-judge independence:
 * - Identical policy, prompt, check cap, and strict cost billing for BOTH Arm A and Arm B.
 * - Reuses SSOT `cli.research solve-visual-bundle` (never touches `judge/` or private files).
 * - Physics-first gate: if submitted controls fail frozen physics, returns exact `first_failure`
 *   with zero VLM tokens spent.
 * - Fails open cleanly on transient VLM/RPC errors so a valid physics pass is never discarded,
 *   while honestly marking `usage_complete = false` if any billed call lacked token accounting.
 */

import {
  defaultTransportForProvider,
  isCodexSubscriptionProvider,
  parseOptionalNonNegNumber,
  redactSecretText,
  resolveCallProviderCost,
} from './provider_auth.mjs';

export const DEFAULT_SOLVE_VISUAL_CHECK_POLICY = Object.freeze({
  enabled: false,
  max_checks: 1,
  min_remaining_turns: 2,
  max_tokens: 1024,
  timeout_ms: 180_000,
});

export const SOLVE_PRE_STOP_VISUAL_CHECK_PROMPT =
  'You are a pre-submission visual quality reviewer checking a candidate manipulation trajectory before final handoff. Compare the real human demonstration (rgb) against the simulated trajectory (sim) and staged reference (staged) across overview and contact close-up chunks strictly for: (1) hand role assignment, (2) opposing functional contact surfaces and contact timing, (3) natural wrist elevation/angle without exaggerated flexion or hovering, (4) faithful non-contact idle chain posture, and (5) object relative motion. Panels labeled sim-only show ONLY simulation geometry; never guess occluded real human contacts from sim-only views. Return STRICT JSON only: {"status": "PASS" | "NEEDS_REVISION" | "UNKNOWN", "blocking_axes": ["wrist_posture" | "contact_timing" | "contact_placement" | "idle_chain_posture" | "hand_role" | "object_motion"], "objective_discrepancy": "1-2 concise sentences citing specific timestamps (s) and observable visual defects, or empty string if PASS"}.';

export function normalizeSolveVisualCheckPolicy(raw) {
  if (raw === undefined || raw === null || raw === false) {
    return { ...DEFAULT_SOLVE_VISUAL_CHECK_POLICY, enabled: false };
  }
  if (raw === true) {
    return { ...DEFAULT_SOLVE_VISUAL_CHECK_POLICY, enabled: true };
  }
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(`Invalid solve_visual_check policy: expected boolean or object, got ${JSON.stringify(raw)}`);
  }
  const enabled = raw.enabled !== undefined ? Boolean(raw.enabled) : true;
  const maxChecks = raw.max_checks !== undefined ? Number(raw.max_checks) : DEFAULT_SOLVE_VISUAL_CHECK_POLICY.max_checks;
  if (!Number.isInteger(maxChecks) || maxChecks < 0 || maxChecks > 5) {
    throw new Error(`Invalid solve_visual_check.max_checks: expected integer in [0, 5], got ${JSON.stringify(raw.max_checks)}`);
  }
  const minRem = raw.min_remaining_turns !== undefined
    ? Number(raw.min_remaining_turns)
    : DEFAULT_SOLVE_VISUAL_CHECK_POLICY.min_remaining_turns;
  if (!Number.isInteger(minRem) || minRem < 1 || minRem > 20) {
    throw new Error(`Invalid solve_visual_check.min_remaining_turns: expected integer in [1, 20], got ${JSON.stringify(raw.min_remaining_turns)}`);
  }
  const maxTok = raw.max_tokens !== undefined ? Number(raw.max_tokens) : DEFAULT_SOLVE_VISUAL_CHECK_POLICY.max_tokens;
  if (!Number.isInteger(maxTok) || maxTok < 64 || maxTok > 8192) {
    throw new Error(`Invalid solve_visual_check.max_tokens: expected integer in [64, 8192], got ${JSON.stringify(raw.max_tokens)}`);
  }
  const timeoutMs = raw.timeout_ms !== undefined ? Number(raw.timeout_ms) : DEFAULT_SOLVE_VISUAL_CHECK_POLICY.timeout_ms;
  if (!Number.isFinite(timeoutMs) || timeoutMs < 1000 || timeoutMs > 600_000) {
    throw new Error(`Invalid solve_visual_check.timeout_ms: expected finite ms in [1000, 600000], got ${JSON.stringify(raw.timeout_ms)}`);
  }
  return {
    enabled: enabled && maxChecks > 0,
    max_checks: maxChecks,
    min_remaining_turns: minRem,
    max_tokens: maxTok,
    timeout_ms: Math.floor(timeoutMs),
  };
}

function parseStrictNonNegInt(v) {
  if (v === null || v === undefined || v === '' || typeof v === 'boolean') return null;
  const n = Number(v);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) return null;
  return n;
}

function hasMalformedTokenField(usageObj, keys) {
  for (const k of keys) {
    if (usageObj[k] !== undefined && usageObj[k] !== null && parseStrictNonNegInt(usageObj[k]) === null) {
      return true;
    }
  }
  return false;
}

function extractUsageDelta(usageObj, explicitComplete) {
  if (!usageObj || typeof usageObj !== 'object' || explicitComplete === false) {
    return { complete: false, total: 0, input: 0, output: 0 };
  }
  if (hasMalformedTokenField(usageObj, ['input', 'inputTokens', 'prompt_tokens', 'output', 'outputTokens', 'completion_tokens', 'totalTokens', 'total_tokens', 'cacheRead', 'cacheWrite'])) {
    return { complete: false, total: 0, input: 0, output: 0 };
  }
  const baseIn = parseStrictNonNegInt(usageObj.input ?? usageObj.inputTokens ?? usageObj.prompt_tokens);
  const cacheRead = parseStrictNonNegInt(usageObj.cacheRead) ?? 0;
  const cacheWrite = parseStrictNonNegInt(usageObj.cacheWrite) ?? 0;
  const outTok = parseStrictNonNegInt(usageObj.output ?? usageObj.outputTokens ?? usageObj.completion_tokens);
  const totTok = parseStrictNonNegInt(usageObj.totalTokens ?? usageObj.total_tokens);
  const effIn = baseIn !== null ? (baseIn + cacheRead + cacheWrite) : null;
  if (totTok !== null) {
    if (effIn !== null && outTok !== null && (effIn + outTok) > totTok) {
      return { complete: false, total: totTok, input: effIn, output: outTok };
    }
    const resolvedIn = effIn !== null ? effIn : (outTok !== null ? Math.max(0, totTok - outTok) : null);
    const resolvedOut = outTok !== null ? outTok : (resolvedIn !== null ? Math.max(0, totTok - resolvedIn) : null);
    if (resolvedIn !== null && resolvedOut !== null) {
      return { complete: true, total: totTok, input: resolvedIn, output: resolvedOut };
    }
    return { complete: false, total: totTok, input: resolvedIn ?? 0, output: resolvedOut ?? 0 };
  }
  if (effIn !== null && outTok !== null) {
    return { complete: true, total: effIn + outTok, input: effIn, output: outTok };
  }
  return { complete: false, total: 0, input: effIn ?? 0, output: outTok ?? 0 };
}

function extractBalancedJsonObjects(text) {
  const s = String(text || '');
  const out = [];
  let depth = 0;
  let start = -1;
  let inStr = false;
  let esc = false;
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (inStr) {
      if (esc) {
        esc = false;
      } else if (ch === '\\') {
        esc = true;
      } else if (ch === '"') {
        inStr = false;
      }
      continue;
    }
    if (ch === '"' && depth > 0) {
      inStr = true;
      continue;
    }
    if (ch === '{') {
      if (depth === 0) start = i;
      depth += 1;
    } else if (ch === '}') {
      if (depth > 0) {
        depth -= 1;
        if (depth === 0 && start >= 0) {
          out.push(s.slice(start, i + 1));
          start = -1;
        }
      }
    }
  }
  return out;
}

export function parseSolveVisualCheckVerdict(rawText) {
  const txt = String(rawText || '').trim();
  const candidates = extractBalancedJsonObjects(txt);
  let obj = null;
  for (let i = candidates.length - 1; i >= 0; i -= 1) {
    try {
      const parsed = JSON.parse(candidates[i]);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        if ('status' in parsed || 'verdict' in parsed) {
          obj = parsed;
          break;
        }
        if (obj === null) obj = parsed;
      }
    } catch {
      // ignore malformed block and inspect earlier balanced objects
    }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
    return {
      status: 'UNKNOWN',
      blocking_axes: [],
      objective_discrepancy: txt ? txt.slice(0, 300) : 'unparseable_visual_check_response',
      parsed_ok: false,
    };
  }
  const rawStatus = String(obj.status || obj.verdict || '').trim().toUpperCase();
  const status = rawStatus === 'PASS' || rawStatus === 'NEEDS_REVISION' || rawStatus === 'UNKNOWN'
    ? rawStatus
    : 'UNKNOWN';
  const axes = Array.isArray(obj.blocking_axes)
    ? [...new Set(obj.blocking_axes.map(x => String(x || '').trim()).filter(Boolean))].slice(0, 8)
    : [];
  const disc = String(obj.objective_discrepancy || obj.reason || '').trim().slice(0, 600);
  return {
    status,
    blocking_axes: axes,
    objective_discrepancy: disc,
    parsed_ok: true,
  };
}

export async function executeSolvePreStopVisualCheck({
  computeCfg,
  labRoot,
  caseId,
  controlsNpz,
  outDir,
  checkIndex,
  maxChecks,
  turn,
  maxTurns,
  remTurns,
  llmConfig,
  visualLlmFn,
  runComputeCli,
  wallBudgetMs = 180_000,
  maxTokens = DEFAULT_SOLVE_VISUAL_CHECK_POLICY.max_tokens,
  mechanismOnly = false,
}) {
  const t0 = performance.now();
  const costDelta = {
    model_calls: 0,
    total_tokens: 0,
    input_tokens: 0,
    output_tokens: 0,
    provider_cost_usd: 0,
    provider_cost_complete: true,
    usage_complete: true,
    wall_s: 0,
    bundle_cli_wall_s: 0,
    llm_wait_s: 0,
  };

  let bundle;
  const cliT0 = performance.now();
  try {
    const cliArgs = [
      'solve-visual-bundle',
      '--root', String(labRoot),
      '--case', String(caseId),
      '--submission', String(controlsNpz),
      '--out', String(outDir),
    ];
    if (mechanismOnly) cliArgs.push('--mechanism-only');
    bundle = runComputeCli(computeCfg, cliArgs);
  } catch (bundleErr) {
    costDelta.bundle_cli_wall_s = (performance.now() - cliT0) / 1000;
    costDelta.wall_s = (performance.now() - t0) / 1000;
    return {
      outcome: 'skip_error',
      status: 'UNKNOWN',
      blocking_axes: [],
      objective_discrepancy: `solve_visual_bundle_error: ${String(bundleErr?.message || bundleErr).slice(0, 240)}`,
      first_failure: null,
      cost_delta: costDelta,
      feedback_text: null,
    };
  }
  costDelta.bundle_cli_wall_s = (performance.now() - cliT0) / 1000;

  if (!bundle || bundle.validation_error || !bundle.physics_qualified) {
    costDelta.wall_s = (performance.now() - t0) / 1000;
    const ff = bundle?.first_failure || null;
    const reason = bundle?.validation_error
      ? `validation_error: ${bundle.validation_error}`
      : (ff?.reason || `${ff?.condition_id || 'physics_failed'} at ref_t=${ff?.reference_time_s ?? '?'}`);
    const fb = [
      `[Turn ${turn}/${maxTurns} | solve_visual_check | physics_failed | check ${checkIndex}/${maxChecks} | remaining_turns=${remTurns}]`,
      `Your submitted controls did NOT pass full-window frozen physics evaluation: ${reason}.`,
      'Repair the failure window, verify with ctx.eval_native, call lab.submit(updated), and re-verify before stopping.',
    ].join('\n');
    return {
      outcome: 'physics_failed',
      status: 'NEEDS_REVISION',
      blocking_axes: ['physics_failed'],
      objective_discrepancy: String(reason).slice(0, 400),
      first_failure: ff,
      cost_delta: costDelta,
      feedback_text: fb,
    };
  }

  const wireChunks = Array.isArray(bundle.wire_chunks) ? bundle.wire_chunks : [];
  if (!bundle.has_real_demonstration_evidence || wireChunks.length === 0 || typeof visualLlmFn !== 'function') {
    costDelta.wall_s = (performance.now() - t0) / 1000;
    return {
      outcome: 'pass',
      status: 'PASS',
      blocking_axes: [],
      objective_discrepancy: '',
      first_failure: null,
      cost_delta: costDelta,
      feedback_text: null,
    };
  }

  const llmT0 = performance.now();
  costDelta.model_calls = 1;
  let visRes;
  try {
    const chunkDesc = wireChunks
      .map((ch, i) => `chunk_${i}(kind=${ch.kind || 'overview'}, times_s=${JSON.stringify(ch.times_s || [])})`)
      .join(', ');
    visRes = await visualLlmFn({
      provider: llmConfig?.provider,
      model: llmConfig?.model,
      thinking: llmConfig?.thinking,
      transport: defaultTransportForProvider(llmConfig?.provider, llmConfig?.transport),
      ...(llmConfig?.auth_path ? { auth_path: llmConfig.auth_path } : {}),
      ...(llmConfig?.models_path ? { models_path: llmConfig.models_path } : {}),
      ...(llmConfig?.base_url ? { base_url: llmConfig.base_url } : {}),
      ...(llmConfig?.api ? { api: llmConfig.api } : {}),
      system_prompt: SOLVE_PRE_STOP_VISUAL_CHECK_PROMPT,
      user_text: `Pre-submission visual check (${wireChunks.length} chunk(s): ${chunkDesc}) over window=${JSON.stringify(bundle.window_duration_s)}s.`,
      images: wireChunks.map(ch => ({ mimeType: ch.mimeType || 'image/jpeg', data: ch.data })),
      max_tokens: maxTokens,
      timeout_ms: Math.max(5000, Math.floor(wallBudgetMs)),
    });
  } catch (vErr) {
    costDelta.llm_wait_s = (performance.now() - llmT0) / 1000;
    costDelta.wall_s = (performance.now() - t0) / 1000;
    const errUsage = vErr && typeof vErr === 'object' && vErr.usage && typeof vErr.usage === 'object' ? vErr.usage : null;
    const parsedErrUsage = extractUsageDelta(errUsage, errUsage ? true : false);
    costDelta.total_tokens = parsedErrUsage.total;
    costDelta.input_tokens = parsedErrUsage.input;
    costDelta.output_tokens = parsedErrUsage.output;
    costDelta.usage_complete = parsedErrUsage.complete;
    const errUsd = parseOptionalNonNegNumber(errUsage?.cost?.total);
    if (errUsd !== null) {
      costDelta.provider_cost_usd = Number(errUsd.toFixed(8));
    }
    if (llmConfig?.provider && !isCodexSubscriptionProvider(llmConfig.provider)) {
      costDelta.provider_cost_complete = false;
    }
    return {
      outcome: 'skip_error',
      status: 'UNKNOWN',
      blocking_axes: [],
      objective_discrepancy: `solve_visual_check_llm_error: ${redactSecretText(String(vErr?.message || vErr)).slice(0, 240)}`,
      first_failure: null,
      cost_delta: costDelta,
      feedback_text: null,
    };
  }

  costDelta.llm_wait_s = (performance.now() - llmT0) / 1000;
  costDelta.wall_s = (performance.now() - t0) / 1000;
  const parsedUsage = extractUsageDelta(visRes?.usage, visRes?.usage_complete);
  costDelta.total_tokens = parsedUsage.total;
  costDelta.input_tokens = parsedUsage.input;
  costDelta.output_tokens = parsedUsage.output;
  costDelta.usage_complete = parsedUsage.complete;
  const visCost = resolveCallProviderCost(visRes, llmConfig?.provider);
  if (visCost.usd !== null) {
    costDelta.provider_cost_usd = visCost.usd;
  }
  if (!visCost.complete) {
    costDelta.provider_cost_complete = false;
  }

  const parsed = parseSolveVisualCheckVerdict(visRes?.text || '');
  const needsFix = parsed.status === 'NEEDS_REVISION' || (parsed.status === 'UNKNOWN' && parsed.blocking_axes.length > 0);
  if (!needsFix) {
    return {
      outcome: 'pass',
      status: parsed.status,
      blocking_axes: parsed.blocking_axes,
      objective_discrepancy: parsed.objective_discrepancy,
      first_failure: null,
      cost_delta: costDelta,
      feedback_text: null,
    };
  }

  const axesTag = parsed.blocking_axes.length > 0 ? parsed.blocking_axes.join(', ') : 'visual_kinematic_mismatch';
  const fb = [
    `[Turn ${turn}/${maxTurns} | solve_visual_check | ${parsed.status} | check ${checkIndex}/${maxChecks} | remaining_turns=${remTurns}]`,
    `Pre-submission independent visual check flagged [${axesTag}]: ${parsed.objective_discrepancy || 'Whole-hand posture or contact timing diverges from Real RGB demonstration.'}`,
    "Your current physics-passing submission remains safely saved. Inspect the flagged timestamp(s) via ctx.show(best_row, times_s=[...], compare=('rgb', 'staged', 'sim'), scale='contact_closeup') and ctx.kin.review_rollout(...), apply a targeted refinement (e.g. ctx.kin.polish_trajectory / ctx.kin.retime_hand_window / ctx.kin.synthesize_contact_span), verify physics via ctx.eval_native, and call lab.submit(updated) before stopping.",
  ].join('\n');

  return {
    outcome: 'needs_revision',
    status: parsed.status,
    blocking_axes: parsed.blocking_axes,
    objective_discrepancy: parsed.objective_discrepancy,
    first_failure: null,
    cost_delta: costDelta,
    feedback_text: fb,
  };
}
