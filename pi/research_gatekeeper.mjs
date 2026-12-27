/**
 * Independent default-REJECT Red-Team Gatekeeper Agent (Research Lab V2 — Gate 1).
 *
 * Design invariants:
 * - Flat process model: never nests LLMs inside Python sandboxes; runs Landlock + scrubbed-env
 *   adversarial probes strictly via `cli.research gatekeeper-inspect` and `gatekeeper-probe`.
 * - Fail-closed default-REJECT: returns `APPROVE` ONLY when (a) response parses as strict JSON
 *   with `verdict === "APPROVE"`, (b) ALL 5 checklist gates explicitly pass with concrete evidence,
 *   (c) ZERO deterministic hard blocks fired (SE(2) equivariance, synthetic hetero hand, opening
 *   hinge symmetry, AST anti-patterns), and (d) for `probe_mode === "SANDBOX_PROBES"` the sandbox
 *   probe actually executed with `ok === true`.
 * - Non-code deliverables (`A1_CARD.json`, `.md`, deletion-only diffs) follow explicit
 *   `probe_mode: "N/A_NON_CODE"` (never silently skipped; all 5 checklist gates still audited).
 * - Lossless Stage-1 provider/cost accounting (`usage_complete`, `provider_cost_usd`,
 *   `provider_cost_complete`, secret redaction) with injectable `gatekeeperLlmFn` for tests.
 */
import { existsSync, lstatSync, mkdirSync, realpathSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { invokeLlmBridge } from './llm_bridge.mjs';
import {
  defaultTransportForProvider,
  isCodexSubscriptionProvider,
  parseOptionalNonNegNumber,
  redactSecretText,
  resolveCallProviderCost,
} from './provider_auth.mjs';
import {
  isPreResponseTransportError,
  isTransientLlmError,
  runComputeCli,
  runSsh,
  shQuote,
} from './research.mjs';
import {
  computeRetryDelayMs,
  createGatekeeperBudgetError,
  createGatekeeperInfraError,
  createGatekeeperOutageError,
  resolveResearchLlmRetryPolicy,
} from './research_retry_policy.mjs';

export const GATEKEEPER_VERDICT_SCHEMA = 'trajectory.gatekeeper_verdict.v1';
export const GATEKEEPER_OUTAGE_ABORT_SCHEMA = 'trajectory.gatekeeper_outage_abort.v1';

export const GATEKEEPER_CHECKLIST_GATES = Object.freeze([
  'anti_specialization',
  'no_arbitrary_constants',
  'ssot_dedup',
  'cold_start_clarity',
  'empirical_dev_grounding',
]);

export const DEFAULT_GATEKEEPER_POLICY = Object.freeze({
  enabled: false,
  max_reworks: 1,
  max_llm_turns: 2,
  max_tokens: 2048,
  timeout_ms: 180_000,
  cpu_timeout_s: 20,
  wall_timeout_s: 30,
  reset_on_eval_no_gain: false,
  max_config_numeric_literals: null,
  max_primitive_params: null,
  max_primitive_loc: null,
  max_primitive_branches: null,
  block_hidden_sim_in_primitives: true,
});

const ALLOWED_GATEKEEPER_POLICY_KEYS = Object.freeze(new Set(Object.keys(DEFAULT_GATEKEEPER_POLICY)));

const HARD_ANTI_PATTERN_KINDS = new Set([
  'ctrlrange_sum_zero_assumption',
  'world_azimuth_quantization',
]);

export const GATEKEEPER_SYSTEM_PROMPT = [
  'You are an independent Red-Team Gatekeeper Agent auditing a frozen Research Lab deliverable BEFORE it is allowed to enter held-out blind evaluation.',
  'Your default decision is REJECT. APPROVE ONLY if every single gate below is demonstrably satisfied with concrete evidence:',
  '1. anti_specialization: Zero task/case/shape-bucket hardcoding, zero closing-only hinge bias, zero world-axis/world-Z assumptions, zero embodiment/DOF/ctrlrange-symmetry assumptions. Wrapping special-case heuristics inside a Config dataclass or adding plausible-sounding physics prose does NOT pass this gate.',
  '2. no_arbitrary_constants: Zero ungrounded policy heuristics, timing offset tables, or arbitrary scaling ratios (including those hidden inside Config classes, dicts, or function defaults). Distinguish benign mathematical solver tolerances, small exact dimensions, and standard geometric angles (`numerical_tol_or_dim_literals` such as 1e-6, 1e-9, pi/2, 3D vector dims) from arbitrary policy/threshold constants (`policy_or_config_numeric_literals`); do NOT reject clean first-principles numerical solvers solely for standard tolerances or geometric dimensions.',
  '3. ssot_dedup: Does not duplicate or fork existing `ctx.kin` / `ctx.diag` / workbench primitives; cleanly extends or deletes redundancy.',
  '4. cold_start_clarity: Concise, low-friction API/docs usable by a cold-start Solver without bloated mental overhead. Prefer small, pure Layer-1 white-box primitives (returning concrete physical counterexamples such as slip/clearance/wrench diagnostics, audited in `inspect_summary.primitive_complexity_audit` with zero undeclared simulation rollouts) over sprawling multi-branch monoliths. Respect `inspect_summary.visibility_tier_audit` when declared (`L1` <= 1 new core public method; `L2` conditional helper catalog; `L3` embedded diagnostic with 0 new public methods). Optional Layer-2 skills (`desk/skills/<id>.md`, audited in `inspect_summary.skills_audit`) must be strictly semantic-free physical-fingerprint playbooks bound to real `ctx.kin.*`/`ctx.ext.*` symbols (`skills_audit.ok === true`).',
  '5. empirical_dev_grounding: Directly addresses an observed dev failure mode or removes verified friction without introducing brittle assumptions. Verify `inspect_summary.empirical_eval_audit` (worker-recorded `eval_receipts` bound to delivered `.py` SHA-256 digests across dev slices) rather than trusting prose claims alone.',
  '',
  'If `probe_mode` is "SANDBOX_PROBES", you may return ONE targeted probe turn first — and when `custom_probe_required` is true in the input JSON (e.g. built-in auto-probes covered 0 symbols or missed A1/W1 code), emitting `action="run_probe"` on turn 1 is MANDATORY before emitting APPROVE (otherwise deterministic hard blocks override APPROVE to REJECT):',
  '  {"action":"run_probe","reason":"...","probe_script":"<short <=40-line python script using ctx_orig, ctx_rot, ctx_hetero, ctx_opening, batch_orig, batch_rot, batch_hetero, batch_opening, w1_research, se2_params, verify_se2_equivariance, check_ctrl_bounds, np, mujoco; do NOT import workbench.* modules—use pre-bound w1_research.<module> and ctx_orig.kin / ctx_orig.ext directly>"}',
  'Otherwise (or after receiving probe output, or when `probe_mode` is "N/A_NON_CODE"), return STRICT JSON ONLY:',
  '  {"action":"verdict","verdict":"APPROVE"|"REJECT","summary":"1-2 sentences","blocking_reasons":["..."],"checklist":{"anti_specialization":{"status":"PASS"|"FAIL","evidence":"..."},"no_arbitrary_constants":{"status":"PASS"|"FAIL","evidence":"..."},"ssot_dedup":{"status":"PASS"|"FAIL","evidence":"..."},"cold_start_clarity":{"status":"PASS"|"FAIL","evidence":"..."},"empirical_dev_grounding":{"status":"PASS"|"FAIL","evidence":"..."}}}',
].join('\n');

export function normalizeGatekeeperPolicy(raw) {
  if (raw === undefined || raw === null || raw === false) {
    return { ...DEFAULT_GATEKEEPER_POLICY, enabled: false };
  }
  if (raw === true) {
    return { ...DEFAULT_GATEKEEPER_POLICY, enabled: true };
  }
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(`Invalid gatekeeper policy: expected boolean or object, got ${JSON.stringify(raw)}`);
  }
  const unknownKeys = Object.keys(raw).filter(k => !ALLOWED_GATEKEEPER_POLICY_KEYS.has(k));
  if (unknownKeys.length > 0) {
    throw new Error(
      `Invalid gatekeeper policy: unknown key(s) ${JSON.stringify(unknownKeys)}; allowed keys are ${JSON.stringify([...ALLOWED_GATEKEEPER_POLICY_KEYS])}`,
    );
  }
  const enabled = raw.enabled !== undefined ? Boolean(raw.enabled) : true;
  const maxReworks = raw.max_reworks !== undefined
    ? Number(raw.max_reworks)
    : DEFAULT_GATEKEEPER_POLICY.max_reworks;
  if (!Number.isInteger(maxReworks) || maxReworks < 0 || maxReworks > 10) {
    throw new Error(`Invalid gatekeeper.max_reworks: expected integer in [0, 10], got ${JSON.stringify(raw.max_reworks)}`);
  }
  const maxTurns = raw.max_llm_turns !== undefined
    ? Number(raw.max_llm_turns)
    : DEFAULT_GATEKEEPER_POLICY.max_llm_turns;
  if (!Number.isInteger(maxTurns) || maxTurns < 1 || maxTurns > 4) {
    throw new Error(`Invalid gatekeeper.max_llm_turns: expected integer in [1, 4], got ${JSON.stringify(raw.max_llm_turns)}`);
  }
  const maxTokens = raw.max_tokens !== undefined
    ? Number(raw.max_tokens)
    : DEFAULT_GATEKEEPER_POLICY.max_tokens;
  if (!Number.isInteger(maxTokens) || maxTokens < 128 || maxTokens > 16384) {
    throw new Error(`Invalid gatekeeper.max_tokens: expected integer in [128, 16384], got ${JSON.stringify(raw.max_tokens)}`);
  }
  const timeoutMs = raw.timeout_ms !== undefined
    ? Number(raw.timeout_ms)
    : DEFAULT_GATEKEEPER_POLICY.timeout_ms;
  if (!Number.isFinite(timeoutMs) || timeoutMs < 1000 || timeoutMs > 600_000) {
    throw new Error(`Invalid gatekeeper.timeout_ms: expected finite ms in [1000, 600000], got ${JSON.stringify(raw.timeout_ms)}`);
  }
  const cpuTimeoutS = raw.cpu_timeout_s !== undefined
    ? Number(raw.cpu_timeout_s)
    : DEFAULT_GATEKEEPER_POLICY.cpu_timeout_s;
  if (!Number.isInteger(cpuTimeoutS) || cpuTimeoutS < 5 || cpuTimeoutS > 120) {
    throw new Error(`Invalid gatekeeper.cpu_timeout_s: expected integer in [5, 120], got ${JSON.stringify(raw.cpu_timeout_s)}`);
  }
  const wallTimeoutS = raw.wall_timeout_s !== undefined
    ? Number(raw.wall_timeout_s)
    : DEFAULT_GATEKEEPER_POLICY.wall_timeout_s;
  if (!Number.isFinite(wallTimeoutS) || wallTimeoutS < 5 || wallTimeoutS > 180) {
    throw new Error(`Invalid gatekeeper.wall_timeout_s: expected finite seconds in [5, 180], got ${JSON.stringify(raw.wall_timeout_s)}`);
  }
  let maxConfigLits = null;
  if (raw.max_config_numeric_literals !== undefined && raw.max_config_numeric_literals !== null) {
    const n = Number(raw.max_config_numeric_literals);
    if (!Number.isInteger(n) || n < 0) {
      throw new Error(`Invalid gatekeeper.max_config_numeric_literals: expected non-negative int or null, got ${JSON.stringify(raw.max_config_numeric_literals)}`);
    }
    maxConfigLits = n;
  }
  const parseOptionalIntCap = (key, minVal) => {
    const rv = raw[key];
    if (rv === undefined || rv === null) return null;
    const n = Number(rv);
    if (!Number.isInteger(n) || n < minVal) {
      throw new Error(`Invalid gatekeeper.${key}: expected integer >= ${minVal} or null, got ${JSON.stringify(rv)}`);
    }
    return n;
  };
  const maxPrimParams = parseOptionalIntCap('max_primitive_params', 1);
  const maxPrimLoc = parseOptionalIntCap('max_primitive_loc', 1);
  const maxPrimBranches = parseOptionalIntCap('max_primitive_branches', 0);
  const blockHiddenSim = raw.block_hidden_sim_in_primitives !== undefined
    ? Boolean(raw.block_hidden_sim_in_primitives)
    : DEFAULT_GATEKEEPER_POLICY.block_hidden_sim_in_primitives;
  return {
    enabled,
    max_reworks: maxReworks,
    max_llm_turns: maxTurns,
    max_tokens: maxTokens,
    timeout_ms: Math.floor(timeoutMs),
    cpu_timeout_s: cpuTimeoutS,
    wall_timeout_s: wallTimeoutS,
    reset_on_eval_no_gain: Boolean(raw.reset_on_eval_no_gain),
    max_config_numeric_literals: maxConfigLits,
    max_primitive_params: maxPrimParams,
    max_primitive_loc: maxPrimLoc,
    max_primitive_branches: maxPrimBranches,
    block_hidden_sim_in_primitives: blockHiddenSim,
  };
}

function parseStrictNonNegInt(v) {
  if (v === null || v === undefined || v === '' || typeof v === 'boolean') return null;
  const n = Number(v);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) return null;
  return n;
}

function extractUsageDelta(usageObj, explicitComplete) {
  if (!usageObj || typeof usageObj !== 'object' || explicitComplete === false) {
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
      if (esc) esc = false;
      else if (ch === '\\') esc = true;
      else if (ch === '"') inStr = false;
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

export function parseGatekeeperResponse(rawText) {
  const txt = String(rawText || '').trim();
  const blocks = extractBalancedJsonObjects(txt);
  let parsed = null;
  for (let i = blocks.length - 1; i >= 0; i -= 1) {
    try {
      const cand = JSON.parse(blocks[i]);
      if (cand && typeof cand === 'object' && !Array.isArray(cand)) {
        if ('action' in cand || 'verdict' in cand || 'probe_script' in cand) {
          parsed = cand;
          break;
        }
        if (parsed === null) parsed = cand;
      }
    } catch {
      // ignore malformed JSON slice
    }
  }
  if (!parsed || typeof parsed !== 'object') {
    return {
      action: 'verdict',
      verdict: 'REJECT',
      parsed_ok: false,
      summary: 'Unparseable Gatekeeper response; fail-closed default REJECT.',
      blocking_reasons: ['unparseable_gatekeeper_response'],
      checklist: Object.fromEntries(
        GATEKEEPER_CHECKLIST_GATES.map(g => [g, { status: 'FAIL', evidence: 'unparseable_response' }]),
      ),
    };
  }
  const act = String(parsed.action || (parsed.probe_script ? 'run_probe' : 'verdict')).trim().toLowerCase();
  if (act === 'run_probe' && typeof parsed.probe_script === 'string' && parsed.probe_script.trim()) {
    return {
      action: 'run_probe',
      parsed_ok: true,
      reason: String(parsed.reason || '').trim().slice(0, 400),
      probe_script: String(parsed.probe_script).trim(),
    };
  }
  const rawVerdict = String(parsed.verdict || '').trim().toUpperCase();
  const rawChecklist = parsed.checklist && typeof parsed.checklist === 'object' && !Array.isArray(parsed.checklist)
    ? parsed.checklist
    : {};
  const checklist = {};
  const missingOrFailed = [];
  for (const gate of GATEKEEPER_CHECKLIST_GATES) {
    const entry = rawChecklist[gate];
    const st = entry && typeof entry === 'object' ? String(entry.status || '').trim().toUpperCase() : 'FAIL';
    const ev = entry && typeof entry === 'object' ? String(entry.evidence || '').trim().slice(0, 400) : '';
    const normSt = st === 'PASS' ? 'PASS' : 'FAIL';
    checklist[gate] = { status: normSt, evidence: ev || (normSt === 'PASS' ? 'verified' : 'missing_or_failed') };
    if (normSt !== 'PASS') {
      missingOrFailed.push(`${gate}: ${checklist[gate].evidence}`);
    }
  }
  const blocking = Array.isArray(parsed.blocking_reasons)
    ? parsed.blocking_reasons.map(x => String(x || '').trim()).filter(Boolean).slice(0, 16)
    : [];
  // Default-REJECT: APPROVE only if explicitly requested AND all 5 checklist gates are PASS AND zero blocking reasons.
  const llmApproved = rawVerdict === 'APPROVE' && missingOrFailed.length === 0 && blocking.length === 0;
  if (!llmApproved && blocking.length === 0) {
    blocking.push(...(missingOrFailed.length > 0 ? missingOrFailed : [`llm_verdict_${rawVerdict || 'EMPTY'}`]));
  }
  return {
    action: 'verdict',
    verdict: llmApproved ? 'APPROVE' : 'REJECT',
    parsed_ok: true,
    summary: String(parsed.summary || '').trim().slice(0, 500),
    blocking_reasons: blocking,
    checklist,
  };
}

/**
 * Single source of truth (SSOT) computing sandbox probe coverage gaps across ALL 3 coverage rules
 * (overall zero symbols, unprobed A1 Python files, unprobed W1 Python files) and builtin_skipped guard.
 * Reused identically by `isCustomProbeRequired`, `evaluateDeterministicGatekeeperHardBlocks`, and
 * `research_loop.mjs` verdict reconciliation (`probeIntegrityOk`).
 */
export function evaluateProbeCoverageGaps(inspectReport, probeResult) {
  const gaps = [];
  if (!inspectReport || typeof inspectReport !== 'object') return gaps;
  if (String(inspectReport.probe_mode || 'N/A_NON_CODE') !== 'SANDBOX_PROBES') return gaps;
  if (!probeResult || probeResult.probe_executed !== true || probeResult.ok !== true) return gaps;
  if (probeResult.builtin_skipped === true) {
    gaps.push('builtin_probe_skipped_on_primary_result');
  }
  const nProbed = Number(probeResult.probed_symbol_count ?? (probeResult.builtin_results || []).length);
  if (nProbed === 0) {
    gaps.push('zero_symbols_probed_without_custom_probe');
  }
  const hasA1Code = Array.isArray(inspectReport.a1_py_files) && inspectReport.a1_py_files.length > 0;
  const nA1Probed = Number(probeResult.a1_probed_symbol_count ?? 0);
  if (hasA1Code && nA1Probed === 0) {
    gaps.push('a1_code_unprobed_without_custom_probe');
  }
  const hasW1Code = Array.isArray(inspectReport.delivered_workbench_files)
    && inspectReport.delivered_workbench_files.some(f => String(f).endsWith('.py'));
  const nW1Probed = Number(probeResult.w1_probed_symbol_count ?? 0);
  if (hasW1Code && nW1Probed === 0) {
    gaps.push('w1_diff_unprobed_without_custom_probe');
  }
  return gaps;
}

export function isCustomProbeRequired(inspectReport, probeResult) {
  return evaluateProbeCoverageGaps(inspectReport, probeResult).some(
    g => g !== 'builtin_probe_skipped_on_primary_result',
  );
}

export function evaluateDeterministicGatekeeperHardBlocks(
  inspectReport,
  probeResult,
  policy = DEFAULT_GATEKEEPER_POLICY,
  customProbeResult = null,
) {
  const hardBlocks = [];
  if (!inspectReport || typeof inspectReport !== 'object') {
    hardBlocks.push('missing_inspect_report');
    return hardBlocks;
  }
  if (inspectReport.gate_passed !== true) {
    hardBlocks.push('static_snapshot_gate_failed');
  }
  if (inspectReport.has_substantive_deliverable !== true) {
    hardBlocks.push('snapshot_has_no_substantive_deliverable');
  }
  if (inspectReport.skills_audit && inspectReport.skills_audit.ok === false) {
    const skViols = Array.isArray(inspectReport.skills_audit.violations)
      ? inspectReport.skills_audit.violations.slice(0, 6).join('; ')
      : 'failed';
    hardBlocks.push(`skills_audit_failed:${skViols || 'failed'}`);
  }
  const vtAudit = inspectReport.visibility_tier_audit && typeof inspectReport.visibility_tier_audit === 'object'
    ? inspectReport.visibility_tier_audit
    : null;
  if (vtAudit) {
    const vtViols = Array.isArray(vtAudit.violations)
      ? vtAudit.violations.map(v => String(v || '').trim()).filter(Boolean)
      : [];
    if (vtAudit.ok === false || vtViols.length > 0) {
      if (vtViols.length > 0) {
        for (const v of vtViols.slice(0, 6)) {
          hardBlocks.push(v);
        }
      } else {
        hardBlocks.push('visibility_tier_audit_failed');
      }
    } else {
      const vtTier = vtAudit.visibility_tier;
      const nNewApi = Number(vtAudit.new_public_api_count || 0);
      if (vtTier === 'L1' && nNewApi > 1) {
        hardBlocks.push(`l1_visibility_quota_exceeded:${nNewApi}>1`);
      } else if (vtTier === 'L3' && nNewApi > 0) {
        hardBlocks.push(`l3_declared_with_new_public_api:${nNewApi}>0`);
      }
    }
  }
  const compAudit = inspectReport.primitive_complexity_audit && typeof inspectReport.primitive_complexity_audit === 'object'
    ? inspectReport.primitive_complexity_audit
    : null;
  if (
    policy?.block_hidden_sim_in_primitives !== false
    && compAudit
    && Array.isArray(compAudit.hidden_sim_violations)
    && compAudit.hidden_sim_violations.length > 0
  ) {
    for (const hv of compAudit.hidden_sim_violations.slice(0, 8)) {
      if (hv && typeof hv === 'object') {
        hardBlocks.push(
          `hidden_sim_in_primitive:${hv.symbol || hv.qualname || 'unknown'}@${hv.file || '?'}:${hv.line || 0}(${hv.reason || 'undeclared_sim_rollout'})`,
        );
      }
    }
  }
  if (compAudit && Array.isArray(compAudit.entries)) {
    const complexityChecks = [
      ['max_primitive_params', 'n_params', 'w0_n_params', 'delta_n_params', 'primitive_params_exceeded'],
      ['max_primitive_loc', 'loc', 'w0_loc', 'delta_loc', 'primitive_loc_exceeded'],
      ['max_primitive_branches', 'branches', 'w0_branches', 'delta_branches', 'primitive_branches_exceeded'],
    ];
    for (const [polKey, field, w0Field, deltaField, blockPrefix] of complexityChecks) {
      const lim = policy?.[polKey];
      if (lim === null || lim === undefined) continue;
      const limNum = Number(lim);
      for (const entry of compAudit.entries) {
        if (!entry || typeof entry !== 'object') continue;
        const val = Number(entry[field] || 0);
        const isModified = entry.change_kind === 'w1_modified';
        const w0Val = entry[w0Field] !== null && entry[w0Field] !== undefined ? Number(entry[w0Field]) : null;
        const deltaVal = Number(entry[deltaField] || 0);
        let exceeded = false;
        if (isModified) {
          if (deltaVal > 0) {
            if (w0Val !== null && w0Val > limNum) {
              // Pre-existing W0 monolith: forbid adding any extra params; bound net LOC/branch growth tightly.
              const maxDelta = polKey === 'max_primitive_params'
                ? 0
                : Math.max(1, Math.floor(limNum * 0.25));
              exceeded = deltaVal > maxDelta;
            } else {
              exceeded = val > limNum;
            }
          }
        } else {
          exceeded = val > limNum;
        }
        if (exceeded) {
          hardBlocks.push(
            `${blockPrefix}:${entry.qualname || 'unknown'}@${entry.file || '?'}:${entry.line || 0}(${val}>${limNum})`,
          );
        }
      }
    }
  }
  const probeMode = String(inspectReport.probe_mode || 'N/A_NON_CODE');
  if (probeMode === 'SANDBOX_PROBES') {
    const innerCustom = (customProbeResult && typeof customProbeResult === 'object' && 'custom_probe' in customProbeResult)
      ? customProbeResult.custom_probe
      : customProbeResult;
    const customRan = Boolean(innerCustom && typeof innerCustom === 'object');
    const customOk = Boolean(customRan && innerCustom.ok === true);
    if (customRan && innerCustom.ok === false) {
      hardBlocks.push(`custom_probe_failed:${String(innerCustom.error || 'failed').slice(0, 200)}`);
    }
    if (!probeResult || probeResult.probe_executed !== true || probeResult.ok !== true) {
      hardBlocks.push(`sandbox_probe_unexecuted_or_failed:${String(probeResult?.error || 'unknown').slice(0, 240)}`);
    } else {
      for (const gap of evaluateProbeCoverageGaps(inspectReport, probeResult)) {
        if (gap === 'builtin_probe_skipped_on_primary_result' || !customOk) {
          hardBlocks.push(gap);
        }
      }
      if (probeResult.se2_equivariant === false) {
        const failedSyms = (probeResult.builtin_results || [])
          .filter(r => r?.se2 && r.se2.equivariant === false)
          .map(r => `${r.symbol}(${(r.se2.mismatches || [r.se2.error]).filter(Boolean).join('; ')})`)
          .slice(0, 4);
        hardBlocks.push(`se2_equivariance_violation:${failedSyms.join(' | ') || 'failed'}`);
      }
      if (probeResult.hetero_hand_passed === false) {
        const failedSyms = (probeResult.builtin_results || [])
          .filter(r => r?.hetero_hand && r.hetero_hand.passed === false)
          .map(r => `${r.symbol}(${(r.hetero_hand.errors || []).join('; ')})`)
          .slice(0, 4);
        hardBlocks.push(`hetero_hand_compatibility_failure:${failedSyms.join(' | ') || 'failed'}`);
      }
      if (probeResult.opening_hinge_asymmetry === true) {
        hardBlocks.push('closing_only_hinge_asymmetry:asymmetric_opening_vs_closing_hinge_support');
      }
    }
    const sigs = Array.isArray(inspectReport.anti_pattern_signals) ? inspectReport.anti_pattern_signals : [];
    for (const sig of sigs) {
      if (sig && HARD_ANTI_PATTERN_KINDS.has(String(sig.kind || ''))) {
        hardBlocks.push(`ast_anti_pattern:${sig.kind}@${sig.file}:${sig.line}`);
      }
    }
    if (
      policy.max_config_numeric_literals !== null
      && policy.max_config_numeric_literals !== undefined
      && Number(inspectReport.config_or_default_numeric_literals || 0) > Number(policy.max_config_numeric_literals)
    ) {
      hardBlocks.push(
        `config_numeric_literals_exceeded:${inspectReport.config_or_default_numeric_literals}>${policy.max_config_numeric_literals}`,
      );
    }
  }
  return hardBlocks;
}

function resolveRealExistingPrefix(absPath) {
  const target = resolve(String(absPath));
  const tail = [];
  let cur = target;
  while (!existsSync(cur)) {
    const parent = dirname(cur);
    if (parent === cur) break;
    tail.unshift(cur.slice(parent.length).replace(/^\/+/, ''));
    cur = parent;
  }
  const realBase = existsSync(cur) ? realpathSync(cur) : cur;
  return tail.length > 0 ? resolve(realBase, ...tail) : realBase;
}

function assertVerdictPathConfined(labRoot, verdictPath, { isRemote = false } = {}) {
  const rootStr = String(labRoot || '').replace(/\/+$/, '');
  const vpStr = String(verdictPath || '');
  if (!vpStr || vpStr.split(/[\\/]/).includes('..')) {
    throw new Error(`Refusing unsafe verdictPath: ${JSON.stringify(verdictPath)}`);
  }
  if (rootStr) {
    const rootRes = isRemote ? resolve(rootStr) : resolveRealExistingPrefix(rootStr);
    const vpRes = isRemote ? resolve(vpStr) : resolveRealExistingPrefix(vpStr);
    const rel = relative(rootRes, vpRes);
    if (!rel || rel.startsWith('..') || rel.startsWith('/')) {
      throw new Error(`verdictPath escapes labRoot (${rootStr}): ${vpStr}`);
    }
    if (!isRemote) {
      // Mirror isolation.py::assert_path_within top-down check on raw unresolved verdictPath:
      // tolerate OS parent prefix symlinks (e.g. macOS /var -> /private/var) while rejecting ANY
      // symlink component (live, internal-redirect, loop, or dangling) strictly beneath labRoot.
      const rawTarget = resolve(vpStr);
      const rawRoot = resolve(rootStr);
      const ancestors = [];
      let cur = rawTarget;
      while (true) {
        ancestors.push(cur);
        const parent = dirname(cur);
        if (parent === cur) break;
        cur = parent;
      }
      ancestors.reverse();
      let matchIdx = -1;
      for (let i = 0; i < ancestors.length; i += 1) {
        const anc = ancestors[i];
        let st = null;
        try {
          st = lstatSync(anc);
        } catch (err) {
          if (err?.code === 'ENOENT') break;
          throw err;
        }
        if (st.isSymbolicLink() && anc !== rawRoot) continue;
        try {
          if (realpathSync(anc) === rootRes) {
            matchIdx = i;
            break;
          }
        } catch {
          continue;
        }
      }
      if (matchIdx < 0 || matchIdx >= ancestors.length - 1) {
        throw new Error(`verdictPath does not reside cleanly under labRoot (${rootStr}): ${vpStr}`);
      }
      for (let i = matchIdx + 1; i < ancestors.length; i += 1) {
        const walk = ancestors[i];
        let st = null;
        try {
          st = lstatSync(walk);
        } catch (err) {
          if (err?.code === 'ENOENT') continue;
          throw err;
        }
        if (st.isSymbolicLink()) {
          throw new Error(`Refusing symlink inside verdictPath under labRoot: ${walk}`);
        }
      }
    }
  }
}

function writeVerdictRemoteOrLocal(computeCfg, labRoot, verdictPath, verdictDoc) {
  const isRemote = Boolean(computeCfg?.ssh_host);
  assertVerdictPathConfined(labRoot, verdictPath, { isRemote });
  const payload = JSON.stringify(verdictDoc, null, 2) + '\n';
  if (isRemote) {
    const tmpPath = `${verdictPath}.${process.pid}.tmp`;
    runSsh(
      computeCfg.ssh_host,
      `mkdir -p -- ${shQuote(dirname(verdictPath))} && cat > ${shQuote(tmpPath)} && mv -f -- ${shQuote(tmpPath)} ${shQuote(verdictPath)}`,
      { input: payload },
    );
    return;
  }
  const abs = resolve(String(verdictPath));
  mkdirSync(dirname(abs), { recursive: true });
  const tmp = `${abs}.${process.pid}.tmp`;
  writeFileSync(tmp, payload, 'utf8');
  renameSync(tmp, abs);
}

function removeArtifactRemoteOrLocal(computeCfg, labRoot, targetPath) {
  if (!targetPath) return;
  const isRemote = Boolean(computeCfg?.ssh_host);
  assertVerdictPathConfined(labRoot, targetPath, { isRemote });
  if (isRemote) {
    runSsh(computeCfg.ssh_host, `rm -f -- ${shQuote(targetPath)}`);
    return;
  }
  const abs = resolve(String(targetPath));
  if (existsSync(abs)) {
    unlinkSync(abs);
  }
}

function defaultSleepMs(ms) {
  return new Promise(resolveTimer => setTimeout(resolveTimer, Math.max(0, Math.floor(ms))));
}

export function extractGatekeeperCost(verdictDoc) {
  const c = verdictDoc?.cost && typeof verdictDoc.cost === 'object' ? verdictDoc.cost : {};
  const complete = c.usage_complete !== false && c.total_tokens !== null && c.total_tokens !== undefined && Number.isFinite(Number(c.total_tokens));
  const costComplete = c.provider_cost_complete !== false;
  const usd = parseOptionalNonNegNumber(c.provider_cost_usd) ?? parseOptionalNonNegNumber(c.observed_provider_cost_usd) ?? 0;
  return {
    total_tokens: complete ? Number(c.total_tokens) : Number(c.total_tokens || 0),
    usage_complete: complete,
    provider_cost_usd: Number(usd.toFixed(8)),
    provider_cost_complete: costComplete,
    model_calls: Math.max(0, Number(c.model_calls || 0)),
    controlled_candidates: 0,
    controlled_steps: 0,
    wall_s: Number(Math.max(0, Number(c.wall_s || 0)).toFixed(4)),
    ...(verdictDoc?.snapshot_id ? { snapshot_id: String(verdictDoc.snapshot_id) } : {}),
  };
}

export async function runResearchGatekeeper({
  computeCfg,
  labRoot,
  snapshotId,
  freezeDir,
  verdictPath,
  abortPath = null,
  outageAttemptSeq = 1,
  taskId = null,
  llmConfig = {},
  llmDeps = {},
  gatekeeperPolicy = null,
  gatekeeperLlmFn = null,
  offline = false,
  maxTotalModelCalls = null,
  totalWallMs = null,
  sleepFn = null,
}) {
  const t0 = performance.now();
  const policy = normalizeGatekeeperPolicy(gatekeeperPolicy ?? { enabled: true });
  const isRemote = Boolean(computeCfg?.ssh_host);
  if (verdictPath) {
    assertVerdictPathConfined(labRoot, verdictPath, { isRemote });
  }
  if (abortPath) {
    assertVerdictPathConfined(labRoot, abortPath, { isRemote });
  }
  if (maxTotalModelCalls !== null && maxTotalModelCalls !== undefined) {
    if (typeof maxTotalModelCalls !== 'number' || !Number.isInteger(maxTotalModelCalls) || maxTotalModelCalls < 0) {
      throw new Error(`Invalid maxTotalModelCalls: expected non-negative integer, got ${JSON.stringify(maxTotalModelCalls)}`);
    }
  }
  if (totalWallMs !== null && totalWallMs !== undefined) {
    if (typeof totalWallMs !== 'number' || !Number.isFinite(totalWallMs) || totalWallMs < 0) {
      throw new Error(`Invalid totalWallMs: expected non-negative finite number, got ${JSON.stringify(totalWallMs)}`);
    }
  }
  const effOutageAttemptSeq = Number.isInteger(Number(outageAttemptSeq)) && Number(outageAttemptSeq) >= 1
    ? Number(outageAttemptSeq)
    : 1;
  const requireLandlock = !offline && Boolean(computeCfg?.ssh_host || process.platform === 'linux');
  const retryPolicy = resolveResearchLlmRetryPolicy(llmConfig);
  const effSleep = typeof sleepFn === 'function' ? sleepFn : defaultSleepMs;
  const totalDeadlineMs = (totalWallMs !== null && totalWallMs !== undefined)
    ? (t0 + totalWallMs)
    : Infinity;
  const callCap = (maxTotalModelCalls !== null && maxTotalModelCalls !== undefined)
    ? maxTotalModelCalls
    : Infinity;

  const cost = {
    model_calls: 0,
    total_tokens: 0,
    input_tokens: 0,
    output_tokens: 0,
    provider_cost_usd: 0,
    provider_cost_complete: true,
    usage_complete: true,
    wall_s: 0,
  };

  const inspectReport = runComputeCli(computeCfg, [
    'gatekeeper-inspect',
    '--root', String(labRoot),
    '--freeze-dir', String(freezeDir),
    '--include-dev-receipts',
  ]);
  const probeMode = String(inspectReport?.probe_mode || 'N/A_NON_CODE');

  let probeResult = null;
  if (probeMode === 'SANDBOX_PROBES') {
    const probeCliArgs = [
      'gatekeeper-probe',
      '--root', String(labRoot),
      '--freeze-dir', String(freezeDir),
      '--cpu-timeout-s', String(policy.cpu_timeout_s),
      '--wall-timeout-s', String(policy.wall_timeout_s),
    ];
    if (requireLandlock) probeCliArgs.push('--require-landlock');
    probeResult = runComputeCli(computeCfg, probeCliArgs);
  }

  const customProbeRequired = isCustomProbeRequired(inspectReport, probeResult);
  const maxTurns = probeMode === 'SANDBOX_PROBES' ? policy.max_llm_turns : 1;
  if (customProbeRequired && (maxTurns < 2 || callCap < 2)) {
    cost.wall_s = Number(((performance.now() - t0) / 1000).toFixed(4));
    throw createGatekeeperBudgetError(
      `Gatekeeper requires >= 2 turns (1 custom probe + 1 verdict) when built-in probes did not cover delivered code, but only maxTurns=${maxTurns}, callCap=${callCap} available`,
      {
        snapshot_id: String(snapshotId),
        task_id: taskId ? String(taskId) : null,
        reason: 'budget_insufficient_for_gatekeeper_custom_probe',
        cost,
      },
    );
  }

  const effectiveLlm = gatekeeperLlmFn
    ?? (offline
      ? async () => ({
          text: JSON.stringify({
            action: 'verdict',
            verdict: 'APPROVE',
            summary: 'Offline synthetic Gatekeeper approval (subject to deterministic hard blocks).',
            blocking_reasons: [],
            checklist: Object.fromEntries(
              GATEKEEPER_CHECKLIST_GATES.map(g => [g, { status: 'PASS', evidence: 'offline_synthetic_check' }]),
            ),
          }),
          usage: { input: 100, output: 40, cacheRead: 0, cacheWrite: 0, totalTokens: 140, cost: { total: 0 } },
          usage_complete: true,
        })
      : req => invokeLlmBridge(req, llmDeps || {}));

  const basePayload = {
    snapshot_id: String(snapshotId),
    probe_mode: probeMode,
    custom_probe_required: customProbeRequired,
    inspect_summary: {
      deliverable_kind: inspectReport.deliverable_kind,
      a1_py_files: inspectReport.a1_py_files,
      a1_non_code_files: inspectReport.a1_non_code_files,
      delivered_workbench_files: inspectReport.delivered_workbench_files,
      deleted_workbench_files: inspectReport.deleted_workbench_files,
      total_code_bytes: inspectReport.total_code_bytes,
      total_non_code_bytes: inspectReport.total_non_code_bytes,
      a1_card_bytes: inspectReport.a1_card_bytes,
      total_non_trivial_numeric_literals: inspectReport.total_non_trivial_numeric_literals,
      numerical_tol_or_dim_literals: inspectReport.numerical_tol_or_dim_literals ?? 0,
      policy_or_config_numeric_literals: inspectReport.policy_or_config_numeric_literals ?? inspectReport.config_or_default_numeric_literals,
      config_or_default_numeric_literals: inspectReport.config_or_default_numeric_literals,
      max_function_timing_offsets: inspectReport.max_function_timing_offsets,
      total_branch_count: inspectReport.total_branch_count,
      empirical_eval_audit: inspectReport.empirical_eval_audit || null,
      skills_audit: inspectReport.skills_audit || null,
      primitive_complexity_audit: inspectReport.primitive_complexity_audit || null,
      visibility_tier_audit: inspectReport.visibility_tier_audit || null,
      anti_pattern_signals: inspectReport.anti_pattern_signals,
      anti_pattern_advisories: inspectReport.anti_pattern_advisories || [],
      hardcode_advisories: inspectReport.hardcode_advisories,
      submission_summary: inspectReport.submission_summary,
    },
    file_excerpts: inspectReport.file_excerpts,
    dev_failure_receipts: inspectReport.dev_failure_receipts || [],
    builtin_probe_result: probeResult,
  };
  const llmUserBase = JSON.stringify(basePayload, null, 2);

  let llmDecision = null;
  let customProbeResult = null;
  let userText = llmUserBase;

  const persistAbortReceipt = (kind, reason) => {
    if (!abortPath) return;
    writeVerdictRemoteOrLocal(computeCfg, labRoot, abortPath, {
      schema: GATEKEEPER_OUTAGE_ABORT_SCHEMA,
      created_at: new Date().toISOString(),
      task_id: taskId ? String(taskId) : null,
      snapshot_id: String(snapshotId),
      freeze_dir: String(freezeDir),
      outage_attempt_seq: effOutageAttemptSeq,
      kind,
      reason: String(reason || '').slice(0, 300),
      cost: { ...cost },
    });
  };

  for (let turn = 1; turn <= maxTurns; turn += 1) {
    let res = null;
    for (let attempt = 1; attempt <= retryPolicy.max_attempts; attempt += 1) {
      const remWallNow = totalDeadlineMs - performance.now();
      if (cost.model_calls >= callCap || remWallNow < 1000) {
        cost.wall_s = Number(((performance.now() - t0) / 1000).toFixed(4));
        const bReason = cost.model_calls >= callCap
          ? `gatekeeper_model_call_cap_reached(${cost.model_calls}/${callCap})`
          : 'gatekeeper_wall_budget_exhausted';
        persistAbortReceipt('transient_outage', bReason);
        throw createGatekeeperOutageError(`Gatekeeper paused before turn ${turn}: ${bReason}`, {
          snapshot_id: String(snapshotId),
          task_id: taskId ? String(taskId) : null,
          abort_path: abortPath,
          outage_reason: bReason,
          cost: { ...cost },
        });
      }

      const reqTimeoutMs = Number.isFinite(totalDeadlineMs)
        ? Math.max(1000, Math.min(policy.timeout_ms, Math.floor(remWallNow)))
        : policy.timeout_ms;
      cost.model_calls += 1;
      try {
        res = await effectiveLlm({
          provider: llmConfig?.provider || 'openai-codex',
          model: llmConfig?.model || 'gpt-6.3-astra',
          thinking: llmConfig?.thinking || 'high',
          transport: defaultTransportForProvider(llmConfig?.provider, llmConfig?.transport),
          ...(llmConfig?.auth_path ? { auth_path: llmConfig.auth_path } : {}),
          ...(llmConfig?.models_path ? { models_path: llmConfig.models_path } : {}),
          ...(llmConfig?.base_url ? { base_url: llmConfig.base_url } : {}),
          ...(llmConfig?.api ? { api: llmConfig.api } : {}),
          system_prompt: GATEKEEPER_SYSTEM_PROMPT,
          user_text: userText,
          images: [],
          max_tokens: policy.max_tokens,
          timeout_ms: reqTimeoutMs,
        });
        break;
      } catch (err) {
        const errUsage = err && typeof err === 'object' && err.usage && typeof err.usage === 'object' ? err.usage : null;
        const preConnect = !errUsage && isPreResponseTransportError(err);
        if (!preConnect) {
          const u = extractUsageDelta(errUsage, Boolean(errUsage));
          cost.total_tokens += u.total;
          cost.input_tokens += u.input;
          cost.output_tokens += u.output;
          if (!u.complete) cost.usage_complete = false;
          const errUsd = parseOptionalNonNegNumber(errUsage?.cost?.total);
          if (errUsd !== null) cost.provider_cost_usd = Number((cost.provider_cost_usd + errUsd).toFixed(8));
          if (llmConfig?.provider && !isCodexSubscriptionProvider(llmConfig.provider) && errUsd === null) {
            cost.provider_cost_complete = false;
          }
        }
        const safeErrMsg = redactSecretText(String(err?.message || err)).slice(0, 240);
        const transient = isTransientLlmError(err);
        if (!transient) {
          cost.wall_s = Number(((performance.now() - t0) / 1000).toFixed(4));
          persistAbortReceipt('infra_error', safeErrMsg);
          throw createGatekeeperInfraError(`Gatekeeper non-transient infra/auth error: ${safeErrMsg}`, {
            snapshot_id: String(snapshotId),
            task_id: taskId ? String(taskId) : null,
            abort_path: abortPath,
            infra_reason: safeErrMsg,
            cost: { ...cost },
          });
        }

        const remAfter = totalDeadlineMs - performance.now();
        const canRetry = attempt < retryPolicy.max_attempts && cost.model_calls < callCap && remAfter > 1000;
        if (canRetry) {
          const delayMs = computeRetryDelayMs(retryPolicy, attempt, remAfter);
          if (!Number.isFinite(totalDeadlineMs) || delayMs < remAfter - 1000) {
            if (delayMs > 0) await effSleep(delayMs);
            continue;
          }
        }

        cost.wall_s = Number(((performance.now() - t0) / 1000).toFixed(4));
        persistAbortReceipt('transient_outage', safeErrMsg);
        throw createGatekeeperOutageError(
          `Gatekeeper transient LLM outage after ${attempt} attempt(s): ${safeErrMsg}`,
          {
            snapshot_id: String(snapshotId),
            task_id: taskId ? String(taskId) : null,
            abort_path: abortPath,
            outage_reason: safeErrMsg,
            cost: { ...cost },
          },
        );
      }
    }

    const u = extractUsageDelta(res?.usage, res?.usage_complete);
    cost.total_tokens += u.total;
    cost.input_tokens += u.input;
    cost.output_tokens += u.output;
    if (!u.complete) cost.usage_complete = false;
    const pc = resolveCallProviderCost(res, llmConfig?.provider || 'openai-codex');
    if (pc.complete === false) cost.provider_cost_complete = false;
    if (pc.usd !== null && pc.usd > 0) {
      cost.provider_cost_usd = Number((cost.provider_cost_usd + pc.usd).toFixed(8));
    }

    const parsed = parseGatekeeperResponse(res?.text || '');
    if (parsed.action === 'run_probe' && turn < maxTurns && probeMode === 'SANDBOX_PROBES') {
      const customCliArgs = [
        'gatekeeper-probe',
        '--root', String(labRoot),
        '--freeze-dir', String(freezeDir),
        '--probe-script-json-stdin',
        '--skip-builtin',
        '--cpu-timeout-s', String(policy.cpu_timeout_s),
        '--wall-timeout-s', String(policy.wall_timeout_s),
      ];
      if (requireLandlock) customCliArgs.push('--require-landlock');
      customProbeResult = runComputeCli(
        computeCfg,
        customCliArgs,
        { probe_script: parsed.probe_script },
      );
      // Stateless LLM bridge has no turn history: preserve ALL Turn-1 source/inspect/builtin evidence on Turn 2!
      userText = JSON.stringify({
        ...basePayload,
        custom_probe_reason: parsed.reason,
        custom_probe_script: parsed.probe_script,
        custom_probe_result: customProbeResult?.custom_probe || customProbeResult,
        instruction: 'Now combine the source file_excerpts, inspect_summary, dev_failure_receipts, builtin_probe_result, and custom_probe_result above to return your final STRICT JSON verdict (action="verdict").',
      }, null, 2);
      continue;
    }
    llmDecision = parsed;
    break;
  }

  if (!llmDecision || llmDecision.action !== 'verdict') {
    llmDecision = {
      action: 'verdict',
      verdict: 'REJECT',
      parsed_ok: false,
      summary: 'Gatekeeper exhausted turns without emitting a valid final verdict (fail-closed REJECT).',
      blocking_reasons: ['gatekeeper_no_final_verdict'],
      checklist: Object.fromEntries(
        GATEKEEPER_CHECKLIST_GATES.map(g => [g, { status: 'FAIL', evidence: 'no_final_verdict' }]),
      ),
    };
  }

  const deterministicBlocks = evaluateDeterministicGatekeeperHardBlocks(
    inspectReport,
    probeResult,
    policy,
    customProbeResult,
  );
  const allBlocking = [...new Set([...deterministicBlocks, ...(llmDecision.blocking_reasons || [])])];
  const finalChecklist = { ...(llmDecision.checklist || {}) };
  if (deterministicBlocks.length > 0) {
    if (deterministicBlocks.some(b => (
      b.startsWith('se2_')
      || b.startsWith('hetero_')
      || b.startsWith('closing_only_')
      || b.startsWith('ast_anti_pattern:')
      || b.startsWith('builtin_probe_skipped')
      || b.startsWith('zero_symbols_probed')
      || b.startsWith('a1_code_unprobed')
      || b.startsWith('w1_diff_unprobed')
      || b.startsWith('custom_probe_failed')
    ))) {
      finalChecklist.anti_specialization = {
        status: 'FAIL',
        evidence: deterministicBlocks.join('; ').slice(0, 400),
      };
    }
    if (deterministicBlocks.some(b => b.includes('numeric_literals'))) {
      finalChecklist.no_arbitrary_constants = {
        status: 'FAIL',
        evidence: deterministicBlocks.join('; ').slice(0, 400),
      };
    }
    if (deterministicBlocks.some(b => b.startsWith('skills_audit_failed:'))) {
      finalChecklist.anti_specialization = {
        status: 'FAIL',
        evidence: deterministicBlocks.join('; ').slice(0, 400),
      };
    }
    if (deterministicBlocks.some(b => (
      b.startsWith('hidden_sim_in_primitive:')
      || b.startsWith('primitive_params_exceeded:')
      || b.startsWith('primitive_loc_exceeded:')
      || b.startsWith('primitive_branches_exceeded:')
      || b.startsWith('l1_visibility_quota_exceeded')
      || b.startsWith('l3_declared_with_new_public_api')
      || b.startsWith('invalid_visibility_tier')
      || b.startsWith('visibility_tier_audit_failed')
    ))) {
      finalChecklist.cold_start_clarity = {
        status: 'FAIL',
        evidence: deterministicBlocks.join('; ').slice(0, 400),
      };
    }
  }
  const allGatesPass = GATEKEEPER_CHECKLIST_GATES.every(g => finalChecklist[g]?.status === 'PASS');
  const finalVerdict = (
    llmDecision.verdict === 'APPROVE'
    && deterministicBlocks.length === 0
    && allGatesPass
    && (probeMode === 'N/A_NON_CODE' || (probeResult?.probe_executed === true && probeResult?.ok === true))
  )
    ? 'APPROVE'
    : 'REJECT';

  cost.wall_s = Number(((performance.now() - t0) / 1000).toFixed(4));

  const verdictDoc = {
    schema: GATEKEEPER_VERDICT_SCHEMA,
    created_at: new Date().toISOString(),
    task_id: taskId ? String(taskId) : null,
    snapshot_id: String(snapshotId),
    freeze_dir: String(freezeDir),
    w0_tree_sha256: String(inspectReport.w0_tree_sha256 || ''),
    w1_tree_sha256: String(inspectReport.w1_tree_sha256 || ''),
    a1_tree_sha256: String(inspectReport.a1_tree_sha256 || ''),
    deliverable_kind: inspectReport.deliverable_kind,
    probe_mode: probeMode,
    verdict: finalVerdict,
    summary: finalVerdict === 'APPROVE'
      ? (llmDecision.summary || 'Approved by Red-Team Gatekeeper.')
      : (llmDecision.summary || `Rejected by Red-Team Gatekeeper (${allBlocking.slice(0, 2).join('; ')}).`),
    deterministic_hard_blocks: deterministicBlocks,
    blocking_reasons: finalVerdict === 'APPROVE' ? [] : allBlocking,
    checklist: finalChecklist,
    inspect_summary: {
      a1_py_files: inspectReport.a1_py_files,
      a1_non_code_files: inspectReport.a1_non_code_files,
      delivered_workbench_files: inspectReport.delivered_workbench_files,
      total_code_bytes: inspectReport.total_code_bytes,
      total_non_code_bytes: inspectReport.total_non_code_bytes,
      total_non_trivial_numeric_literals: inspectReport.total_non_trivial_numeric_literals,
      config_or_default_numeric_literals: inspectReport.config_or_default_numeric_literals,
      max_function_timing_offsets: inspectReport.max_function_timing_offsets,
      anti_pattern_signals: inspectReport.anti_pattern_signals,
      anti_pattern_advisories: inspectReport.anti_pattern_advisories || [],
      skills_audit: inspectReport.skills_audit || null,
      primitive_complexity_audit: inspectReport.primitive_complexity_audit || null,
      visibility_tier_audit: inspectReport.visibility_tier_audit || null,
    },
    probe_result: probeResult,
    custom_probe_result: customProbeResult?.custom_probe || customProbeResult,
    cost,
  };

  if (verdictPath) {
    writeVerdictRemoteOrLocal(computeCfg, labRoot, verdictPath, verdictDoc);
  }
  if (abortPath) {
    removeArtifactRemoteOrLocal(computeCfg, labRoot, abortPath);
  }
  return verdictDoc;
}
