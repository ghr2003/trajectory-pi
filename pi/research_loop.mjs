#!/usr/bin/env node
/**
 * Thin, resumable, crash-safe outer loop controller for autonomous research <-> cold-start Solver trials.
 *
 * Key invariants:
 * - Flat process model: never nests LLMs inside Python sandboxes; delegates strictly to `runResearchOrchestrator`.
 * - Single shared cumulative budget ledger (`LEDGER.json`) surviving session replacement, waves, & restarts:
 *   settles strictly from incremental `wave_cost` (never double-billing cumulative session costs) and tracks
 *   `usage_complete` / `incomplete_task_ids` plus visual judge calls/tokens.
 * - Strict pause priority (`PAUSE` locally or on remote `<lab_root>/loop/PAUSE`, or `config.paused=true`) halts
 *   immediately with 0 model calls.
 * - Crash-safe `in_flight` reconciliation for BOTH `eval` and `research` tasks across BOTH local and SSH compute:
 *   settles completed receipts without double-billing or re-running, and pauses on ambiguous missing receipts.
 * - Zero model polling: transitions to `idle_waiting` whenever no new observation/feedback/offer requires action.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import {
  DEFAULT_PILOT_BUDGET,
  isTransientLlmError,
  normalizeBudget,
  resolvePauseOnIncompleteUsage,
  runComputeCli,
  runResearchOrchestrator,
  runSsh,
  shQuote,
} from './research.mjs';
import { validatePairReportScope } from './research_eval.mjs';
import {
  canonicalCellId,
  canonicalCellSlug,
  computeNormalizedPlanDigest,
  expandPlannedCaseSpecs,
} from './research_eval_identity.mjs';
import {
  DEFAULT_EVAL_CONSECUTIVE_OUTAGE_THRESHOLD,
  formatEvalAttemptId,
  isEvalOutageAbortError,
  isGatekeeperBudgetError,
  isGatekeeperInfraError,
  isGatekeeperOutageError,
  isTransientLlmOutageError,
  resolveResearchLlmRetryPolicy,
} from './research_retry_policy.mjs';
import { DEFAULT_SOLVE_VISUAL_CHECK_POLICY, normalizeSolveVisualCheckPolicy } from './research_solve_visual_check.mjs';
import {
  GATEKEEPER_CHECKLIST_GATES,
  GATEKEEPER_OUTAGE_ABORT_SCHEMA,
  GATEKEEPER_VERDICT_SCHEMA,
  evaluateProbeCoverageGaps,
  extractGatekeeperCost,
  normalizeGatekeeperPolicy,
  runResearchGatekeeper,
} from './research_gatekeeper.mjs';
import { localModelRuntime } from './model_runtime.mjs';
import {
  assertModelCapabilities,
  assertProviderAuthConfigured,
  normalizeProvider,
  parseOptionalNonNegNumber,
  sanitizeCredentialPathForProvider,
} from './provider_auth.mjs';

function canonicalSha256(obj) {
  const sortObj = v => {
    if (Array.isArray(v)) return v.map(sortObj);
    if (v && typeof v === 'object') {
      return Object.fromEntries(Object.keys(v).sort().map(k => [k, sortObj(v[k])]));
    }
    return v;
  };
  return createHash('sha256').update(JSON.stringify(sortObj(obj))).digest('hex');
}

function writeJsonAtomic(filePath, doc) {
  mkdirSync(resolve(filePath, '..'), { recursive: true });
  const tmp = `${filePath}.${process.pid}.tmp`;
  writeFileSync(tmp, JSON.stringify(doc, null, 2) + '\n', 'utf8');
  renameSync(tmp, filePath);
}

function readJsonOr(filePath, fallback) {
  if (!existsSync(filePath)) return fallback;
  try {
    return JSON.parse(readFileSync(filePath, 'utf8'));
  } catch {
    return fallback;
  }
}

function remoteOrLocalExists(computeCfg, targetPath) {
  if (computeCfg?.ssh_host) {
    const out = runSsh(
      computeCfg.ssh_host,
      `if [ -e ${shQuote(targetPath)} ]; then printf '1'; else printf '0'; fi`,
    );
    return String(out.stdout || '').trim() === '1';
  }
  return existsSync(targetPath);
}

function remoteOrLocalReadJson(computeCfg, targetPath) {
  if (computeCfg?.ssh_host) {
    const out = runSsh(
      computeCfg.ssh_host,
      `if [ -f ${shQuote(targetPath)} ]; then cat -- ${shQuote(targetPath)}; fi`,
    );
    const txt = String(out.stdout || '').trim();
    if (!txt) return null;
    try {
      return JSON.parse(txt);
    } catch {
      return null;
    }
  }
  return readJsonOr(targetPath, null);
}

function defaultLedger() {
  return {
    schema: 'trajectory.research_loop_ledger.v1',
    total_tokens: 0,
    usage_complete: true,
    total_provider_cost_usd: 0,
    provider_cost_complete: true,
    incomplete_task_ids: [],
    model_calls: 0,
    controlled_candidates: 0,
    controlled_steps: 0,
    wall_s: 0,
    research_runs: 0,
    eval_runs: 0,
    gatekeeper_runs: 0,
    settled_task_ids: {},
  };
}

function defaultLoopState() {
  return {
    schema: 'trajectory.research_loop_state.v1',
    consumed_event_ids: [],
    active_research_session_id: null,
    research_run_seq: 0,
    session_epoch: 0,
    consecutive_gate_rejections: 0,
    consecutive_gatekeeper_rejections: 0,
    pending_gatekeeper: null,
    aborted_outage_eval_ids: {},
    in_flight: null,
    last_status: 'init',
    last_updated_at: null,
  };
}

function normalizeMaxConsecutiveGateRetries(raw) {
  if (raw === undefined || raw === null) return 1;
  if (typeof raw !== 'number' || !Number.isFinite(raw) || !Number.isInteger(raw) || raw < 0) {
    throw new Error(`Invalid max_consecutive_gate_retries: expected non-negative integer, got ${JSON.stringify(raw)}`);
  }
  return raw;
}

function defaultGatekeeperVerdictPath(labRoot, snapshotId) {
  const safeSid = String(snapshotId || 'snap').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[_.-]+|[_.-]+$/g, '') || 'snap';
  return `${String(labRoot).replace(/\/+$/, '')}/loop/gatekeeper/${safeSid}/GATEKEEPER_VERDICT.json`;
}

function defaultGatekeeperAbortPath(labRoot, snapshotId, attemptSeq = 1) {
  const safeSid = String(snapshotId || 'snap').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[_.-]+|[_.-]+$/g, '') || 'snap';
  const seq = Number.isInteger(Number(attemptSeq)) && Number(attemptSeq) >= 1 ? Number(attemptSeq) : 1;
  return `${String(labRoot).replace(/\/+$/, '')}/loop/gatekeeper/${safeSid}/GATEKEEPER_OUTAGE_ABORT_a${seq}.json`;
}

const EVAL_HARD_RESET_VERDICTS = new Set([
  'REGRESSION_REJECTED',
  'GATE_REJECTED',
  'INVALID_PAIRING',
  'NO_DELIVERABLE',
]);

function hasEstimatedEfficiencyGain(eff) {
  if (!eff || typeof eff !== 'object' || String(eff.status || '').trim().toLowerCase() !== 'estimated') {
    return false;
  }
  const rows = Array.isArray(eff.cases) ? eff.cases : [];
  if (rows.length === 0) return false;
  for (const field of ['model_calls_delta', 'wall_delta_s', 'total_tokens_delta']) {
    const vals = rows
      .map(r => r?.[field])
      .filter(v => typeof v === 'number' && Number.isFinite(v));
    if (vals.length > 0) {
      const meanDelta = vals.reduce((a, b) => a + b, 0) / vals.length;
      if (meanDelta < 0) return true;
    }
  }
  return false;
}

function isEvalNoGainReport(pairRep) {
  if (!pairRep || typeof pairRep !== 'object') return false;
  const v = String(pairRep.verdict || '').trim().toUpperCase();
  if (Array.isArray(pairRep.regressions) && pairRep.regressions.length > 0) return true;
  if (EVAL_HARD_RESET_VERDICTS.has(v)) return true;
  if (v === 'COLLECT_MORE') {
    const pending = Array.isArray(pairRep.pending_cases) ? pairRep.pending_cases.length : 0;
    const onlyB = Array.isArray(pairRep.transitions?.only_B_passed) ? pairRep.transitions.only_B_passed.length : 0;
    // Reset only when evidence is complete (0 pending) with ZERO pass gain and ZERO estimated efficiency gain!
    if (pending === 0 && onlyB === 0 && !hasEstimatedEfficiencyGain(pairRep.efficiency_comparison)) {
      return true;
    }
  }
  return false;
}

function maybeResetWorkspaceOnEvalNoGain({
  computeCfg,
  labRoot,
  evalId,
  snapshotId,
  pairRep,
  loopState,
  gkPolicy,
}) {
  if (!gkPolicy?.enabled || !gkPolicy?.reset_on_eval_no_gain) return false;
  if (!isEvalNoGainReport(pairRep)) return false;
  const repVerdict = String(pairRep?.verdict || 'NO_GAIN').trim().toUpperCase();
  const nextEpoch = Math.max(0, Number(loopState.session_epoch || 0)) + 1;
  loopState.session_epoch = nextEpoch;
  loopState.consecutive_gatekeeper_rejections = 0;
  loopState.active_research_session_id = null;
  runComputeCli(computeCfg, [
    'loop-reset-workspace',
    '--root', labRoot,
    '--session-epoch', String(nextEpoch),
    '--reason', `eval_no_gain_${repVerdict.toLowerCase()}`,
    '--summary', `Eval ${evalId} on ${snapshotId} returned ${repVerdict} (regressions=${pairRep?.regressions?.length || 0}).`,
    '--snapshot-id', String(snapshotId || ''),
  ]);
  return true;
}

function settleResearchSnapshotGateOutcome({
  computeCfg,
  labRoot,
  sessionId,
  runSeq,
  snap,
  summary = '',
  executedModelCalls = 0,
  loopState,
  maxGateRetries = 1,
  checkExistingRegistry = false,
  gatekeeperEnabled = false,
}) {
  if (executedModelCalls <= 0 || !snap || typeof snap !== 'object') {
    return { registeredSnapshotId: null, gateFeedbackEmitted: false, pendingGatekeeperSnapshotId: null };
  }
  if (snap.gate_passed && snap.freeze_wave_dir && snap.has_method_deliverable) {
    const sid = formatSnapshotId(sessionId, snap.freeze_wave_tag || `w${runSeq || 1}`);
    if (gatekeeperEnabled) {
      let alreadyRegistered = false;
      if (checkExistingRegistry) {
        const curNow = runComputeCli(computeCfg, ['loop-cursor', '--root', labRoot]);
        if (curNow?.snapshot_registry?.[sid]) alreadyRegistered = true;
      }
      loopState.consecutive_gate_rejections = 0;
      if (!alreadyRegistered) {
        loopState.pending_gatekeeper = {
          snapshot_id: sid,
          freeze_dir: String(snap.freeze_wave_dir),
          verdict_path: defaultGatekeeperVerdictPath(labRoot, sid),
          w0_tree_sha256: String(snap.w0_tree_sha256 || ''),
          w1_tree_sha256: String(snap.w1_tree_sha256 || ''),
          a1_tree_sha256: String(snap.a1_tree_sha256 || ''),
          summary: String(summary || ''),
          session_id: String(sessionId || ''),
          run_seq: Number(runSeq || 1),
        };
      }
      return {
        registeredSnapshotId: alreadyRegistered ? sid : null,
        gateFeedbackEmitted: false,
        pendingGatekeeperSnapshotId: alreadyRegistered ? null : sid,
      };
    }
    let shouldRegister = true;
    if (checkExistingRegistry) {
      const curNow = runComputeCli(computeCfg, ['loop-cursor', '--root', labRoot]);
      if (curNow?.snapshot_registry?.[sid]) shouldRegister = false;
    }
    if (shouldRegister) {
      runComputeCli(computeCfg, [
        'loop-register-snapshot',
        '--root', labRoot,
        '--snapshot-id', sid,
        '--freeze-dir', String(snap.freeze_wave_dir),
        '--summary', String(summary || ''),
      ]);
    }
    loopState.consecutive_gate_rejections = 0;
    return { registeredSnapshotId: sid, gateFeedbackEmitted: false, pendingGatekeeperSnapshotId: null };
  }
  const viols = Array.isArray(snap.gate_violations) ? snap.gate_violations.filter(v => String(v || '').trim()) : [];
  if (snap.gate_passed === false && snap.freeze_wave_dir && viols.length > 0) {
    const priorRejects = Math.max(0, Number(loopState.consecutive_gate_rejections || 0));
    if (priorRejects < maxGateRetries) {
      const failedSid = formatSnapshotId(sessionId, snap.freeze_wave_tag || `w${runSeq || 1}`);
      runComputeCli(computeCfg, [
        'loop-gate-feedback',
        '--root', labRoot,
        '--snapshot-id', failedSid,
        '--freeze-dir', String(snap.freeze_wave_dir),
      ]);
      loopState.consecutive_gate_rejections = priorRejects + 1;
      return { registeredSnapshotId: null, gateFeedbackEmitted: true, pendingGatekeeperSnapshotId: null };
    }
    return { registeredSnapshotId: null, gateFeedbackEmitted: false, pendingGatekeeperSnapshotId: null };
  }
  loopState.consecutive_gate_rejections = 0;
  return { registeredSnapshotId: null, gateFeedbackEmitted: false, pendingGatekeeperSnapshotId: null };
}

function applyGatekeeperVerdict({
  computeCfg,
  labRoot,
  snapshotId,
  freezeDir,
  verdictPath,
  verdictDoc,
  summary = '',
  loopState,
  gkPolicy,
  checkExistingRegistry = false,
}) {
  const verdict = String(verdictDoc?.verdict || 'REJECT').trim().toUpperCase();
  if (verdict === 'APPROVE') {
    let shouldRegister = true;
    if (checkExistingRegistry) {
      const curNow = runComputeCli(computeCfg, ['loop-cursor', '--root', labRoot]);
      if (curNow?.snapshot_registry?.[snapshotId]) shouldRegister = false;
    }
    if (shouldRegister) {
      runComputeCli(computeCfg, [
        'loop-register-snapshot',
        '--root', labRoot,
        '--snapshot-id', String(snapshotId),
        '--freeze-dir', String(freezeDir),
        '--summary', String(summary || verdictDoc?.summary || ''),
      ]);
    }
    loopState.consecutive_gatekeeper_rejections = 0;
    return { action: 'approved', registered_snapshot_id: String(snapshotId), workspace_reset: false };
  }

  const nextRej = Math.max(0, Number(loopState.consecutive_gatekeeper_rejections || 0)) + 1;
  if (nextRej <= Number(gkPolicy.max_reworks ?? 1)) {
    loopState.consecutive_gatekeeper_rejections = nextRej;
    runComputeCli(computeCfg, [
      'loop-gatekeeper-feedback',
      '--root', labRoot,
      '--snapshot-id', String(snapshotId),
      '--verdict-path', String(verdictPath),
    ]);
    return { action: 'rework_feedback', registered_snapshot_id: null, workspace_reset: false };
  }

  const nextEpoch = Math.max(0, Number(loopState.session_epoch || 0)) + 1;
  loopState.session_epoch = nextEpoch;
  loopState.consecutive_gatekeeper_rejections = 0;
  loopState.active_research_session_id = null;
  runComputeCli(computeCfg, [
    'loop-reset-workspace',
    '--root', labRoot,
    '--session-epoch', String(nextEpoch),
    '--reason', 'gatekeeper_reworks_exhausted',
    '--summary', String(verdictDoc?.summary || summary || ''),
    '--snapshot-id', String(snapshotId),
    '--verdict-path', String(verdictPath),
  ]);
  return {
    action: 'workspace_reset',
    registered_snapshot_id: null,
    workspace_reset: true,
    session_epoch: nextEpoch,
  };
}

function recordAbortedOutageEval(loopState, pairKey, evalId) {
  const pk = String(pairKey || '').trim();
  const eid = String(evalId || '').trim();
  if (!pk || !eid) return;
  if (!loopState.aborted_outage_eval_ids || typeof loopState.aborted_outage_eval_ids !== 'object') {
    loopState.aborted_outage_eval_ids = {};
  }
  if (!loopState.gatekeeper_outage_attempts || typeof loopState.gatekeeper_outage_attempts !== 'object') {
    loopState.gatekeeper_outage_attempts = {};
  }
  const existing = Array.isArray(loopState.aborted_outage_eval_ids[pk])
    ? loopState.aborted_outage_eval_ids[pk].map(String)
    : [];
  if (!existing.includes(eid)) {
    existing.push(eid);
  }
  loopState.aborted_outage_eval_ids[pk] = existing;
}

export function sumEvalSummaryCost(evalSummary) {
  const out = {
    total_tokens: 0,
    usage_complete: true,
    provider_cost_usd: 0,
    provider_cost_complete: true,
    model_calls: 0,
    controlled_candidates: 0,
    controlled_steps: 0,
    solve_wall_s: 0,
    judge_wall_s: 0,
    visual_wall_s: 0,
    wall_s: 0,
  };
  const _extractStrictCellIdentity = (obj, fallbackKey = null) => {
    const structKey = (obj && typeof obj === 'object' && obj.group && obj.case_id !== undefined)
      ? canonicalCellId({
          group: obj.group,
          caseId: obj.case_id,
          seed: obj.seed ?? 0,
          attempt: obj.attempt ?? 1,
        })
      : null;
    const explicitCell = (obj && typeof obj === 'object' && obj.cell_id) ? String(obj.cell_id) : null;
    if (structKey && explicitCell && explicitCell !== structKey) {
      throw new Error(`Contradictory cell_id ${explicitCell} vs structured cell identity ${structKey}`);
    }
    const effKey = structKey || explicitCell || (fallbackKey ? String(fallbackKey) : null);
    let basePair = null;
    let isLegacy = false;
    if (obj && typeof obj === 'object' && obj.group && obj.case_id !== undefined) {
      basePair = `${String(obj.group).trim().toUpperCase()}:${String(obj.case_id)}`;
      isLegacy = obj.seed === undefined && !explicitCell && (!fallbackKey || !/:s-?\d+:a\d+$/.test(String(fallbackKey)));
    } else if (effKey) {
      const mCan = /^([AB]):(.+):s-?\d+:a\d+$/.exec(effKey);
      const mLeg = /^([AB]):(.+)$/.exec(effKey);
      if (mCan) {
        basePair = `${mCan[1]}:${mCan[2]}`;
        isLegacy = false;
      } else if (mLeg) {
        basePair = `${mLeg[1]}:${mLeg[2]}`;
        isLegacy = true;
      }
    }
    return { cellKey: effKey, structKey, basePair, isLegacy };
  };
  const sc = evalSummary?.session_costs && typeof evalSummary.session_costs === 'object' ? evalSummary.session_costs : {};
  const seenSessionCells = new Set();
  const seenSessionStructKeys = new Set();
  const seenCanonicalPairs = new Set();
  const seenLegacyPairs = new Set();
  for (const [k, c] of Object.entries(sc)) {
    if (!c || typeof c !== 'object') continue;
    const id = _extractStrictCellIdentity(c, k);
    if (id.cellKey) {
      if (seenSessionCells.has(id.cellKey)) {
        throw new Error(`Duplicate session_costs cell detected in sumEvalSummaryCost: ${id.cellKey}`);
      }
      seenSessionCells.add(id.cellKey);
    }
    if (id.structKey) {
      if (seenSessionStructKeys.has(id.structKey)) {
        throw new Error(`Duplicate structured session_costs cell detected in sumEvalSummaryCost: ${id.structKey}`);
      }
      seenSessionStructKeys.add(id.structKey);
    }
    if (id.basePair) {
      if (id.isLegacy) {
        if (seenCanonicalPairs.has(id.basePair)) {
          throw new Error(`Mixed canonical and legacy session_costs keys for ${id.basePair}`);
        }
        seenLegacyPairs.add(id.basePair);
      } else {
        if (seenLegacyPairs.has(id.basePair)) {
          throw new Error(`Mixed canonical and legacy session_costs keys for ${id.basePair}`);
        }
        seenCanonicalPairs.add(id.basePair);
      }
    }
    if (c.usage_complete === false || c.total_tokens === null || c.total_tokens === undefined || !Number.isFinite(Number(c.total_tokens))) {
      out.usage_complete = false;
      if (c.total_tokens !== null && c.total_tokens !== undefined && Number.isFinite(Number(c.total_tokens)) && Number(c.total_tokens) > 0) {
        out.total_tokens += Number(c.total_tokens);
      }
    } else {
      out.total_tokens += Number(c.total_tokens);
    }
    if (c.provider_cost_complete === false) {
      out.provider_cost_complete = false;
    }
    const cellCost = parseOptionalNonNegNumber(c.provider_cost_usd) ?? parseOptionalNonNegNumber(c.observed_provider_cost_usd);
    if (cellCost !== null && cellCost > 0) {
      out.provider_cost_usd += cellCost;
    }
    out.model_calls += Number(c.model_calls || 0);
    out.controlled_candidates += Number(c.controlled_candidates || 0);
    out.controlled_steps += Number(c.controlled_steps || 0);
    const sw = Number(c.wall_s || 0);
    if (Number.isFinite(sw) && sw > 0) out.solve_wall_s += sw;
  }
  const jrs = Array.isArray(evalSummary?.judge_results) ? evalSummary.judge_results : [];
  const seenJudgeCells = new Set();
  const seenJudgeStructKeys = new Set();
  for (const j of jrs) {
    if (!j || typeof j !== 'object') continue;
    const jid = _extractStrictCellIdentity(j, null);
    if (jid.cellKey) {
      if (seenJudgeCells.has(jid.cellKey)) {
        throw new Error(`Duplicate judge_results cell detected in sumEvalSummaryCost: ${jid.cellKey}`);
      }
      seenJudgeCells.add(jid.cellKey);
    }
    if (jid.structKey) {
      if (seenJudgeStructKeys.has(jid.structKey)) {
        throw new Error(`Duplicate structured judge_results cell detected in sumEvalSummaryCost: ${jid.structKey}`);
      }
      seenJudgeStructKeys.add(jid.structKey);
    }
    const jw = Number(j.judge_wall_s || 0);
    if (Number.isFinite(jw) && jw > 0) out.judge_wall_s += jw;
    const vc = (j.visual_meta && typeof j.visual_meta === 'object' && j.visual_meta.cost) || j.visual_cost || null;
    if (vc && typeof vc === 'object' && Object.keys(vc).length > 0) {
      const nVisCalls = Number.isInteger(Number(vc.n_attempts)) && Number(vc.n_attempts) > 0
        ? Number(vc.n_attempts)
        : (Array.isArray(vc.attempts) && vc.attempts.length > 0 ? vc.attempts.length : 1);
      out.model_calls += nVisCalls;
      if (vc.usage_complete === false || vc.total_tokens === null || vc.total_tokens === undefined || !Number.isFinite(Number(vc.total_tokens))) {
        out.usage_complete = false;
        // Honest lower-bound accounting: still add known observed tokens from completed retry attempts!
        let knownVisTok = 0;
        if (vc.observed_total_tokens !== null && vc.observed_total_tokens !== undefined && Number.isFinite(Number(vc.observed_total_tokens))) {
          knownVisTok = Math.max(0, Number(vc.observed_total_tokens));
        } else if (Array.isArray(vc.attempts)) {
          for (const att of vc.attempts) {
            if (att && att.total_tokens !== null && att.total_tokens !== undefined && Number.isFinite(Number(att.total_tokens))) {
              knownVisTok += Math.max(0, Number(att.total_tokens));
            }
          }
        }
        out.total_tokens += knownVisTok;
      } else {
        out.total_tokens += Number(vc.total_tokens);
      }
      if (Number.isFinite(Number(vc.latency_ms)) && Number(vc.latency_ms) > 0) {
        out.visual_wall_s += Number(vc.latency_ms) / 1000;
      }
      if (vc.provider_cost_complete === false) {
        out.provider_cost_complete = false;
      }
      const visUsd = parseOptionalNonNegNumber(vc.provider_cost_usd) ?? parseOptionalNonNegNumber(vc.observed_provider_cost_usd);
      if (visUsd !== null && visUsd > 0) {
        out.provider_cost_usd += visUsd;
      }
    }
  }
  out.provider_cost_usd = Number(out.provider_cost_usd.toFixed(8));
  out.solve_wall_s = Number(out.solve_wall_s.toFixed(4));
  out.judge_wall_s = Number(out.judge_wall_s.toFixed(4));
  out.visual_wall_s = Number(out.visual_wall_s.toFixed(4));
  out.wall_s = Number((out.solve_wall_s + out.judge_wall_s + out.visual_wall_s).toFixed(4));
  return out;
}

function extractResearchCostDelta(pilotSummary, prevCost = null) {
  const wc = pilotSummary?.research_wave_cost;
  if (wc && typeof wc === 'object') {
    const complete = wc.usage_complete !== false && wc.total_tokens !== null && wc.total_tokens !== undefined && Number.isFinite(Number(wc.total_tokens));
    const costComplete = wc.provider_cost_complete !== false;
    const usd = parseOptionalNonNegNumber(wc.provider_cost_usd) ?? parseOptionalNonNegNumber(wc.observed_provider_cost_usd) ?? 0;
    return {
      total_tokens: complete ? Number(wc.total_tokens) : 0,
      usage_complete: complete,
      provider_cost_usd: Number(usd.toFixed(8)),
      provider_cost_complete: costComplete,
      model_calls: Math.max(0, Number(wc.model_calls || 0)),
      controlled_candidates: Math.max(0, Number(wc.controlled_candidates || 0)),
      controlled_steps: Math.max(0, Number(wc.controlled_steps || 0)),
      wall_s: Number(Math.max(0, Number(wc.wall_s || 0)).toFixed(4)),
    };
  }
  const rc = pilotSummary?.research_cost || {};
  const pc = prevCost && typeof prevCost === 'object' ? prevCost : {};
  const complete = rc.usage_complete !== false && rc.total_tokens !== null && rc.total_tokens !== undefined && Number.isFinite(Number(rc.total_tokens));
  const costComplete = rc.provider_cost_complete !== false;
  const prevTok = Number.isFinite(Number(pc.total_tokens)) ? Number(pc.total_tokens) : 0;
  const curUsd = parseOptionalNonNegNumber(rc.provider_cost_usd) ?? parseOptionalNonNegNumber(rc.observed_provider_cost_usd) ?? 0;
  const prevUsd = parseOptionalNonNegNumber(pc.provider_cost_usd) ?? parseOptionalNonNegNumber(pc.observed_provider_cost_usd) ?? 0;
  return {
    total_tokens: complete ? Math.max(0, Number(rc.total_tokens) - prevTok) : 0,
    usage_complete: complete,
    provider_cost_usd: Number(Math.max(0, curUsd - prevUsd).toFixed(8)),
    provider_cost_complete: costComplete,
    model_calls: Math.max(0, Number(rc.model_calls || 0) - Number(pc.model_calls || 0)),
    controlled_candidates: Math.max(0, Number(rc.controlled_candidates || 0) - Number(pc.controlled_candidates || 0)),
    controlled_steps: Math.max(0, Number(rc.controlled_steps || 0) - Number(pc.controlled_steps || 0)),
    wall_s: Number(Math.max(0, Number(rc.wall_s || 0) - Number(pc.wall_s || 0)).toFixed(4)),
  };
}

function settleLedgerOnce(ledger, taskId, kind, costDelta) {
  if (ledger.settled_task_ids[taskId]) {
    return false;
  }
  const complete = costDelta.usage_complete !== false;
  if (!complete) {
    ledger.usage_complete = false;
    if (!Array.isArray(ledger.incomplete_task_ids)) ledger.incomplete_task_ids = [];
    if (!ledger.incomplete_task_ids.includes(taskId)) {
      ledger.incomplete_task_ids.push(taskId);
    }
  }
  if (costDelta.provider_cost_complete === false) {
    ledger.provider_cost_complete = false;
  }
  const deltaUsd = parseOptionalNonNegNumber(costDelta.provider_cost_usd);
  if (deltaUsd !== null && deltaUsd > 0) {
    ledger.total_provider_cost_usd = Number(
      (Number(ledger.total_provider_cost_usd || 0) + deltaUsd).toFixed(8),
    );
  }
  if (Number.isFinite(Number(costDelta.total_tokens))) {
    ledger.total_tokens += Number(costDelta.total_tokens);
  }
  ledger.model_calls += Number(costDelta.model_calls || 0);
  ledger.controlled_candidates += Number(costDelta.controlled_candidates || 0);
  ledger.controlled_steps += Number(costDelta.controlled_steps || 0);
  ledger.wall_s = Number((ledger.wall_s + Number(costDelta.wall_s || 0)).toFixed(4));
  if (kind === 'research') ledger.research_runs += 1;
  if (kind === 'eval') ledger.eval_runs += 1;
  if (kind === 'gatekeeper') ledger.gatekeeper_runs = Number(ledger.gatekeeper_runs || 0) + 1;
  ledger.settled_task_ids[taskId] = {
    kind,
    settled_at: new Date().toISOString(),
    ...costDelta,
  };
  return true;
}

const TOTAL_BUDGET_FIELDS = [
  'deadline_unix_s',
  'max_total_tokens',
  'max_provider_cost_usd',
  'max_model_calls',
  'max_controlled_candidates',
  'max_controlled_steps',
  'max_wall_s',
  'max_eval_runs',
  'max_research_runs',
];

function validateTotalBudget(limits = {}) {
  const out = {};
  if (!limits || typeof limits !== 'object') return out;
  for (const k of TOTAL_BUDGET_FIELDS) {
    if (limits[k] === undefined || limits[k] === null) continue;
    const v = limits[k];
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
      throw new Error(`Invalid total_budget.${k}: expected non-negative finite number, got ${JSON.stringify(v)}`);
    }
    out[k] = v;
  }
  return out;
}

export function checkGlobalResourceBudget(ledger, limits = {}) {
  const lim = validateTotalBudget(limits);
  if (lim.deadline_unix_s !== undefined && Date.now() / 1000 >= lim.deadline_unix_s) {
    return 'deadline_reached';
  }
  if (lim.max_total_tokens !== undefined && ledger.total_tokens >= lim.max_total_tokens) {
    return 'total_tokens_budget_exhausted';
  }
  if (lim.max_provider_cost_usd !== undefined) {
    if (ledger.provider_cost_complete === false) {
      return 'provider_cost_incomplete_under_cap';
    }
    if (Number(ledger.total_provider_cost_usd || 0) >= lim.max_provider_cost_usd) {
      return 'total_provider_cost_budget_exhausted';
    }
  }
  if (lim.max_model_calls !== undefined && ledger.model_calls >= lim.max_model_calls) {
    return 'total_model_calls_budget_exhausted';
  }
  if (lim.max_controlled_candidates !== undefined && ledger.controlled_candidates >= lim.max_controlled_candidates) {
    return 'total_candidates_budget_exhausted';
  }
  if (lim.max_controlled_steps !== undefined && ledger.controlled_steps >= lim.max_controlled_steps) {
    return 'total_steps_budget_exhausted';
  }
  if (lim.max_wall_s !== undefined && ledger.wall_s >= lim.max_wall_s) {
    return 'total_wall_budget_exhausted';
  }
  return null;
}

export function checkKindRunBudget(ledger, limits = {}, kind = null) {
  const lim = validateTotalBudget(limits);
  if (kind === 'eval') {
    if (lim.max_eval_runs !== undefined && ledger.eval_runs >= lim.max_eval_runs) {
      return 'max_eval_runs_reached';
    }
    return null;
  }
  if (kind === 'research') {
    if (lim.max_research_runs !== undefined && ledger.research_runs >= lim.max_research_runs) {
      return 'max_research_runs_reached';
    }
    return null;
  }
  return null;
}

export function checkTotalBudget(ledger, limits = {}, { kind = null } = {}) {
  const globalStop = checkGlobalResourceBudget(ledger, limits);
  if (globalStop) return globalStop;
  if (kind === 'eval' || kind === 'research') {
    return checkKindRunBudget(ledger, limits, kind);
  }
  // When no specific task kind is supplied, block globally only if ALL configured run-count caps are exhausted.
  const lim = validateTotalBudget(limits);
  const evalSet = lim.max_eval_runs !== undefined;
  const resSet = lim.max_research_runs !== undefined;
  const evalDone = evalSet && ledger.eval_runs >= lim.max_eval_runs;
  const resDone = resSet && ledger.research_runs >= lim.max_research_runs;
  if (evalSet && resSet) {
    return (evalDone && resDone) ? 'max_eval_and_research_runs_reached' : null;
  }
  if (evalDone) return 'max_eval_runs_reached';
  if (resDone) return 'max_research_runs_reached';
  return null;
}

function clampPerUnitBudget(baseBudget, ledger, limits, divisor = 1) {
  const lim = validateTotalBudget(limits);
  const d = Math.max(1, Math.floor(divisor));
  const out = { ...baseBudget };
  if (lim.max_total_tokens !== undefined) {
    const remTok = Math.max(0, Math.floor((lim.max_total_tokens - ledger.total_tokens) / d));
    out.max_input_tokens = Math.min(out.max_input_tokens, remTok);
  }
  if (lim.max_model_calls !== undefined) {
    const rem = Math.max(0, Math.floor((lim.max_model_calls - ledger.model_calls) / d));
    out.max_turns = Math.min(out.max_turns, rem);
  }
  if (lim.max_controlled_candidates !== undefined) {
    const rem = Math.max(0, Math.floor((lim.max_controlled_candidates - ledger.controlled_candidates) / d));
    out.max_candidates = Math.min(out.max_candidates, rem);
  }
  if (lim.max_controlled_steps !== undefined) {
    const rem = Math.max(0, Math.floor((lim.max_controlled_steps - ledger.controlled_steps) / d));
    out.max_controlled_steps = Math.min(out.max_controlled_steps, rem);
  }
  if (lim.max_wall_s !== undefined) {
    const rem = Math.max(0, (lim.max_wall_s - ledger.wall_s) / d);
    out.wall_timeout_s = Math.min(out.wall_timeout_s, Number(rem.toFixed(3)));
  }
  if (lim.deadline_unix_s !== undefined) {
    const rem = Math.max(0, (lim.deadline_unix_s - Date.now() / 1000) / d);
    out.wall_timeout_s = Math.min(out.wall_timeout_s, Number(rem.toFixed(3)));
  }
  return out;
}

function formatSnapshotId(sessionId, waveTag) {
  const cleanTag = String(waveTag || 'w1').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[_.-]+|[_.-]+$/g, '') || 'w1';
  const suffix = `_${cleanTag}`;
  const maxPrefixLen = Math.max(1, 64 - suffix.length);
  const cleanPrefix = String(sessionId || 'res').replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, maxPrefixLen) || 'res';
  return `${cleanPrefix}${suffix}`.slice(0, 64);
}

function computePairKey({
  snapshotId,
  caseIds = null,
  caseSpecs = null,
  scope,
  w1Sha,
  a1Sha,
  solveBudget = null,
  llmConfig = null,
  protocolDigest = '',
  solveVisualCheck = null,
  earlyStopOnRegression = false,
}) {
  return computeNormalizedPlanDigest({
    snapshotId,
    caseIds,
    caseSpecs,
    scope,
    w1Sha,
    a1Sha,
    solveBudget,
    llmConfig,
    protocolDigest,
    solveVisualCheck,
    earlyStopOnRegression,
  });
}

function isResearchReadableLoopFeedback(ev) {
  if (!ev || ev.kind !== 'feedback') return false;
  const sc = String(ev.scope || '').trim().toLowerCase();
  if (sc !== 'dev_handoff' && sc !== 'same_clip_handoff_check' && sc !== 'blind_val_loop') return false;
  return typeof ev.sandbox_feedback_md === 'string' && ev.sandbox_feedback_md.startsWith('feedback/loop_feedback/');
}

function buildAuditNotesFromEvents(newEvents) {
  const notes = [];
  for (const ev of newEvents) {
    if (ev.kind === 'observation') {
      const obsPath = ev.sandbox_observation_md ? ` read_file=${ev.sandbox_observation_md}` : '';
      notes.push(`[Loop Observation ${ev.event_id}] ${ev.summary || ''}${obsPath}`);
    } else if (ev.kind === 'feedback') {
      // Hard P0-2 guard: NEVER leak sealed_formal / unseen_video_transfer verdicts, usage stats, or host paths into Researcher prompt!
      if (!isResearchReadableLoopFeedback(ev)) {
        continue;
      }
      const us = ev.usage_summary || {};
      const sc = String(ev.scope || '').trim().toLowerCase();
      if (sc === 'blind_val_loop') {
        const agg = ev.blind_aggregate_summary && typeof ev.blind_aggregate_summary === 'object'
          ? ev.blind_aggregate_summary
          : {};
        notes.push(
          `[Blind Val Aggregate Feedback ${ev.event_id}] snapshot=${ev.snapshot_id} eval_id=${ev.eval_id} scope=blind_val_loop verdict=${ev.verdict} n_blind_cases=${agg.n_blind_cases ?? 'unknown'} n_regressions=${agg.n_regressions ?? ev.n_regressions ?? 0} mean_turns_A=${agg.mean_turns_A ?? 'n/a'} mean_turns_B=${agg.mean_turns_B ?? 'n/a'} turns_delta=${agg.mean_turns_delta ?? 'n/a'} llm_wait_delta_s=${agg.mean_llm_wait_s_delta ?? 'n/a'} read=${us.any_B_read} called=${us.any_B_imported_or_called} benefited=${us.any_B_benefited} arm_B_phys_fails=${JSON.stringify(agg.arm_B_physics_failure_conditions || {})} arm_B_vis=${JSON.stringify(agg.arm_B_visual_verdicts || {})} read_file=${ev.sandbox_feedback_md}`,
        );
        continue;
      }
      const briefs = Array.isArray(ev.per_case_briefs) && ev.per_case_briefs.length > 0
        ? ' cases=' + ev.per_case_briefs
            .map(b => `${b.case_id}:${b.outcome}(A=${b.A_max_valid_time_s}s,B=${b.B_max_valid_time_s}s,read=${b.B_read},called=${b.B_called},errs=${b.B_errors},reason=${b.B_unused_or_call_reason})`)
            .join('; ')
        : '';
      notes.push(
        `[Loop Handoff Feedback ${ev.event_id}] snapshot=${ev.snapshot_id} eval_id=${ev.eval_id} scope=${ev.scope} verdict=${ev.verdict} read=${us.any_B_read} called=${us.any_B_imported_or_called} benefited=${us.any_B_benefited} read_file=${ev.sandbox_feedback_md}${briefs}`,
      );
    }
  }
  return notes;
}

function resolveSnapshotResearchCost(ledger, snapshotId) {
  const settled = ledger?.settled_task_ids && typeof ledger.settled_task_ids === 'object'
    ? Object.values(ledger.settled_task_ids)
    : [];
  const researchEntries = settled.filter(
    e => e && (e.kind === 'research' || e.kind === 'gatekeeper' || e.kind === 'gatekeeper_aborted_outage'),
  );
  if (researchEntries.length === 0) return null;
  const matched = researchEntries.filter(e => e.snapshot_id && String(e.snapshot_id) === String(snapshotId));
  // P1-5: NEVER double-count research entries attributed to a DIFFERENT snapshot_id!
  const unattributed = matched.length === 0 ? researchEntries.filter(e => e.kind === 'research' && !e.snapshot_id) : [];
  const target = matched.length > 0 ? matched : unattributed;
  if (target.length === 0) return null;
  let totalTokens = 0;
  let usageComplete = true;
  let totalProviderCostUsd = 0;
  let providerCostComplete = true;
  let modelCalls = 0;
  let wallS = 0;
  let cands = 0;
  let steps = 0;
  for (const e of target) {
    if (e.usage_complete === false || !Number.isFinite(Number(e.total_tokens))) {
      usageComplete = false;
    } else {
      totalTokens += Number(e.total_tokens);
    }
    if (e.provider_cost_complete === false) {
      providerCostComplete = false;
    }
    const eUsd = parseOptionalNonNegNumber(e.provider_cost_usd) ?? parseOptionalNonNegNumber(e.observed_provider_cost_usd);
    if (eUsd !== null && eUsd > 0) {
      totalProviderCostUsd += eUsd;
    }
    modelCalls += Number(e.model_calls || 0);
    wallS += Number(e.wall_s || 0);
    cands += Number(e.controlled_candidates || 0);
    steps += Number(e.controlled_steps || 0);
  }
  return {
    scope: matched.length > 0 ? 'snapshot_specific' : 'unattributed_research_runs',
    snapshot_id: String(snapshotId),
    research_runs_included: target.length,
    total_tokens: usageComplete ? totalTokens : null,
    usage_complete: usageComplete,
    provider_cost_usd: providerCostComplete ? Number(totalProviderCostUsd.toFixed(8)) : null,
    observed_provider_cost_usd: Number(totalProviderCostUsd.toFixed(8)),
    provider_cost_complete: providerCostComplete,
    model_calls: modelCalls,
    wall_s: Number(wallS.toFixed(4)),
    controlled_candidates: cands,
    controlled_steps: steps,
  };
}

export async function stepResearchLoopOnce(
  config,
  {
    offline = false,
    llmFn = null,
    evalLlmFn = null,
    visualLlmFn = null,
    gatekeeperLlmFn = null,
    sleepFn = null,
    sourceFn = null,
    crashHook = null,
  } = {},
) {
  const isOffline = Boolean(offline || config.offline);
  const computeCfg = config.compute || {};
  if (isOffline && computeCfg.ssh_host) {
    throw new Error('Refusing --offline loop tick with remote compute.ssh_host configured');
  }
  const labRoot = String(config.lab_root);
  const localArtRoot = config.local_state_dir
    ? resolve(String(config.local_state_dir))
    : (computeCfg.ssh_host ? resolve(process.cwd(), '.runs', 'research_loop') : labRoot);
  const localLoopRoot = computeCfg.ssh_host
    ? join(localArtRoot, 'loop_controller')
    : join(labRoot, 'loop');
  mkdirSync(localLoopRoot, { recursive: true });

  const statePath = join(localLoopRoot, 'LOOP_STATE.json');
  const ledgerPath = join(localLoopRoot, 'LEDGER.json');
  const pausePath = join(localLoopRoot, 'PAUSE');
  const remotePausePath = `${labRoot}/loop/PAUSE`;

  const loopState = { ...defaultLoopState(), ...readJsonOr(statePath, {}) };
  const maxGateRetries = normalizeMaxConsecutiveGateRetries(config.max_consecutive_gate_retries);
  const gkPolicy = normalizeGatekeeperPolicy(config.gatekeeper);
  if (!loopState.aborted_outage_eval_ids || typeof loopState.aborted_outage_eval_ids !== 'object') {
    loopState.aborted_outage_eval_ids = {};
  }
  if (!loopState.gatekeeper_outage_attempts || typeof loopState.gatekeeper_outage_attempts !== 'object') {
    loopState.gatekeeper_outage_attempts = {};
  }
  const ledger = { ...defaultLedger(), ...readJsonOr(ledgerPath, {}) };
  if (!ledger.settled_task_ids || typeof ledger.settled_task_ids !== 'object') {
    ledger.settled_task_ids = {};
  }
  if (!Array.isArray(ledger.incomplete_task_ids)) {
    ledger.incomplete_task_ids = [];
  }

  // 1) Pause takes absolute precedence over reconciliation, relay, model suggestions, or auto-retry (P2-6: checks SSH PAUSE too!)
  const isRemotePaused = computeCfg.ssh_host ? remoteOrLocalExists(computeCfg, remotePausePath) : false;
  if (Boolean(config.paused) || existsSync(pausePath) || isRemotePaused) {
    loopState.last_status = 'paused';
    loopState.last_updated_at = new Date().toISOString();
    writeJsonAtomic(statePath, loopState);
    return { status: 'paused', reason: 'user_pause_flag', dispatched: null, ledger, loop_state: loopState };
  }

  // 2) Reconcile any prior in_flight task BEFORE dispatching new work (supports local & SSH, BOTH eval & research!)
  if (loopState.in_flight) {
    const inf = loopState.in_flight;
    if (inf.kind === 'eval' && inf.eval_root) {
      const sumPath = `${inf.eval_root}/EVAL_SNAPSHOT_SUMMARY.json`;
      const repPath = `${inf.eval_root}/PAIR_REPORT.json`;
      const evalSum = remoteOrLocalReadJson(computeCfg, sumPath);
      const pairRep = remoteOrLocalReadJson(computeCfg, repPath);
      if (evalSum && pairRep) {
        // Idempotently ensure feedback JSON + events.jsonl + cursor.json are written with ZERO extra LLM calls!
        runComputeCli(computeCfg, ['loop-feedback'], {
          lab_root: labRoot,
          eval_dir: inf.eval_root,
          eval_id: String(inf.eval_id),
          snapshot_id: String(inf.snapshot_id),
          scope: String(inf.scope || 'same_clip_handoff_check'),
          pair_report: pairRep,
          snapshot_meta: evalSum.snapshot_meta || {},
          session_transcripts: computeCfg.ssh_host ? {} : (inf.session_transcripts || {}),
          pair_key: inf.pair_key || evalSum.pair_key || null,
          offline: Boolean(evalSum.offline || isOffline),
          emit: true,
        });
        settleLedgerOnce(ledger, inf.task_id, 'eval', sumEvalSummaryCost(evalSum));
        const recReset = maybeResetWorkspaceOnEvalNoGain({
          computeCfg,
          labRoot,
          evalId: String(inf.eval_id),
          snapshotId: String(inf.snapshot_id),
          pairRep,
          loopState,
          gkPolicy,
        });
        loopState.in_flight = null;
        loopState.last_status = recReset ? 'reconciled_eval_reset_workspace' : 'reconciled_eval';
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(ledgerPath, ledger);
        writeJsonAtomic(statePath, loopState);
        return {
          status: 'reconciled',
          reconciled_task: inf.task_id,
          dispatched: null,
          workspace_reset: recReset,
          ledger,
          loop_state: loopState,
        };
      }
      const abortPath = `${inf.eval_root}/EVAL_OUTAGE_ABORT.json`;
      const abortDoc = remoteOrLocalReadJson(computeCfg, abortPath);
      const abortEvalId = String(abortDoc?.eval_id || '');
      const abortPairKey = String(abortDoc?.pair_key || '');
      const abortSnapId = String(abortDoc?.snapshot_id || '');
      const abortSessionCosts = (
        abortDoc?.session_costs
        && typeof abortDoc.session_costs === 'object'
        && !Array.isArray(abortDoc.session_costs)
      )
        ? abortDoc.session_costs
        : null;
      const validAbortCellEntries = abortSessionCosts
        ? Object.values(abortSessionCosts).filter(
            c => c && typeof c === 'object' && !Array.isArray(c) && Number(c.model_calls || 0) > 0,
          )
        : [];
      const abortIdentityValid = Boolean(
        abortDoc
        && abortDoc.schema === 'trajectory.research_eval_outage_abort.v1'
        && abortEvalId
        && abortEvalId === String(inf.eval_id || '')
        && (!inf.pair_key || abortPairKey === String(inf.pair_key))
        && (!inf.snapshot_id || abortSnapId === String(inf.snapshot_id))
        && Number.isInteger(abortDoc.consecutive_transient_outages)
        && abortDoc.consecutive_transient_outages >= DEFAULT_EVAL_CONSECUTIVE_OUTAGE_THRESHOLD
        && validAbortCellEntries.length >= DEFAULT_EVAL_CONSECUTIVE_OUTAGE_THRESHOLD,
      );
      if (abortIdentityValid) {
        settleLedgerOnce(
          ledger,
          `${inf.task_id}__outage_${abortEvalId}`,
          'eval_aborted_outage',
          sumEvalSummaryCost(abortDoc),
        );
        if (abortPairKey && abortEvalId) {
          recordAbortedOutageEval(loopState, abortPairKey, abortEvalId);
        }
        loopState.in_flight = null;
        loopState.last_status = 'reconciled_eval_outage';
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(ledgerPath, ledger);
        writeJsonAtomic(statePath, loopState);
        return { status: 'reconciled', reconciled_task: inf.task_id, dispatched: null, ledger, loop_state: loopState };
      }
    } else if (inf.kind === 'research' && inf.session_id) {
      const sumPath = inf.expected_summary_path || `${labRoot}/OPEN_RESEARCH_SUMMARY.json`;
      const resSum = remoteOrLocalReadJson(computeCfg, sumPath);
      const prevWaveIdx = Number(inf.prev_wave_index || 0);
      if (
        resSum
        && String(resSum.research_session_id || '') === String(inf.session_id)
        && Number(resSum.wave_index || 0) > prevWaveIdx
      ) {
        const deltaCost = extractResearchCostDelta(resSum, inf.prev_session_cost || null);
        const snap = resSum.freeze_snapshot;
        const {
          registeredSnapshotId: regSid,
          gateFeedbackEmitted: recGateFb,
          pendingGatekeeperSnapshotId: recPendingGkSid,
        } = settleResearchSnapshotGateOutcome({
          computeCfg,
          labRoot,
          sessionId: inf.session_id,
          runSeq: inf.research_run_seq || 1,
          snap,
          summary: String(resSum.research_stop_summary || ''),
          executedModelCalls: Number(deltaCost.model_calls || 0),
          loopState,
          maxGateRetries,
          checkExistingRegistry: true,
          gatekeeperEnabled: gkPolicy.enabled,
        });
        const didWorkRec = Number(deltaCost.model_calls || 0) > 0
          || Number(deltaCost.total_tokens || 0) > 0
          || Number(deltaCost.controlled_steps || 0) > 0;
        const attrRecSid = regSid || recPendingGkSid;
        if (didWorkRec) {
          settleLedgerOnce(ledger, inf.task_id, 'research', {
            ...deltaCost,
            ...(attrRecSid ? { snapshot_id: attrRecSid } : {}),
          });
        }
        if (Number(deltaCost.model_calls || 0) > 0) {
          const consumedSet = new Set(Array.isArray(loopState.consumed_event_ids) ? loopState.consumed_event_ids : []);
          for (const eid of inf.input_event_ids || []) consumedSet.add(eid);
          loopState.consumed_event_ids = [...consumedSet].sort();
          loopState.active_research_session_id = inf.session_id;
          loopState.research_run_seq = Math.max(Number(loopState.research_run_seq || 0), Number(inf.research_run_seq || 1));
        }
        loopState.in_flight = null;
        loopState.last_status = 'reconciled_research';
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(ledgerPath, ledger);
        writeJsonAtomic(statePath, loopState);
        return {
          status: 'reconciled',
          reconciled_task: inf.task_id,
          dispatched: null,
          registered_snapshot_id: regSid,
          pending_gatekeeper_snapshot_id: recPendingGkSid,
          gate_feedback_emitted: recGateFb,
          ledger,
          loop_state: loopState,
        };
      }
    } else if (inf.kind === 'gatekeeper' && inf.verdict_path) {
      const vdoc = remoteOrLocalReadJson(computeCfg, inf.verdict_path);
      const vCustomOk = vdoc?.custom_probe_result?.ok;
      const vProbe = vdoc?.probe_result;
      const vCoverageGaps = evaluateProbeCoverageGaps(
        {
          probe_mode: vdoc?.probe_mode,
          a1_py_files: vdoc?.inspect_summary?.a1_py_files || [],
          delivered_workbench_files: vdoc?.inspect_summary?.delivered_workbench_files || [],
        },
        vProbe,
      );
      const probeIntegrityOk = (
        String(vdoc?.probe_mode || '') === 'N/A_NON_CODE'
        || (
          vProbe?.probe_executed === true
          && vProbe?.ok === true
          && vProbe?.se2_equivariant !== false
          && vProbe?.hetero_hand_passed !== false
          && vProbe?.opening_hinge_asymmetry !== true
          && vCustomOk !== false
          && !vCoverageGaps.includes('builtin_probe_skipped_on_primary_result')
          && (vCoverageGaps.length === 0 || vCustomOk === true)
        )
      );
      const approveIntegrityOk = (
        String(vdoc?.verdict || '').toUpperCase() !== 'APPROVE'
        || (
          Array.isArray(vdoc?.deterministic_hard_blocks)
          && vdoc.deterministic_hard_blocks.length === 0
          && GATEKEEPER_CHECKLIST_GATES.every(g => vdoc?.checklist?.[g]?.status === 'PASS')
          && probeIntegrityOk
        )
      );
      const validVerdict = Boolean(
        vdoc
        && vdoc.schema === GATEKEEPER_VERDICT_SCHEMA
        && (!inf.task_id || String(vdoc.task_id || '') === String(inf.task_id))
        && String(vdoc.snapshot_id || '') === String(inf.snapshot_id || '')
        && String(vdoc.freeze_dir || '') === String(inf.freeze_dir || '')
        && (!inf.w0_tree_sha256 || String(vdoc.w0_tree_sha256 || '') === String(inf.w0_tree_sha256))
        && (!inf.w1_tree_sha256 || String(vdoc.w1_tree_sha256 || '') === String(inf.w1_tree_sha256))
        && (!inf.a1_tree_sha256 || String(vdoc.a1_tree_sha256 || '') === String(inf.a1_tree_sha256))
        && approveIntegrityOk,
      );
      if (validVerdict) {
        settleLedgerOnce(ledger, inf.task_id, 'gatekeeper', extractGatekeeperCost(vdoc));
        const gkOutcome = applyGatekeeperVerdict({
          computeCfg,
          labRoot,
          snapshotId: inf.snapshot_id,
          freezeDir: inf.freeze_dir,
          verdictPath: inf.verdict_path,
          verdictDoc: vdoc,
          summary: String(inf.summary || ''),
          loopState,
          gkPolicy,
          checkExistingRegistry: true,
        });
        loopState.in_flight = null;
        loopState.pending_gatekeeper = null;
        loopState.last_status = 'reconciled_gatekeeper';
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(ledgerPath, ledger);
        writeJsonAtomic(statePath, loopState);
        return {
          status: 'reconciled',
          reconciled_task: inf.task_id,
          dispatched: null,
          gatekeeper_verdict: vdoc.verdict,
          gatekeeper_outcome: gkOutcome,
          registered_snapshot_id: gkOutcome.registered_snapshot_id,
          ledger,
          loop_state: loopState,
        };
      }
      if (inf.abort_path) {
        const adoc = remoteOrLocalReadJson(computeCfg, inf.abort_path);
        const expAttemptSeq = Number(inf.outage_attempt_seq || 0);
        const validAbort = Boolean(
          adoc
          && adoc.schema === GATEKEEPER_OUTAGE_ABORT_SCHEMA
          && (!inf.task_id || String(adoc.task_id || '') === String(inf.task_id))
          && String(adoc.snapshot_id || '') === String(inf.snapshot_id || '')
          && String(adoc.freeze_dir || '') === String(inf.freeze_dir || '')
          && Number.isInteger(expAttemptSeq) && expAttemptSeq >= 1
          && Number(adoc.outage_attempt_seq) === expAttemptSeq
          && (adoc.kind === 'transient_outage' || adoc.kind === 'infra_error')
          && adoc.cost && typeof adoc.cost === 'object' && !Array.isArray(adoc.cost),
        );
        if (validAbort) {
          const sidRec = String(inf.snapshot_id || '');
          const seqRec = expAttemptSeq;
          settleLedgerOnce(
            ledger,
            `${inf.task_id}__outage_${seqRec}`,
            'gatekeeper_aborted_outage',
            extractGatekeeperCost(adoc),
          );
          loopState.gatekeeper_outage_attempts[sidRec] = Math.max(
            Number(loopState.gatekeeper_outage_attempts?.[sidRec] || 0),
            seqRec,
          );
          loopState.in_flight = null;
          const isTransientAbort = adoc.kind === 'transient_outage';
          loopState.last_status = isTransientAbort ? 'paused_infra_outage' : 'paused_infra_error';
          loopState.last_updated_at = new Date().toISOString();
          writeJsonAtomic(ledgerPath, ledger);
          writeJsonAtomic(statePath, loopState);
          return {
            status: loopState.last_status,
            reconciled_task: inf.task_id,
            reason: String(adoc.reason || loopState.last_status),
            dispatched: null,
            ledger,
            loop_state: loopState,
          };
        }
      }
    }
    // Ambiguous in-flight without verifiable receipt -> pause cleanly, NEVER double-bill!
    loopState.last_status = 'paused_needs_reconcile';
    loopState.last_updated_at = new Date().toISOString();
    writeJsonAtomic(statePath, loopState);
    return {
      status: 'paused_needs_reconcile',
      reason: `Incomplete in_flight task ${inf.task_id} (${inf.kind}) missing verifiable receipt`,
      dispatched: null,
      ledger,
      loop_state: loopState,
    };
  }

  // 2.5) Fail-fast scope & retry-policy validation AFTER pause & in_flight reconcile, BEFORE any loop-observe side effects or model calls!
  const rawLoopScope = String(config.scope || 'same_clip_handoff_check').trim();
  const isBlindValScope = rawLoopScope === 'blind_val_loop';
  const evalScope = validatePairReportScope(rawLoopScope, { allowedRoles: isBlindValScope ? ['blind_val'] : ['dev'] });
  resolveResearchLlmRetryPolicy(config.llm);
  if (!isOffline && !llmFn && !evalLlmFn && !gatekeeperLlmFn && config.llm && typeof config.llm === 'object') {
    const preProvider = normalizeProvider(config.llm.provider, 'openai-codex');
    const preModelId = String(config.llm.model || 'gpt-6.3-astra');
    const preThinking = String(config.llm.thinking || 'high');
    const deps = config.llm_deps && typeof config.llm_deps === 'object' ? config.llm_deps : {};
    const preRt = await localModelRuntime({
      provider: preProvider,
      credentialPath: sanitizeCredentialPathForProvider(preProvider, deps.credentialPath ?? deps.credential_path),
      authPath: config.llm.auth_path ?? deps.authPath ?? deps.auth_path,
      modelsPath: config.llm.models_path ?? deps.modelsPath ?? deps.models_path,
      requiredModelId: preModelId,
      baseUrl: config.llm.base_url ?? deps.baseUrl ?? deps.base_url ?? null,
      api: config.llm.api ?? deps.api ?? null,
    });
    const preModel = preRt.getModel(preProvider, preModelId);
    if (!preModel) {
      throw new Error(`Research loop LLM preflight failed: model unavailable ${preProvider}/${preModelId}`);
    }
    assertModelCapabilities(preModel, { thinking: preThinking, requireImage: true });
    assertProviderAuthConfigured(preRt, preProvider);
  }

  // 3) Sync new Pass 2 observations (idempotent: duplicate identical observations never re-emit!)
  const runDirs = Array.isArray(config.pass2_run_dirs) ? config.pass2_run_dirs : [];
  for (const rdir of runDirs) {
    if (!rdir) continue;
    runComputeCli(computeCfg, ['loop-observe', '--root', labRoot, '--run-dir', String(rdir)]);
  }

  // 4) Rebuild authoritative cursor from append-only events.jsonl
  const cursor = runComputeCli(computeCfg, ['loop-cursor', '--root', labRoot]);

  // 5) Check shared total budget (and incomplete-usage pause guard in live mode; ALWAYS enforced for sealed_formal) BEFORE dispatching any work
  const enforceIncompleteUsagePause = resolvePauseOnIncompleteUsage('eval-snapshot', config, { scope: evalScope, offline: isOffline });
  if (enforceIncompleteUsagePause && ledger.usage_complete === false) {
    loopState.last_status = 'paused_incomplete_usage';
    loopState.last_updated_at = new Date().toISOString();
    writeJsonAtomic(statePath, loopState);
    return {
      status: 'paused_incomplete_usage',
      reason: `Ledger usage_complete=false for task(s) ${JSON.stringify(ledger.incomplete_task_ids)}`,
      dispatched: null,
      ledger,
      loop_state: loopState,
    };
  }
  const globalBudgetStop = checkGlobalResourceBudget(ledger, config.total_budget || {});
  if (globalBudgetStop) {
    loopState.last_status = globalBudgetStop;
    loopState.last_updated_at = new Date().toISOString();
    writeJsonAtomic(statePath, loopState);
    return { status: 'budget_exhausted', reason: globalBudgetStop, dispatched: null, ledger, loop_state: loopState };
  }

  const hasExplicitEvalSpecs = Array.isArray(config.eval_case_specs) && config.eval_case_specs.length > 0;
  const evalCaseIds = hasExplicitEvalSpecs
    ? [...new Set(config.eval_case_specs.map(c => String(c.case_id)))]
    : (Array.isArray(config.eval_case_ids) && config.eval_case_ids.length > 0
        ? config.eval_case_ids.map(String)
        : Object.keys((isBlindValScope ? config.blind_val_cases : config.dev_cases) || {}));
  const evaluatedPairs = cursor.evaluated_pairs || {};
  const snapReg = cursor.snapshot_registry || {};
  let blockedKindReason = null;

  // 5.5) Priority 0: Dispatch independent Gate-1 Red-Team Gatekeeper for any pending post-static-gate snapshot
  if (gkPolicy.enabled && loopState.pending_gatekeeper && typeof loopState.pending_gatekeeper === 'object') {
    const pg = loopState.pending_gatekeeper;
    const sid = String(pg.snapshot_id || '');
    const fdir = String(pg.freeze_dir || '');
    const vpath = String(pg.verdict_path || defaultGatekeeperVerdictPath(labRoot, sid));
    const taskId = `task_gatekeeper_${sid}_${canonicalSha256({ sid, fdir }).slice(0, 8)}`;
    const gkOutageAttemptSeq = Math.max(0, Number(loopState.gatekeeper_outage_attempts?.[sid] || 0)) + 1;
    // Per-attempt isolated abort path prevents cross-attempt stale receipt replay on crash recovery (P0-1).
    const apath = defaultGatekeeperAbortPath(labRoot, sid, gkOutageAttemptSeq);

    // Clamp Gatekeeper turns, shared retry call ceiling & wall timeout against remaining global total_budget (P1-2 & A-P0-3)
    const limGk = validateTotalBudget(config.total_budget || {});
    let effMaxTurns = gkPolicy.max_llm_turns;
    let effTimeoutMs = gkPolicy.timeout_ms;
    let remCallsCap = null;
    let remTotalWallMs = null;
    if (limGk.max_model_calls !== undefined) {
      const remCalls = Math.max(0, Math.floor(limGk.max_model_calls - Number(ledger.model_calls || 0)));
      effMaxTurns = Math.min(effMaxTurns, remCalls);
      remCallsCap = remCalls;
    }
    if (limGk.max_wall_s !== undefined) {
      const remWallMs = Math.max(0, Math.floor((limGk.max_wall_s - Number(ledger.wall_s || 0)) * 1000));
      effTimeoutMs = Math.min(effTimeoutMs, remWallMs);
      remTotalWallMs = remTotalWallMs === null ? remWallMs : Math.min(remTotalWallMs, remWallMs);
    }
    if (limGk.deadline_unix_s !== undefined) {
      const remDeadMs = Math.max(0, Math.floor((limGk.deadline_unix_s - Date.now() / 1000) * 1000));
      effTimeoutMs = Math.min(effTimeoutMs, remDeadMs);
      remTotalWallMs = remTotalWallMs === null ? remDeadMs : Math.min(remTotalWallMs, remDeadMs);
    }
    if (effMaxTurns <= 0 || effTimeoutMs < 1000) {
      loopState.last_status = 'budget_insufficient_for_gatekeeper';
      loopState.last_updated_at = new Date().toISOString();
      writeJsonAtomic(statePath, loopState);
      return {
        status: 'budget_exhausted',
        reason: 'budget_insufficient_for_gatekeeper',
        dispatched: null,
        ledger,
        loop_state: loopState,
      };
    }
    const clampedGkPolicy = {
      ...gkPolicy,
      max_llm_turns: effMaxTurns,
      timeout_ms: effTimeoutMs,
    };

    // Resolve expected frozen digests from RESEARCH_SNAPSHOT.json if not already captured on pending_gatekeeper
    let expW0 = String(pg.w0_tree_sha256 || '');
    let expW1 = String(pg.w1_tree_sha256 || '');
    let expA1 = String(pg.a1_tree_sha256 || '');
    if (!expW0 || !expW1 || !expA1) {
      const snapDoc = remoteOrLocalReadJson(computeCfg, `${fdir}/RESEARCH_SNAPSHOT.json`);
      if (snapDoc && typeof snapDoc === 'object') {
        expW0 = expW0 || String(snapDoc.w0_tree_sha256 || '');
        expW1 = expW1 || String(snapDoc.w1_tree_sha256 || '');
        expA1 = expA1 || String(snapDoc.a1_tree_sha256 || '');
      }
    }

    loopState.in_flight = {
      task_id: taskId,
      kind: 'gatekeeper',
      snapshot_id: sid,
      freeze_dir: fdir,
      verdict_path: vpath,
      abort_path: apath,
      outage_attempt_seq: gkOutageAttemptSeq,
      w0_tree_sha256: expW0,
      w1_tree_sha256: expW1,
      a1_tree_sha256: expA1,
      summary: String(pg.summary || ''),
      started_at: new Date().toISOString(),
    };
    writeJsonAtomic(statePath, loopState);

    let verdictDoc;
    try {
      verdictDoc = await runResearchGatekeeper({
        computeCfg,
        labRoot,
        snapshotId: sid,
        freezeDir: fdir,
        verdictPath: vpath,
        abortPath: apath,
        outageAttemptSeq: gkOutageAttemptSeq,
        taskId,
        llmConfig: config.llm || {},
        llmDeps: config.llm_deps || {},
        gatekeeperPolicy: clampedGkPolicy,
        gatekeeperLlmFn,
        offline: isOffline,
        maxTotalModelCalls: remCallsCap,
        totalWallMs: remTotalWallMs,
        sleepFn,
      });
    } catch (gkErr) {
      if (isGatekeeperBudgetError(gkErr)) {
        loopState.in_flight = null;
        loopState.last_status = String(gkErr.reason || 'budget_insufficient_for_gatekeeper_custom_probe');
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(statePath, loopState);
        return {
          status: 'budget_exhausted',
          reason: loopState.last_status,
          dispatched: null,
          ledger,
          loop_state: loopState,
        };
      }
      if (isGatekeeperOutageError(gkErr) || isGatekeeperInfraError(gkErr)) {
        settleLedgerOnce(
          ledger,
          `${taskId}__outage_${gkOutageAttemptSeq}`,
          'gatekeeper_aborted_outage',
          extractGatekeeperCost({ snapshot_id: sid, cost: gkErr.cost }),
        );
        loopState.gatekeeper_outage_attempts[sid] = gkOutageAttemptSeq;
        loopState.in_flight = null;
        // CRITICAL: keep loopState.pending_gatekeeper intact, NEVER increment consecutive_gatekeeper_rejections,
        // and NEVER reset the Research Agent workspace on an infrastructure outage or auth error!
        const pauseStatus = isGatekeeperOutageError(gkErr) ? 'paused_infra_outage' : 'paused_infra_error';
        loopState.last_status = pauseStatus;
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(ledgerPath, ledger);
        writeJsonAtomic(statePath, loopState);
        return {
          status: pauseStatus,
          reason: String(gkErr.outage_reason || gkErr.infra_reason || gkErr.message || pauseStatus),
          snapshot_id: sid,
          dispatched: null,
          ledger,
          loop_state: loopState,
        };
      }
      throw gkErr;
    }

    if (crashHook === 'after_gatekeeper_verdict') {
      throw new Error(`Simulated crash at hook=after_gatekeeper_verdict for ${taskId}`);
    }

    settleLedgerOnce(ledger, taskId, 'gatekeeper', extractGatekeeperCost(verdictDoc));
    const gkOutcome = applyGatekeeperVerdict({
      computeCfg,
      labRoot,
      snapshotId: sid,
      freezeDir: fdir,
      verdictPath: vpath,
      verdictDoc,
      summary: String(pg.summary || ''),
      loopState,
      gkPolicy,
      checkExistingRegistry: false,
    });
    loopState.in_flight = null;
    loopState.pending_gatekeeper = null;
    loopState.last_status = verdictDoc.verdict === 'APPROVE'
      ? 'gatekeeper_approved'
      : (gkOutcome.workspace_reset ? 'gatekeeper_reset_workspace' : 'gatekeeper_rejected');
    loopState.last_updated_at = new Date().toISOString();
    writeJsonAtomic(ledgerPath, ledger);
    writeJsonAtomic(statePath, loopState);

    return {
      status: 'dispatched',
      dispatched: 'gatekeeper',
      task_id: taskId,
      snapshot_id: sid,
      gatekeeper_verdict: verdictDoc.verdict,
      gatekeeper_outcome: gkOutcome,
      registered_snapshot_id: gkOutcome.registered_snapshot_id,
      verdict_doc: verdictDoc,
      ledger,
      loop_state: loopState,
    };
  }

  // 6) Priority 1: Dispatch isolated eval-snapshot for any unevaluated substantive registered offer
  if (evalCaseIds.length > 0) {
    let resolvedPreCasesCache = null;
    for (const sid of Object.keys(snapReg).sort()) {
      const offer = snapReg[sid];
      if (!offer || offer.withdrawn || !offer.gate_passed || !offer.has_substantive_deliverable || !offer.trial_requested) {
        continue;
      }
      if (!config.budget || typeof config.budget.solve !== 'object' || config.budget.solve === null) {
        throw new Error('research_loop requires explicit config.budget.solve before dispatching eval-snapshot');
      }
      const baseSolveBudget = normalizeBudget(config.budget.solve, DEFAULT_PILOT_BUDGET.solve);
      const rawPlanSpecs = hasExplicitEvalSpecs
        ? config.eval_case_specs
        : evalCaseIds.map((cid, i) => ({ case_id: cid, seed: Number(config.case_seeds?.[cid] ?? i) }));
      const baseExpandedSpecs = expandPlannedCaseSpecs(rawPlanSpecs);
      const uniqueEvalCaseIds = [...new Set(baseExpandedSpecs.map(c => c.case_id))];
      // P0-F + P1-2 fix: resolve authorized cases (blind_val vs dev) & bind contract/state digests BEFORE computing pairKey or writing in_flight!
      if (resolvedPreCasesCache === null) {
        const loopResolverCmd = isBlindValScope ? 'resolve-blind-val-cases' : 'resolve-dev-cases';
        resolvedPreCasesCache = runComputeCli(computeCfg, [loopResolverCmd, '--root', labRoot, '--cases', ...uniqueEvalCaseIds]);
      }
      const preCases = resolvedPreCasesCache;
      const expandedSpecs = baseExpandedSpecs.map(spec => {
        const pc = preCases[spec.case_id] || {};
        return {
          ...spec,
          start_state_sha256: pc.start_state_sha256 || null,
          expected_clocks_sha256: pc.expected_clocks_sha256 || null,
          evaluation_contract_sha256: pc.evaluation_contract_sha256 || null,
          evaluation_contract_canonical_sha256: pc.evaluation_contract_canonical_sha256 || null,
        };
      });
      const normSvcForKey = normalizeSolveVisualCheckPolicy(
        (isOffline || Boolean(config.skip_visual)) ? false : config.solve_visual_check,
      );
      const effEarlyStop = Boolean(config.early_stop_on_regression) && evalScope === 'blind_val_loop';
      const pairKey = computePairKey({
        snapshotId: sid,
        caseSpecs: expandedSpecs,
        scope: evalScope,
        w1Sha: offer.w1_tree_sha256,
        a1Sha: offer.a1_tree_sha256,
        solveBudget: baseSolveBudget,
        llmConfig: config.llm || null,
        protocolDigest: cursor.protocol_digest || '',
        solveVisualCheck: normSvcForKey,
        earlyStopOnRegression: effEarlyStop,
      });
      if (evaluatedPairs[pairKey]) {
        continue;
      }
      const evalKindStop = checkKindRunBudget(ledger, config.total_budget || {}, 'eval');
      if (evalKindStop) {
        blockedKindReason = evalKindStop;
        break;
      }
      const nEvalArms = 2 * expandedSpecs.length;
      const clampedSolveBudget = clampPerUnitBudget(baseSolveBudget, ledger, config.total_budget || {}, nEvalArms);
      const maxCaseCtrlSteps = uniqueEvalCaseIds.reduce((mx, cid) => Math.max(mx, Number(preCases[cid]?.n_control_steps || 0)), 0);
      const stepsShort = maxCaseCtrlSteps > 0
        && clampedSolveBudget.max_controlled_steps < maxCaseCtrlSteps
        && config.allow_partial_window_budget !== true;
      if (
        clampedSolveBudget.max_turns <= 0
        || clampedSolveBudget.wall_timeout_s <= 0
        || clampedSolveBudget.max_candidates <= 0
        || clampedSolveBudget.max_input_tokens <= 0
        || stepsShort
      ) {
        loopState.last_status = 'budget_insufficient_for_eval';
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(statePath, loopState);
        return { status: 'budget_exhausted', reason: 'budget_insufficient_for_eval', dispatched: null, ledger, loop_state: loopState };
      }

      const priorOutageAttempts = Array.isArray(loopState.aborted_outage_eval_ids?.[pairKey])
        ? loopState.aborted_outage_eval_ids[pairKey].length
        : 0;
      const evalId = formatEvalAttemptId(sid, pairKey, priorOutageAttempts);
      const taskId = `task_eval_${evalId}`;
      const evalRoot = `${labRoot}/eval/${evalId}`;
      const expectedTx = {};
      for (const spec of expandedSpecs) {
        for (const grp of ['A', 'B']) {
          const cellId = canonicalCellId({ group: grp, caseId: spec.case_id, seed: spec.seed, attempt: 1 });
          const cellSlug = canonicalCellSlug({ group: grp, caseId: spec.case_id, seed: spec.seed, attempt: 1 });
          expectedTx[cellId] = join(localArtRoot, 'eval_sessions', evalId, `eval_${evalId}_${cellSlug}`, 'TRANSCRIPT.jsonl');
        }
      }

      loopState.in_flight = {
        task_id: taskId,
        kind: 'eval',
        snapshot_id: sid,
        eval_id: evalId,
        eval_root: evalRoot,
        scope: evalScope,
        early_stop_on_regression: effEarlyStop,
        pair_key: pairKey,
        reserved_budget: { per_arm: clampedSolveBudget, n_arms: nEvalArms },
        session_transcripts: expectedTx,
        started_at: new Date().toISOString(),
      };
      writeJsonAtomic(statePath, loopState);

      const shouldDeferFeedback = crashHook === 'before_feedback_write';
      const linkedResearchCost = resolveSnapshotResearchCost(ledger, sid);
      let evalOut;
      try {
        evalOut = await runResearchOrchestrator(
          {
            ...config,
            local_state_dir: localArtRoot,
            budget: { ...(config.budget || {}), solve: clampedSolveBudget },
            snapshot_id: sid,
            eval_id: evalId,
            pair_key: pairKey,
            eval_case_ids: evalCaseIds,
            scope: evalScope,
            early_stop_on_regression: effEarlyStop,
            research_cost: linkedResearchCost,
            emit_feedback: !shouldDeferFeedback,
            offline: isOffline,
          },
          {
            mode: 'eval-snapshot',
            snapshotId: sid,
            evalId,
            offline: isOffline,
            llmFn: evalLlmFn || llmFn,
            visualLlmFn,
          },
        );
      } catch (evalErr) {
        if (isEvalOutageAbortError(evalErr)) {
          settleLedgerOnce(
            ledger,
            `${taskId}__outage_${evalId}`,
            'eval_aborted_outage',
            sumEvalSummaryCost(evalErr.partial_eval_summary),
          );
          recordAbortedOutageEval(loopState, pairKey, evalId);
          loopState.in_flight = null;
          loopState.last_status = 'paused_infra_outage';
          loopState.last_updated_at = new Date().toISOString();
          writeJsonAtomic(ledgerPath, ledger);
          writeJsonAtomic(statePath, loopState);
          return {
            status: 'paused_infra_outage',
            reason: String(evalErr.message || 'eval_infra_outage'),
            aborted_eval_id: evalId,
            dispatched: null,
            ledger,
            loop_state: loopState,
          };
        }
        throw evalErr;
      }

      if (crashHook === 'before_feedback_write' || crashHook === 'after_feedback_write') {
        throw new Error(`Simulated crash at hook=${crashHook} for ${taskId}`);
      }

      settleLedgerOnce(ledger, taskId, 'eval', sumEvalSummaryCost(evalOut.eval_summary));
      const evalTriggeredReset = maybeResetWorkspaceOnEvalNoGain({
        computeCfg,
        labRoot,
        evalId,
        snapshotId: sid,
        pairRep: evalOut?.report || {},
        loopState,
        gkPolicy,
      });
      loopState.in_flight = null;
      loopState.last_status = evalTriggeredReset ? 'evaluated_offer_reset_workspace' : 'evaluated_offer';
      loopState.last_updated_at = new Date().toISOString();
      writeJsonAtomic(ledgerPath, ledger);
      writeJsonAtomic(statePath, loopState);
      return {
        status: 'dispatched',
        dispatched: 'eval-snapshot',
        task_id: taskId,
        snapshot_id: sid,
        eval_id: evalId,
        workspace_reset: evalTriggeredReset,
        result: evalOut,
        ledger,
        loop_state: loopState,
      };
    }
  }

  // 7) Priority 2: Dispatch research session if there are unconsumed observation or loop-readable feedback events (NEVER sealed_formal/unseen_video_transfer! P0-2)
  const consumed = new Set(Array.isArray(loopState.consumed_event_ids) ? loopState.consumed_event_ids : []);
  const pendingInputs = [
    ...(cursor.observations || []).map(o => ({ ...o, kind: 'observation' })),
    ...(cursor.feedbacks || [])
      .map(f => ({ ...f, kind: 'feedback' }))
      .filter(f => isResearchReadableLoopFeedback(f)),
  ].filter(ev => ev.event_id && !consumed.has(ev.event_id));

  if (pendingInputs.length > 0) {
    const resKindStop = checkKindRunBudget(ledger, config.total_budget || {}, 'research');
    if (resKindStop) {
      blockedKindReason = blockedKindReason || resKindStop;
    } else {
      const curEpoch = Math.max(0, Number(loopState.session_epoch || 0));
      const epochSuffix = curEpoch > 0 ? `_e${curEpoch}` : '';
      const reqSessionId = config.session_id ? `${String(config.session_id)}${epochSuffix}` : null;
      const prevSessionId = loopState.active_research_session_id;
      const sessionReplaced = Boolean(reqSessionId && prevSessionId && reqSessionId !== prevSessionId);
      const nextSeq = Number(loopState.research_run_seq || 0) + 1;
      const effSessionId = reqSessionId || prevSessionId || `research_loop_${nextSeq}${epochSuffix}`;
      const shouldResume = Boolean(!sessionReplaced && prevSessionId && effSessionId === prevSessionId);
      const shouldWaveHandoff = shouldResume;

      // P0-3 & P1-1: Clamp per-wave research budget by remaining total_budget BEFORE writing in_flight!
      const baseWaveBudget = normalizeBudget(config.budget?.research, DEFAULT_PILOT_BUDGET.research);
      const clampedWaveBudget = clampPerUnitBudget(baseWaveBudget, ledger, config.total_budget || {}, 1);
      if (
        clampedWaveBudget.max_turns <= 0
        || clampedWaveBudget.wall_timeout_s <= 0
        || clampedWaveBudget.max_input_tokens <= 0
      ) {
        loopState.last_status = 'budget_insufficient_for_research';
        loopState.last_updated_at = new Date().toISOString();
        writeJsonAtomic(statePath, loopState);
        return {
          status: 'budget_exhausted',
          dispatched: null,
          reason: 'budget_insufficient_for_research',
          consumed_event_ids: [],
          ledger,
          loop_state: loopState,
        };
      }
      const prevStatePath = join(localArtRoot, 'sessions', effSessionId, 'SESSION_STATE.json');
      const prevState = shouldResume ? readJsonOr(prevStatePath, null) : null;
      const prevCost = prevState?.cost && typeof prevState.cost === 'object' ? prevState.cost : {};
      const prevTurnsCompleted = shouldResume ? Math.max(0, Number(prevState?.turns_completed || 0)) : 0;
      const prevWaveIndex = shouldResume ? Math.max(0, Number(prevState?.wave_index || 0)) : 0;

      const effectiveResearchBudget = shouldResume
        ? {
            ...clampedWaveBudget,
            max_turns: prevTurnsCompleted + clampedWaveBudget.max_turns,
            max_candidates: Math.max(0, Number(prevCost.controlled_candidates || 0)) + clampedWaveBudget.max_candidates,
            max_controlled_steps: Math.max(0, Number(prevCost.controlled_steps || 0)) + clampedWaveBudget.max_controlled_steps,
            max_input_tokens: Math.max(0, Number(prevCost.input_tokens || 0)) + clampedWaveBudget.max_input_tokens,
            max_total_images: Math.max(0, Number(prevCost.images_delivered || 0)) + clampedWaveBudget.max_total_images,
            wall_timeout_s: Number((Math.max(0, Number(prevCost.wall_s || 0)) + clampedWaveBudget.wall_timeout_s).toFixed(3)),
            cpu_timeout_s: Number((Math.max(0, Number(prevCost.cpu_s || 0)) + clampedWaveBudget.cpu_timeout_s).toFixed(3)),
            allow_sublinear_cpu_budget: true,
          }
        : clampedWaveBudget;

      const inputIds = pendingInputs.map(e => e.event_id).sort();
      const taskId = `task_research_${nextSeq}_${canonicalSha256(inputIds).slice(0, 10)}`;
      const auditNotes = [
        ...(Array.isArray(config.prior_audit_notes) ? config.prior_audit_notes : []),
        ...buildAuditNotesFromEvents(pendingInputs),
      ];

      loopState.in_flight = {
        task_id: taskId,
        kind: 'research',
        session_id: effSessionId,
        research_run_seq: nextSeq,
        prev_wave_index: prevWaveIndex,
        prev_session_cost: prevCost,
        session_state_path: prevStatePath,
        expected_summary_path: `${labRoot}/OPEN_RESEARCH_SUMMARY.json`,
        reserved_budget: clampedWaveBudget,
        input_event_ids: inputIds,
        started_at: new Date().toISOString(),
      };
      writeJsonAtomic(statePath, loopState);

      let resOut;
      try {
        resOut = await runResearchOrchestrator(
          {
            ...config,
            local_state_dir: localArtRoot,
            budget: { ...(config.budget || {}), research: effectiveResearchBudget },
            session_id: effSessionId,
            prior_audit_notes: auditNotes,
            eval_scope: evalScope,
            blind_val_count: isBlindValScope ? evalCaseIds.length : 0,
            offline: isOffline,
          },
          {
            mode: 'open-research',
            resume: shouldResume,
            waveHandoff: shouldWaveHandoff,
            offline: isOffline,
            llmFn,
            sourceFn,
          },
        );
      } catch (resErr) {
        const isTurnZeroTransientOutage = Boolean(
          isTransientLlmOutageError(resErr, isTransientLlmError)
          && Number(resErr.wave_cost?.turns_executed ?? -1) === 0,
        );
        if (isTurnZeroTransientOutage) {
          const priorOutageCount = Object.keys(ledger.settled_task_ids)
            .filter(k => k.startsWith(`${taskId}__outage_`))
            .length;
          const outageKey = `${taskId}__outage_${priorOutageCount + 1}`;
          const deltaOutage = extractResearchCostDelta({ research_wave_cost: resErr.wave_cost }, prevCost);
          settleLedgerOnce(ledger, outageKey, 'research_aborted_outage', deltaOutage);
          loopState.in_flight = null;
          loopState.last_status = 'paused_infra_outage';
          loopState.last_updated_at = new Date().toISOString();
          writeJsonAtomic(ledgerPath, ledger);
          writeJsonAtomic(statePath, loopState);
          return {
            status: 'paused_infra_outage',
            reason: String(resErr.message || 'research_infra_outage'),
            dispatched: null,
            consumed_event_ids: [],
            ledger,
            loop_state: loopState,
          };
        }
        throw resErr;
      }

      if (crashHook === 'after_research_run') {
        throw new Error(`Simulated crash at hook=after_research_run for ${taskId}`);
      }

      const deltaCost = extractResearchCostDelta(resOut?.pilot_summary, prevCost);
      const executedModelCalls = Number(deltaCost.model_calls || 0);

      const snap = resOut?.pilot_summary?.freeze_snapshot;
      const {
        registeredSnapshotId: registeredSnapId,
        gateFeedbackEmitted,
        pendingGatekeeperSnapshotId,
      } = settleResearchSnapshotGateOutcome({
        computeCfg,
        labRoot,
        sessionId: effSessionId,
        runSeq: nextSeq,
        snap,
        summary: String(resOut?.pilot_summary?.research_stop_summary || ''),
        executedModelCalls,
        loopState,
        maxGateRetries,
        checkExistingRegistry: false,
        gatekeeperEnabled: gkPolicy.enabled,
      });

      const didWork = executedModelCalls > 0 || Number(deltaCost.total_tokens || 0) > 0 || Number(deltaCost.controlled_steps || 0) > 0;
      const attrSnapId = registeredSnapId || pendingGatekeeperSnapshotId;
      if (didWork) {
        settleLedgerOnce(ledger, taskId, 'research', {
          ...deltaCost,
          ...(attrSnapId ? { snapshot_id: attrSnapId } : {}),
        });
      }
      // P0-3: NEVER swallow pending observation/feedback events (or poison settled_task_ids) when 0 model calls executed!
      if (executedModelCalls > 0) {
        for (const eid of inputIds) consumed.add(eid);
        loopState.consumed_event_ids = [...consumed].sort();
        loopState.active_research_session_id = effSessionId;
        loopState.research_run_seq = nextSeq;
        loopState.last_status = pendingGatekeeperSnapshotId ? 'completed_research_pending_gatekeeper' : 'completed_research';
      } else {
        loopState.last_status = 'research_zero_turns';
      }
      loopState.in_flight = null;
      loopState.last_updated_at = new Date().toISOString();
      writeJsonAtomic(ledgerPath, ledger);
      writeJsonAtomic(statePath, loopState);

      return {
        status: executedModelCalls > 0 ? 'dispatched' : 'budget_exhausted',
        dispatched: executedModelCalls > 0 ? 'open-research' : null,
        reason: executedModelCalls > 0 ? undefined : (resOut?.pilot_summary?.research_stop_reason || 'research_zero_turns'),
        task_id: taskId,
        session_id: effSessionId,
        session_replaced: sessionReplaced,
        registered_snapshot_id: registeredSnapId,
        pending_gatekeeper_snapshot_id: pendingGatekeeperSnapshotId,
        gate_feedback_emitted: gateFeedbackEmitted,
        consumed_event_ids: executedModelCalls > 0 ? inputIds : [],
        audit_notes_passed: auditNotes,
        result: resOut,
        ledger,
        loop_state: loopState,
      };
    }
  }

  if (blockedKindReason) {
    loopState.last_status = blockedKindReason;
    loopState.last_updated_at = new Date().toISOString();
    writeJsonAtomic(statePath, loopState);
    return { status: 'budget_exhausted', reason: blockedKindReason, dispatched: null, ledger, loop_state: loopState };
  }

  // 8) No actionable offer or new event -> idle wait with ZERO model polling!
  loopState.last_status = 'idle_waiting';
  loopState.last_updated_at = new Date().toISOString();
  writeJsonAtomic(statePath, loopState);
  return { status: 'idle_waiting', dispatched: null, ledger, loop_state: loopState };
}

export async function runResearchLoop(config, { maxTicks = 6, ...opts } = {}) {
  const ticks = [];
  const cap = Math.max(1, Number(maxTicks) || 1);
  for (let i = 0; i < cap; i += 1) {
    const res = await stepResearchLoopOnce(config, opts);
    ticks.push(res);
    if (res.status !== 'dispatched' && res.status !== 'reconciled') {
      break;
    }
  }
  return {
    ticks_executed: ticks.length,
    final_status: ticks.length > 0 ? ticks[ticks.length - 1].status : 'idle_waiting',
    ticks,
  };
}

async function main() {
  const { values } = parseArgs({
    options: {
      config: { type: 'string' },
      'max-ticks': { type: 'string', default: '6' },
      'solve-visual-check': { type: 'boolean' },
      'solve-visual-max-checks': { type: 'string' },
      'max-provider-cost-usd': { type: 'string' },
      offline: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  });
  if (!values.config) {
    throw new Error(
      'Usage: node pi/research_loop.mjs --config <LOOP_CONFIG.json> [--max-ticks <N>] [--solve-visual-check] [--solve-visual-max-checks <N>] [--max-provider-cost-usd <USD>] [--offline]',
    );
  }
  const cfg = JSON.parse(readFileSync(resolve(String(values.config)), 'utf8'));
  if (values['max-provider-cost-usd'] !== undefined) {
    const rawUsd = String(values['max-provider-cost-usd']).trim();
    const parsedUsd = Number(rawUsd);
    if (!rawUsd || !Number.isFinite(parsedUsd) || parsedUsd < 0) {
      throw new Error(`Invalid --max-provider-cost-usd: expected non-negative finite number, got ${JSON.stringify(values['max-provider-cost-usd'])}`);
    }
    cfg.total_budget = { ...(cfg.total_budget || {}), max_provider_cost_usd: parsedUsd };
  }
  if (values['solve-visual-check'] !== undefined || values['solve-visual-max-checks'] !== undefined) {
    const basePol = normalizeSolveVisualCheckPolicy(cfg.solve_visual_check);
    const hasExplicitMax = values['solve-visual-max-checks'] !== undefined;
    let maxChk = basePol.max_checks;
    if (hasExplicitMax) {
      const rawMaxStr = String(values['solve-visual-max-checks']).trim();
      if (!rawMaxStr) {
        throw new Error('Invalid --solve-visual-max-checks: empty value');
      }
      maxChk = Number(rawMaxStr);
    } else if (values['solve-visual-check'] === true && maxChk <= 0) {
      maxChk = DEFAULT_SOLVE_VISUAL_CHECK_POLICY.max_checks;
    }
    cfg.solve_visual_check = normalizeSolveVisualCheckPolicy({
      ...basePol,
      enabled: values['solve-visual-check'] !== undefined ? Boolean(values['solve-visual-check']) : true,
      max_checks: maxChk,
    });
  }
  const out = await runResearchLoop(cfg, {
    maxTicks: Number(values['max-ticks'] || 6),
    offline: Boolean(values.offline),
  });
  process.stdout.write(JSON.stringify(out, null, 2) + '\n');
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (isMain) {
  main().catch(err => {
    process.stderr.write(JSON.stringify({ error: err?.message ?? String(err) }) + '\n');
    process.exitCode = 1;
  });
}
