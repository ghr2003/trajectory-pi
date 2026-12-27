/**
 * Shared paired cold-start A/B evaluation engine used by BOTH `eval-snapshot` and `pilot`/`dry-run`.
 *
 * Strictly unidirectional dependencies (zero imports from `./research.mjs`; runtime helpers injected via `deps`).
 * Guarantees:
 * - Strict eval_id validation & fail-closed collision check for isolated `eval/<eval_id>/` trials.
 * - Version-matched read-only `source_A` (W0) and `source_B` (W1) exports for BOTH `eval-snapshot` and `pilot`.
 * - Zero answer leakage: dev-role solve sessions NEVER mount `public/history/`.
 * - Fault-safe per-arm execution: LLM/exec errors record `stop_reason` + spent cost and pass `--session-stop-reason`
 *   to `cli.research judge` so infra/timeout failures become `undecided`, never fake `only_B_passed` wins.
 */
import { chmodSync, existsSync, lstatSync, mkdirSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  aggregateVisualAttempts,
  canonicalCellId,
  canonicalCellSlug,
  expandPlannedCaseSpecs,
} from './research_eval_identity.mjs';
import {
  DEFAULT_EVAL_CONSECUTIVE_OUTAGE_THRESHOLD,
  DEFAULT_VISUAL_JUDGE_RETRY_POLICY,
  computeRetryDelayMs,
  createEvalOutageAbortError,
  isTransientLlmOutageError,
  resolveResearchLlmRetryPolicy,
} from './research_retry_policy.mjs';
import { normalizeSolveVisualCheckPolicy } from './research_solve_visual_check.mjs';
import {
  isCodexSubscriptionProvider,
  parseOptionalNonNegNumber,
  redactSecretText,
  resolveCallProviderCost,
} from './provider_auth.mjs';

function chmodTreeWritableLocal(dirPath) {
  if (!existsSync(dirPath)) return;
  const st = lstatSync(dirPath);
  if (st.isSymbolicLink()) return;
  if (st.isDirectory()) {
    try { chmodSync(dirPath, 0o700); } catch { /* ignore */ }
    for (const ent of readdirSync(dirPath)) {
      chmodTreeWritableLocal(join(dirPath, ent));
    }
  } else {
    try { chmodSync(dirPath, 0o600); } catch { /* ignore */ }
  }
}

export const EVAL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
export const VALID_PAIR_REPORT_SCOPES = Object.freeze([
  'dev_handoff',
  'same_clip_handoff_check',
  'blind_val_loop',
  'sealed_formal',
  'unseen_video_transfer',
]);

export function validatePairReportScope(raw, { allowedRoles = null } = {}) {
  const s = String(raw || '').trim();
  if (!VALID_PAIR_REPORT_SCOPES.includes(s)) {
    throw new Error(
      `Unsupported pair report scope ${JSON.stringify(raw)}; expected one of ${JSON.stringify(VALID_PAIR_REPORT_SCOPES)}`,
    );
  }
  if (Array.isArray(allowedRoles) && allowedRoles.length > 0) {
    const roleSet = new Set(allowedRoles.map(r => String(r || '').trim().toLowerCase()));
    if (s === 'sealed_formal' || s === 'unseen_video_transfer') {
      if (roleSet.has('dev') || roleSet.has('blind_val') || !roleSet.has('sealed')) {
        throw new Error(
          `Scope '${s}' requires sealed-only allowedRoles (got ${JSON.stringify([...roleSet])})`,
        );
      }
    } else if (s === 'blind_val_loop') {
      if (roleSet.has('dev') || roleSet.has('sealed') || !roleSet.has('blind_val')) {
        throw new Error(
          `Scope '${s}' requires blind_val-only allowedRoles (got ${JSON.stringify([...roleSet])})`,
        );
      }
    } else if (roleSet.has('sealed') || roleSet.has('blind_val') || !roleSet.has('dev')) {
      throw new Error(
        `Non-formal scope ${JSON.stringify(s)} requires 'dev' in allowedRoles (got ${JSON.stringify([...roleSet])})`,
      );
    }
  }
  return s;
}

export function validateEvalId(raw) {
  const s = String(raw || '').trim();
  if (!s || !EVAL_ID_RE.test(s) || s.includes('..')) {
    throw new Error(
      `Invalid eval_id ${JSON.stringify(raw)}: must match ${EVAL_ID_RE} and must not contain '..'`,
    );
  }
  return s;
}

export const BLIND_VISUAL_SYSTEM_PROMPT =
  'You are an independent blind demonstration-fidelity visual reviewer. Compare the real human demonstration against the simulated trajectory strictly for hand role assignment, opposing functional contact surfaces, contact timing, wrist posture/compensation, and object relative motion. You may receive overview triptych chunks (kind=overview) and close-up ROI chunks (kind=closeup_roi: native-res rgb_crop paired with cam-matched sim_crop plus supplementary sim_side/sim_top views). Panels labeled sim-only (sim_side, sim_top, sim_focus) show ONLY the simulation geometry; NEVER use sim-only views to guess occluded real human contacts. Reserve UNKNOWN strictly for when persistent occlusion, missing views, or insufficient visual resolution prevents verifying the primary interaction itself even after cross-checking adjacent unoccluded Real RGB frames; do NOT return UNKNOWN for minor, transient, or non-critical partial occlusion when hand role assignment, opposing contact placement, wrist posture, and object transport are visually verifiable across the Real RGB sequence. A physically stable hold that clearly alters the demonstrated contact pattern, hand role, or wrist posture MUST be judged NEEDS_REVISION. Return STRICT JSON only: {"verdict": "PASS" | "NEEDS_REVISION" | "UNKNOWN", "reason": "..."}.';

export async function executePairedSnapshotEvaluation(
  {
    labRoot,
    evalRoot,
    evalId = null,
    experimentId,
    protocolDigest,
    parentCommit,
    preflightMode,
    scope = 'same_clip_handoff_check',
    snapshotInfo,
    caseSpecs,
    solveBudget,
    computeCfg,
    sharedPublicHistoryDir = null,
    localArtifactsRoot,
    requireLandlock = false,
    allowedRoles = ['dev'],
    offline = false,
    skipVisual = false,
    mechanismOnly = false,
    pauseOnIncompleteUsage = null,
    requireFreshEvalRoot = true,
    sessionIdPrefix = null,
    transcriptsSubdir = null,
    writeEvalSummary = true,
    runReport = true,
    emitFeedback = true,
    researchCost = null,
    pairKey = null,
    solveVisualCheck = null,
    earlyStopOnRegression = false,
    llmFn,
    visualLlmFn = null,
    llmConfig,
  },
  deps,
) {
  const {
    runMultiTurnSession,
    runComputeCli,
    runSsh,
    shQuote,
    copyDirCleanLocal,
    isTransientLlmError,
    solverSystemPrompt,
  } = deps;
  const normScope = validatePairReportScope(scope, { allowedRoles });
  const effEarlyStop = Boolean(earlyStopOnRegression);
  if (effEarlyStop && (normScope === 'sealed_formal' || normScope === 'unseen_video_transfer')) {
    throw new Error(`early_stop_on_regression is strictly forbidden in formal scope '${normScope}'`);
  }
  const allowEarlyStop = effEarlyStop && normScope === 'blind_val_loop';
  const visualRetryPolicy = resolveResearchLlmRetryPolicy(llmConfig, DEFAULT_VISUAL_JUDGE_RETRY_POLICY);
  const normSolveVisualCheck = normalizeSolveVisualCheckPolicy(
    (skipVisual || offline || mechanismOnly) ? false : solveVisualCheck,
  );

  if (requireFreshEvalRoot) {
    validateEvalId(evalId);
  }
  const evalRootPath = String(evalRoot);
  if (requireFreshEvalRoot) {
    if (computeCfg.ssh_host) {
      const chk = runSsh(computeCfg.ssh_host, `if [ -e ${shQuote(evalRootPath)} ]; then printf 'EXISTS'; else printf 'FREE'; fi`);
      if (String(chk.stdout || '').trim() === 'EXISTS') {
        throw new Error(`Refusing to overwrite existing eval directory: ${evalRootPath}`);
      }
    } else if (existsSync(evalRootPath)) {
      throw new Error(`Refusing to overwrite existing eval directory: ${evalRootPath}`);
    }
  }

  const judgeBaseDir = `${evalRootPath}/judge`;
  const solveBaseDir = `${evalRootPath}/solve`;
  const sourceADir = `${evalRootPath}/source_A`;
  const sourceBDir = `${evalRootPath}/source_B`;
  const pairPlanPath = `${evalRootPath}/PAIR_PLAN.json`;
  const summaryPath = `${evalRootPath}/EVAL_SNAPSHOT_SUMMARY.json`;
  const trialsPath = `${evalRootPath}/TRIALS.jsonl`;

  if (computeCfg.ssh_host) {
    runSsh(computeCfg.ssh_host, `mkdir -p -- ${shQuote(evalRootPath)} ${shQuote(judgeBaseDir)} ${shQuote(solveBaseDir)}`);
  } else {
    mkdirSync(evalRootPath, { recursive: true });
    mkdirSync(judgeBaseDir, { recursive: true });
    mkdirSync(solveBaseDir, { recursive: true });
  }

  runComputeCli(computeCfg, [
    'export-versioned-source',
    '--workbench-root', String(snapshotInfo.w0_base_dir),
    '--out', sourceADir,
    '--commit-id', String(parentCommit || ''),
  ]);
  runComputeCli(computeCfg, [
    'export-versioned-source',
    '--workbench-root', String(snapshotInfo.frozen_w1_dir),
    '--out', sourceBDir,
    '--commit-id', String(parentCommit || ''),
  ]);

  const expandedCases = expandPlannedCaseSpecs(caseSpecs);

  const pairPlan = {
    schema: 'trajectory.research_pair_plan.v1',
    ...(evalId ? { eval_id: String(evalId) } : {}),
    scope: normScope,
    ...(snapshotInfo.snapshot_id ? { snapshot_id: String(snapshotInfo.snapshot_id) } : {}),
    experiment_id: String(experimentId),
    parent_commit: String(parentCommit || ''),
    protocol_digest: String(protocolDigest || ''),
    preflight_mode: String(preflightMode || 'mechanism_only'),
    solve_budget: solveBudget,
    ...(normSolveVisualCheck.enabled ? { solve_visual_check: normSolveVisualCheck } : {}),
    ...(allowEarlyStop ? { early_stop_on_regression: true } : {}),
    delivered_a1_tree_sha256: snapshotInfo.a1_tree_sha256 || null,
    expected_workbench_digests: {
      A: snapshotInfo.w0_tree_sha256 || null,
      B: snapshotInfo.w1_tree_sha256 || null,
    },
    cases: expandedCases,
  };
  const planPayload = JSON.stringify(pairPlan, null, 2) + '\n';
  if (computeCfg.ssh_host) {
    runSsh(computeCfg.ssh_host, `cat > ${shQuote(pairPlanPath)}`, { input: planPayload });
  } else {
    writeFileSync(pairPlanPath, planPayload, 'utf8');
  }

  // P0-1 & P0-3: NEVER expose public/history (which contains dev_reference_solution/ and historical solved runs)
  // to ANY cold-start solve session (neither dev nor unseen/sealed)!
  const normRoles = Array.isArray(allowedRoles) ? allowedRoles.map(r => String(r).trim().toLowerCase()) : ['dev'];
  const effectiveHistoryDir = null;
  const effectivePauseIncomplete = (!offline && !mechanismOnly && normScope === 'sealed_formal')
    ? true
    : (pauseOnIncompleteUsage !== null ? Boolean(pauseOnIncompleteUsage) : (!offline && !mechanismOnly));
  const effSidPrefix = sessionIdPrefix || (evalId ? `eval_${evalId}` : 'solve');
  const effTxBase = transcriptsSubdir
    ? join(localArtifactsRoot, transcriptsSubdir)
    : join(localArtifactsRoot, 'eval_sessions', String(evalId || 'paired'));

  const sessionCosts = {};
  const sessionTranscripts = {};
  const judgeResults = [];
  const effectiveVisLlm = visualLlmFn || llmFn;
  let consecutiveTransientOutages = 0;

  // V5.2: Render compact bounded opening card ONCE for Arm B when frozen A1 ships Python modules OR non-code priors/cards (Arm A untouched!)
  let armBExtCardText = '';
  let armBExtCardMeta = null;
  const a1Raw = snapshotInfo.a1_files;
  const a1List = Array.isArray(a1Raw)
    ? a1Raw
    : (a1Raw && typeof a1Raw === 'object' ? Object.keys(a1Raw) : null);
  const hasA1Deliverable = a1List !== null
    ? a1List.some(f => typeof f === 'string' && f.trim().length > 0 && f !== 'build_prior.py' && !f.startsWith('_') && !f.startsWith('.'))
    : Boolean(snapshotInfo.frozen_a1_dir);
  if (hasA1Deliverable && snapshotInfo.frozen_a1_dir) {
    const maxCardBytes = 4096;
    const cardArgs = [
      'render-ext-card',
      '--bundle-dir', String(snapshotInfo.frozen_a1_dir),
      '--max-bytes', String(maxCardBytes),
    ];
    if (snapshotInfo.frozen_w1_dir) {
      cardArgs.push('--workbench-root', String(snapshotInfo.frozen_w1_dir));
    }
    if (labRoot) {
      cardArgs.push('--lab-root', String(labRoot));
    }
    const cardRes = runComputeCli(computeCfg, cardArgs);
    if (cardRes && typeof cardRes.card_text === 'string' && cardRes.card_text.trim()) {
      let cleanText = cardRes.card_text.trim();
      const rawBytes = Buffer.byteLength(cleanText, 'utf8');
      let hostTruncated = Boolean(cardRes.truncated);
      if (rawBytes > maxCardBytes) {
        // Strict UTF-8 codepoint-boundary truncation: never splits multi-byte chars into \uFFFD!
        const rawBuf = Buffer.from(cleanText, 'utf8');
        let end = maxCardBytes;
        while (end > 0 && (rawBuf[end] & 0xc0) === 0x80) {
          end -= 1;
        }
        cleanText = rawBuf.subarray(0, end).toString('utf8');
        while (cleanText.length > 0 && Buffer.byteLength(cleanText, 'utf8') > maxCardBytes) {
          cleanText = Array.from(cleanText).slice(0, -1).join('');
        }
        hostTruncated = true;
      }
      armBExtCardText = cleanText;
      armBExtCardMeta = {
        bundle_digest: cardRes.bundle_digest || null,
        serialized_bytes: Buffer.byteLength(cleanText, 'utf8'),
        max_card_bytes: maxCardBytes,
        truncated: hostTruncated,
        available_symbols: Array.isArray(cardRes.available_symbols) ? cardRes.available_symbols : [],
      };
    }
  }

  let earlyStoppedOnRegression = false;
  let nEvaluatedPairs = 0;
  const openingCardCacheByCase = new Map();
  const includeOpeningOverview = (
    Number(solveBudget?.max_total_images || 0) > 0
    && !offline
    && !mechanismOnly
  );

  for (let idx = 0; idx < expandedCases.length; idx += 1) {
    const planCase = expandedCases[idx];
    const cid = String(planCase.case_id);
    const seed = Number(planCase.seed);
    const attempt = 1;
    const order = idx % 2 === 0 ? ['A', 'B'] : ['B', 'A'];
    const pairJudgeOutDirs = { A: null, B: null };

    // V3.2 Symmetric Turn-0 Opening Checkup + optional 2x2 Real RGB overview computed ONCE per case_id
    // strictly OUTSIDE `for (const grp of order)` so Arm A and Arm B receive byte-identical Turn-0 evidence!
    let caseOpening = openingCardCacheByCase.get(cid);
    if (!caseOpening) {
      let checkupLines = [];
      let openingImages = [];
      if (labRoot && cid) {
        try {
          const openCardArgs = [
            'case-opening-card',
            '--lab-root', String(labRoot),
            '--case-id', cid,
          ];
          if (includeOpeningOverview) {
            openCardArgs.push(
              '--include-overview-image',
              '--out-image-dir', `${evalRootPath}/opening_overview/${cid}`,
            );
          }
          const openCardRes = runComputeCli(computeCfg, openCardArgs);
          if (openCardRes && Array.isArray(openCardRes.opening_checkup_lines)) {
            checkupLines = openCardRes.opening_checkup_lines
              .map(x => String(x || '').trim())
              .filter(Boolean);
          }
          const ov = openCardRes?.overview_image;
          if (includeOpeningOverview && ov && typeof ov.base64_data === 'string' && ov.base64_data) {
            openingImages = [{
              artifact_id: `opening_overview_${cid}`,
              role: String(ov.role || 'overview_only'),
              mimeType: String(ov.mime_type || 'image/jpeg'),
              data: ov.base64_data,
              caption: String(
                ov.banner
                || "OVERVIEW_ONLY — macro context; verify contacts with ctx.show(..., scale='contact_closeup')",
              ),
              path: ov.path || null,
              times_s: Array.isArray(ov.times_s) ? ov.times_s : [],
            }];
          }
        } catch {
          // Graceful degradation when a synthetic unit-test stub does not implement case-opening-card.
          checkupLines = [];
          openingImages = [];
        }
      }
      caseOpening = { checkupLines, openingImages };
      openingCardCacheByCase.set(cid, caseOpening);
    }

    for (const grp of order) {
      const cellId = canonicalCellId({ group: grp, caseId: cid, seed, attempt });
      const cellSlug = canonicalCellSlug({ group: grp, caseId: cid, seed, attempt });
      const sid = `${effSidPrefix}_${cellSlug}`;
      const sRoot = `${solveBaseDir}/${cellSlug}`;
      const deskDir = `${sRoot}/desk`;
      const scratchDir = `${sRoot}/scratch`;
      const wbRoot = grp === 'B' ? String(snapshotInfo.frozen_w1_dir) : String(snapshotInfo.w0_base_dir);
      const srcDir = grp === 'B' ? sourceBDir : sourceADir;
      const expWbDigest = pairPlan.expected_workbench_digests[grp];

      if (computeCfg.ssh_host) {
        const setupCmd = grp === 'B'
          ? `rm -rf -- ${shQuote(sRoot)} && mkdir -p -- ${shQuote(scratchDir)} && cp -a -- ${shQuote(String(snapshotInfo.frozen_a1_dir))} ${shQuote(deskDir)} && chmod -R u+w -- ${shQuote(deskDir)} && rm -rf -- ${shQuote(`${deskDir}/skills`)}`
          : `rm -rf -- ${shQuote(sRoot)} && mkdir -p -- ${shQuote(deskDir)} ${shQuote(scratchDir)}`;
        runSsh(computeCfg.ssh_host, setupCmd);
      } else {
        rmSync(sRoot, { recursive: true, force: true });
        mkdirSync(scratchDir, { recursive: true });
        if (grp === 'B' && snapshotInfo.frozen_a1_dir && existsSync(String(snapshotInfo.frozen_a1_dir))) {
          copyDirCleanLocal(String(snapshotInfo.frozen_a1_dir), deskDir);
          chmodTreeWritableLocal(deskDir);
          // Exclude skills/ from Solver's writable desk/ so Solver NEVER bypasses ctx.skills.read('<id>') via files.read!
          rmSync(join(deskDir, 'skills'), { recursive: true, force: true });
        } else {
          mkdirSync(deskDir, { recursive: true });
        }
      }

      const solveOpenLines = [
        `Assigned case: ${cid}.`,
        `Budget: max_turns=${solveBudget.max_turns}, max_candidates=${solveBudget.max_candidates}, max_controlled_steps=${solveBudget.max_controlled_steps}.`,
        `Acceptance requires BOTH: (1) full-window frozen physics qualification (\`ctx.eval_native\`), AND (2) Real RGB whole-hand visual fidelity (natural wrist elevation/angle, accurate functional contact placement & timing, and faithful non-contact idle chains).`,
        `Inspect \`lab.open(${JSON.stringify(cid)})\` and \`files.list('desk')\`, fork \`ctx = lab.fork(${JSON.stringify(cid)})\`, repair the draft controls over the full window, verify physics via \`ctx.eval_native\`, inspect whole-hand posture against Real RGB via \`ctx.kin.review_rollout(...)\` and \`ctx.show(best_row, times_s=[...], compare=('rgb', 'staged', 'sim'), scale='contact_closeup')\` across onset, active peak, and release/exit, polish any wrist or idle-chain discrepancy, and call \`lab.submit(best_row)\` as soon as physics and visual posture are clean (do NOT wait for the final turn—early completion in fewer turns is strongly preferred once verified).`,
      ];
      if (caseOpening.checkupLines.length > 0) {
        solveOpenLines.push('', '[Turn-0 Opening Checkup]', ...caseOpening.checkupLines);
      }
      if (grp === 'B' && armBExtCardText) {
        solveOpenLines.push('', armBExtCardText);
      }
      const solveOpen = solveOpenLines.join('\n');

      const txPath = join(effTxBase, sid, 'TRANSCRIPT.jsonl');
      const progPath = join(effTxBase, sid, 'PROGRESS.json');
      sessionTranscripts[cellId] = txPath;

      // P0-2: Catch per-arm LLM/exec/infra errors cleanly so the paired evaluation records stop_reason
      // and passes --session-stop-reason to judge (marking the side 'undecided' rather than fake failure).
      let sOut;
      let isTransientArmOutage = false;
      try {
        sOut = await runMultiTurnSession({
          sessionId: sid,
          experimentId,
          mode: 'solve',
          systemPrompt: solverSystemPrompt,
          openingPrompt: solveOpen,
          openingImages: caseOpening.openingImages,
          turnBudget: solveBudget,
          computeCfg,
          execTurnTemplate: {
            trials_path: trialsPath,
            lab_root: labRoot,
            case_ids: [cid],
            allowed_roles: normRoles,
            workbench_root: wbRoot,
            parent_version: String(parentCommit || ''),
            desk_dir: deskDir,
            ext_bundle_dir: grp === 'B' && snapshotInfo.frozen_a1_dir ? String(snapshotInfo.frozen_a1_dir) : null,
            scratch_dir: scratchDir,
            history_dir: effectiveHistoryDir,
            source_dir: srcDir,
            require_landlock: requireLandlock,
          },
          transcriptPath: txPath,
          progressPath: progPath,
          pauseOnIncompleteUsage: effectivePauseIncomplete,
          solveZeroImageSoftReminder: !offline && !mechanismOnly,
          solveVisualCheck: normSolveVisualCheck,
          solveVisualCheckOutBase: `${sRoot}/pre_stop_visual_check`,
          visualLlmFn: effectiveVisLlm,
          llmFn,
          llmConfig,
        });
        consecutiveTransientOutages = 0;
      } catch (armErr) {
        const fallbackCost = armErr?.cost && typeof armErr.cost === 'object'
          ? { ...armErr.cost }
          : {
              model_calls: 0,
              total_tokens: null,
              input_tokens: null,
              output_tokens: null,
              usage_complete: false,
              provider_cost_usd: null,
              observed_provider_cost_usd: 0,
              provider_cost_complete: isCodexSubscriptionProvider(llmConfig?.provider),
              wall_s: 0,
              cpu_s: null,
              cpu_complete: false,
              controlled_candidates: 0,
              controlled_steps: 0,
              materialize_steps: 0,
              images_delivered: 0,
              opening_images_delivered: 0,
              source_calls: 0,
              turns_completed: 0,
              solve_visual_checks_run: 0,
            };
        const armStopReason = String(armErr?.stop_reason || 'infra_error');
        sOut = {
          session_id: sid,
          submission: null,
          stop_reason: armStopReason,
          error: redactSecretText(String(armErr?.message || armErr)).slice(0, 500),
          cost: fallbackCost,
        };
        isTransientArmOutage = isTransientLlmOutageError(
          {
            stop_reason: armStopReason,
            transient_llm_error: armErr?.transient_llm_error,
            message: armErr?.message,
            code: armErr?.code,
            cause: armErr?.cause,
          },
          isTransientLlmError,
        );
        consecutiveTransientOutages = isTransientArmOutage ? consecutiveTransientOutages + 1 : 0;
      }
      sessionCosts[cellId] = {
        ...sOut.cost,
        cell_id: cellId,
        group: grp,
        case_id: cid,
        seed,
        attempt,
        session_id: sid,
        stop_reason: sOut.stop_reason || 'completed',
        ...(sOut.error ? { error: sOut.error } : {}),
      };

      // Circuit breaker: a sustained transient network/proxy outage (>= 2 consecutive cells exhausting all
      // retries with transient llm_error) must abort cleanly BEFORE wasting remaining cells or poisoning
      // PAIR_REPORT.json / evaluated_pairs with an empty unknown_or_incomplete verdict.
      if (isTransientArmOutage && consecutiveTransientOutages >= DEFAULT_EVAL_CONSECUTIVE_OUTAGE_THRESHOLD) {
        const abortDoc = {
          schema: 'trajectory.research_eval_outage_abort.v1',
          aborted_at: new Date().toISOString(),
          eval_id: evalId ? String(evalId) : null,
          pair_key: pairKey ? String(pairKey) : null,
          snapshot_id: snapshotInfo.snapshot_id ? String(snapshotInfo.snapshot_id) : null,
          scope: normScope,
          reason: 'consecutive_transient_llm_outage',
          aborted_after_cell: cellId,
          consecutive_transient_outages: consecutiveTransientOutages,
          last_error: sOut.error || null,
          session_costs: sessionCosts,
          judge_results: judgeResults,
        };
        const abortPath = `${evalRootPath}/EVAL_OUTAGE_ABORT.json`;
        const abortTmpPath = `${abortPath}.${process.pid}.tmp`;
        const abortPayload = JSON.stringify(abortDoc, null, 2) + '\n';
        if (computeCfg.ssh_host) {
          runSsh(
            computeCfg.ssh_host,
            `cat > ${shQuote(abortTmpPath)} && mv -f -- ${shQuote(abortTmpPath)} ${shQuote(abortPath)}`,
            { input: abortPayload },
          );
        } else {
          writeFileSync(abortTmpPath, abortPayload, 'utf8');
          renameSync(abortTmpPath, abortPath);
        }
        throw createEvalOutageAbortError(
          `Eval ${evalId || evalRootPath} aborted after ${consecutiveTransientOutages} consecutive transient LLM failures (last cell ${cellId}: ${sOut.error || 'llm_error'})`,
          {
            eval_id: evalId ? String(evalId) : null,
            eval_root: evalRootPath,
            pair_key: pairKey ? String(pairKey) : null,
            aborted_after_cell: cellId,
            consecutive_transient_outages: consecutiveTransientOutages,
            partial_eval_summary: { session_costs: sessionCosts, judge_results: judgeResults },
          },
        );
      }

      const judgeOutDir = `${judgeBaseDir}/${cellSlug}`;
      const judgeArgs = [
        'judge',
        '--root', labRoot,
        '--case', cid,
        '--group', grp,
        '--out', judgeOutDir,
        '--experiment-id', String(experimentId),
        '--seed', String(seed),
        '--attempt', String(attempt),
        '--cell-id', cellId,
        '--session-id', sid,
        '--protocol-digest', String(protocolDigest || ''),
      ];
      if (sOut.stop_reason) judgeArgs.push('--session-stop-reason', String(sOut.stop_reason));
      if (expWbDigest) judgeArgs.push('--expected-workbench-digest', String(expWbDigest));
      if (sOut.submission?.controls_npz) judgeArgs.push('--submission', sOut.submission.controls_npz);
      if (skipVisual) judgeArgs.push('--skip-visual');
      if (offline || mechanismOnly) judgeArgs.push('--mechanism-only');

      let jRes = runComputeCli(computeCfg, judgeArgs);
      const wireChunks = Array.isArray(jRes.wire_chunks) ? jRes.wire_chunks : [];
      if (
        !skipVisual
        && jRes.physics_qualified
        && jRes.has_real_demonstration_evidence
        && wireChunks.length > 0
        && jRes.replay_id
        && jRes.evidence_bundle_sha256
      ) {
        let visRes = null;
        const visAttemptLogs = [];
        const visWallBudgetMs = (
          typeof solveBudget?.wall_timeout_s === 'number'
          && Number.isFinite(solveBudget.wall_timeout_s)
          && solveBudget.wall_timeout_s > 0
        )
          ? Math.max(1, Math.floor(solveBudget.wall_timeout_s * 1000))
          : 180_000;
        const visLoopStartMs = Date.now();
        let visRetryBackoffMs = 0;
        for (let vAttempt = 1; vAttempt <= visualRetryPolicy.max_attempts; vAttempt += 1) {
          const remVisMs = visWallBudgetMs - (Date.now() - visLoopStartMs);
          if (remVisMs <= 0) {
            visRes = {
              text: JSON.stringify({ verdict: 'UNKNOWN', reason: 'Visual judge wall budget exhausted' }),
              usage_complete: false,
            };
            break;
          }
          const vStartMs = Date.now();
          try {
            const chunkDesc = wireChunks
              .map((ch, i) => `chunk_${i}(kind=${ch.kind || 'overview'}, times_s=${JSON.stringify(ch.times_s || [])})`)
              .join(', ');
            visRes = await effectiveVisLlm({
              provider: llmConfig.provider,
              model: llmConfig.model,
              thinking: llmConfig.thinking,
              transport: llmConfig.transport ?? (llmConfig.provider === 'openai-codex' ? 'sse' : undefined),
              ...(llmConfig.auth_path ? { auth_path: llmConfig.auth_path } : {}),
              ...(llmConfig.models_path ? { models_path: llmConfig.models_path } : {}),
              ...(llmConfig.base_url ? { base_url: llmConfig.base_url } : {}),
              ...(llmConfig.api ? { api: llmConfig.api } : {}),
              system_prompt: BLIND_VISUAL_SYSTEM_PROMPT,
              user_text: `Review anonymized multi-chunk candidate evidence (${wireChunks.length} chunk(s): ${chunkDesc}) for window=${JSON.stringify(jRes.window_duration_s)}s.`,
              images: wireChunks.map(ch => ({ mimeType: ch.mimeType || 'image/jpeg', data: ch.data })),
              max_tokens: 1024,
              timeout_ms: Math.min(180000, remVisMs),
            });
            const visCost = resolveCallProviderCost(visRes, llmConfig.provider);
            visAttemptLogs.push({
              attempt: vAttempt,
              ok: true,
              total_tokens: visRes.usage_complete ? visRes.usage?.totalTokens ?? null : null,
              input_tokens: visRes.usage?.input ?? null,
              output_tokens: visRes.usage?.output ?? null,
              provider_cost_usd: visCost.usd,
              provider_cost_complete: visCost.complete,
              usage_complete: Boolean(visRes.usage_complete),
              latency_ms: visRes.latency_ms ?? Math.max(0, Date.now() - vStartMs),
            });
            break;
          } catch (vErr) {
            const errLatMs = Math.max(0, Date.now() - vStartMs);
            const errUsage = vErr && typeof vErr === 'object' && vErr.usage && typeof vErr.usage === 'object' ? vErr.usage : null;
            const errTotal = parseOptionalNonNegNumber(errUsage?.totalTokens);
            const errIn = parseOptionalNonNegNumber(errUsage?.input);
            const errOut = parseOptionalNonNegNumber(errUsage?.output);
            const errUsd = parseOptionalNonNegNumber(errUsage?.cost?.total);
            const safeVErr = redactSecretText(String(vErr?.message || vErr)).slice(0, 200);
            visAttemptLogs.push({
              attempt: vAttempt,
              ok: false,
              total_tokens: errTotal,
              input_tokens: errIn,
              output_tokens: errOut,
              provider_cost_usd: errUsd,
              provider_cost_complete: isCodexSubscriptionProvider(llmConfig.provider),
              usage_complete: false,
              latency_ms: errLatMs,
              error: safeVErr,
            });
            const remAfterErrMs = visWallBudgetMs - (Date.now() - visLoopStartMs);
            const rawVDelayMs = computeRetryDelayMs(visualRetryPolicy, vAttempt, Infinity);
            if (
              vAttempt >= visualRetryPolicy.max_attempts
              || !isTransientLlmError(vErr)
              || remAfterErrMs <= 0
              || rawVDelayMs >= remAfterErrMs
            ) {
              visRes = {
                text: JSON.stringify({ verdict: 'UNKNOWN', reason: `Visual judge call failed: ${safeVErr}` }),
                usage_complete: false,
              };
              break;
            }
            const vDelayMs = computeRetryDelayMs(visualRetryPolicy, vAttempt, remAfterErrMs);
            if (vDelayMs > 0) {
              const bStartMs = Date.now();
              await new Promise(r => setTimeout(r, vDelayMs));
              visRetryBackoffMs += Math.max(0, Date.now() - bStartMs);
            }
          }
        }
        let vObj = { verdict: 'UNKNOWN', reason: String(visRes.text || '').slice(0, 400) };
        try {
          const m = String(visRes.text || '').match(/\{[\s\S]*\}/);
          if (m) {
            const p = JSON.parse(m[0]);
            vObj = { verdict: String(p.verdict || 'UNKNOWN').toUpperCase(), reason: String(p.reason || '') };
          }
        } catch {
          // keep UNKNOWN fallback
        }
        const aggVis = aggregateVisualAttempts(visAttemptLogs);
        const vCost = {
          total_tokens: aggVis.total_tokens,
          observed_total_tokens: aggVis.observed_total_tokens,
          input_tokens: aggVis.input_tokens,
          output_tokens: aggVis.output_tokens,
          observed_input_tokens: aggVis.observed_input_tokens,
          observed_output_tokens: aggVis.observed_output_tokens,
          provider_cost_usd: aggVis.provider_cost_usd,
          observed_provider_cost_usd: aggVis.observed_provider_cost_usd,
          provider_cost_complete: aggVis.provider_cost_complete,
          usage_complete: aggVis.usage_complete,
          latency_ms: Number((aggVis.latency_ms + visRetryBackoffMs).toFixed(3)),
          retry_backoff_ms: visRetryBackoffMs,
          n_attempts: aggVis.n_attempts,
          attempts: aggVis.attempts,
        };
        const recArgs = [
          'record-visual',
          `--judge-json=${judgeOutDir}/JUDGE_RESULT.json`,
          `--verdict=${['PASS', 'NEEDS_REVISION', 'UNKNOWN'].includes(vObj.verdict) ? vObj.verdict : 'UNKNOWN'}`,
          `--reason=${vObj.reason.slice(0, 800)}`,
          `--replay-id=${String(jRes.replay_id)}`,
          `--evidence-sha256=${String(jRes.evidence_bundle_sha256)}`,
          `--cost-json=${JSON.stringify(vCost)}`,
        ];
        if (offline || mechanismOnly) recArgs.push('--simulated-test');
        jRes = runComputeCli(computeCfg, recArgs);
      }
      const { blind_sheet_b64: _dropB64, wire_chunks: _dropChunks, ...jResClean } = jRes;
      judgeResults.push(jResClean);
      pairJudgeOutDirs[grp] = judgeOutDir;
    }
    nEvaluatedPairs += 1;
    if (
      allowEarlyStop
      && idx < expandedCases.length - 1
      && pairJudgeOutDirs.A
      && pairJudgeOutDirs.B
    ) {
      const regRes = runComputeCli(computeCfg, [
        'check-pair-regression',
        '--judge-a', `${pairJudgeOutDirs.A}/JUDGE_RESULT.json`,
        '--judge-b', `${pairJudgeOutDirs.B}/JUDGE_RESULT.json`,
        '--plan-case-json', JSON.stringify(planCase),
      ]);
      if (regRes && regRes.is_regression === true) {
        earlyStoppedOnRegression = true;
        break;
      }
    }
  }

  // Clear any stale EVAL_OUTAGE_ABORT.json when reusing an eval root (e.g., pilot re-run succeeding).
  if (!requireFreshEvalRoot) {
    const staleAbortPath = `${evalRootPath}/EVAL_OUTAGE_ABORT.json`;
    if (computeCfg.ssh_host) {
      runSsh(computeCfg.ssh_host, `rm -f -- ${shQuote(staleAbortPath)}`);
    } else {
      rmSync(staleAbortPath, { force: true });
    }
  }

  let evalSummary = null;
  if (writeEvalSummary) {
    evalSummary = {
      schema: 'trajectory.research_eval_snapshot_summary.v1',
      mode: 'eval-snapshot',
      offline: Boolean(offline),
      mechanism_only: Boolean(offline || mechanismOnly),
      scope: normScope,
      eval_id: String(evalId),
      pair_key: pairKey ? String(pairKey) : null,
      snapshot_id: String(snapshotInfo.snapshot_id),
      experiment_id: String(experimentId),
      protocol_digest: String(protocolDigest || ''),
      snapshot_meta: {
        freeze_dir: snapshotInfo.freeze_dir,
        w0_tree_sha256: snapshotInfo.w0_tree_sha256,
        w1_tree_sha256: snapshotInfo.w1_tree_sha256,
        a1_tree_sha256: snapshotInfo.a1_tree_sha256,
        has_w1_diff: snapshotInfo.has_w1_diff,
        a1_files: snapshotInfo.a1_files,
        delivered_workbench_files: snapshotInfo.delivered_workbench_files,
      },
      solve_budget: solveBudget,
      solve_visual_check: normSolveVisualCheck,
      early_stop_on_regression: allowEarlyStop,
      early_stopped_on_regression: earlyStoppedOnRegression,
      n_evaluated_pairs: nEvaluatedPairs,
      arm_b_ext_card: armBExtCardMeta,
      research_cost: researchCost || null,
      session_costs: sessionCosts,
      judge_results: judgeResults,
    };
    const sumPayload = JSON.stringify(evalSummary, null, 2) + '\n';
    if (computeCfg.ssh_host) {
      runSsh(computeCfg.ssh_host, `cat > ${shQuote(summaryPath)}`, { input: sumPayload });
    } else {
      writeFileSync(summaryPath, sumPayload, 'utf8');
    }
  }

  let report = null;
  if (runReport) {
    const repArgs = [
      'report',
      '--root', labRoot,
      '--pair-plan', pairPlanPath,
      '--eval-root', evalRootPath,
      '--snapshot-json', String(snapshotInfo.snapshot_json),
      '--scope', normScope,
    ];
    if (writeEvalSummary) {
      repArgs.push('--summary-json', summaryPath);
    }
    report = runComputeCli(computeCfg, repArgs);
  }

  let feedbackOut = null;
  const isLoopFeedbackScope = (
    normScope === 'dev_handoff'
    || normScope === 'same_clip_handoff_check'
    || normScope === 'blind_val_loop'
  );
  // P0-D isolation lock: unseen_video_transfer and sealed_formal MUST NEVER emit handoff feedback!
  if (isLoopFeedbackScope && emitFeedback && writeEvalSummary && report) {
    const fbReq = {
      lab_root: labRoot,
      eval_dir: evalRootPath,
      eval_id: String(evalId),
      pair_key: pairKey ? String(pairKey) : null,
      snapshot_id: String(snapshotInfo.snapshot_id),
      scope: normScope,
      pair_report: report,
      snapshot_meta: evalSummary.snapshot_meta,
      session_transcripts: computeCfg.ssh_host ? {} : sessionTranscripts,
      offline: Boolean(offline),
      emit: true,
    };
    feedbackOut = runComputeCli(computeCfg, ['loop-feedback'], fbReq);
  }

  return {
    eval_summary: evalSummary,
    pair_plan: pairPlan,
    session_costs: sessionCosts,
    judge_results: judgeResults,
    session_transcripts: sessionTranscripts,
    report,
    feedback: feedbackOut,
  };
}
