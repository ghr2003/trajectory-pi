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
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  aggregateVisualAttempts,
  canonicalCellId,
  canonicalCellSlug,
  expandPlannedCaseSpecs,
} from './research_eval_identity.mjs';

export const EVAL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
export const VALID_PAIR_REPORT_SCOPES = Object.freeze([
  'dev_handoff',
  'same_clip_handoff_check',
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
      if (roleSet.has('dev') || !roleSet.has('sealed')) {
        throw new Error(
          `Scope '${s}' requires sealed-only allowedRoles (got ${JSON.stringify([...roleSet])})`,
        );
      }
    } else if (!roleSet.has('dev')) {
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

  // V5.1: Render compact bounded opening ctx.ext card ONCE for Arm B when frozen A1 ships Python modules (Arm A untouched!)
  let armBExtCardText = '';
  let armBExtCardMeta = null;
  const a1Raw = snapshotInfo.a1_files;
  const a1List = Array.isArray(a1Raw)
    ? a1Raw
    : (a1Raw && typeof a1Raw === 'object' ? Object.keys(a1Raw) : null);
  const hasA1Py = a1List !== null
    ? a1List.some(f => typeof f === 'string' && f.endsWith('.py') && !f.includes('/') && !f.startsWith('_') && f !== 'build_prior.py')
    : Boolean(snapshotInfo.frozen_a1_dir);
  if (hasA1Py && snapshotInfo.frozen_a1_dir) {
    const maxCardBytes = 4096;
    const cardArgs = [
      'render-ext-card',
      '--bundle-dir', String(snapshotInfo.frozen_a1_dir),
      '--max-bytes', String(maxCardBytes),
    ];
    if (snapshotInfo.frozen_w1_dir) {
      cardArgs.push('--workbench-root', String(snapshotInfo.frozen_w1_dir));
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

  for (let idx = 0; idx < expandedCases.length; idx += 1) {
    const planCase = expandedCases[idx];
    const cid = String(planCase.case_id);
    const seed = Number(planCase.seed);
    const attempt = 1;
    const order = idx % 2 === 0 ? ['A', 'B'] : ['B', 'A'];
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
          ? `rm -rf -- ${shQuote(sRoot)} && mkdir -p -- ${shQuote(scratchDir)} && cp -a -- ${shQuote(String(snapshotInfo.frozen_a1_dir))} ${shQuote(deskDir)} && chmod -R u+w -- ${shQuote(deskDir)}`
          : `rm -rf -- ${shQuote(sRoot)} && mkdir -p -- ${shQuote(deskDir)} ${shQuote(scratchDir)}`;
        runSsh(computeCfg.ssh_host, setupCmd);
      } else {
        rmSync(sRoot, { recursive: true, force: true });
        mkdirSync(scratchDir, { recursive: true });
        if (grp === 'B' && snapshotInfo.frozen_a1_dir && existsSync(String(snapshotInfo.frozen_a1_dir))) {
          copyDirCleanLocal(String(snapshotInfo.frozen_a1_dir), deskDir);
        } else {
          mkdirSync(deskDir, { recursive: true });
        }
      }

      const solveOpenLines = [
        `Assigned case: ${cid}.`,
        `Budget: max_turns=${solveBudget.max_turns}, max_candidates=${solveBudget.max_candidates}, max_controlled_steps=${solveBudget.max_controlled_steps}.`,
        `Inspect \`lab.open(${JSON.stringify(cid)})\` and \`files.list('desk')\`, fork \`ctx = lab.fork(${JSON.stringify(cid)})\`, repair the draft controls over the full window, verify with \`ctx.eval_native\`, and call \`lab.submit(best_cand)\` before stopping.`,
      ];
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
      try {
        sOut = await runMultiTurnSession({
          sessionId: sid,
          experimentId,
          mode: 'solve',
          systemPrompt: solverSystemPrompt,
          openingPrompt: solveOpen,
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
            scratch_dir: scratchDir,
            history_dir: effectiveHistoryDir,
            source_dir: srcDir,
            require_landlock: requireLandlock,
          },
          transcriptPath: txPath,
          progressPath: progPath,
          pauseOnIncompleteUsage: effectivePauseIncomplete,
          llmFn,
          llmConfig,
        });
      } catch (armErr) {
        const fallbackCost = armErr?.cost && typeof armErr.cost === 'object'
          ? { ...armErr.cost }
          : {
              model_calls: 0,
              total_tokens: null,
              input_tokens: null,
              output_tokens: null,
              usage_complete: false,
              wall_s: 0,
              cpu_s: null,
              cpu_complete: false,
              controlled_candidates: 0,
              controlled_steps: 0,
              materialize_steps: 0,
              images_delivered: 0,
              source_calls: 0,
            };
        sOut = {
          session_id: sid,
          submission: null,
          stop_reason: String(armErr?.stop_reason || 'infra_error'),
          error: String(armErr?.message || armErr).slice(0, 500),
          cost: fallbackCost,
        };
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
        for (let vAttempt = 1; vAttempt <= 2; vAttempt += 1) {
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
              system_prompt: BLIND_VISUAL_SYSTEM_PROMPT,
              user_text: `Review anonymized multi-chunk candidate evidence (${wireChunks.length} chunk(s): ${chunkDesc}) for window=${JSON.stringify(jRes.window_duration_s)}s.`,
              images: wireChunks.map(ch => ({ mimeType: ch.mimeType || 'image/jpeg', data: ch.data })),
              max_tokens: 1024,
              timeout_ms: 180000,
            });
            visAttemptLogs.push({
              attempt: vAttempt,
              ok: true,
              total_tokens: visRes.usage_complete ? visRes.usage?.totalTokens ?? null : null,
              input_tokens: visRes.usage?.input ?? null,
              output_tokens: visRes.usage?.output ?? null,
              usage_complete: Boolean(visRes.usage_complete),
              latency_ms: visRes.latency_ms ?? Math.max(0, Date.now() - vStartMs),
            });
            break;
          } catch (vErr) {
            const errLatMs = Math.max(0, Date.now() - vStartMs);
            const errUsage = vErr && typeof vErr === 'object' && vErr.usage && typeof vErr.usage === 'object' ? vErr.usage : null;
            const errTotal = errUsage && errUsage.totalTokens !== undefined && errUsage.totalTokens !== null && Number.isFinite(Number(errUsage.totalTokens))
              ? Number(errUsage.totalTokens)
              : null;
            const errIn = errUsage && errUsage.input !== undefined && errUsage.input !== null && Number.isFinite(Number(errUsage.input))
              ? Number(errUsage.input)
              : null;
            const errOut = errUsage && errUsage.output !== undefined && errUsage.output !== null && Number.isFinite(Number(errUsage.output))
              ? Number(errUsage.output)
              : null;
            visAttemptLogs.push({
              attempt: vAttempt,
              ok: false,
              total_tokens: errTotal,
              input_tokens: errIn,
              output_tokens: errOut,
              usage_complete: false,
              latency_ms: errLatMs,
              error: String(vErr?.message || vErr).slice(0, 200),
            });
            if (vAttempt >= 2 || !isTransientLlmError(vErr)) {
              visRes = {
                text: JSON.stringify({ verdict: 'UNKNOWN', reason: `Visual judge call failed: ${String(vErr?.message || vErr).slice(0, 200)}` }),
                usage_complete: false,
              };
              break;
            }
            await new Promise(r => setTimeout(r, 1500));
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
          usage_complete: aggVis.usage_complete,
          latency_ms: aggVis.latency_ms,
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
  const isDevFeedbackScope = normScope === 'dev_handoff' || normScope === 'same_clip_handoff_check';
  // P0-D isolation lock: unseen_video_transfer and sealed_formal MUST NEVER emit handoff feedback!
  if (isDevFeedbackScope && emitFeedback && writeEvalSummary && report) {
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
