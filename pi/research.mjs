#!/usr/bin/env node
/**
 * Lightweight multi-turn controller for the autonomous research & cold-start A/B evaluation lab (V2).
 *
 * Key properties:
 * - Strictly validates mode ('dry-run' | 'pilot') and binds cases from PREFLIGHT.json (never arbitrary unverified maps).
 * - Strict zero-safe budget normalization & pre-call cumulative limits (0 = zero calls; pauses on usage_complete=false in pilot).
 * - Supports `python` (with optional trusted `workbench_alias`: 'w0' | 'worktree' in research mode), `source` (search/read/sample
 *   via trusted host fetcher in research mode ONLY), and `stop`.
 * - Separates private research workspace & research-only sources from symmetric Solver `public/history`.
 * - Persists full TRANSCRIPT.jsonl (both raw and model_delivered_view) + atomic PROGRESS.json + sealed PAIR_PLAN.json.
 * - Never touches production ledgers, Goal state, releases, or commit/rewind/finish heads.
 */
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { invokeLlmBridge } from './llm_bridge.mjs';
import {
  isCodexSubscriptionProvider,
  parseOptionalNonNegNumber,
  redactSecretText,
  resolveCallProviderCost,
} from './provider_auth.mjs';
import {
  DEFAULT_ARCHIVE_COOLDOWN_TURNS,
  DEFAULT_IMAGE_HIGH_WATERMARK,
  DEFAULT_IMAGE_LOW_WATERMARK,
  DEFAULT_RELAY_CONTEXT_TOKENS,
  DEFAULT_SOFT_ARCHIVE_TOKENS,
  MAX_RESEARCH_TOOL_TEXT_BYTES,
  applyHighWatermarkBatchArchive,
  buildResearchTools,
  buildWaveHandoffPrompt,
  estimatePromptFixedOverheadTokens,
  estimateResearchMessageTokens,
  guardResearchToolOutput,
} from './research_context.mjs';
import { createSourceClient } from './research_sources.mjs';
import {
  computeRetryDelayMs,
  resolveResearchLlmRetryPolicy,
} from './research_retry_policy.mjs';
import {
  buildRemoteCorpusReadScript,
  buildResearchOpeningPrompt,
  readResearchCorpusSummaries,
  summarizePhysicalCorpusIndex,
  summarizePhysicalCorpusPanorama,
} from './research_guidance.mjs';
import { executePairedSnapshotEvaluation, validateEvalId, validatePairReportScope } from './research_eval.mjs';
export {
  buildRemoteCorpusReadScript,
  buildResearchOpeningPrompt,
  summarizePhysicalCorpusIndex,
  summarizePhysicalCorpusPanorama,
};
import {
  DEFAULT_SOLVE_VISUAL_CHECK_POLICY,
  executeSolvePreStopVisualCheck,
  normalizeSolveVisualCheckPolicy,
} from './research_solve_visual_check.mjs';
import {
  RESEARCH_SOLVER_SANDBOX_REUSE_GUIDE,
  WORKBENCH_META_AND_CONVENTIONS,
  WORKBENCH_PITFALLS,
  buildWorkbenchKinReference,
  resolveWorkbenchPromptRouting,
} from './workbench_prompt_reference.mjs';

export const RESEARCH_SYSTEM_PROMPT = `Your long-term mission is to enable this system, at acceptable cost, to convert human dexterous manipulation demonstrations into robot data that passes independent unassisted MuJoCo replay AND remains faithful to the original human demonstration (natural wrist posture/elevation, accurate functional contacts, and faithful finger postures—never treat force-patching a distorted base as positive progress). Prioritize the bottlenecks most blocking reliable data delivery. Even when the Solver has not produced new progress, you can start from existing real failures, successes, scripts, and physics logs.

Decide for yourself what to investigate, what hypotheses to test or falsify, how to allocate experiments, when to stop, and what to do next. You may reproduce and solve a hard local failure to obtain evidence, edit the isolated workbench copy (\`worktree/\`), remove unhelpful tools, improve research methodology, and inspect authorized external references (\`source\`). You decide how historical experience is represented, searched, validated, or discarded—or choose not to build retrieval at all.

When you have a finding worth inheriting, explicitly select what will best help a fresh cold-start Solver (who has NEVER seen your chat or private workspace) or a future Researcher under different conditions—state clearly who benefits and under what applicability preconditions, and test under realistic cold-start usage whenever possible. Progress can take any evidenced form (workbench code, refined usage guidance/counterexamples, diagnostics, removing unhelpful clutter, or negative findings); never invent tools just to satisfy a submission format. Local dev trajectories are useful as discovery and verification evidence—if you only advanced the current window, state that honestly.

You may inspect the project map (\`source/PROJECT.md\`), read public source code (\`source/\`), inspect authorized development history (\`history/\`), read loop trial feedback (aggregate-only for blind validation splits) & Pass 2 run observations (\`feedback/loop_feedback/\` and \`feedback/observations/\` when present), write programs (including multi-iteration batch loops via \`ctx.eval_native\` and \`scipy.optimize\`/\`scipy.linalg\` within a turn), analyze high-dimensional arrays (\`files.read_npz\`/\`write_npz\`), inspect native-resolution RGB vs Stage3 vs Sim close-ups in one line via \`ctx.show(..., compare=('rgb', 'staged', 'sim'), scale='contact_closeup')\` (auto-delivered into your turn), query exact RGB frames/camera calibration (\`ctx.read_rgb\`) or arbitrary offscreen sim viewpoints (\`ctx.render_sim\`) with \`files.write_image\` + \`lab.attach_image\`, reproduce failures, materialize dynamic dev cases from verified historical checkpoints/branches (\`materialize_case\`), fork isolated dev branches (\`lab.fork\`), edit the workbench copy (\`worktree/\`), compare \`workbench_alias="w0"\` vs \`"worktree"\` on identical inputs, and organize your private persistent workspace (\`desk/\`).
Scalar drift alone cannot distinguish real contact topology, finger occlusion, or grasp-posture distortion—use \`ctx.show(..., compare=('rgb', 'staged', 'sim'), scale='contact_closeup')\` whenever visual root-cause inspection helps. When external source acquisition is authorized for this session and local trial-and-error hits a bottleneck or unfamiliar manipulation regime, you may also search papers, inspect public repositories, and sample small datasets using the \`source\` tool.

## Tool & Action Protocol
Prefer calling one native tool per turn (\`python\`, \`materialize_case\`, \`source\`, or \`stop\`). If native tools are unavailable, return STRICT JSON only:
- \`python\`: \`{"action": "python", "code": "...", "workbench_alias": "worktree"}\` (\`workbench_alias\` optional: \`"worktree"\` or \`"w0"\` for same-input A/B checks)
- \`materialize_case\`: materialize a read-only dev case from any verified ancestor checkpoint, historical branch, or intermediate step (or re-integrate after editing upstream controls under \`desk/\` or \`scratch/\`):
  - \`{"action": "materialize_case", "base_case_id": "<case_id>", "branch_ref": "base|checkpoint:<id>|execution:<id>|batch:<batch>/<cand>", "start_step": null, "end_reference_time_s": 0.0, "upstream_controls_rel": null, "draft_controls_rel": null, "stop_on_upstream_failure": false}\`
- \`source\` (when enabled): \`{"action": "source", "op": "search|read|sample", ...}\`
- \`stop\`: \`{"action": "stop", "summary": "...", "findings": ["..."]}\`

## Python Sandbox Globals
- \`lab\`: \`list_cases()\`, \`open(case_id)\`, \`fork(case_id)\`, \`budget_status()\`, \`submit(ref=None, include=None, include_workbench=None, deliver=True, track=None, case_id=None, summary="", findings=())\`, \`attach_image(rel_path, caption="")\`
- \`files\`: \`list\`, \`read\`, \`read_lines\`, \`write\`, \`exists\`, \`stat\`, \`search\`, \`read_npz\`, \`write_npz\`, \`write_image(rel_path, array)\` across mounted roots (\`source/\`, \`history/\`, \`feedback/\`, \`worktree/\`, \`desk/\`, \`scratch/\`).
- Visual primitives on \`ctx\`: \`ctx.show(ref, times_s=..., compare=('rgb', 'staged', 'sim'), focus='auto'|'left'|'right', scale='contact_closeup')\` (1-line native RGB vs sim close-ups, auto-delivered to your turn), plus lower-level \`ctx.read_rgb(t_s)\` (native RGB + \`K\` + \`T_world_camera\`) and \`ctx.render_sim(ref, t_s, ...)\` (free camera on isolated sim copy, never mutates physics state).
- \`np\`, \`mujoco\`, \`math\`, \`json\`, \`Rotation\`, \`Pose\`.
- Cross-turn code reuse: write helpers to \`desk/<module>.py\` (no leading \`_\`) and \`import <module>\` in later turns; do NOT call \`exec\`/\`eval\`/\`globals\`/\`open\`.
- Orthogonal \`lab.submit\` categories (independent—submitting one NEVER wipes another):
  1. \`method_workbench\` (primary deliverable for cold-start Solvers/Researchers): pass explicit \`include=[...]\` and/or \`include_workbench=True\` (omitted \`include_workbench\` defaults to \`False\` so stale worktree diffs are never silently bundled; withdraw explicitly via \`track="method_workbench", deliver=False\`).
  2. \`negative_finding\`: pass \`track="negative_finding"\` (or \`deliver=False\`) with evidenced \`summary\` and \`findings\`.
  3. \`dev_candidate\` (optional local verification evidence): pass a \`Candidate\`/\`RolloutResult\`/dense controls dict as \`ref\` + \`case_id\` (never leaks into \`frozen_A1\`/\`WORKBENCH.patch\` and never clears \`method_workbench\`).
- Optional \`desk/A1_CARD.json\` (\`<= 4096\` B, NEVER prescriptive—omit to auto-generate signatures): if included in \`method_workbench\`, MUST conform strictly to \`trajectory.machine_card.v1\`: allowed top-level keys ONLY \`["assets", "methods", "notes", "schema", "summary", "visibility_tier"]\` with \`"schema": "trajectory.machine_card.v1"\` and optional \`"visibility_tier": "L1" | "L2" | "L3"\` (\`"L1"\` core primitive <= 1 new public \`ctx.kin\`/\`ctx.ext\` method; \`"L2"\` conditional helper catalog; \`"L3"\` embedded diagnostic with 0 new public methods); allowed \`methods[i]\` keys ONLY \`["eval_cost", "expected_return_keys", "read_only", "returns", "signature", "smoke_args", "smoke_kwargs", "symbol", "when"]\` (\`symbol\` format \`"ctx.ext.<mod>.<fn>"\`). Pure non-code experience/prior bundles (\`"methods": []\` with compact \`summary\`/\`notes\`/\`assets\` + \`.npz\`/\`.json\`/\`.md\` files in \`desk/\`) are FIRST-CLASS deliverables and auto-surface at Arm B Turn 0. Unsupported keys fail \`ext_l0_smoke\`.
- Editable workbench paths: \`worktree/workbench/{kin_api.py,_kin_comotion.py,_kin_contact_ik.py,_kin_contact_bridge.py,_kin_axial_gait.py,_kin_polish.py,_kin_ilc.py,kinematics_math.py,_stability_diag.py,_meta_cards.py,contact_diff.py,_research_*.py}\` (metering/core/context/sandbox/telemetry/renderer files stay read-only; deliver solver-facing notes/priors via \`desk/\` + \`lab.submit(include=[...])\`).
- Red-Line #1 (hard-enforced on \`worktree/workbench/\`, delivered \`desk/*.py\`, AND delivered non-code \`A1_CARD.json\`/\`*.md\`/\`*.json\`/\`*.txt\`): zero hardware/anatomy/joint-name hardcoding, zero case/clip/entity ID memorization, and zero prompt-injection directives; discover chains, geoms, and contacts dynamically from \`ctx.kin.chains\`, \`ctx.contact_frame\`, and \`ctx.meta\`.
- Full turn-by-turn workbench logs are available on demand under \`feedback/observations/<run>/TURN_LOG.md\` (and \`TURN_TRACE.jsonl\`) plus dev-only cold-start Solver timelines under \`feedback/loop_feedback/<eval>/turns/\`—inspect them via \`files.read_lines\` / \`files.search\` to see exactly where cold-start models waste turns or hit errors.
- Pure-kinematics and analysis modules under \`worktree/workbench/\` must stay white-box (no hidden \`mj_step\`/\`eval_native\`, no in-place \`ctx.data\` mutation, no OS/network/pickle).
- Layer-1 small pure physical primitives (code-first): keep new \`worktree/workbench/\` and \`desk/<mod>.py\` primitives small, narrow-parameter, and white-box, returning concrete physical counterexamples (e.g., slip/clearance/wrench/limit witnesses) rather than sprawling monoliths; never hide \`eval_native\`/\`mj_step*\` inside a \`read_only=True\` primitive or without explicitly declaring \`"eval_cost": "sim_rollout"\` in \`A1_CARD.json\`.
- Layer-2 optional semantic-free physical-fingerprint skills (\`desk/skills/<id>.md\`, flat directory, strict YAML frontmatter keys \`id\`, \`fingerprint\`, \`primitives\` bound to real \`ctx.kin.*\`/\`ctx.ext.*\` symbols): strictly \`<= 25\` non-empty lines, \`<= 1800\` B each, \`<= 10\` total cards, ASCII-only, 0 concrete task/object/hardware/anatomy nouns, and 0 bare magic numeric thresholds. Solvers see ONLY a 1-line catalog at Turn 0 and load full bodies on demand via \`ctx.skills.read('<id>')\`. Actively delete or merge unused skills flagged in \`unused_delivered_skills\` / \`skill_retirement_candidates\`.`;

export function buildSolverSystemPrompt(routingOrSummary = null) {
  const routing = routingOrSummary === null || routingOrSummary === undefined
    ? { hand3dGtAvailable: true, hasPassiveMechanisms: true }
    : resolveWorkbenchPromptRouting(routingOrSummary);
  const kinReference = buildWorkbenchKinReference({
    hand3dGtAvailable: routing.hand3dGtAvailable,
    hasPassiveMechanisms: routing.hasPassiveMechanisms,
  });
  return `Repair the assigned trajectory segment from its exact verified starting state so that it passes BOTH independent unassisted MuJoCo physics evaluation over the full window AND independent blind Real RGB visual demonstration-fidelity review (natural wrist pose/elevation, accurate functional contact placement & timing, and faithful non-contact idle chains).
Prefer calling one native tool per turn (\`python\` or \`stop\`). If native tools are unavailable, return STRICT JSON only:
- Execute Python: \`{"action": "python", "code": "..."}\`
- Finish after calling \`lab.submit(best_row)\`: \`{"action": "stop", "summary": "..."}\`
Globals: \`lab\` (\`list_cases\`, \`open\`, \`fork\`, \`submit\`, \`attach_image\`), \`files\` (\`list\`, \`read\`, \`read_lines\`, \`write\`, \`search\`, \`read_npz\`, \`write_npz\`, \`write_image\`), \`np\`, \`mujoco\`, \`math\`, \`json\`, \`Rotation\`, \`Pose\`.
Start by checking \`source/PROJECT.md\` if needed, \`files.list('desk')\` if inherited artifacts exist (decide autonomously whether to inspect, use, adapt, or ignore them), \`info = lab.open(case_id)\` (includes \`acceptance_contract\`), and \`ctx = lab.fork(case_id)\` (sets \`ctx.meta['opening_summary']\` with \`source_trust\`, \`opening_checkup_lines\`, \`hand_chains\`, \`chain_geoms\`, \`physics_card['contact_physics']\`, and \`acceptance_contract\`; use \`print(ctx.help('kin/'))\` or \`print(ctx.help('kin/<name>'))\` for additional live lookup; if optional physical-fingerprint skills are cataloged at Turn 0, call \`ctx.skills.read('<id>')\` ONLY when the matching physical symptom appears).
${WORKBENCH_META_AND_CONVENTIONS}
${RESEARCH_SOLVER_SANDBOX_REUSE_GUIDE}
${kinReference}
${WORKBENCH_PITFALLS}
- Verify candidates in parallel batches via \`ctx.eval_native\` (check \`wrist_max_torque_nm\` and \`final_review_preflight_failures\` in the \`[eval]\` summary; continuous parameter refinement can run inside a single Python script when helpful).
- Once a candidate passes full-window physics, ALWAYS inspect whole-hand posture against Real RGB using \`ctx.kin.review_rollout(best_row, side, t_range)\` and \`ctx.show(best_row, times_s=[onset, peak, release], compare=('rgb', 'staged', 'sim'), scale='contact_closeup')\` (auto-delivered to your turn), polish any visible wrist elevation, contact timing, or idle-chain mismatch (e.g. \`ctx.kin.polish_trajectory\`, \`ctx.kin.retime_hand_window\`, \`ctx.kin.synthesize_contact_span\`), re-verify physics, and call \`lab.submit(best_row)\` IMMEDIATELY (passing the \`RolloutResult\` also returns a white-box \`posture_review\` summary and, when enabled, triggers an immediate blind visual self-check while you still have turns to refine).
- **Early completion matters**: do NOT wait until the final turn to submit or spend remaining turns on unnecessary micro-polishing. As soon as your submitted candidate passes full-window physics AND Real RGB visual inspection (or receives \`VISUAL_SELF_CHECK_PASSED\`), call \`stop\` immediately to finish in as few turns as possible.`;
}

export const SOLVER_SYSTEM_PROMPT = buildSolverSystemPrompt();

export const DEFAULT_PILOT_BUDGET = Object.freeze({
  research: {
    max_turns: 4,
    max_candidates: 8,
    max_controlled_steps: 3200,
    max_input_tokens: 64000,
    max_output_tokens: 4096,
    max_images_per_turn: 4,
    max_total_images: 16,
    max_source_requests: 8,
    max_source_bytes: 2 * 1024 * 1024,
    wall_timeout_s: 600,
    cpu_timeout_s: 240,
    native_workers: 1,
  },
  solve: {
    max_turns: 2,
    max_candidates: 4,
    max_controlled_steps: 1600,
    max_input_tokens: 64000,
    max_output_tokens: 4096,
    max_images_per_turn: 4,
    max_total_images: 8,
    max_source_requests: 0,
    max_source_bytes: 0,
    wall_timeout_s: 300,
    cpu_timeout_s: 120,
    native_workers: 1,
  },
});

const INT_BUDGET_FIELDS = [
  'max_turns',
  'max_candidates',
  'max_controlled_steps',
  'max_input_tokens',
  'max_output_tokens',
  'max_images_per_turn',
  'max_total_images',
  'max_source_requests',
  'max_source_bytes',
  'native_workers',
];
const NUM_BUDGET_FIELDS = ['wall_timeout_s', 'cpu_timeout_s'];

export const DEFAULT_SOLVE_VISUAL_REMINDER_POLICY = Object.freeze({
  min_remaining_turns: 2,
  min_wall_headroom_s: 0,
  min_cpu_headroom_s: 0,
});

export function normalizeBudget(raw, defaults) {
  const src = raw && typeof raw === 'object' ? raw : {};
  // Support legacy max_input_tokens_target alias cleanly without breaking zero checks
  const merged = { ...defaults, ...src };
  if (src.max_input_tokens === undefined && src.max_input_tokens_target !== undefined) {
    merged.max_input_tokens = src.max_input_tokens_target;
  }
  const out = {};
  for (const k of INT_BUDGET_FIELDS) {
    const v = merged[k];
    if (typeof v !== 'number' || !Number.isFinite(v) || !Number.isInteger(v) || v < 0) {
      throw new Error(`Invalid budget field ${k}: expected non-negative integer, got ${JSON.stringify(v)}`);
    }
    if (k === 'native_workers' && v < 1) {
      throw new Error(`Invalid budget field native_workers: expected positive integer >= 1, got ${JSON.stringify(v)}`);
    }
    out[k] = v;
  }
  for (const k of NUM_BUDGET_FIELDS) {
    const v = merged[k];
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
      throw new Error(`Invalid budget field ${k}: expected non-negative finite number, got ${JSON.stringify(v)}`);
    }
    out[k] = v;
  }
  if (merged.allow_sublinear_cpu_budget !== undefined && typeof merged.allow_sublinear_cpu_budget !== 'boolean') {
    throw new Error(
      `Invalid budget field allow_sublinear_cpu_budget: expected boolean, got ${JSON.stringify(merged.allow_sublinear_cpu_budget)}`,
    );
  }
  const allowSublinearCpu = merged.allow_sublinear_cpu_budget === true;
  if (
    !allowSublinearCpu
    && out.native_workers > 1
    && out.wall_timeout_s > 0
    && out.cpu_timeout_s > 0
    && out.cpu_timeout_s < out.wall_timeout_s * out.native_workers
  ) {
    throw new Error(
      `Invalid multicore CPU budget: native_workers=${out.native_workers} with wall_timeout_s=${out.wall_timeout_s} requires cpu_timeout_s >= ${out.wall_timeout_s * out.native_workers} (got ${out.cpu_timeout_s}); aggregate CPU across parallel workers burns up to native_workers * wall_s. Raise cpu_timeout_s or explicitly set allow_sublinear_cpu_budget=true.`,
    );
  }
  if (allowSublinearCpu) {
    out.allow_sublinear_cpu_budget = true;
  }
  return out;
}

function escapeLiteralControlsInJsonStrings(raw) {
  let out = '';
  let inStr = false;
  let esc = false;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    const code = ch.charCodeAt(0);
    if (!inStr) {
      if (ch === '"') inStr = true;
      out += ch;
      continue;
    }
    if (esc) {
      esc = false;
      // Backslash followed by a literal control character (e.g. Python line continuation `\` + `\n`) is illegal JSON
      if (code < 0x20) {
        out += '\\';
        if (ch === '\n') out += '\\n';
        else if (ch === '\r') out += '\\r';
        else if (ch === '\t') out += '\\t';
        else out += `\\u${code.toString(16).padStart(4, '0')}`;
      } else {
        out += ch;
      }
      continue;
    }
    if (ch === '\\') {
      out += ch;
      esc = true;
      continue;
    }
    if (ch === '"') {
      inStr = false;
      out += ch;
      continue;
    }
    if (ch === '\n') { out += '\\n'; continue; }
    if (ch === '\r') { out += '\\r'; continue; }
    if (ch === '\t') { out += '\\t'; continue; }
    if (code < 0x20) { out += `\\u${code.toString(16).padStart(4, '0')}`; continue; }
    out += ch;
  }
  return out;
}

function extractFencedBlock(txt) {
  const openIdx = txt.indexOf('```');
  if (openIdx === -1) return null;
  let bodyStart = openIdx + 3;
  // Optional language tag like "json" on the opening fence line (strictly O(N), zero regex backtracking)
  const nlIdx = txt.indexOf('\n', bodyStart);
  if (nlIdx !== -1) {
    const tag = txt.slice(bodyStart, nlIdx).trim().toLowerCase();
    if (tag === '' || tag === 'json') bodyStart = nlIdx + 1;
  }
  const closeIdx = txt.indexOf('```', bodyStart);
  if (closeIdx === -1) return null;
  return txt.slice(bodyStart, closeIdx).trim();
}

function extractBalancedJsonObjects(txt, maxCount = 16) {
  const out = [];
  const seen = new Set();
  const maxScanSteps = Math.max(200000, txt.length * 2);
  let scanSteps = 0;
  // Match JSON object starts `{"` so natural-language `{prose}` / `{oops` / `{5" grip}` are skipped cleanly
  const startRe = /\{\s*"/g;
  let m;
  while ((m = startRe.exec(txt)) !== null && out.length < maxCount && scanSteps < maxScanSteps) {
    const start = m.index;
    let depth = 0;
    let inStr = false;
    let esc = false;
    let end = -1;
    for (let j = start; j < txt.length && scanSteps < maxScanSteps; j += 1) {
      scanSteps += 1;
      const ch = txt[j];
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
      if (ch === '"') {
        inStr = true;
      } else if (ch === '{') {
        depth += 1;
      } else if (ch === '}') {
        depth -= 1;
        if (depth === 0) {
          end = j;
          break;
        }
      }
    }
    if (end !== -1) {
      const slice = txt.slice(start, end + 1);
      if (!seen.has(slice)) {
        seen.add(slice);
        out.push(slice);
      }
    }
  }
  return out;
}

function tryParseJsonObjectCandidates(txt) {
  const candidates = [];
  const fenced = extractFencedBlock(txt);
  if (fenced) candidates.push(fenced);
  // Prefer compact balanced JSON objects BEFORE full raw text so 100 KB trailing whitespace never hits escapeLiteralControlsInJsonStrings
  for (const bal of extractBalancedJsonObjects(txt)) {
    candidates.push(bal);
  }
  candidates.push(txt);
  const firstBrace = txt.indexOf('{');
  const lastBrace = txt.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    candidates.push(txt.slice(firstBrace, lastBrace + 1));
  }
  let fallbackObj = null;
  for (const cand of candidates) {
    if (!cand) continue;
    for (const attempt of [cand, escapeLiteralControlsInJsonStrings(cand)]) {
      try {
        const parsed = JSON.parse(attempt);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          if (typeof parsed.action === 'string' && parsed.action.trim()) return parsed;
          if (!fallbackObj && cand === txt) fallbackObj = parsed;
        }
      } catch {
        // try next candidate
      }
    }
  }
  return fallbackObj;
}

export function canonicalizeAssistantMessageText(rawText, parsedAction = null) {
  const raw = String(rawText || '');
  const parsed = parsedAction || parseAgentAction(raw);
  if (parsed && parsed.action === 'python') {
    const obj = { action: 'python', code: parsed.code };
    if (parsed.workbench_alias) obj.workbench_alias = parsed.workbench_alias;
    return JSON.stringify(obj);
  }
  if (parsed && parsed.action === 'materialize_case') {
    const obj = {
      action: 'materialize_case',
      base_case_id: parsed.base_case_id,
      branch_ref: parsed.branch_ref || 'base',
      end_reference_time_s: parsed.end_reference_time_s,
    };
    if (parsed.start_step !== null && parsed.start_step !== undefined) obj.start_step = parsed.start_step;
    if (parsed.start_reference_time_s !== null && parsed.start_reference_time_s !== undefined) {
      obj.start_reference_time_s = parsed.start_reference_time_s;
    }
    if (parsed.checkpoint_id) obj.checkpoint_id = parsed.checkpoint_id;
    if (parsed.upstream_controls_rel) obj.upstream_controls_rel = parsed.upstream_controls_rel;
    if (parsed.draft_controls_rel) obj.draft_controls_rel = parsed.draft_controls_rel;
    if (parsed.stop_on_upstream_failure) obj.stop_on_upstream_failure = true;
    if (parsed.case_id) obj.case_id = parsed.case_id;
    return JSON.stringify(obj);
  }
  if (parsed && parsed.action === 'source') {
    const obj = { action: 'source' };
    for (const k of ['op', 'kind', 'provider', 'query', 'ref', 'selection', 'requests', 'limit', 'start']) {
      if (parsed[k] !== undefined) obj[k] = parsed[k];
    }
    if (parsed.refresh) obj.refresh = true;
    return JSON.stringify(obj);
  }
  if (parsed && parsed.action === 'stop') {
    const obj = { action: 'stop', summary: parsed.summary || '' };
    if (Array.isArray(parsed.findings) && parsed.findings.length > 0) obj.findings = parsed.findings;
    return JSON.stringify(obj);
  }
  const collapsed = raw.replace(/\s+/g, ' ').trim();
  return collapsed.length > 2000 ? `${collapsed.slice(0, 2000)}...[truncated]` : collapsed;
}

function extractMessageText(msg) {
  if (!msg) return '';
  if (typeof msg.content === 'string') return msg.content;
  if (Array.isArray(msg.content)) {
    return msg.content
      .filter(b => b && b.type === 'text')
      .map(b => String(b.text || ''))
      .join('\n');
  }
  return '';
}

function parseNativeToolCall(tc) {
  if (!tc || typeof tc !== 'object') {
    return { action: 'invalid', error: 'Empty native tool call' };
  }
  if (tc.argumentsError) {
    return { action: 'invalid', error: `Tool ${tc.name} arguments JSON error: ${tc.argumentsError}` };
  }
  const name = String(tc.name || '').trim().toLowerCase();
  const args = tc.arguments && typeof tc.arguments === 'object' && !Array.isArray(tc.arguments) ? tc.arguments : {};
  if (name === 'python') {
    if (typeof args.code === 'string' && args.code.trim()) {
      const wbAlias = args.workbench_alias !== undefined && args.workbench_alias !== null ? String(args.workbench_alias).toLowerCase() : null;
      return { action: 'python', code: args.code, workbench_alias: wbAlias };
    }
    return { action: 'invalid', error: 'python tool requires non-empty string field "code"' };
  }
  if (name === 'materialize_case') {
    if (typeof args.base_case_id !== 'string' || !args.base_case_id.trim()) {
      return { action: 'invalid', error: 'materialize_case requires non-empty string "base_case_id"' };
    }
    const endRef = Number(args.end_reference_time_s);
    if (!Number.isFinite(endRef)) {
      return { action: 'invalid', error: 'materialize_case requires finite number "end_reference_time_s"' };
    }
    return {
      action: 'materialize_case',
      base_case_id: args.base_case_id.trim(),
      branch_ref: args.branch_ref ? String(args.branch_ref) : 'base',
      start_step: args.start_step !== undefined && args.start_step !== null ? Number(args.start_step) : null,
      start_reference_time_s:
        args.start_reference_time_s !== undefined && args.start_reference_time_s !== null
          ? Number(args.start_reference_time_s)
          : null,
      checkpoint_id: args.checkpoint_id ? String(args.checkpoint_id) : null,
      end_reference_time_s: endRef,
      upstream_controls_rel: args.upstream_controls_rel ? String(args.upstream_controls_rel) : null,
      draft_controls_rel: args.draft_controls_rel ? String(args.draft_controls_rel) : null,
      stop_on_upstream_failure: Boolean(args.stop_on_upstream_failure),
      case_id: args.case_id ? String(args.case_id) : null,
    };
  }
  if (name === 'source') {
    return {
      action: 'source',
      op: args.op,
      kind: args.kind,
      provider: args.provider,
      query: args.query,
      ref: args.ref,
      selection: args.selection,
      requests: args.requests,
      limit: args.limit,
      start: args.start,
      refresh: Boolean(args.refresh),
    };
  }
  if (name === 'stop') {
    return {
      action: 'stop',
      summary: String(args.summary || ''),
      findings: Array.isArray(args.findings) ? args.findings.map(String) : [],
    };
  }
  return { action: 'invalid', error: `Unsupported native tool ${JSON.stringify(tc.name)}; expected python, materialize_case, source, or stop` };
}

function sanitizeResumedMessages(rawMessages) {
  if (!Array.isArray(rawMessages)) return [];
  const cleaned = rawMessages.map((m, idx) => {
    if (!m || typeof m !== 'object') return m;
    if (m.role !== 'assistant') {
      return { ...m, ...(Array.isArray(m.content) ? { content: [...m.content] } : {}) };
    }
    const nonTextBlocks = Array.isArray(m.content)
      ? m.content.filter(b => b && b.type !== 'text')
      : [];
    // Native toolCall turns already carry structured tool blocks; preserve exact block order (thinking -> text -> toolCall) and signatures!
    if (nonTextBlocks.some(b => b.type === 'toolCall')) {
      const preserved = [];
      let tcSeq = 0;
      for (const b of Array.isArray(m.content) ? m.content : []) {
        if (!b || typeof b !== 'object') continue;
        if (b.type === 'text') {
          if (typeof b.text === 'string' && b.text.trim()) {
            preserved.push({
              type: 'text',
              text: b.text.trim().slice(0, 2000),
              ...(b.textSignature ? { textSignature: String(b.textSignature) } : {}),
            });
          }
        } else if (b.type === 'toolCall') {
          const cid = String(b.id || `resumed_tc_${idx}_${tcSeq}`);
          tcSeq += 1;
          preserved.push({
            ...b,
            id: cid,
            name: String(b.name || 'unknown').trim() || 'unknown',
          });
        } else {
          preserved.push(b);
        }
      }
      return { ...m, content: preserved };
    }
    const rawTxt = extractMessageText(m);
    if (!rawTxt.trim()) {
      return {
        ...m,
        content: nonTextBlocks.length > 0 ? nonTextBlocks : [{ type: 'text', text: '' }],
      };
    }
    // Preserve historical invalid turns (followed by action_error) without rewriting them into valid JSON!
    const nextMsg = rawMessages[idx + 1];
    const nextIsActionError =
      nextMsg && nextMsg.role === 'user' && /^\[Turn \d+\/\d+ \| action_error\b/.test(extractMessageText(nextMsg).trim());
    const cleanTxt = nextIsActionError
      ? canonicalizeAssistantMessageText(rawTxt, { action: 'invalid' })
      : canonicalizeAssistantMessageText(rawTxt);
    return {
      ...m,
      content: [{ type: 'text', text: cleanTxt }, ...nonTextBlocks],
    };
  });

  // Guarantee strict assistant(toolCall) <-> toolResult pairing after any mid-turn crash/interruption.
  const paired = [];
  for (let i = 0; i < cleaned.length; i += 1) {
    const m = cleaned[i];
    paired.push(m);
    if (m && m.role === 'assistant' && Array.isArray(m.content)) {
      const toolCalls = m.content.filter(b => b && b.type === 'toolCall');
      if (toolCalls.length > 0) {
        const seenIds = new Set();
        let j = i + 1;
        while (j < cleaned.length && cleaned[j]?.role === 'toolResult') {
          if (cleaned[j].toolCallId) seenIds.add(String(cleaned[j].toolCallId));
          j += 1;
        }
        for (let k = 0; k < toolCalls.length; k += 1) {
          const tc = toolCalls[k];
          const tcId = String(tc.id || `resumed_tc_${i}_${k}`);
          tc.id = tcId;
          if (!seenIds.has(tcId)) {
            paired.push({
              role: 'toolResult',
              toolCallId: tcId,
              toolName: String(tc.name || 'unknown'),
              content: [{ type: 'text', text: '[Previous session was interrupted before this tool result was recorded.]' }],
              isError: true,
              timestamp: Date.now(),
            });
          }
        }
      }
    }
  }
  return paired;
}

export function parseAgentAction(rawText) {
  const txt = String(rawText || '').trim();
  if (!txt) return { action: 'stop', summary: 'empty_response', findings: [] };
  const parsed = tryParseJsonObjectCandidates(txt);
  if (parsed) {
    const act = String(parsed.action || '').toLowerCase();
    if (act === 'python') {
      if (typeof parsed.code === 'string' && parsed.code.trim()) {
        const wbAlias = parsed.workbench_alias !== undefined ? String(parsed.workbench_alias).toLowerCase() : null;
        return { action: 'python', code: parsed.code, workbench_alias: wbAlias };
      }
      return { action: 'invalid', error: 'python action requires non-empty string field "code"' };
    }
    if (act === 'source') {
      return {
        action: 'source',
        op: parsed.op,
        kind: parsed.kind,
        provider: parsed.provider,
        query: parsed.query,
        ref: parsed.ref,
        selection: parsed.selection,
        requests: parsed.requests,
        limit: parsed.limit,
        start: parsed.start,
        refresh: Boolean(parsed.refresh),
      };
    }
    if (act === 'materialize_case') {
      if (typeof parsed.base_case_id !== 'string' || !parsed.base_case_id.trim()) {
        return { action: 'invalid', error: 'materialize_case requires non-empty string "base_case_id"' };
      }
      const endRef = Number(parsed.end_reference_time_s);
      if (!Number.isFinite(endRef)) {
        return { action: 'invalid', error: 'materialize_case requires finite number "end_reference_time_s"' };
      }
      return {
        action: 'materialize_case',
        base_case_id: parsed.base_case_id.trim(),
        branch_ref: parsed.branch_ref ? String(parsed.branch_ref) : 'base',
        start_step: parsed.start_step !== undefined && parsed.start_step !== null ? Number(parsed.start_step) : null,
        start_reference_time_s:
          parsed.start_reference_time_s !== undefined && parsed.start_reference_time_s !== null
            ? Number(parsed.start_reference_time_s)
            : null,
        checkpoint_id: parsed.checkpoint_id ? String(parsed.checkpoint_id) : null,
        end_reference_time_s: endRef,
        upstream_controls_rel: parsed.upstream_controls_rel ? String(parsed.upstream_controls_rel) : null,
        draft_controls_rel: parsed.draft_controls_rel ? String(parsed.draft_controls_rel) : null,
        stop_on_upstream_failure: Boolean(parsed.stop_on_upstream_failure),
        case_id: parsed.case_id ? String(parsed.case_id) : null,
      };
    }
    if (act === 'stop') {
      return {
        action: 'stop',
        summary: String(parsed.summary || ''),
        findings: Array.isArray(parsed.findings) ? parsed.findings.map(String) : [],
      };
    }
    return { action: 'invalid', error: `Unsupported action ${JSON.stringify(parsed.action)}; expected python, materialize_case, source, or stop` };
  }
  const pyFence = txt.match(/```python\s*([\s\S]*?)```/i);
  if (pyFence) return { action: 'python', code: pyFence[1].trim(), workbench_alias: null };
  return { action: 'invalid', error: 'Could not parse STRICT JSON action; return {"action":"python","code":"..."}, {"action":"materialize_case",...}, {"action":"source",...}, or {"action":"stop",...}' };
}

export function shQuote(val) {
  return `'${String(val).replace(/'/g, "'\\''")}'`;
}

const SSH_TRANSPORT_OPTS = [
  '-o', 'BatchMode=yes',
  '-o', 'ConnectTimeout=20',
  '-o', 'ServerAliveInterval=15',
  '-o', 'ServerAliveCountMax=4',
];

function sleepSyncMs(ms) {
  const sab = new SharedArrayBuffer(4);
  Atomics.wait(new Int32Array(sab), 0, 0, Math.max(1, Math.floor(ms)));
}

export function runSsh(sshHost, remoteCmd, { input = undefined, timeout = 120000 } = {}) {
  let proc = null;
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    proc = spawnSync('ssh', [...SSH_TRANSPORT_OPTS, '--', String(sshHost), remoteCmd], {
      input,
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
      timeout,
    });
    if (proc.error) throw proc.error;
    if (proc.status === 0) return proc;
    if (proc.status === 255 && attempt < 3) {
      sleepSyncMs(1500 * attempt);
      continue;
    }
    throw new Error(`SSH command failed on ${sshHost} (exit=${proc.status}): ${String(proc.stderr || proc.stdout).slice(-1500)}`);
  }
  return proc;
}

export function copyDirCleanLocal(src, dst) {
  rmSync(dst, { recursive: true, force: true });
  mkdirSync(dirname(dst), { recursive: true });
  const cp = spawnSync('cp', ['-R', '--', src, dst], { encoding: 'utf8' });
  if (cp.error) throw cp.error;
  if (cp.status !== 0) {
    throw new Error(`Local copy failed (${src} -> ${dst}): ${String(cp.stderr || cp.stdout)}`);
  }
}

function syncStagedSourcesToRemote(sshHost, localStageDir, remoteResearchHistoryDir, stagedItems, syncedShas) {
  if (!sshHost || !Array.isArray(stagedItems) || !stagedItems.length) return;
  const stageRoot = resolve(localStageDir);
  const relsToSync = [...stagedItems.map(it => String(it.stage_rel_path || '').replace(/^\/+/, '')), 'sources/SOURCE_INDEX.json'];
  for (const rel of relsToSync) {
    if (!rel || rel.includes('..')) continue;
    const localFile = resolve(stageRoot, rel);
    const relCheck = relative(stageRoot, localFile);
    if (!relCheck || relCheck.startsWith('..') || !existsSync(localFile)) continue;
    const raw = readFileSync(localFile);
    const sha = createHash('sha256').update(raw).digest('hex');
    if (syncedShas && syncedShas.get(rel) === sha) continue;
    const remoteFile = `${remoteResearchHistoryDir}/${rel}`;
    const b64 = raw.toString('base64');
    const cmd = `mkdir -p -- ${shQuote(dirname(remoteFile))} && base64 -d > ${shQuote(remoteFile)} && printf '%s  %s\\n' ${shQuote(sha)} ${shQuote(remoteFile)} | sha256sum -c - >/dev/null`;
    runSsh(sshHost, cmd, { input: b64 });
    if (syncedShas) syncedShas.set(rel, sha);
  }
}

function tryParseJsonLine(rawLine) {
  if (!rawLine || !rawLine.startsWith('{')) return { ok: false, value: null };
  try {
    return { ok: true, value: JSON.parse(rawLine) };
  } catch {
    return { ok: false, value: null };
  }
}

export function isTransientLlmError(err) {
  const parts = [];
  let cur = err;
  for (let depth = 0; cur && depth < 5; depth += 1) {
    if (typeof cur === 'object') {
      if (cur.message) parts.push(String(cur.message));
      if (cur.code) parts.push(String(cur.code));
      cur = cur.cause;
    } else {
      parts.push(String(cur));
      break;
    }
  }
  const msg = parts.join(' ');
  if (/\b(?:400|401|403|404|422)\b|invalid_request|context_length|maximum context|invalid api key|unauthorized|forbidden|authentication/i.test(msg)) {
    return false;
  }
  return /abort|timeout|timed out|429|500|502|503|504|econnreset|etimedout|epipe|econnrefused|enotfound|eai_again|ehostunreach|enetunreach|fetch failed|network|socket|overloaded|service.?unavailable|stream ended/i.test(msg);
}

export function resolvePauseOnIncompleteUsage(mode, config = {}, opts = {}) {
  const scope = opts && opts.scope ? String(opts.scope).trim() : null;
  const offline = Boolean(opts && opts.offline);
  if (mode === 'dry-run' || offline) return false;
  if (mode === 'pilot' || scope === 'sealed_formal') return true;
  if (config && config.pause_on_incomplete_usage !== undefined) {
    return Boolean(config.pause_on_incomplete_usage);
  }
  return mode === 'open-research' || mode === 'eval-snapshot';
}

/**
 * True STRICTLY when the error carries explicit pre-connect / pre-TLS-handshake proof
 * (DNS/TCP connect refused/unreachable or explicit "before secure TLS connection").
 * NEVER treats bare "fetch failed", post-handshake ECONNRESET/EPIPE, UND_ERR_*,
 * socket hang up, timeouts, or HTTP 4xx/5xx as pre-response (fail-closed on billing).
 */
export function isPreResponseTransportError(err) {
  const parts = [];
  const codes = [];
  let cur = err;
  for (let depth = 0; cur && depth < 5; depth += 1) {
    if (typeof cur === 'object') {
      if (cur.code) codes.push(String(cur.code));
      if (cur.message) parts.push(String(cur.message));
      if (
        (cur.status != null && cur.status !== '' && Number.isFinite(Number(cur.status)))
        || (cur.statusCode != null && cur.statusCode !== '' && Number.isFinite(Number(cur.statusCode)))
      ) {
        return false;
      }
      cur = cur.cause;
    } else {
      parts.push(String(cur));
      break;
    }
  }
  const combined = `${parts.join(' ')} ${codes.join(' ')}`;
  if (
    /(?<!:)\b(?:4\d\d|5\d\d)\b|timeout|timed out|etimedout|abort|stream|overloaded|service.?unavailable|other side closed|terminated|socket hang up|und_err_(?:socket|headers|body|closed|destroyed|aborted)/i.test(combined)
  ) {
    return false;
  }
  return /\b(?:ECONNREFUSED|ENOTFOUND|EAI_AGAIN|EHOSTUNREACH|ENETUNREACH)\b|before secure tls connection/i.test(combined);
}

export function runComputeCli(computeCfg, cliArgs, stdinObj = null) {
  const pyBin = String(computeCfg.python_bin || 'python3');
  const cwd = String(computeCfg.repo_root || process.cwd());
  const sshHost = computeCfg.ssh_host ? String(computeCfg.ssh_host) : null;
  const inputStr = stdinObj !== null ? JSON.stringify(stdinObj) : undefined;
  const timeoutMs = Math.max(30000, Number(computeCfg.rpc_timeout_ms || 360000));
  const subcmd = String(cliArgs[0] || '');
  const idempotentSshRetry = subcmd === 'exec-turn' || subcmd === 'preflight';

  let proc;
  let parsedOut = { ok: false, value: null };
  if (sshHost) {
    const escaped = [pyBin, '-B', '-m', 'cli.research', ...cliArgs].map(shQuote).join(' ');
    const remoteCmd = `cd ${shQuote(cwd)} && ${escaped}`;
    let sawSshDrop = false;
    const maxAttempts = idempotentSshRetry ? 3 : 1;
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      proc = spawnSync('ssh', [...SSH_TRANSPORT_OPTS, '--', sshHost, remoteCmd], {
        input: inputStr,
        encoding: 'utf8',
        maxBuffer: 32 * 1024 * 1024,
        timeout: timeoutMs,
      });
      if (proc.error) throw proc.error;
      const outLines = String(proc.stdout || '').split('\n').map(s => s.trim()).filter(Boolean);
      const outLast = outLines[outLines.length - 1] || '';
      parsedOut = tryParseJsonLine(outLast);
      if (parsedOut.ok) return parsedOut.value;
      const stderrTxt = String(proc.stderr || '');
      if (proc.status === 255 && attempt < maxAttempts) {
        sawSshDrop = true;
        sleepSyncMs(2000 * attempt);
        continue;
      }
      // If a previous SSH drop left remote exec-turn still finishing IN_FLIGHT, wait briefly for idempotent TRIALS commit
      if (sawSshDrop && subcmd === 'exec-turn' && /Incomplete partial execution/i.test(stderrTxt) && attempt < maxAttempts) {
        sleepSyncMs(4000 * attempt);
        continue;
      }
      break;
    }
  } else {
    let spawnEnv = process.env;
    if (
      subcmd === 'render-ext-card'
      || subcmd === 'l0-ext-smoke'
      || subcmd === 'gatekeeper-probe'
      || subcmd === 'gatekeeper-inspect'
    ) {
      spawnEnv = {};
      for (const [k, v] of Object.entries(process.env)) {
        if (/(?:TOKEN|SECRET|API_KEY|PASSWORD|CREDENTIAL|COOKIE)/i.test(k)) continue;
        spawnEnv[k] = v;
      }
    }
    proc = spawnSync(pyBin, ['-B', '-m', 'cli.research', ...cliArgs], {
      cwd,
      env: spawnEnv,
      input: inputStr,
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
      timeout: timeoutMs,
    });
  }
  if (proc.error) throw proc.error;
  const lines = String(proc.stdout || '').split('\n').map(s => s.trim()).filter(Boolean);
  const lastLine = lines[lines.length - 1] || '';
  parsedOut = tryParseJsonLine(lastLine);
  if (parsedOut.ok) return parsedOut.value;
  throw new Error(`cli.research ${subcmd} failed (exit=${proc.status}): ${String(proc.stderr || proc.stdout).slice(-1500)}`);
}

function compactMessagesForState(messages) {
  const n = messages.length;
  return messages.map((m, idx) => {
    const keepImages = idx >= n - 2;
    if (!Array.isArray(m.content) || keepImages) return m;
    const stripped = m.content.map(blk => {
      if (!blk || blk.type !== 'image') return blk;
      const meta = [];
      if (blk.artifact_id) meta.push(`artifact_id=${blk.artifact_id}`);
      if (blk.source_path || blk.path) meta.push(`path=${blk.source_path || blk.path}`);
      if (blk.caption) meta.push(`caption=${JSON.stringify(blk.caption)}`);
      if (Array.isArray(blk.times_s) && blk.times_s.length > 0) meta.push(`times_s=${JSON.stringify(blk.times_s)}`);
      const suffix = meta.length > 0 ? ` ${meta.join(', ')}` : '';
      return { type: 'text', text: `[archived_image${suffix}; omitted from persisted state]` };
    });
    return { ...m, content: stripped };
  });
}

export async function runMultiTurnSession({
  sessionId,
  experimentId = '',
  mode,
  systemPrompt,
  openingPrompt,
  openingSummary = null,
  openingImages = [],
  turnBudget,
  computeCfg,
  execTurnTemplate,
  workbenchAliases = null,
  sourceFn = null,
  sourceSyncFn = null,
  sourceQuotaFn = null,
  transcriptPath = null,
  progressPath = null,
  statePath = null,
  resume = false,
  waveHandoff = false,
  pauseOnIncompleteUsage = false,
  contextConfig = null,
  priorFreezeSummary = null,
  priorAuditNotes = [],
  solveZeroImageSoftReminder = true,
  solveVisualCheck = null,
  solveVisualCheckOutBase = null,
  visualLlmFn = null,
  llmFn,
  llmConfig,
}) {
  if (mode !== 'research' && mode !== 'solve') {
    throw new Error(`Unsupported session mode ${JSON.stringify(mode)}; expected 'research' or 'solve'`);
  }
  const budget = normalizeBudget(
    turnBudget,
    mode === 'research' ? DEFAULT_PILOT_BUDGET.research : DEFAULT_PILOT_BUDGET.solve,
  );
  const ctxCfg = contextConfig && typeof contextConfig === 'object' ? contextConfig : {};
  const softArchiveTokens = Number.isFinite(Number(ctxCfg.soft_archive_tokens)) && Number(ctxCfg.soft_archive_tokens) > 0
    ? Number(ctxCfg.soft_archive_tokens)
    : DEFAULT_SOFT_ARCHIVE_TOKENS;
  const relayContextTokens = Number.isFinite(Number(ctxCfg.relay_context_tokens)) && Number(ctxCfg.relay_context_tokens) > 0
    ? Number(ctxCfg.relay_context_tokens)
    : DEFAULT_RELAY_CONTEXT_TOKENS;
  const imageHighWatermark = Number.isFinite(Number(ctxCfg.image_high_watermark)) && Number(ctxCfg.image_high_watermark) > 1
    ? Math.floor(Number(ctxCfg.image_high_watermark))
    : DEFAULT_IMAGE_HIGH_WATERMARK;
  const imageLowWatermark = Number.isFinite(Number(ctxCfg.image_low_watermark)) && Number(ctxCfg.image_low_watermark) >= 1
    ? Math.min(imageHighWatermark - 1, Math.floor(Number(ctxCfg.image_low_watermark)))
    : DEFAULT_IMAGE_LOW_WATERMARK;
  const toolMaxBytes = Number.isFinite(Number(ctxCfg.max_tool_text_bytes)) && Number(ctxCfg.max_tool_text_bytes) >= 2048
    ? Math.floor(Number(ctxCfg.max_tool_text_bytes))
    : MAX_RESEARCH_TOOL_TEXT_BYTES;
  const enableAutoRelay = ctxCfg.auto_relay !== false;
  const maxAutoRelays = Number.isFinite(Number(ctxCfg.max_auto_relays)) && Number(ctxCfg.max_auto_relays) >= 0
    ? Math.floor(Number(ctxCfg.max_auto_relays))
    : 8;
  const archiveCooldownTurns = Number.isFinite(Number(ctxCfg.archive_cooldown_turns)) && Number(ctxCfg.archive_cooldown_turns) >= 0
    ? Math.floor(Number(ctxCfg.archive_cooldown_turns))
    : DEFAULT_ARCHIVE_COOLDOWN_TURNS;
  const nativeTools = buildResearchTools({
    mode,
    enableSource: mode === 'research' && typeof sourceFn === 'function',
  });
  let effectiveSystemPrompt = systemPrompt;
  if (mode === 'solve' && systemPrompt === SOLVER_SYSTEM_PROMPT) {
    if (openingSummary && typeof openingSummary === 'object') {
      effectiveSystemPrompt = buildSolverSystemPrompt(openingSummary);
    } else {
      const routed = resolveWorkbenchPromptRouting(openingPrompt);
      if (routed.detected) {
        effectiveSystemPrompt = buildSolverSystemPrompt(routed);
      }
    }
  }
  const promptFixedOverheadTokens = estimatePromptFixedOverheadTokens(effectiveSystemPrompt, nativeTools);

  const cleanInitNotes = Array.isArray(priorAuditNotes) ? priorAuditNotes.map(x => String(x || '').trim()).filter(Boolean) : [];
  const initialOpeningText = cleanInitNotes.length > 0
    ? `${openingPrompt}\n\n### Independent Review & Loop Evidence\n${cleanInitNotes.map(n => `- ${n}`).join('\n')}`
    : openingPrompt;
  const cleanOpeningImages = (budget.max_total_images > 0 && Array.isArray(openingImages))
    ? openingImages
      .filter(im => im && typeof im === 'object' && typeof im.data === 'string' && im.data.length > 0)
      .map((im, oi) => ({
        type: 'image',
        mimeType: im.mimeType || im.mime_type || 'image/jpeg',
        data: im.data,
        role: String(im.role || 'overview_only'),
        is_opening_image: true,
        artifact_id: String(im.artifact_id || `opening_image_${oi}`),
        ...(im.source_path || im.path ? { source_path: String(im.source_path || im.path) } : {}),
        ...(im.caption ? { caption: String(im.caption) } : {}),
        ...(Array.isArray(im.times_s) ? { times_s: im.times_s } : {}),
      }))
    : [];
  const initialUserContent = [{ type: 'text', text: initialOpeningText }, ...cleanOpeningImages];
  let messages = [{ role: 'user', content: initialUserContent, timestamp: Date.now() }];
  let openingImagesDelivered = cleanOpeningImages.length;
  let totalTokens = 0;
  let totalInputTokens = 0;
  let totalOutputTokens = 0;
  let usageComplete = true;
  let waveUsageComplete = true;
  let totalProviderCostUsd = 0;
  let providerCostComplete = true;
  let waveProviderCostComplete = true;
  let modelCalls = 0;
  let totalWallS = 0;
  let totalCpuS = 0;
  let cpuComplete = true;
  let waveCpuComplete = true;
  let totalCands = 0;
  let totalSteps = 0;
  let totalMaterializeSteps = 0;
  const sessionT0 = performance.now();
  let priorSessionWallS = 0;
  let totalImagesDelivered = 0;
  let totalSourceCalls = 0;
  let llmWaitS = 0;
  let llmRetryBackoffS = 0;
  let llmRetryCount = 0;
  let execTurnRpcRoundtripS = 0;
  let materializeRpcRoundtripS = 0;
  let sourceWaitS = 0;
  let remoteWorkerWallS = 0;
  let remoteWallComplete = true;
  let waveRemoteWallComplete = true;
  let remoteEvalCpuS = 0;
  let remoteEvalCpuComplete = true;
  let waveRemoteEvalCpuComplete = true;
  let remotePrivateCpuS = 0;
  let remotePrivateCpuComplete = true;
  let waveRemotePrivateCpuComplete = true;
  let timeoutCount = 0;
  let infraErrorCount = 0;
  let failedRpcWallS = 0;
  let lastSubmission = null;
  let lastWorkerInfraError = null;
  let solveZeroImageReminderSent = false;
  let solvePostSubmitVisualHintSent = false;
  const solveVisualCheckPolicy = normalizeSolveVisualCheckPolicy(mode === 'solve' ? solveVisualCheck : false);
  let solveVisualChecksRun = 0;
  let lastVisualCheckedDigest = null;
  let stopSummary = '';
  let stopFindings = [];
  let stopReason = 'completed';
  let waveIndex = 1;
  let nextCallSeq = 1;
  let turnsCompletedPrev = 0;
  let activeCaseIds = Array.isArray(execTurnTemplate?.case_ids) ? [...execTurnTemplate.case_ids] : [];
  let autoRelayCount = 0;
  let contextArchiveCount = 0;
  let lastApiPromptTokens = 0;
  let lastApiAnchorRawTokens = 0;
  let lastArchiveTurn = -999;
  let calibrationRatio = 1.0;
  let inheritedFreezeSummary = priorFreezeSummary;
  let relayFindingsAccumulator = [];
  const waveBreadcrumbs = [];
  let turnsInCurrentWave = 0;

  const mergeUniqueFindings = (target, incoming) => {
    const seen = new Set(target.map(x => String(x).trim()));
    for (const item of incoming || []) {
      const s = String(item || '').trim();
      if (s && !seen.has(s)) {
        seen.add(s);
        target.push(s);
      }
    }
  };

  if (resume && statePath && existsSync(statePath)) {
    const prev = JSON.parse(readFileSync(statePath, 'utf8'));
    if (experimentId && prev.experiment_id && prev.experiment_id !== experimentId) {
      throw new Error(`Resume experiment_id mismatch: state=${prev.experiment_id} != requested=${experimentId}`);
    }
    const isUnstartedZeroTurnError = prev.status === 'error' && Number(prev.turns_completed || 0) === 0;
    if (!isUnstartedZeroTurnError) {
      waveIndex = Number(prev.wave_index || 1) + 1;
    nextCallSeq = Math.max(1, Number(prev.next_call_seq || 1));
    turnsCompletedPrev = Math.max(0, Number(prev.turns_completed || 0));
    const pc = prev.cost || {};
    modelCalls = Number(pc.model_calls || 0);
    totalTokens = Number(pc.total_tokens || 0);
    totalInputTokens = Number(pc.input_tokens || 0);
    totalOutputTokens = Number(pc.output_tokens || 0);
    usageComplete = pc.usage_complete !== false;
    totalProviderCostUsd =
      parseOptionalNonNegNumber(pc.provider_cost_usd)
      ?? parseOptionalNonNegNumber(pc.observed_provider_cost_usd)
      ?? 0;
    providerCostComplete = pc.provider_cost_complete !== false;
    totalWallS = Number(pc.wall_s || 0);
    totalCpuS = Number(pc.cpu_s || 0);
    cpuComplete = pc.cpu_complete !== false;
    totalCands = Number(pc.controlled_candidates || 0);
    totalSteps = Number(pc.controlled_steps || 0);
    totalMaterializeSteps = Number(pc.materialize_steps || 0);
    totalImagesDelivered = Number(pc.images_delivered || 0);
    openingImagesDelivered = Number(pc.opening_images_delivered || openingImagesDelivered || 0);
    totalSourceCalls = Number(pc.source_calls || 0);
    const hasPrevTiming = Boolean(pc.timing_breakdown && typeof pc.timing_breakdown === 'object');
    const ptb = hasPrevTiming ? pc.timing_breakdown : {};
    const por = ptb.orchestrator_stages || {};
    const prem = ptb.remote_worker || {};
    const prel = ptb.reliability || {};
    if (turnsCompletedPrev > 0 && !hasPrevTiming) {
      // Legacy pre-B1 session_state.json had no per-stage breakdown; do not fabricate 0s for prior remote timing!
      priorSessionWallS = totalWallS;
      remoteWallComplete = false;
      remoteEvalCpuComplete = false;
      remotePrivateCpuComplete = false;
    } else {
      priorSessionWallS = typeof por.session_wall_s === 'number' && Number.isFinite(por.session_wall_s) && por.session_wall_s >= 0 ? por.session_wall_s : 0;
      llmWaitS = Number(por.llm_wait_s || 0);
      llmRetryBackoffS = Number(por.llm_retry_backoff_s || 0);
      execTurnRpcRoundtripS = Number(por.exec_turn_rpc_roundtrip_s || 0);
      materializeRpcRoundtripS = Number(por.materialize_rpc_roundtrip_s || 0);
      sourceWaitS = Number(por.source_wait_s || 0);
      if (prem.worker_wall_complete === false || prem.worker_wall_s === null) {
        remoteWallComplete = false;
        remoteWorkerWallS = 0;
      } else {
        remoteWorkerWallS = Number(prem.worker_wall_s || 0);
      }
      if (prem.eval_cpu_complete === false || prem.eval_cpu_s === null) {
        remoteEvalCpuComplete = false;
        remoteEvalCpuS = 0;
      } else {
        remoteEvalCpuS = Number(prem.eval_cpu_s || 0);
      }
      if (prem.private_cpu_complete === false || prem.private_cpu_s === null) {
        remotePrivateCpuComplete = false;
        remotePrivateCpuS = 0;
      } else {
        remotePrivateCpuS = Number(prem.private_cpu_s || 0);
      }
    }
    llmRetryCount = Number(prel.llm_retry_count || 0);
    timeoutCount = Number(prel.timeout_count || 0);
    infraErrorCount = Number(prel.infra_error_count || 0);
    failedRpcWallS = Number(prel.failed_rpc_wall_s || 0);
    lastSubmission = prev.last_submission ?? null;
    lastWorkerInfraError = prev.last_worker_infra_error ?? null;
    solveZeroImageReminderSent = Boolean(prev.solve_zero_image_reminder_sent);
    solvePostSubmitVisualHintSent = Boolean(prev.solve_post_submit_visual_hint_sent);
    solveVisualChecksRun = Math.max(0, Number(prev.solve_visual_checks_run || 0));
    lastVisualCheckedDigest = prev.last_visual_checked_digest || prev.last_visual_checked_pass_digest || null;
    stopSummary = String(prev.stop_summary || '');
    stopFindings = Array.isArray(prev.stop_findings) ? prev.stop_findings : [];
    mergeUniqueFindings(relayFindingsAccumulator, stopFindings);
    autoRelayCount = Math.max(0, Number(prev.auto_relay_count || 0));
    contextArchiveCount = Math.max(0, Number(prev.context_archive_count || 0));
    if (!inheritedFreezeSummary && prev.last_freeze_summary) {
      inheritedFreezeSummary = prev.last_freeze_summary;
    }
    if (Array.isArray(prev.active_case_ids)) {
      for (const cid of prev.active_case_ids) {
        if (!activeCaseIds.includes(cid)) activeCaseIds.push(cid);
      }
    }
    if (!waveHandoff && Array.isArray(prev.compacted_messages) && prev.compacted_messages.length > 0) {
      messages = sanitizeResumedMessages(prev.compacted_messages);
      const notesAddon = cleanInitNotes.length > 0
        ? `\n\n### New Independent Review & Loop Evidence\n${cleanInitNotes.map(n => `- ${n}`).join('\n')}`
        : '';
      const resumeNotice = `[Resumed wave ${waveIndex} | completed_turns=${turnsCompletedPrev}/${budget.max_turns} | used_cands=${totalCands}/${budget.max_candidates} | used_steps=${totalSteps}/${budget.max_controlled_steps} | authorized_cases=${JSON.stringify(activeCaseIds)}] Your desk/, worktree/, and previous materialized dev cases are preserved. Continue from where you left off.${notesAddon}`;
      const lastMsg = messages[messages.length - 1];
      if (lastMsg && lastMsg.role === 'user' && Array.isArray(lastMsg.content)) {
        messages[messages.length - 1] = {
          ...lastMsg,
          content: [...lastMsg.content, { type: 'text', text: `\n${resumeNotice}` }],
        };
      } else if (lastMsg && lastMsg.role === 'user' && typeof lastMsg.content === 'string') {
        messages[messages.length - 1] = {
          ...lastMsg,
          content: [{ type: 'text', text: lastMsg.content }, { type: 'text', text: `\n${resumeNotice}` }],
        };
      } else {
        messages.push({
          role: 'user',
          content: [{ type: 'text', text: resumeNotice }],
          timestamp: Date.now(),
        });
      }
    } else {
      const handoffNote = buildWaveHandoffPrompt({
        openingPrompt,
        waveIndex,
        turnsCompletedPrev,
        maxTurns: budget.max_turns,
        usedCands: totalCands,
        maxCands: budget.max_candidates,
        usedSteps: totalSteps,
        maxSteps: budget.max_controlled_steps,
        activeCaseIds,
        stopSummary,
        stopFindings,
        priorFreezeSummary: inheritedFreezeSummary,
        priorAuditNotes,
      });
      messages = [{ role: 'user', content: [{ type: 'text', text: handoffNote }], timestamp: Date.now() }];
      // P1-12: Clear prior-wave submission & stop fields AFTER building handoff prompt so a new wave
      // never carries over stale submission/summary metadata if it stops without submitting.
      lastSubmission = null;
      lastWorkerInfraError = null;
      stopSummary = '';
      stopFindings = [];
    }
    }
  }

  // P0-3: Snapshot entry counters so every invocation reports BOTH cumulative `cost` and exact incremental `wave_cost`.
  const entryCounters = {
    modelCalls,
    totalTokens,
    totalInputTokens,
    totalOutputTokens,
    totalProviderCostUsd,
    totalWallS,
    totalCpuS,
    totalCands,
    totalSteps,
    totalMaterializeSteps,
    totalImagesDelivered,
    openingImagesDelivered,
    totalSourceCalls,
    llmWaitS,
    llmRetryBackoffS,
    llmRetryCount,
    execTurnRpcRoundtripS,
    materializeRpcRoundtripS,
    sourceWaitS,
    remoteWorkerWallS,
    remoteEvalCpuS,
    remotePrivateCpuS,
    timeoutCount,
    infraErrorCount,
    failedRpcWallS,
    turnsCompletedPrev,
  };

  function round3(v) {
    return Math.round(Math.max(0, Number(v || 0)) * 1000) / 1000;
  }

  function parseNonNegFinite(v) {
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) return null;
    return v;
  }

  function buildTimingBreakdown(delta = false) {
    const rawSub = (cur, base) => Math.max(0, delta ? (cur - base) : cur);
    const subInt = (cur, base) => Math.max(0, delta ? (cur - base) : cur);
    const rawLlm = rawSub(llmWaitS, entryCounters.llmWaitS);
    const rawBackoff = rawSub(llmRetryBackoffS, entryCounters.llmRetryBackoffS);
    const rawExecRpc = rawSub(execTurnRpcRoundtripS, entryCounters.execTurnRpcRoundtripS);
    const rawMatRpc = rawSub(materializeRpcRoundtripS, entryCounters.materializeRpcRoundtripS);
    const rawSrc = rawSub(sourceWaitS, entryCounters.sourceWaitS);
    const rawOrchAttributed = rawLlm + rawBackoff + rawExecRpc + rawMatRpc + rawSrc;
    const waveElapsedS = Math.max(0, (performance.now() - sessionT0) / 1000);
    const rawSessionWall = delta ? waveElapsedS : (priorSessionWallS + waveElapsedS);
    const sessionWallS = round3(rawSessionWall);
    const orchAttributed = round3(rawOrchAttributed);
    const unattributedS = round3(Math.max(0, rawSessionWall - rawOrchAttributed));
    const rwOk = delta ? waveRemoteWallComplete : remoteWallComplete;
    const reOk = delta ? (waveCpuComplete && waveRemoteEvalCpuComplete) : (cpuComplete && remoteEvalCpuComplete);
    const rpOk = delta ? (waveCpuComplete && waveRemotePrivateCpuComplete) : (cpuComplete && remotePrivateCpuComplete);
    return {
      schema: 'trajectory.orchestrator_timing.v1',
      clock: 'monotonic_local',
      orchestrator_stages: {
        session_wall_s: sessionWallS,
        llm_wait_s: round3(rawLlm),
        llm_retry_backoff_s: round3(rawBackoff),
        exec_turn_rpc_roundtrip_s: round3(rawExecRpc),
        materialize_rpc_roundtrip_s: round3(rawMatRpc),
        source_wait_s: round3(rawSrc),
        orchestrator_attributed_wall_s: orchAttributed,
        unattributed_s: unattributedS,
      },
      // Remote/subprocess wall & CPU kept strictly separate from orchestrator RPC roundtrip (never summed!).
      remote_worker: {
        worker_wall_s: rwOk ? round3(rawSub(remoteWorkerWallS, entryCounters.remoteWorkerWallS)) : null,
        worker_wall_complete: rwOk,
        eval_cpu_s: reOk ? round3(rawSub(remoteEvalCpuS, entryCounters.remoteEvalCpuS)) : null,
        eval_cpu_complete: reOk,
        private_cpu_s: rpOk ? round3(rawSub(remotePrivateCpuS, entryCounters.remotePrivateCpuS)) : null,
        private_cpu_complete: rpOk,
      },
      reliability: {
        llm_retry_count: subInt(llmRetryCount, entryCounters.llmRetryCount),
        timeout_count: subInt(timeoutCount, entryCounters.timeoutCount),
        infra_error_count: subInt(infraErrorCount, entryCounters.infraErrorCount),
        failed_rpc_wall_s: round3(rawSub(failedRpcWallS, entryCounters.failedRpcWallS)),
      },
    };
  }

  let lastTurnCompleted = turnsCompletedPrev;

  function buildCost() {
    return {
      turns_completed: lastTurnCompleted,
      solve_visual_checks_run: solveVisualChecksRun,
      model_calls: modelCalls,
      total_tokens: usageComplete ? totalTokens : null,
      input_tokens: usageComplete ? totalInputTokens : null,
      output_tokens: usageComplete ? totalOutputTokens : null,
      usage_complete: usageComplete,
      provider_cost_usd: providerCostComplete ? Number(totalProviderCostUsd.toFixed(8)) : null,
      observed_provider_cost_usd: Number(totalProviderCostUsd.toFixed(8)),
      provider_cost_complete: providerCostComplete,
      wall_s: Math.round(totalWallS * 1000) / 1000,
      cpu_s: cpuComplete ? Math.round(totalCpuS * 1000) / 1000 : null,
      cpu_complete: cpuComplete,
      controlled_candidates: totalCands,
      controlled_steps: totalSteps,
      materialize_steps: totalMaterializeSteps,
      images_delivered: totalImagesDelivered,
      opening_images_delivered: openingImagesDelivered,
      source_calls: totalSourceCalls,
      timing_breakdown: buildTimingBreakdown(false),
    };
  }

  function buildWaveCost(turnsCompletedNow) {
    return {
      turns_executed: Math.max(0, turnsCompletedNow - entryCounters.turnsCompletedPrev),
      model_calls: Math.max(0, modelCalls - entryCounters.modelCalls),
      total_tokens: waveUsageComplete ? Math.max(0, totalTokens - entryCounters.totalTokens) : null,
      input_tokens: waveUsageComplete ? Math.max(0, totalInputTokens - entryCounters.totalInputTokens) : null,
      output_tokens: waveUsageComplete ? Math.max(0, totalOutputTokens - entryCounters.totalOutputTokens) : null,
      usage_complete: waveUsageComplete,
      provider_cost_usd: waveProviderCostComplete ? Number(Math.max(0, totalProviderCostUsd - entryCounters.totalProviderCostUsd).toFixed(8)) : null,
      observed_provider_cost_usd: Number(Math.max(0, totalProviderCostUsd - entryCounters.totalProviderCostUsd).toFixed(8)),
      provider_cost_complete: waveProviderCostComplete,
      wall_s: Math.round(Math.max(0, totalWallS - entryCounters.totalWallS) * 1000) / 1000,
      cpu_s: waveCpuComplete ? Math.round(Math.max(0, totalCpuS - entryCounters.totalCpuS) * 1000) / 1000 : null,
      cpu_complete: waveCpuComplete,
      controlled_candidates: Math.max(0, totalCands - entryCounters.totalCands),
      controlled_steps: Math.max(0, totalSteps - entryCounters.totalSteps),
      materialize_steps: Math.max(0, totalMaterializeSteps - entryCounters.totalMaterializeSteps),
      images_delivered: Math.max(0, totalImagesDelivered - entryCounters.totalImagesDelivered),
      opening_images_delivered: openingImagesDelivered,
      source_calls: Math.max(0, totalSourceCalls - entryCounters.totalSourceCalls),
      timing_breakdown: buildTimingBreakdown(true),
    };
  }

  function writeTranscript(row) {
    if (!transcriptPath) return;
    mkdirSync(dirname(transcriptPath), { recursive: true });
    appendFileSync(transcriptPath, JSON.stringify({ timestamp_s: Date.now() / 1000, session_id: sessionId, wave_index: waveIndex, ...row }) + '\n', 'utf8');
  }

  function writeSessionState(turnsCompleted, statusLabel) {
    if (!statePath) return;
    mkdirSync(dirname(statePath), { recursive: true });
    const tmp = `${statePath}.tmp`;
    writeFileSync(
      tmp,
      JSON.stringify(
        {
          schema: 'trajectory.research_session_state.v1',
          experiment_id: experimentId || null,
          session_id: sessionId,
          mode,
          status: statusLabel,
          wave_index: waveIndex,
          turns_completed: turnsCompleted,
          next_call_seq: nextCallSeq,
          active_case_ids: activeCaseIds,
          last_submission: lastSubmission,
          last_worker_infra_error: lastWorkerInfraError,
          solve_zero_image_reminder_sent: solveZeroImageReminderSent,
          solve_post_submit_visual_hint_sent: solvePostSubmitVisualHintSent,
          solve_visual_checks_run: solveVisualChecksRun,
          last_visual_checked_digest: lastVisualCheckedDigest,
          last_visual_checked_pass_digest: lastVisualCheckedDigest,
          last_freeze_summary: inheritedFreezeSummary,
          auto_relay_count: autoRelayCount,
          context_archive_count: contextArchiveCount,
          stop_summary: stopSummary,
          stop_findings: stopFindings.length > 0 ? stopFindings : relayFindingsAccumulator,
          stop_reason: stopReason,
          source_quota: typeof sourceQuotaFn === 'function' ? sourceQuotaFn() : null,
          cost: buildCost(),
          compacted_messages: compactMessagesForState(messages),
        },
        null,
        2,
      ) + '\n',
      'utf8',
    );
    renameSync(tmp, statePath);
  }

  function writeProgress(status, turn) {
    if (!progressPath) return;
    mkdirSync(dirname(progressPath), { recursive: true });
    const tmp = `${progressPath}.tmp`;
    writeFileSync(
      tmp,
      JSON.stringify(
        {
          schema: 'trajectory.research_session_progress.v1',
          experiment_id: experimentId || null,
          session_id: sessionId,
          wave_index: waveIndex,
          mode,
          status,
          turn,
          next_call_seq: nextCallSeq,
          model_calls: modelCalls,
          total_tokens: usageComplete ? totalTokens : null,
          usage_complete: usageComplete,
          controlled_candidates: totalCands,
          controlled_steps: totalSteps,
          materialize_steps: totalMaterializeSteps,
          source_calls: totalSourceCalls,
          active_case_ids: activeCaseIds,
          stop_reason: stopReason,
          has_submission: Boolean(lastSubmission),
        },
        null,
        2,
      ) + '\n',
      'utf8',
    );
    renameSync(tmp, progressPath);
  }

  // Validate retry policy fail-closed BEFORE any LLM calls or state mutations.
  const llmRetryPolicy = resolveResearchLlmRetryPolicy(llmConfig);

  // Strict zero-budget guard BEFORE any LLM call (includes turns, input/output tokens, wall, and CPU)!
  if (
    budget.max_turns === 0
    || turnsCompletedPrev >= budget.max_turns
    || budget.max_output_tokens === 0
    || budget.max_input_tokens === 0
    || budget.wall_timeout_s === 0
    || budget.cpu_timeout_s === 0
  ) {
    stopReason = turnsCompletedPrev >= budget.max_turns && budget.max_turns > 0 ? 'max_turns_reached' : 'budget_exhausted_before_start';
    writeProgress('stopped', turnsCompletedPrev);
    writeSessionState(turnsCompletedPrev, 'stopped');
    return {
      session_id: sessionId,
      mode,
      wave_index: waveIndex,
      auto_relay_count: autoRelayCount,
      context_archive_count: contextArchiveCount,
      active_case_ids: activeCaseIds,
      next_call_seq: nextCallSeq,
      submission: lastSubmission,
      stop_summary: stopSummary,
      stop_findings: stopFindings.length > 0 ? stopFindings : relayFindingsAccumulator,
      stop_reason: stopReason,
      cost: buildCost(),
      wave_cost: buildWaveCost(turnsCompletedPrev),
    };
  }

  let cacheSessionId = `${sessionId}_w${waveIndex}_${Date.now()}`;
  let pendingSafeRelay = false;

  function maybeAutoRelay(turn) {
    if (!enableAutoRelay || !pendingSafeRelay || turn >= budget.max_turns) return;
    if (autoRelayCount >= maxAutoRelays) {
      pendingSafeRelay = false;
      return;
    }
    if (autoRelayCount > 0 && turnsInCurrentWave < 2) {
      return;
    }
    pendingSafeRelay = false;
    autoRelayCount += 1;
    waveIndex += 1;
    turnsInCurrentWave = 0;
    cacheSessionId = `${sessionId}_w${waveIndex}_${Date.now()}`;
    const relayFindings = [...relayFindingsAccumulator];
    if (waveBreadcrumbs.length > 0) {
      mergeUniqueFindings(relayFindings, waveBreadcrumbs.slice(-8));
    }
    const handoffNote = buildWaveHandoffPrompt({
      openingPrompt,
      waveIndex,
      turnsCompletedPrev: turn,
      maxTurns: budget.max_turns,
      usedCands: totalCands,
      maxCands: budget.max_candidates,
      usedSteps: totalSteps,
      maxSteps: budget.max_controlled_steps,
      activeCaseIds,
      stopSummary: stopSummary || `Auto safe-point relay triggered at context ${lastApiPromptTokens} tokens (turn ${turn}/${budget.max_turns}).`,
      stopFindings: relayFindings,
      priorFreezeSummary: inheritedFreezeSummary,
      priorAuditNotes,
    });
    messages = [{ role: 'user', content: [{ type: 'text', text: handoffNote }], timestamp: Date.now() }];
    lastApiPromptTokens = 0;
    lastApiAnchorRawTokens = 0;
    lastArchiveTurn = -999;
    waveBreadcrumbs.length = 0;
    writeTranscript({
      turn,
      role: 'auto_wave_relay',
      new_wave_index: waveIndex,
      relay_count: autoRelayCount,
      active_case_ids: [...activeCaseIds],
    });
    writeSessionState(turn, 'running');
  }

  for (let turn = turnsCompletedPrev + 1; turn <= budget.max_turns; turn += 1) {
    turnsInCurrentWave += 1;
    if (totalWallS >= budget.wall_timeout_s) {
      stopReason = 'wall_budget_exhausted';
      break;
    }
    if (totalCpuS >= budget.cpu_timeout_s) {
      stopReason = 'cpu_budget_exhausted';
      break;
    }
    if (totalInputTokens >= budget.max_input_tokens) {
      stopReason = 'input_token_budget_exhausted';
      break;
    }

    // KV-Cache-friendly high-watermark batch archiver (byte-identical prefix below soft watermark + cooldown hysteresis)
    const arch = applyHighWatermarkBatchArchive(messages, {
      softArchiveTokens,
      imageHighWatermark,
      imageLowWatermark,
      calibrationRatio,
      lastApiPromptTokens,
      anchorRawTokens: lastApiAnchorRawTokens,
      fixedOverheadTokens: promptFixedOverheadTokens,
      allowSoftTokenArchive: (turn - lastArchiveTurn) >= archiveCooldownTurns,
    });
    if (arch.mutated) {
      messages = arch.messages;
      contextArchiveCount += 1;
      lastArchiveTurn = turn;
      // Update anchor to post-archive tokens so stale pre-archive API count NEVER triggers repeat archiving on the next turn!
      lastApiPromptTokens = arch.estimatedTokens;
      lastApiAnchorRawTokens = arch.rawTokens;
      writeTranscript({
        turn,
        role: 'context_archive',
        archived_images: arch.archivedImages,
        archived_texts: arch.archivedTexts,
        estimated_tokens_after: arch.estimatedTokens,
      });
    }
    const preCallRawEst = Math.max(
      1,
      promptFixedOverheadTokens + messages.reduce((acc, m) => acc + estimateResearchMessageTokens(m), 0),
    );
    writeProgress('running', turn);

    function throwFatalLlmError(fatalErr, transientErr, forceWallExhausted = false) {
      usageComplete = false;
      waveUsageComplete = false;
      infraErrorCount += 1;
      stopReason = (forceWallExhausted || (budget.wall_timeout_s - totalWallS) <= 0)
        ? 'wall_budget_exhausted'
        : 'llm_error';
      const waveCostNow = buildWaveCost(lastTurnCompleted);
      const turnsCompletedInWave = waveCostNow.turns_executed;
      writeProgress('error', turn);
      // Never clobber prior completed SESSION_STATE.json (resume) or write a poisoned 0-turn error
      // SESSION_STATE.json (fresh Wave 1) when 0 turns completed in this wave.
      if (turnsCompletedInWave > 0) {
        writeSessionState(lastTurnCompleted, 'error');
      }
      if (fatalErr && typeof fatalErr === 'object') {
        fatalErr.stop_reason = stopReason;
        fatalErr.transient_llm_error = Boolean(transientErr);
        fatalErr.turns_in_wave = turnsCompletedInWave;
        fatalErr.cost = buildCost();
        fatalErr.wave_cost = waveCostNow;
      }
      throw fatalErr;
    }

    let llmRes = null;
    let lastLlmErr = null;
    let wallExhaustedInRetry = false;
    let turnLlmWaitS = 0;
    let turnLlmRetryBackoffS = 0;
    let turnLlmAttempts = 0;
    for (let attempt = 1; attempt <= llmRetryPolicy.max_attempts; attempt += 1) {
      const remWallMs = Math.floor((budget.wall_timeout_s - totalWallS) * 1000);
      if (remWallMs <= 0) {
        wallExhaustedInRetry = true;
        break;
      }
      const reqTimeoutMs = Math.min(240000, remWallMs);
      const aT0 = performance.now();
      turnLlmAttempts = attempt;
      try {
        llmRes = await llmFn({
          provider: llmConfig.provider,
          model: llmConfig.model,
          thinking: llmConfig.thinking,
          transport: llmConfig.transport ?? (llmConfig.provider === 'openai-codex' ? 'sse' : undefined),
          ...(llmConfig.auth_path ? { auth_path: llmConfig.auth_path } : {}),
          ...(llmConfig.models_path ? { models_path: llmConfig.models_path } : {}),
          ...(llmConfig.base_url ? { base_url: llmConfig.base_url } : {}),
          ...(llmConfig.api ? { api: llmConfig.api } : {}),
          session_id: cacheSessionId,
          system_prompt: effectiveSystemPrompt,
          tools: nativeTools,
          messages,
          max_tokens: budget.max_output_tokens,
          timeout_ms: reqTimeoutMs,
        });
        const aDtS = Math.max(0, (performance.now() - aT0) / 1000);
        totalWallS += aDtS;
        llmWaitS += aDtS;
        turnLlmWaitS += aDtS;
        modelCalls += 1;
        lastLlmErr = null;
        break;
      } catch (err) {
        const aDtS = Math.max(0, (performance.now() - aT0) / 1000);
        totalWallS += aDtS;
        llmWaitS += aDtS;
        turnLlmWaitS += aDtS;
        modelCalls += 1;
        lastLlmErr = err;
        const transientErr = isTransientLlmError(err);
        const remAfterErrMs = Math.floor((budget.wall_timeout_s - totalWallS) * 1000);
        const nextBackoffMs = computeRetryDelayMs(llmRetryPolicy, attempt, Infinity);
        const wallAlreadyExhausted = remAfterErrMs <= 0;
        const backoffWouldExhaustWall = attempt < llmRetryPolicy.max_attempts
          && transientErr
          && nextBackoffMs >= remAfterErrMs;
        const canRetry = attempt < llmRetryPolicy.max_attempts
          && transientErr
          && !wallAlreadyExhausted
          && !backoffWouldExhaustWall;
        // Mark usage incomplete when the call might have billed server-side (HTTP/timeout/stream) or cannot be retried;
        // pure pre-response client socket resets (e.g. fetch failed / ECONNRESET) that retry cleanly do NOT poison billing.
        if (!canRetry || !isPreResponseTransportError(err)) {
          usageComplete = false;
          waveUsageComplete = false;
          if (!isCodexSubscriptionProvider(llmConfig.provider)) {
            providerCostComplete = false;
            waveProviderCostComplete = false;
          }
        }
        if (!canRetry) {
          throwFatalLlmError(err, transientErr, wallAlreadyExhausted || backoffWouldExhaustWall);
        }
        llmRetryCount += 1;
        writeTranscript({ turn, role: 'llm_retry', attempt, max_attempts: llmRetryPolicy.max_attempts, llm_wait_s: round3(aDtS), error: redactSecretText(String(err?.message || err)) });
        const backoffMs = computeRetryDelayMs(llmRetryPolicy, attempt, remAfterErrMs);
        if (backoffMs > 0) {
          const bT0 = performance.now();
          await new Promise(r => setTimeout(r, backoffMs));
          const bDtS = Math.max(0, (performance.now() - bT0) / 1000);
          totalWallS += bDtS;
          llmRetryBackoffS += bDtS;
          turnLlmRetryBackoffS += bDtS;
        }
      }
    }
    if (wallExhaustedInRetry) {
      if (lastLlmErr) {
        throwFatalLlmError(lastLlmErr, isTransientLlmError(lastLlmErr), true);
      }
      stopReason = 'wall_budget_exhausted';
      if (Math.max(0, lastTurnCompleted - entryCounters.turnsCompletedPrev) > 0) {
        writeSessionState(lastTurnCompleted, 'paused');
      }
      break;
    }
    if (llmRes.usage_complete === false) {
      usageComplete = false;
      waveUsageComplete = false;
      if (!isCodexSubscriptionProvider(llmConfig.provider)) {
        providerCostComplete = false;
        waveProviderCostComplete = false;
      }
    } else if (llmRes.usage && Number.isFinite(llmRes.usage.totalTokens)) {
      totalTokens += Number(llmRes.usage.totalTokens);
      if (Number.isFinite(llmRes.usage.input)) totalInputTokens += Number(llmRes.usage.input);
      if (Number.isFinite(llmRes.usage.cacheRead)) totalInputTokens += Number(llmRes.usage.cacheRead);
      if (Number.isFinite(llmRes.usage.cacheWrite)) totalInputTokens += Number(llmRes.usage.cacheWrite);
      if (Number.isFinite(llmRes.usage.output)) totalOutputTokens += Number(llmRes.usage.output);
      const turnCost = resolveCallProviderCost(llmRes, llmConfig.provider);
      if (turnCost.usd !== null) {
        totalProviderCostUsd += turnCost.usd;
      }
      if (!turnCost.complete) {
        providerCostComplete = false;
        waveProviderCostComplete = false;
      }
      const promptTok =
        (Number.isFinite(llmRes.usage.input) ? Number(llmRes.usage.input) : 0)
        + (Number.isFinite(llmRes.usage.cacheRead) ? Number(llmRes.usage.cacheRead) : 0)
        + (Number.isFinite(llmRes.usage.cacheWrite) ? Number(llmRes.usage.cacheWrite) : 0);
      if (promptTok > 0) {
        lastApiPromptTokens = promptTok;
        lastApiAnchorRawTokens = preCallRawEst;
        const obsRatio = promptTok / preCallRawEst;
        if (Number.isFinite(obsRatio) && obsRatio > 0.4 && obsRatio < 4.0) {
          calibrationRatio = 0.6 * calibrationRatio + 0.4 * obsRatio;
        }
        if (enableAutoRelay && promptTok >= relayContextTokens && turn < budget.max_turns) {
          pendingSafeRelay = true;
        }
      }
    } else {
      usageComplete = false;
      waveUsageComplete = false;
      if (!isCodexSubscriptionProvider(llmConfig.provider)) {
        providerCostComplete = false;
        waveProviderCostComplete = false;
      }
    }

    const assistantText = String(llmRes.text || '');
    const rawNativeCalls = Array.isArray(llmRes.tool_calls) ? llmRes.tool_calls : [];
    const canonicalToolCalls = rawNativeCalls
      .filter(tc => tc && typeof tc === 'object' && typeof tc.name === 'string' && tc.name.trim())
      .map((tc, idx) => ({
        id: String(tc.id || `tc_${turn}_${idx}`),
        name: tc.name.trim(),
        arguments: tc.arguments && typeof tc.arguments === 'object' && !Array.isArray(tc.arguments) ? tc.arguments : {},
        ...(tc.namespace ? { namespace: String(tc.namespace) } : {}),
        ...(tc.argumentsError ? { argumentsError: String(tc.argumentsError) } : {}),
        ...(tc.thoughtSignature ? { thoughtSignature: String(tc.thoughtSignature) } : {}),
      }));
    const usedNativeToolCall = canonicalToolCalls.length > 0;
    const primaryToolCall = usedNativeToolCall ? canonicalToolCalls[0] : null;
    const extraToolCalls = usedNativeToolCall ? canonicalToolCalls.slice(1) : [];
    const parsed = usedNativeToolCall ? parseNativeToolCall(primaryToolCall) : parseAgentAction(assistantText);

    if (usedNativeToolCall) {
      const am = llmRes.assistant_message && typeof llmRes.assistant_message === 'object' ? llmRes.assistant_message : null;
      const contentBlocks = [];
      let tcEmitIdx = 0;
      if (am && Array.isArray(am.content)) {
        for (const blk of am.content) {
          if (blk?.type === 'thinking') {
            contentBlocks.push(blk);
          } else if (blk?.type === 'text' && typeof blk.text === 'string' && blk.text.trim()) {
            contentBlocks.push({
              type: 'text',
              text: blk.text.trim().slice(0, 2000),
              ...(blk.textSignature ? { textSignature: String(blk.textSignature) } : {}),
            });
          } else if (blk?.type === 'toolCall' && typeof blk.name === 'string' && blk.name.trim()) {
            const ctc = canonicalToolCalls[tcEmitIdx];
            if (ctc) {
              tcEmitIdx += 1;
              contentBlocks.push({
                type: 'toolCall',
                id: ctc.id,
                name: ctc.name,
                arguments: ctc.arguments,
                ...(ctc.namespace ? { namespace: ctc.namespace } : {}),
                ...(ctc.thoughtSignature ? { thoughtSignature: ctc.thoughtSignature } : {}),
              });
            }
          }
        }
      }
      for (; tcEmitIdx < canonicalToolCalls.length; tcEmitIdx += 1) {
        const ctc = canonicalToolCalls[tcEmitIdx];
        contentBlocks.push({
          type: 'toolCall',
          id: ctc.id,
          name: ctc.name,
          arguments: ctc.arguments,
          ...(ctc.namespace ? { namespace: ctc.namespace } : {}),
          ...(ctc.thoughtSignature ? { thoughtSignature: ctc.thoughtSignature } : {}),
        });
      }
      messages.push({
        role: 'assistant',
        content: contentBlocks,
        ...(am?.api ? { api: am.api } : {}),
        ...(am?.provider ? { provider: am.provider } : {}),
        ...(am?.model ? { model: am.model } : {}),
        stopReason: am?.stopReason || 'toolUse',
        ...(am?.usage ? { usage: am.usage } : {}),
        timestamp: Date.now(),
      });
    } else {
      const cleanAssistantText = canonicalizeAssistantMessageText(assistantText, parsed);
      messages.push({ role: 'assistant', content: [{ type: 'text', text: cleanAssistantText }], timestamp: Date.now() });
    }

    const pushTurnFeedback = (blocks, { isError = false } = {}) => {
      if (usedNativeToolCall && primaryToolCall) {
        messages.push({
          role: 'toolResult',
          toolCallId: primaryToolCall.id,
          toolName: primaryToolCall.name,
          content: blocks,
          isError: Boolean(isError),
          timestamp: Date.now(),
        });
        for (const extraTc of extraToolCalls) {
          messages.push({
            role: 'toolResult',
            toolCallId: extraTc.id,
            toolName: extraTc.name,
            content: [{ type: 'text', text: 'Only one action tool call is executed per turn; re-issue if still needed.' }],
            isError: true,
            timestamp: Date.now(),
          });
        }
      } else {
        messages.push({ role: 'user', content: blocks, timestamp: Date.now() });
      }
    };

    writeTranscript({
      turn,
      role: 'assistant',
      action: parsed.action,
      native_tool_call: usedNativeToolCall,
      raw_assistant_chars: assistantText.length,
      clean_assistant_chars: usedNativeToolCall ? JSON.stringify(primaryToolCall?.arguments || {}).length : canonicalizeAssistantMessageText(assistantText, parsed).length,
      prompt_tokens: lastApiPromptTokens || null,
      usage: llmRes.usage || null,
      usage_complete: usageComplete,
      llm_wait_s: round3(turnLlmWaitS),
      llm_retry_backoff_s: round3(turnLlmRetryBackoffS),
      llm_attempts: turnLlmAttempts,
    });

    const runSymmetricSolveVisualCheck = async ({
      triggerKind,
      submissionObj,
      remTurnsNow,
    }) => {
      const elapsedWallNowS = priorSessionWallS + (performance.now() - sessionT0) / 1000;
      const effWallUsedS = Math.max(totalWallS, elapsedWallNowS);
      const remWallNowS = budget.wall_timeout_s - effWallUsedS;
      const remCpuNowS = budget.cpu_timeout_s - totalCpuS;
      const minTurnsReq = DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_remaining_turns;
      const completedTurnsForAvg = Math.max(1, modelCalls);
      const reqWallHeadroomS = Math.max(
        DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_wall_headroom_s,
        minTurnsReq * (effWallUsedS / completedTurnsForAvg),
      );
      const reqCpuHeadroomS = Math.max(
        DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_cpu_headroom_s,
        minTurnsReq * (totalCpuS / completedTurnsForAvg),
      );
      const subSha = submissionObj?.controls_sha256 ? String(submissionObj.controls_sha256) : null;
      const subCaseId = submissionObj?.case_id || (activeCaseIds.length > 0 ? activeCaseIds[0] : null);
      if (
        !(
          mode === 'solve'
          && solveVisualCheckPolicy.enabled
          && solveVisualChecksRun < solveVisualCheckPolicy.max_checks
          && !(pauseOnIncompleteUsage && !usageComplete)
          && Boolean(submissionObj?.controls_npz)
          && Boolean(execTurnTemplate?.lab_root)
          && Boolean(subCaseId)
          && (!subSha || subSha !== lastVisualCheckedDigest)
          && remTurnsNow >= solveVisualCheckPolicy.min_remaining_turns
          && (budget.wall_timeout_s <= 0 || remWallNowS > reqWallHeadroomS)
          && (budget.cpu_timeout_s <= 0 || (cpuComplete && remCpuNowS > reqCpuHeadroomS))
        )
      ) {
        return null;
      }
      const nextCheckIdx = solveVisualChecksRun + 1;
      // Never write visual-check artifacts inside solver-readable scratch/ or desk/ (P0-4)!
      const defaultCheckBase = execTurnTemplate?.scratch_dir
        ? `${dirname(String(execTurnTemplate.scratch_dir))}/pre_stop_visual_check`
        : null;
      const checkOutBase = solveVisualCheckOutBase || defaultCheckBase;
      const _normPathLower = (p) => (p ? resolve(String(p)).replaceAll('\\', '/').replace(/\/+$/, '').toLowerCase() : '');
      const normBasePosix = _normPathLower(checkOutBase);
      const normScratchPosix = _normPathLower(execTurnTemplate?.scratch_dir);
      const normDeskPosix = _normPathLower(execTurnTemplate?.desk_dir);
      const escapesIntoSolverMount = Boolean(
        !normBasePosix
        || (normScratchPosix && (normBasePosix === normScratchPosix || normBasePosix.startsWith(`${normScratchPosix}/`)))
        || (normDeskPosix && (normBasePosix === normDeskPosix || normBasePosix.startsWith(`${normDeskPosix}/`))),
      );
      if (escapesIntoSolverMount) {
        throw new Error(`solveVisualCheckOutBase must lie outside solver scratch/ and desk/: ${checkOutBase}`);
      }
      const checkOutDir = `${checkOutBase}_${nextCheckIdx}`;
      const checkWallCapMs = budget.wall_timeout_s > 0
        ? Math.min(solveVisualCheckPolicy.timeout_ms, Math.max(5000, Math.floor(remWallNowS * 1000)))
        : solveVisualCheckPolicy.timeout_ms;
      const vcRes = await executeSolvePreStopVisualCheck({
        computeCfg,
        labRoot: execTurnTemplate.lab_root,
        caseId: subCaseId,
        controlsNpz: submissionObj.controls_npz,
        outDir: checkOutDir,
        checkIndex: nextCheckIdx,
        maxChecks: solveVisualCheckPolicy.max_checks,
        turn,
        maxTurns: budget.max_turns,
        remTurns: remTurnsNow,
        llmConfig,
        visualLlmFn: visualLlmFn || llmFn,
        runComputeCli,
        wallBudgetMs: checkWallCapMs,
        maxTokens: solveVisualCheckPolicy.max_tokens,
        mechanismOnly: false,
      });
      const cd = vcRes.cost_delta || {};
      const vlmInvoked = Number(cd.model_calls || 0) > 0;
      // Only consume VLM visual-check quota & suppress zero-image reminder when a real VLM check executed!
      // Pre-VLM physics_failed / skip_error / 0-RGB skips must NEVER burn max_checks!
      if (vlmInvoked) {
        solveVisualChecksRun = nextCheckIdx;
        solveZeroImageReminderSent = true;
      }
      // Bill visual-check cost honestly into cell session cost, wave cost, and orchestrator timing stages
      modelCalls += Number(cd.model_calls || 0);
      if (cd.usage_complete === false) {
        usageComplete = false;
        waveUsageComplete = false;
      }
      if (cd.provider_cost_complete === false) {
        providerCostComplete = false;
        waveProviderCostComplete = false;
      }
      const vcUsd = parseOptionalNonNegNumber(cd.provider_cost_usd);
      if (vcUsd !== null) {
        totalProviderCostUsd += vcUsd;
      }
      if (Number.isFinite(Number(cd.total_tokens))) totalTokens += Number(cd.total_tokens);
      if (Number.isFinite(Number(cd.input_tokens))) totalInputTokens += Number(cd.input_tokens);
      if (Number.isFinite(Number(cd.output_tokens))) totalOutputTokens += Number(cd.output_tokens);
      if (Number.isFinite(Number(cd.wall_s))) totalWallS += Number(cd.wall_s);
      if (Number.isFinite(Number(cd.llm_wait_s))) llmWaitS += Number(cd.llm_wait_s);
      if (Number.isFinite(Number(cd.bundle_cli_wall_s))) execTurnRpcRoundtripS += Number(cd.bundle_cli_wall_s);
      writeTranscript({
        turn,
        role: 'solve_visual_check',
        trigger: triggerKind,
        check_index: vlmInvoked ? nextCheckIdx : solveVisualChecksRun,
        outcome: vcRes.outcome,
        status: vcRes.status,
        blocking_axes: vcRes.blocking_axes,
        objective_discrepancy: vcRes.objective_discrepancy,
        cost_delta: cd,
        model_delivered_text: vcRes.feedback_text || '',
      });
      // Deduplicate ALL checked digests (pass, needs_revision, physics_failed) to prevent double-billing unchanged submissions!
      if (subSha && vcRes.outcome !== 'skip_error') {
        lastVisualCheckedDigest = subSha;
      }
      return vcRes;
    };

    if (parsed.action === 'stop') {
      const remTurnsStop = budget.max_turns - turn;
      const elapsedWallStopS = priorSessionWallS + (performance.now() - sessionT0) / 1000;
      const effWallUsedS = Math.max(totalWallS, elapsedWallStopS);
      const remWallStopS = budget.wall_timeout_s - effWallUsedS;
      const remCpuStopS = budget.cpu_timeout_s - totalCpuS;
      const minTurnsReq = DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_remaining_turns;
      const completedTurnsForAvg = Math.max(1, modelCalls);
      const reqWallHeadroomS = Math.max(
        DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_wall_headroom_s,
        minTurnsReq * (effWallUsedS / completedTurnsForAvg),
      );
      const reqCpuHeadroomS = Math.max(
        DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_cpu_headroom_s,
        minTurnsReq * (totalCpuS / completedTurnsForAvg),
      );
      // 1) Symmetric metered pre-stop visual self-check fallback (deduplicated with post-submit check via lastVisualCheckedPassDigest)
      const vcRes = await runSymmetricSolveVisualCheck({
        triggerKind: 'pre_stop',
        submissionObj: lastSubmission,
        remTurnsNow: remTurnsStop,
      });
      if (vcRes) {
        // Enforce pauseOnIncompleteUsage strictly BEFORE continuing to another paid model turn (P0-3)!
        if (pauseOnIncompleteUsage && !usageComplete) {
          if (usedNativeToolCall && primaryToolCall) {
            pushTurnFeedback([{ type: 'text', text: 'Paused due to incomplete usage accounting in pre-stop visual check.' }], { isError: true });
          }
          stopReason = 'usage_incomplete_paused';
          lastTurnCompleted = turn;
          writeSessionState(lastTurnCompleted, 'paused');
          break;
        }
        if ((vcRes.outcome === 'needs_revision' || vcRes.outcome === 'physics_failed') && vcRes.feedback_text) {
          pushTurnFeedback([{ type: 'text', text: vcRes.feedback_text }], { isError: false });
          lastTurnCompleted = turn;
          writeSessionState(lastTurnCompleted, 'running');
          continue;
        }
      }
      // 2) Fallback one-time non-blocking zero-image reminder when solve_visual_check did not run
      if (
        mode === 'solve'
        && solveZeroImageSoftReminder !== false
        && !solveZeroImageReminderSent
        && !(pauseOnIncompleteUsage && !usageComplete)
        && Boolean(lastSubmission)
        && totalImagesDelivered === 0
        && budget.max_total_images > 0
        && budget.max_images_per_turn > 0
        && remTurnsStop >= minTurnsReq
        && (budget.wall_timeout_s <= 0 || remWallStopS > reqWallHeadroomS)
        && (budget.cpu_timeout_s <= 0 || (cpuComplete && remCpuStopS > reqCpuHeadroomS))
      ) {
        solveZeroImageReminderSent = true;
        const remMsg = [
          `[Turn ${turn}/${budget.max_turns} | visual_check_reminder | remaining_turns=${remTurnsStop}]`,
          'Your candidate is already saved via lab.submit(), but 0 visual comparison images have been inspected in this session.',
          "Before stopping, consider running one ctx.show(best_row, times_s=[...], compare=('rgb', 'staged', 'sim'), scale='contact_closeup') call across contact onset, active peak, and release/exit to verify whole-hand posture against Real RGB (call lab.submit(updated) if you refine it).",
          'Calling stop again will finish immediately with your saved submission.',
        ].join('\n');
        pushTurnFeedback([{ type: 'text', text: remMsg }], { isError: false });
        writeTranscript({ turn, role: 'visual_check_reminder', model_delivered_text: remMsg });
        lastTurnCompleted = turn;
        writeSessionState(lastTurnCompleted, 'running');
        continue;
      }
      stopSummary = parsed.summary;
      stopFindings = parsed.findings;
      if (Array.isArray(parsed.findings) && parsed.findings.length > 0) {
        relayFindingsAccumulator = [...parsed.findings];
      }
      if (usedNativeToolCall && primaryToolCall) {
        pushTurnFeedback([{ type: 'text', text: 'Session stopped cleanly.' }], { isError: false });
      }
      stopReason = 'explicit_stop';
      lastTurnCompleted = turn;
      writeSessionState(lastTurnCompleted, 'finished');
      break;
    }

    // Pause further paid dispatch if billing usage is incomplete in pilot mode
    if (pauseOnIncompleteUsage && !usageComplete) {
      if (usedNativeToolCall && primaryToolCall) {
        pushTurnFeedback([{ type: 'text', text: 'Paused due to incomplete usage accounting.' }], { isError: true });
      }
      stopReason = 'usage_incomplete_paused';
      lastTurnCompleted = turn;
      writeSessionState(lastTurnCompleted, 'paused');
      break;
    }

    if (parsed.action === 'invalid') {
      const remTurns = budget.max_turns - turn;
      const errText = `[Turn ${turn}/${budget.max_turns} | action_error | remaining_turns=${remTurns}]\n${parsed.error}`;
      pushTurnFeedback([{ type: 'text', text: errText }], { isError: true });
      writeTranscript({ turn, role: 'tool_error', model_delivered_text: errText });
      lastTurnCompleted = turn;
      writeSessionState(lastTurnCompleted, 'running');
      maybeAutoRelay(turn);
      if (remTurns <= 0) {
        stopReason = 'max_turns_reached';
        break;
      }
      continue;
    }

    if (parsed.action === 'materialize_case') {
      const remTurns = budget.max_turns - turn;
      if (mode !== 'research' || !execTurnTemplate?.lab_root) {
        const denyMsg = `[Turn ${turn}/${budget.max_turns} | materialize_denied | remaining_turns=${remTurns}]\nDynamic case materialization is prohibited in sealed solve mode.`;
        pushTurnFeedback([{ type: 'text', text: denyMsg }], { isError: true });
        writeTranscript({ turn, role: 'materialize_denied', request: parsed, model_delivered_text: denyMsg });
        lastTurnCompleted = turn;
        writeSessionState(lastTurnCompleted, 'running');
        maybeAutoRelay(turn);
        if (remTurns <= 0) {
          stopReason = 'max_turns_reached';
          break;
        }
        continue;
      }
      const remWallMat = budget.wall_timeout_s - totalWallS;
      const remCpuMat = budget.cpu_timeout_s - totalCpuS;
      if (remWallMat <= 0) {
        if (usedNativeToolCall && primaryToolCall) {
          pushTurnFeedback([{ type: 'text', text: 'Paused: wall timeout budget exhausted before materialize_case.' }], { isError: true });
        }
        stopReason = 'wall_budget_exhausted';
        writeSessionState(lastTurnCompleted, 'paused');
        break;
      }
      if (remCpuMat <= 0) {
        if (usedNativeToolCall && primaryToolCall) {
          pushTurnFeedback([{ type: 'text', text: 'Paused: CPU timeout budget exhausted before materialize_case.' }], { isError: true });
        }
        stopReason = 'cpu_budget_exhausted';
        writeSessionState(lastTurnCompleted, 'paused');
        break;
      }
      const mT0 = performance.now();
      let mRes;
      try {
        const matComputeCfg = {
          ...computeCfg,
          rpc_timeout_ms: Math.min(Number(computeCfg.rpc_timeout_ms || 360000), Math.max(5000, Math.ceil(remWallMat * 1000))),
        };
        mRes = runComputeCli(matComputeCfg, ['materialize-case'], {
          lab_root: execTurnTemplate.lab_root,
          base_case_id: parsed.base_case_id,
          branch_ref: parsed.branch_ref,
          start_step: parsed.start_step,
          start_reference_time_s: parsed.start_reference_time_s,
          checkpoint_id: parsed.checkpoint_id,
          end_reference_time_s: parsed.end_reference_time_s,
          upstream_controls_rel: parsed.upstream_controls_rel,
          draft_controls_rel: parsed.draft_controls_rel,
          research_desk_dir: execTurnTemplate.desk_dir,
          research_scratch_dir: execTurnTemplate.scratch_dir,
          public_out_root: execTurnTemplate.history_dir ? `${execTurnTemplate.history_dir}/dynamic_cases` : null,
          max_replay_steps: Math.max(0, budget.max_controlled_steps - totalSteps),
          stop_on_upstream_failure: Boolean(parsed.stop_on_upstream_failure),
          case_id: parsed.case_id,
        });
      } catch (mErr) {
        const mErrMsg = String(mErr?.message || mErr);
        mRes = { ok: false, error: mErrMsg, replay_steps_used: 0, cpu_s: null };
        cpuComplete = false;
        waveCpuComplete = false;
        if (/timed?\s*out/i.test(mErrMsg)) {
          timeoutCount += 1;
        } else {
          infraErrorCount += 1;
        }
      }
      const mDtS = Math.max(0, (performance.now() - mT0) / 1000);
      totalWallS += mDtS;
      materializeRpcRoundtripS += mDtS;
      if (!mRes?.ok) {
        failedRpcWallS += mDtS;
      }
      const mCpuVal = parseNonNegFinite(mRes?.cpu_s);
      if (mCpuVal !== null) {
        totalCpuS += mCpuVal;
      } else {
        cpuComplete = false;
        waveCpuComplete = false;
      }
      const usedM = Math.max(0, Number(mRes?.replay_steps_used || 0));
      totalMaterializeSteps += usedM;
      totalSteps += usedM;
      if (mRes?.ok && mRes?.case_id && !activeCaseIds.includes(String(mRes.case_id))) {
        activeCaseIds.push(String(mRes.case_id));
        waveBreadcrumbs.push(`Turn ${turn}: materialized dev case ${mRes.case_id} (branch=${parsed.branch_ref}, steps=${usedM})`);
      }
      const remStepsM = Math.max(0, budget.max_controlled_steps - totalSteps);
      const guardedM = guardResearchToolOutput(JSON.stringify(mRes, null, 2), toolMaxBytes);
      const deliveredM = `[Turn ${turn}/${budget.max_turns} | materialize_case | ok=${Boolean(mRes?.ok)} | replay_steps=${usedM} | steps=${totalSteps}/${budget.max_controlled_steps} | remaining_steps=${remStepsM} | remaining_turns=${remTurns}]\n${guardedM.text}`;
      pushTurnFeedback([{ type: 'text', text: deliveredM }], { isError: !mRes?.ok });
      writeTranscript({ turn, role: 'materialize_result', request: parsed, result: mRes, rpc_roundtrip_s: round3(mDtS), model_delivered_text: deliveredM });
      lastTurnCompleted = turn;
      writeSessionState(lastTurnCompleted, 'running');
      maybeAutoRelay(turn);
      if (remTurns <= 0) {
        stopReason = 'max_turns_reached';
        break;
      }
      continue;
    }

    if (parsed.action === 'source') {
      const remTurns = budget.max_turns - turn;
      if (mode !== 'research' || typeof sourceFn !== 'function') {
        const denyMsg = mode !== 'research'
          ? `[Turn ${turn}/${budget.max_turns} | source_denied | remaining_turns=${remTurns}]\nExternal source acquisition is prohibited in sealed solve mode. Use python or stop.`
          : `[Turn ${turn}/${budget.max_turns} | source_disabled | remaining_turns=${remTurns}]\nExternal source acquisition is disabled for this session. Use python or stop.`;
        pushTurnFeedback([{ type: 'text', text: denyMsg }], { isError: true });
        writeTranscript({ turn, role: 'source_denied', request: parsed, model_delivered_text: denyMsg });
        lastTurnCompleted = turn;
        writeSessionState(lastTurnCompleted, 'running');
        maybeAutoRelay(turn);
        if (remTurns <= 0) {
          stopReason = 'max_turns_reached';
          break;
        }
        continue;
      }
      const sT0 = performance.now();
      let srcRes;
      try {
        srcRes = await sourceFn(parsed);
        totalSourceCalls += 1;
        if (typeof sourceSyncFn === 'function') {
          await sourceSyncFn(srcRes);
        }
      } catch (srcErr) {
        srcRes = { ok: false, error: String(srcErr?.message || srcErr) };
      }
      const sDtS = Math.max(0, (performance.now() - sT0) / 1000);
      totalWallS += sDtS;
      sourceWaitS += sDtS;
      const rawJson = JSON.stringify(srcRes, null, 2);
      const guardedSrc = guardResearchToolOutput(rawJson, toolMaxBytes);
      const deliveredText = `[Turn ${turn}/${budget.max_turns} | source:${parsed.op} | ok=${Boolean(srcRes?.ok)} | cached=${Boolean(srcRes?.cached)} | remaining_turns=${remTurns}]\n${guardedSrc.text}`;
      pushTurnFeedback([{ type: 'text', text: deliveredText }], { isError: !srcRes?.ok });
      writeTranscript({
        turn,
        role: 'source_result',
        request: parsed,
        source_wait_s: round3(sDtS),
        raw_result_chars: rawJson.length,
        truncated: guardedSrc.truncated,
        model_delivered_text: deliveredText,
      });
      lastTurnCompleted = turn;
      writeSessionState(lastTurnCompleted, 'running');
      maybeAutoRelay(turn);
      if (remTurns <= 0) {
        stopReason = 'max_turns_reached';
        break;
      }
      continue;
    }

    // Resolve optional trusted workbench_alias ('w0' | 'worktree') in research mode
    let targetWbRoot = execTurnTemplate.workbench_root;
    if (parsed.workbench_alias) {
      if (mode === 'research' && workbenchAliases && workbenchAliases[parsed.workbench_alias]) {
        targetWbRoot = workbenchAliases[parsed.workbench_alias];
      } else {
        const remTurns = budget.max_turns - turn;
        const badAlias = `[Turn ${turn}/${budget.max_turns} | alias_error | remaining_turns=${remTurns}]\nUnknown or unauthorized workbench_alias ${JSON.stringify(parsed.workbench_alias)}. Allowed: ${JSON.stringify(Object.keys(workbenchAliases || {}))}.`;
        pushTurnFeedback([{ type: 'text', text: badAlias }], { isError: true });
        writeTranscript({ turn, role: 'alias_error', model_delivered_text: badAlias });
        lastTurnCompleted = turn;
        writeSessionState(lastTurnCompleted, 'running');
        maybeAutoRelay(turn);
        if (remTurns <= 0) {
          stopReason = 'max_turns_reached';
          break;
        }
        continue;
      }
    }

    const remWallRaw = budget.wall_timeout_s - totalWallS;
    const remCpuRaw = budget.cpu_timeout_s - totalCpuS;
    if (remWallRaw <= 0) {
      if (usedNativeToolCall && primaryToolCall) {
        pushTurnFeedback([{ type: 'text', text: 'Paused: wall timeout budget exhausted before python turn.' }], { isError: true });
      }
      stopReason = 'wall_budget_exhausted';
      writeSessionState(lastTurnCompleted, 'paused');
      break;
    }
    if (remCpuRaw <= 0) {
      if (usedNativeToolCall && primaryToolCall) {
        pushTurnFeedback([{ type: 'text', text: 'Paused: CPU timeout budget exhausted before python turn.' }], { isError: true });
      }
      stopReason = 'cpu_budget_exhausted';
      writeSessionState(lastTurnCompleted, 'paused');
      break;
    }
    const remWall = Math.max(1, Math.ceil(remWallRaw));
    const remCpu = Math.max(1, Math.ceil(remCpuRaw));
    const remImgSlot = Math.max(0, Math.min(budget.max_images_per_turn, budget.max_total_images - totalImagesDelivered));
    const callSeq = nextCallSeq;
    nextCallSeq += 1;
    const callId = `${sessionId}_c${callSeq}`;
    // Flush incremented next_call_seq BEFORE invoking exec-turn so crash/timeout resume never collides in TRIALS.jsonl (R12 P1-5)!
    writeSessionState(lastTurnCompleted, 'in_flight');
    const turnReq = {
      ...execTurnTemplate,
      ...(Array.isArray(execTurnTemplate?.case_ids) ? { case_ids: [...activeCaseIds] } : {}),
      workbench_root: targetWbRoot,
      session_id: sessionId,
      call_id: callId,
      reservation_id: `${callId}_r1`,
      mode,
      code: parsed.code,
      max_candidates: Math.max(0, budget.max_candidates - totalCands),
      max_controlled_steps: Math.max(0, budget.max_controlled_steps - totalSteps),
      max_images_per_turn: remImgSlot,
      wall_timeout_s: remWall,
      cpu_timeout_s: remCpu,
      native_workers: Math.max(1, Number(budget.native_workers || 1)),
    };
    let pyRes;
    const eT0 = performance.now();
    try {
      pyRes = runComputeCli(computeCfg, ['exec-turn'], turnReq);
    } catch (execErr) {
      const failDtS = Math.max(0, (performance.now() - eT0) / 1000);
      totalWallS += failDtS;
      execTurnRpcRoundtripS += failDtS;
      failedRpcWallS += failDtS;
      cpuComplete = false;
      waveCpuComplete = false;
      remoteWallComplete = false;
      waveRemoteWallComplete = false;
      remoteEvalCpuComplete = false;
      waveRemoteEvalCpuComplete = false;
      remotePrivateCpuComplete = false;
      waveRemotePrivateCpuComplete = false;
      const errMsgStr = String(execErr?.message || execErr);
      if (/timed?\s*out/i.test(errMsgStr)) {
        timeoutCount += 1;
      } else {
        infraErrorCount += 1;
      }
      writeTranscript({
        turn,
        role: 'python_exec_error',
        call_id: callId,
        rpc_roundtrip_s: round3(failDtS),
        remote_worker_wall_s: null,
        error: errMsgStr.slice(0, 1000),
      });
      if (usedNativeToolCall && primaryToolCall) {
        pushTurnFeedback([{ type: 'text', text: `exec-turn infrastructure error: ${errMsgStr.slice(0, 800)}` }], { isError: true });
      }
      stopReason = 'exec_error';
      writeProgress('error', turn);
      writeSessionState(lastTurnCompleted, 'error');
      if (execErr && typeof execErr === 'object') {
        execErr.stop_reason = stopReason;
        execErr.cost = buildCost();
        execErr.wave_cost = buildWaveCost(lastTurnCompleted);
      }
      throw execErr;
    }
    const execRpcDtS = Math.max(0, (performance.now() - eT0) / 1000);
    execTurnRpcRoundtripS += execRpcDtS;
    const remoteWallThis = parseNonNegFinite(pyRes.wall_s);
    if (remoteWallThis !== null) {
      remoteWorkerWallS += remoteWallThis;
    } else {
      remoteWallComplete = false;
      waveRemoteWallComplete = false;
    }
    // Never add local RPC wall and remote worker wall together! Use local monotonic roundtrip wall.
    totalWallS += execRpcDtS;
    const pyCpuVal = parseNonNegFinite(pyRes.cpu_s);
    if (pyCpuVal !== null) {
      totalCpuS += pyCpuVal;
    } else {
      cpuComplete = false;
      waveCpuComplete = false;
    }
    const pyEvalCpuVal = parseNonNegFinite(pyRes.eval_cpu_s);
    if (pyEvalCpuVal !== null) {
      remoteEvalCpuS += pyEvalCpuVal;
    } else {
      remoteEvalCpuComplete = false;
      waveRemoteEvalCpuComplete = false;
    }
    const pyPrivCpuVal = parseNonNegFinite(pyRes.private_cpu_s);
    if (pyPrivCpuVal !== null) {
      remotePrivateCpuS += pyPrivCpuVal;
    } else {
      remotePrivateCpuComplete = false;
      waveRemotePrivateCpuComplete = false;
    }
    totalCands += Number(pyRes.controlled_candidates || 0);
    totalSteps += Number(pyRes.controlled_steps || 0);
    if (pyRes.status === 'timeout') {
      lastWorkerInfraError = 'timeout';
      timeoutCount += 1;
      failedRpcWallS += execRpcDtS;
    } else if (pyRes.status === 'worker_error') {
      lastWorkerInfraError = 'infra_error';
      infraErrorCount += 1;
      failedRpcWallS += execRpcDtS;
    }
    let pauseAfterIncompleteBudget = false;
    if (pyRes.budget_accounting_incomplete === true) {
      cpuComplete = false;
      waveCpuComplete = false;
      if (pauseOnIncompleteUsage) {
        pauseAfterIncompleteBudget = true;
      }
    }
    if (pyRes.submission) {
      lastSubmission = pyRes.submission;
      lastWorkerInfraError = null;
      if (Array.isArray(pyRes.submission.findings) && pyRes.submission.findings.length > 0) {
        mergeUniqueFindings(relayFindingsAccumulator, pyRes.submission.findings.map(String));
      }
      if (pyRes.submission.summary) {
        stopSummary = String(pyRes.submission.summary);
      }
      waveBreadcrumbs.push(`Turn ${turn}: recorded submission (${pyRes.submission.track || 'method'})`);
    }
    if (Array.isArray(pyRes.file_accesses)) {
      const writes = pyRes.file_accesses
        .filter(a => a && (a.op === 'write' || a.op === 'write_npz' || a.op === 'write_image') && a.path)
        .map(a => String(a.path));
      if (writes.length > 0) {
        waveBreadcrumbs.push(`Turn ${turn}: wrote ${[...new Set(writes)].slice(0, 6).join(', ')}`);
      }
    }

    const remTurns = budget.max_turns - turn;
    const remCands = Math.max(0, budget.max_candidates - totalCands);
    const remSteps = Math.max(0, budget.max_controlled_steps - totalSteps);
    const rawStdout = String(pyRes.stdout || '');
    const rawErr = String(pyRes.error || '');
    const guardedOut = guardResearchToolOutput(rawStdout, toolMaxBytes);
    const guardedErr = guardResearchToolOutput(rawErr, Math.min(toolMaxBytes, 8192));
    const sentStdout = guardedOut.text;
    const sentErr = guardedErr.text;

    const availImgs = Array.isArray(pyRes.images) ? pyRes.images : [];
    const deliveredImgs = [];
    for (const img of availImgs.slice(0, remImgSlot)) {
      if (img && typeof img.data === 'string' && img.data) {
        deliveredImgs.push(img);
      }
    }
    totalImagesDelivered += deliveredImgs.length;
    const droppedImgCount = Math.max(0, Number(pyRes.total_available_images ?? availImgs.length) - deliveredImgs.length);

    const postSubmitZeroImageReminder = (
      mode === 'solve'
      && Boolean(pyRes.submission)
      && solveZeroImageSoftReminder !== false
      && !solvePostSubmitVisualHintSent
      && !solveZeroImageReminderSent
      && !solveVisualCheckPolicy.enabled
      && totalImagesDelivered === 0
      && budget.max_total_images > 0
      && budget.max_images_per_turn > 0
      && remTurns >= DEFAULT_SOLVE_VISUAL_REMINDER_POLICY.min_remaining_turns
    );
    if (postSubmitZeroImageReminder) {
      solvePostSubmitVisualHintSent = true;
    }

    // Immediate symmetric metered visual self-check right upon lab.submit() so early-submitting Solvers
    // get live blind posture feedback while turns remain AND can early-stop cleanly on PASS!
    let postSubmitVisualNote = '';
    let pauseAfterIncompleteVisualCheck = false;
    if (mode === 'solve' && Boolean(pyRes.submission?.controls_npz) && !pauseAfterIncompleteBudget) {
      const postVcRes = await runSymmetricSolveVisualCheck({
        triggerKind: 'post_submit',
        submissionObj: pyRes.submission,
        remTurnsNow: remTurns,
      });
      if (postVcRes) {
        if (pauseOnIncompleteUsage && !usageComplete) {
          pauseAfterIncompleteVisualCheck = true;
        } else if (
          postVcRes.outcome === 'pass'
          && postVcRes.status === 'PASS'
          && Number(postVcRes.cost_delta?.model_calls || 0) > 0
        ) {
          postSubmitVisualNote =
            'VISUAL_SELF_CHECK_PASSED: Both frozen physics and automated blind visual self-check PASSED for your submitted candidate. Call stop immediately to finish cleanly and minimize turns.';
        } else if ((postVcRes.outcome === 'needs_revision' || postVcRes.outcome === 'physics_failed') && postVcRes.feedback_text) {
          postSubmitVisualNote = postVcRes.feedback_text;
        }
      }
    }

    const feedbackLines = [
      `[Turn ${turn}/${budget.max_turns} | wb=${parsed.workbench_alias || 'default'} | status=${pyRes.status} | wall=${pyRes.wall_s}s | cpu=${pyRes.cpu_s}s | cands=${totalCands}/${budget.max_candidates} | steps=${totalSteps}/${budget.max_controlled_steps} | remaining_turns=${remTurns} | remaining_cands=${remCands} | remaining_steps=${remSteps}]`,
      sentStdout ? `STDOUT${guardedOut.truncated ? ` (guarded ${guardedOut.deliveredBytes}/${guardedOut.rawBytes} B)` : ''}:\n${sentStdout}` : '',
      sentErr ? `ERROR${guardedErr.truncated ? ` (guarded ${guardedErr.deliveredBytes}/${guardedErr.rawBytes} B)` : ''}:\n${sentErr}` : '',
      droppedImgCount > 0 ? `IMAGES_NOTE: delivered ${deliveredImgs.length}, dropped ${droppedImgCount} due to turn/session image budget.` : '',
      pyRes.submission ? `SUBMISSION_RECORDED: ${JSON.stringify(pyRes.submission)}` : '',
      postSubmitVisualNote,
      postSubmitZeroImageReminder
        ? "VISUAL_CHECK_REMINDER: Your candidate is saved, but 0 rendered comparison images have been inspected yet. Before stopping, call ctx.show(best_row, times_s=[onset, peak, release], compare=('rgb', 'staged', 'sim'), scale='contact_closeup') and ctx.kin.review_rollout(...) to verify whole-hand Real RGB fidelity (re-submit via lab.submit(updated) if you refine it)."
        : '',
    ].filter(Boolean);

    const userText = feedbackLines.join('\n');
    const userBlocks = [{ type: 'text', text: userText }];
    for (const img of deliveredImgs) {
      userBlocks.push({
        type: 'image',
        mimeType: img.mimeType || 'image/jpeg',
        data: img.data,
        ...(img.artifact_id ? { artifact_id: img.artifact_id } : {}),
        ...(img.path ? { source_path: img.path } : {}),
        ...(img.caption ? { caption: img.caption } : {}),
        ...(Array.isArray(img.times_s) ? { times_s: img.times_s } : {}),
      });
    }
    pushTurnFeedback(userBlocks, { isError: pyRes.status !== 'ok' });
    writeTranscript({
      turn,
      role: 'python_result',
      call_id: callId,
      workbench_alias: parsed.workbench_alias || 'default',
      workbench_file: pyRes.workbench_file || null,
      status: pyRes.status,
      raw_stdout_chars: rawStdout.length,
      delivered_stdout_chars: sentStdout.length,
      raw_error_chars: rawErr.length,
      delivered_error_chars: sentErr.length,
      delivered_images: deliveredImgs.map(im => ({ artifact_id: im.artifact_id || null, path: im.path || null, sha256: im.sha256 || null })),
      dropped_image_count: droppedImgCount,
      artifacts_dir: pyRes.artifacts_dir || null,
      usage_trace: pyRes.usage_trace || null,
      rpc_roundtrip_s: round3(execRpcDtS),
      remote_worker_wall_s: remoteWallThis !== null ? round3(remoteWallThis) : null,
      runner_stage_timing: pyRes.runner_stage_timing || null,
      code: typeof parsed.code === 'string' ? parsed.code.slice(0, 8192) : null,
    });

    lastTurnCompleted = turn;
    if (pauseAfterIncompleteBudget || pauseAfterIncompleteVisualCheck) {
      stopReason = pauseAfterIncompleteVisualCheck ? 'usage_incomplete_paused' : 'paused_incomplete_budget';
      writeProgress('paused', lastTurnCompleted);
      writeSessionState(lastTurnCompleted, 'paused');
      break;
    }
    writeSessionState(lastTurnCompleted, remTurns <= 0 ? 'finished' : 'running');
    maybeAutoRelay(turn);

    if (remTurns <= 0) {
      stopReason = 'max_turns_reached';
      break;
    }
  }

  // P1-4: If a solve arm encountered worker timeout/infra error and ended without any valid submission,
  // propagate 'timeout'/'infra_error' as stopReason so judge classifies the arm 'undecided' (never fake failure!).
  if (
    !lastSubmission
    && lastWorkerInfraError
    && (stopReason === 'max_turns_reached' || stopReason === 'explicit_stop' || stopReason === 'completed')
  ) {
    stopReason = lastWorkerInfraError;
  }

  const finalStateTag = (
    stopReason === 'paused_incomplete_budget'
    || stopReason === 'usage_incomplete_paused'
    || stopReason === 'wall_budget_exhausted'
  )
    ? 'paused'
    : 'finished';
  const finalTurnsInWave = Math.max(0, lastTurnCompleted - entryCounters.turnsCompletedPrev);
  const isZeroTurnBudgetPause = finalTurnsInWave === 0 && (
    stopReason === 'wall_budget_exhausted'
    || stopReason === 'cpu_budget_exhausted'
    || stopReason === 'input_token_budget_exhausted'
  );
  writeProgress(finalStateTag, lastTurnCompleted);
  if (!isZeroTurnBudgetPause) {
    writeSessionState(lastTurnCompleted, finalStateTag);
  }
  return {
    session_id: sessionId,
    mode,
    wave_index: waveIndex,
    auto_relay_count: autoRelayCount,
    context_archive_count: contextArchiveCount,
    active_case_ids: activeCaseIds,
    next_call_seq: nextCallSeq,
    submission: lastSubmission,
    stop_summary: stopSummary,
    stop_findings: stopFindings.length > 0 ? stopFindings : relayFindingsAccumulator,
    stop_reason: stopReason,
    cost: buildCost(),
    wave_cost: buildWaveCost(lastTurnCompleted),
  };
}

export async function runPairedSnapshotEvaluation(opts) {
  return executePairedSnapshotEvaluation(opts, {
    runMultiTurnSession,
    runComputeCli,
    runSsh,
    shQuote,
    copyDirCleanLocal,
    isTransientLlmError,
    solverSystemPrompt: SOLVER_SYSTEM_PROMPT,
  });
}

export async function runResearchOrchestrator(
  config,
  {
    mode = 'dry-run',
    resume = false,
    waveHandoff = false,
    snapshotId = null,
    frozenSnapshotDir = null,
    evalId = null,
    offline = false,
    llmFn = null,
    visualLlmFn = null,
    sourceFn = null,
  } = {},
) {
  if (mode !== 'dry-run' && mode !== 'pilot' && mode !== 'open-research' && mode !== 'eval-snapshot') {
    throw new Error(`Unsupported research mode ${JSON.stringify(mode)}; expected 'dry-run', 'pilot', 'open-research', or 'eval-snapshot'`);
  }
  const isOffline = Boolean(offline || config.offline);
  const doResume = Boolean(resume || config.resume);
  const doWaveHandoff = Boolean(waveHandoff || config.wave_handoff);
  const computeCfg = config.compute || {};
  if (isOffline && computeCfg.ssh_host) {
    throw new Error('Refusing --offline run with remote compute.ssh_host configured (offline mode forbids SSH/network)');
  }
  const labRoot = String(config.lab_root);
  const preflightPath = config.preflight_json ? String(config.preflight_json) : `${labRoot}/PREFLIGHT.json`;
  let preflight;
  if (computeCfg.ssh_host) {
    const probe = runSsh(computeCfg.ssh_host, `cat -- ${shQuote(preflightPath)}`);
    preflight = JSON.parse(probe.stdout);
  } else {
    if (!existsSync(preflightPath)) throw new Error(`Missing PREFLIGHT.json: ${preflightPath}`);
    preflight = JSON.parse(readFileSync(preflightPath, 'utf8'));
  }

  if (!preflight.ok) {
    throw new Error(`Refusing ${mode}: PREFLIGHT.json ok=false`);
  }
  const formalAbReady = Boolean(preflight.ready_for_formal_ab ?? preflight.ready_for_live_pilot);
  if (mode === 'pilot' && !formalAbReady) {
    throw new Error(
      `Refusing pilot: PREFLIGHT.json ready_for_live_pilot=false (mode=${preflight.preflight_mode}, blockers=${JSON.stringify(preflight.formal_pilot_blockers || [])})`,
    );
  }
  const allowUnisolatedOpen = Boolean(config.allow_unisolated_open_research);
  const openReady = allowUnisolatedOpen
    ? Boolean(preflight.ready_for_open_research_unisolated ?? preflight.ready_for_open_research)
    : Boolean(preflight.ready_for_open_research);
  if (mode === 'open-research' && !openReady) {
    throw new Error(
      `Refusing open-research: PREFLIGHT.json ready_for_open_research=false (mode=${preflight.preflight_mode}, blockers=${JSON.stringify(preflight.open_research_blockers || [])})`,
    );
  }

  // Early dispatch for --mode eval-snapshot BEFORE creating/touching research_session/, worktree/, or running any freeze!
  if (mode === 'eval-snapshot') {
    const rawScope = String(config.scope || 'same_clip_handoff_check').trim();
    const isUnseenOrFormalScope = rawScope === 'sealed_formal' || rawScope === 'unseen_video_transfer';
    const isBlindValScope = rawScope === 'blind_val_loop';
    const preStaticCases = preflight.cases && typeof preflight.cases === 'object' ? preflight.cases : {};
    const targetStaticRole = isUnseenOrFormalScope ? 'sealed' : (isBlindValScope ? 'blind_val' : 'dev');
    const preStaticRoleIds = Object.keys(preStaticCases).filter(k => preStaticCases[k]?.role === targetStaticRole);
    const hasExplicitSpecs = Array.isArray(config.eval_case_specs) && config.eval_case_specs.length > 0;
    const reqEvalIds = hasExplicitSpecs
      ? [...new Set(config.eval_case_specs.map(c => String(c.case_id)))]
      : (Array.isArray(config.eval_case_ids) && config.eval_case_ids.length > 0
          ? config.eval_case_ids.map(String)
          : (isBlindValScope && config.blind_val_cases
              ? Object.keys(config.blind_val_cases)
              : (!isUnseenOrFormalScope && !isBlindValScope && config.dev_cases ? Object.keys(config.dev_cases) : preStaticRoleIds)));

    // Fail-fast scope + role alignment BEFORE contacting remote CLI (loop-resolve-snapshot / resolve-*-cases)!
    let effAllowedRoles = Array.isArray(config.eval_allowed_roles) && config.eval_allowed_roles.length > 0
      ? config.eval_allowed_roles.map(r => String(r).trim().toLowerCase())
      : [targetStaticRole];
    if (isUnseenOrFormalScope || isBlindValScope) {
      const requestedRoles = [...new Set(
        reqEvalIds
          .map(cid => preStaticCases[cid]?.role)
          .filter(Boolean)
          .map(r => String(r).trim().toLowerCase()),
      )];
      if (requestedRoles.some(r => r !== targetStaticRole)) {
        effAllowedRoles = requestedRoles;
      } else if (reqEvalIds.length === 0 && Object.keys(preStaticCases).some(k => preStaticCases[k]?.role === 'dev')) {
        effAllowedRoles = ['dev'];
      }
    }
    const effScope = validatePairReportScope(rawScope, { allowedRoles: effAllowedRoles });
    if (reqEvalIds.length === 0) {
      throw new Error(`eval-snapshot has no authorized ${targetStaticRole} cases to evaluate`);
    }
    if (!isOffline && config.allow_mechanism_only_eval !== true) {
      if (effScope === 'sealed_formal' && !formalAbReady) {
        throw new Error(
          `Refusing live eval-snapshot (scope=sealed_formal): PREFLIGHT.json ready_for_live_pilot=false (mode=${preflight.preflight_mode}, blockers=${JSON.stringify(preflight.formal_pilot_blockers || [])})`,
        );
      }
      const unseenReady = (
        preflight.ready_for_unseen_transfer === true
        && Array.isArray(preflight.unseen_transfer_blockers)
        && preflight.unseen_transfer_blockers.length === 0
      );
      if (effScope === 'unseen_video_transfer' && !(formalAbReady || unseenReady)) {
        throw new Error(
          `Refusing live eval-snapshot (scope=unseen_video_transfer): PREFLIGHT.json ready_for_unseen_transfer=false (mode=${preflight.preflight_mode}, blockers=${JSON.stringify(preflight.unseen_transfer_blockers || preflight.formal_pilot_blockers || [])})`,
        );
      }
      const blindValReady = (
        preflight.ready_for_blind_val_loop === true
        && Array.isArray(preflight.blind_val_loop_blockers)
        && preflight.blind_val_loop_blockers.length === 0
      );
      if (effScope === 'blind_val_loop' && !blindValReady) {
        throw new Error(
          `Refusing live eval-snapshot (scope=blind_val_loop): PREFLIGHT.json ready_for_blind_val_loop=false (mode=${preflight.preflight_mode}, blockers=${JSON.stringify(preflight.blind_val_loop_blockers || [])})`,
        );
      }
    }
    const effSnapId = snapshotId || config.snapshot_id || null;
    const effFreezeDir = frozenSnapshotDir || config.frozen_snapshot_dir || null;
    if (!effSnapId && !effFreezeDir) {
      throw new Error('eval-snapshot requires --snapshot-id (or config.snapshot_id) or --frozen-snapshot (or config.frozen_snapshot_dir)');
    }
    const resolveArgs = ['loop-resolve-snapshot', '--root', labRoot];
    if (effSnapId) resolveArgs.push('--snapshot-id', String(effSnapId));
    if (effFreezeDir) resolveArgs.push('--freeze-dir', String(effFreezeDir));
    const snapInfo = runComputeCli(computeCfg, resolveArgs);
    // Single authoritative case authorization & integrity verifier (dev vs blind_val vs sealed/unseen).
    const resolverCmd = isUnseenOrFormalScope
      ? 'resolve-sealed-cases'
      : (isBlindValScope ? 'resolve-blind-val-cases' : 'resolve-dev-cases');
    const preCasesEval = runComputeCli(computeCfg, [resolverCmd, '--root', labRoot, '--cases', ...reqEvalIds]);
    if (!isOffline && config.live_authorized !== true && typeof llmFn !== 'function') {
      throw new Error('eval-snapshot refuses live model calls without --offline or explicit config.live_authorized=true');
    }

    const basePlanEval = preflight.sealed_pair_plan || {};
    const evalExpId = String(config.experiment_id || basePlanEval.experiment_id || `eval_${Date.now()}`);
    const effEvalId = validateEvalId(evalId || config.eval_id || `eval_${snapInfo.snapshot_id}_${Date.now()}`);
    const localArtRoot = config.local_state_dir
      ? resolve(String(config.local_state_dir))
      : (computeCfg.ssh_host ? resolve(process.cwd(), '.runs', `research_local_${evalExpId}`) : labRoot);
    // P1-12: Require explicit config.budget.solve on eval-snapshot (never silently fall back to 2-turn/1600-step defaults!)
    if (!config.budget || typeof config.budget.solve !== 'object' || config.budget.solve === null) {
      throw new Error('eval-snapshot requires explicit config.budget.solve (refusing silent fallback to DEFAULT_PILOT_BUDGET.solve)');
    }
    const evalBudget = normalizeBudget(config.budget.solve, DEFAULT_PILOT_BUDGET.solve);
    const evalLlmCfg = {
      provider: config.llm?.provider || 'openai-codex',
      model: config.llm?.model || 'gpt-6.3-astra',
      thinking: config.llm?.thinking || 'high',
      ...(config.llm?.transport !== undefined ? { transport: config.llm.transport } : {}),
      ...(config.llm?.auth_path !== undefined ? { auth_path: config.llm.auth_path } : {}),
      ...(config.llm?.models_path !== undefined ? { models_path: config.llm.models_path } : {}),
      ...(config.llm?.base_url !== undefined ? { base_url: config.llm.base_url } : {}),
      ...(config.llm?.api !== undefined ? { api: config.llm.api } : {}),
      ...(config.llm?.retry_delays_ms !== undefined ? { retry_delays_ms: config.llm.retry_delays_ms } : {}),
      ...(config.llm?.retry_max_attempts !== undefined ? { retry_max_attempts: config.llm.retry_max_attempts } : {}),
    };
    // Validate retry policy fail-closed BEFORE touching remote eval directories!
    resolveResearchLlmRetryPolicy(evalLlmCfg);
    const evalLlm = llmFn ?? (isOffline
      ? async () => ({
          text: JSON.stringify({ action: 'stop', summary: 'offline synthetic eval stop' }),
          usage: { input: 60, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 80 },
          usage_complete: true,
        })
      : req => invokeLlmBridge(req, config.llm_deps || {}));
    const evalVisLlm = visualLlmFn ?? (isOffline
      ? async () => ({
          text: JSON.stringify({ verdict: 'UNKNOWN', reason: 'offline synthetic visual stub' }),
          usage: { input: 40, output: 15, cacheRead: 0, cacheWrite: 0, totalTokens: 55 },
          usage_complete: true,
        })
      : evalLlm);

    const rawCaseRows = hasExplicitSpecs
      ? config.eval_case_specs.map((row, i) => ({
          case_id: String(row.case_id),
          seed: Number(row.seed ?? i),
        }))
      : reqEvalIds.map((cid, i) => ({
          case_id: cid,
          seed: Number(config.case_seeds?.[cid] ?? i),
        }));
    const caseSpecs = rawCaseRows.map(row => {
      const pc = preCasesEval[row.case_id] || {};
      return {
        case_id: row.case_id,
        seed: row.seed,
        start_state_sha256: pc.start_state_sha256 || null,
        expected_clocks_sha256: pc.expected_clocks_sha256 || null,
        public_case_sha256: pc.public_case_sha256 || null,
        evaluation_contract_sha256: pc.evaluation_contract_sha256 || null,
        evaluation_contract_canonical_sha256: pc.evaluation_contract_canonical_sha256 || null,
        n_control_steps: pc.n_control_steps !== undefined ? Number(pc.n_control_steps) : null,
        actual_window_s: pc.actual_window_s || null,
        reference_window_s: pc.reference_window_s || null,
      };
    });
    const maxCaseCtrlSteps = caseSpecs.reduce((mx, c) => Math.max(mx, Number(c.n_control_steps || 0)), 0);
    if (
      maxCaseCtrlSteps > 0
      && evalBudget.max_controlled_steps < maxCaseCtrlSteps
      && config.allow_partial_window_budget !== true
    ) {
      throw new Error(
        `eval-snapshot solve budget max_controlled_steps=${evalBudget.max_controlled_steps} < required case n_control_steps=${maxCaseCtrlSteps} (set allow_partial_window_budget=true to override explicitly)`,
      );
    }

    return runPairedSnapshotEvaluation({
      labRoot,
      evalRoot: `${labRoot}/eval/${effEvalId}`,
      evalId: effEvalId,
      experimentId: evalExpId,
      protocolDigest: String(preflight.protocol_digest || basePlanEval.protocol_digest || ''),
      parentCommit: String(preflight.parent_commit || ''),
      preflightMode: String(preflight.preflight_mode || 'mechanism_only'),
      scope: effScope,
      snapshotInfo: snapInfo,
      caseSpecs,
      solveBudget: evalBudget,
      computeCfg,
      sharedPublicHistoryDir: null,
      localArtifactsRoot: localArtRoot,
      requireLandlock: !isOffline && (isUnseenOrFormalScope || isBlindValScope || !allowUnisolatedOpen),
      allowedRoles: effAllowedRoles,
      offline: isOffline,
      researchCost: config.research_cost || null,
      pairKey: config.pair_key || null,
      skipVisual: Boolean(config.skip_visual),
      mechanismOnly: isOffline,
      solveVisualCheck: config.solve_visual_check ?? null,
      earlyStopOnRegression: Boolean(config.early_stop_on_regression) && effScope === 'blind_val_loop',
      pauseOnIncompleteUsage: resolvePauseOnIncompleteUsage('eval-snapshot', config, { scope: effScope, offline: isOffline }),
      requireFreshEvalRoot: true,
      llmFn: evalLlm,
      visualLlmFn: evalVisLlm,
      llmConfig: evalLlmCfg,
      emitFeedback: isUnseenOrFormalScope ? false : (config.emit_feedback !== false),
    });
  }

  // Bind dev, blind_val & sealed case IDs strictly from PREFLIGHT.json (refuse arbitrary unverified maps!)
  const preCases = preflight.cases && typeof preflight.cases === 'object' ? preflight.cases : {};
  const preDevIds = Object.keys(preCases).filter(k => preCases[k]?.role === 'dev');
  const preBlindValIds = Object.keys(preCases).filter(k => preCases[k]?.role === 'blind_val');
  const preSealedIds = Object.keys(preCases).filter(k => preCases[k]?.role === 'sealed');
  if (config.dev_cases) {
    const reqDev = Object.keys(config.dev_cases).sort();
    for (const cid of reqDev) {
      if (!preDevIds.includes(cid)) {
        throw new Error(`Unauthorized dev_case ${JSON.stringify(cid)} not present in PREFLIGHT.json`);
      }
    }
  }
  if (config.sealed_cases) {
    const reqSealed = Object.keys(config.sealed_cases).sort();
    for (const cid of reqSealed) {
      if (!preSealedIds.includes(cid)) {
        throw new Error(`Unauthorized sealed_case ${JSON.stringify(cid)} not present in PREFLIGHT.json`);
      }
    }
  }
  const devIds = config.dev_cases ? Object.keys(config.dev_cases) : preDevIds;
  const sealedIds = mode === 'open-research' ? [] : (config.sealed_cases ? Object.keys(config.sealed_cases) : preSealedIds);

  const effectiveLlm =
    llmFn
    ?? ((mode === 'dry-run' || isOffline)
      ? async () => ({
          text: JSON.stringify({ action: 'stop', summary: `${isOffline ? 'offline' : 'dry-run'} synthetic stop`, findings: ['synthetic verified'] }),
          usage: { input: 100, output: 30, cacheRead: 0, cacheWrite: 0, totalTokens: 130 },
          usage_complete: true,
        })
      : req => invokeLlmBridge(req, config.llm_deps || {}));

  const llmConfig = {
    provider: config.llm?.provider || 'openai-codex',
    model: config.llm?.model || 'gpt-6.3-astra',
    thinking: config.llm?.thinking || 'high',
    ...(config.llm?.transport !== undefined ? { transport: config.llm.transport } : {}),
    ...(config.llm?.auth_path !== undefined ? { auth_path: config.llm.auth_path } : {}),
    ...(config.llm?.models_path !== undefined ? { models_path: config.llm.models_path } : {}),
    ...(config.llm?.base_url !== undefined ? { base_url: config.llm.base_url } : {}),
    ...(config.llm?.api !== undefined ? { api: config.llm.api } : {}),
    ...(config.llm?.retry_delays_ms !== undefined ? { retry_delays_ms: config.llm.retry_delays_ms } : {}),
    ...(config.llm?.retry_max_attempts !== undefined ? { retry_max_attempts: config.llm.retry_max_attempts } : {}),
  };
  resolveResearchLlmRetryPolicy(llmConfig);
  const researchBudget = normalizeBudget(config.budget?.research, DEFAULT_PILOT_BUDGET.research);
  const solveBudget = normalizeBudget(config.budget?.solve, DEFAULT_PILOT_BUDGET.solve);
  const requireLandlock = !isOffline && (mode === 'pilot' || (mode === 'open-research' && !allowUnisolatedOpen));

  const basePlan = preflight.sealed_pair_plan || {};
  const experimentId = String(config.experiment_id || basePlan.experiment_id || `exp_${Date.now()}`);
  const localArtifactsRoot = config.local_state_dir ? resolve(String(config.local_state_dir)) : (computeCfg.ssh_host ? resolve(process.cwd(), '.runs', `research_local_${experimentId}`) : labRoot);
  let researchSessionId = String(config.session_id || `research_${experimentId}`);
  if (!doResume && !config.session_id) {
    let suffix = 1;
    let candidateSid = researchSessionId;
    while (existsSync(join(localArtifactsRoot, 'sessions', candidateSid))) {
      suffix += 1;
      candidateSid = `${researchSessionId}_r${suffix}`;
    }
    researchSessionId = candidateSid;
  }

  const researchWorktree = `${labRoot}/research_session/worktree`;
  const researchDesk = `${labRoot}/research_session/desk`;
  const researchScratch = `${labRoot}/research_session/scratch`;
  const researchHistoryDir = `${labRoot}/research_session/history`;
  const sharedPublicHistoryDir = `${labRoot}/public/history`;
  const publicSourceDir = `${labRoot}/public/source`;

  // Provision editable worktree + research-only history copy; NEVER wipe worktree/desk when resuming!
  if (computeCfg.ssh_host) {
    if (doResume) {
      runSsh(
        computeCfg.ssh_host,
        [
          `mkdir -p -- ${shQuote(dirname(researchWorktree))} ${shQuote(researchDesk)} ${shQuote(researchScratch)} ${shQuote(researchHistoryDir)}`,
          `if [ ! -d ${shQuote(researchWorktree)} ]; then cp -a -- ${shQuote(`${labRoot}/w0_base`)} ${shQuote(researchWorktree)}; fi`,
          `if [ -d ${shQuote(sharedPublicHistoryDir)} ]; then cp -an -- ${shQuote(`${sharedPublicHistoryDir}/.`)} ${shQuote(researchHistoryDir)} 2>/dev/null || cp -ru -- ${shQuote(`${sharedPublicHistoryDir}/.`)} ${shQuote(researchHistoryDir)}; fi`,
        ].join(' && '),
      );
    } else {
      runSsh(
        computeCfg.ssh_host,
        [
          `rm -rf -- ${shQuote(researchWorktree)} ${shQuote(researchDesk)} ${shQuote(researchScratch)} ${shQuote(researchHistoryDir)}`,
          `mkdir -p -- ${shQuote(dirname(researchWorktree))} ${shQuote(researchDesk)} ${shQuote(researchScratch)} ${shQuote(researchHistoryDir)}`,
          `cp -a -- ${shQuote(`${labRoot}/w0_base`)} ${shQuote(researchWorktree)}`,
          `if [ -d ${shQuote(sharedPublicHistoryDir)} ]; then cp -a -- ${shQuote(`${sharedPublicHistoryDir}/.`)} ${shQuote(researchHistoryDir)}; fi`,
        ].join(' && '),
      );
    }
  } else {
    if (doResume) {
      mkdirSync(researchDesk, { recursive: true });
      mkdirSync(researchScratch, { recursive: true });
      if (!existsSync(researchWorktree)) {
        copyDirCleanLocal(`${labRoot}/w0_base`, researchWorktree);
      }
      if (!existsSync(researchHistoryDir)) {
        if (existsSync(sharedPublicHistoryDir)) {
          copyDirCleanLocal(sharedPublicHistoryDir, researchHistoryDir);
        } else {
          mkdirSync(researchHistoryDir, { recursive: true });
        }
      } else if (existsSync(sharedPublicHistoryDir)) {
        // Non-destructively sync newly staged read-only public history without overwriting sources/ or dynamic_cases/
        spawnSync('cp', ['-Rn', '--', `${sharedPublicHistoryDir}/.`, researchHistoryDir], { encoding: 'utf8' });
      }
    } else {
      rmSync(researchDesk, { recursive: true, force: true });
      rmSync(researchScratch, { recursive: true, force: true });
      mkdirSync(researchDesk, { recursive: true });
      mkdirSync(researchScratch, { recursive: true });
      copyDirCleanLocal(`${labRoot}/w0_base`, researchWorktree);
      if (existsSync(sharedPublicHistoryDir)) {
        copyDirCleanLocal(sharedPublicHistoryDir, researchHistoryDir);
      } else {
        rmSync(researchHistoryDir, { recursive: true, force: true });
        mkdirSync(researchHistoryDir, { recursive: true });
      }
    }
  }

  const researchStatePath = join(localArtifactsRoot, 'sessions', researchSessionId, 'SESSION_STATE.json');
  let prevSourceReqUsed = 0;
  let prevSourceBytesUsed = 0;
  if (doResume && existsSync(researchStatePath)) {
    try {
      const prevSt = JSON.parse(readFileSync(researchStatePath, 'utf8'));
      prevSourceReqUsed = Math.max(0, Number(prevSt?.source_quota?.requests_used || 0));
      prevSourceBytesUsed = Math.max(0, Number(prevSt?.source_quota?.bytes_used || 0));
    } catch {
      // ignore unreadable prior state
    }
  }

  // Configure optional trusted host-side autonomous source acquisition (research session ONLY!)
  const srcCfg = config.sources || {};
  const sourcesEnabled = Boolean(srcCfg.enabled) && !isOffline;
  let effectiveSourceFn = isOffline ? null : sourceFn;
  let sourceClient = null;
  let localStageDir = computeCfg.ssh_host ? join(localArtifactsRoot, 'research_sources_stage') : researchHistoryDir;
  const syncedRemoteSourceShas = new Map();
  if (!effectiveSourceFn && sourcesEnabled) {
    sourceClient = createSourceClient({
      enabled: true,
      allowedProviders: srcCfg.allowed_providers || ['arxiv', 'github', 'huggingface'],
      extraAllowedHosts: srcCfg.extra_allowed_hosts || [],
      customProviders: srcCfg.custom_providers || {},
      maxRequests: researchBudget.max_source_requests,
      maxBytes: researchBudget.max_source_bytes,
      initialUsedRequests: prevSourceReqUsed,
      initialUsedBytes: prevSourceBytesUsed,
      restoreStagedIndex: doResume,
      cacheDir: join(localArtifactsRoot, 'source_cache'),
      stageDir: localStageDir,
      ledgerPath: join(localArtifactsRoot, 'SOURCE_LEDGER.jsonl'),
      pendingApprovalsPath: join(localArtifactsRoot, 'PENDING_APPROVALS.json'),
      forbiddenTokens: [...sealedIds, ...preBlindValIds, ...(srcCfg.forbidden_tokens || [])],
      fetchFn: srcCfg.fetchFn || globalThis.fetch,
    });
    effectiveSourceFn = action => sourceClient.handleAction(action);
  }
  const sourceSyncFn = computeCfg.ssh_host && sourceClient
    ? async () => syncStagedSourcesToRemote(computeCfg.ssh_host, localStageDir, researchHistoryDir, sourceClient.getStagedIndex(), syncedRemoteSourceShas)
    : null;
  if (doResume && sourceSyncFn && sourceClient.getStagedIndex().length > 0) {
    await sourceSyncFn();
  }

  // On new wave handoff OR fresh/replaced research session (!doResume), archive & clear any leftover
  // scratch/RESEARCH_SUBMISSION.json so a new wave/session NEVER silently re-submits an earlier wave's selection!
  if (doWaveHandoff || !doResume) {
    const prevSubPath = `${researchScratch}/RESEARCH_SUBMISSION.json`;
    const archSubPath = `${researchScratch}/PREV_WAVE_SUBMISSION_${Date.now()}.json`;
    if (computeCfg.ssh_host) {
      runSsh(computeCfg.ssh_host, `if [ -f ${shQuote(prevSubPath)} ]; then mv -- ${shQuote(prevSubPath)} ${shQuote(archSubPath)}; fi`);
    } else if (existsSync(prevSubPath)) {
      renameSync(prevSubPath, archSubPath);
    }
  }

  // 1) Research session on authorized dev case(s) ONLY (never blind_val or sealed!)
  const sourceLine = (!isOffline && (sourcesEnabled || typeof effectiveSourceFn === 'function'))
    ? `External source acquisition is ENABLED (providers: ${JSON.stringify(srcCfg.allowed_providers || ['arxiv', 'github', 'huggingface'])}, quota: max_requests=${researchBudget.max_source_requests}, max_bytes=${researchBudget.max_source_bytes}).`
    : 'External source acquisition is disabled for this session.';
  const corpusSummaries = readResearchCorpusSummaries(computeCfg, researchHistoryDir, { runSsh, shQuote });
  const researchOpen = buildResearchOpeningPrompt({
    devIds,
    corpusPanoramaLine: corpusSummaries.panoramaLine,
    corpusIndexLine: corpusSummaries.indexLine,
    devFailurePanoramaLine: corpusSummaries.devFailurePanoramaLine,
    sourceLine,
    researchBudget,
    openResearchGoal: config.open_research_goal || '',
    researchProtocol: config.research_protocol || '',
    evalScope: config.eval_scope || config.scope || '',
    blindValCount: Number(config.blind_val_count || preBlindValIds.length || 0),
  });

  const researchOut = await runMultiTurnSession({
    sessionId: researchSessionId,
    experimentId,
    mode: 'research',
    systemPrompt: RESEARCH_SYSTEM_PROMPT,
    openingPrompt: researchOpen,
    turnBudget: researchBudget,
    computeCfg,
    execTurnTemplate: {
      trials_path: `${labRoot}/TRIALS.jsonl`,
      lab_root: labRoot,
      case_ids: devIds,
      workbench_root: researchWorktree,
      parent_version: String(preflight.parent_commit || ''),
      desk_dir: researchDesk,
      scratch_dir: researchScratch,
      history_dir: researchHistoryDir,
      feedback_dir: `${labRoot}/public/research_feedback`,
      source_dir: publicSourceDir,
      worktree_dir: researchWorktree,
      require_landlock: requireLandlock,
    },
    workbenchAliases: { w0: `${labRoot}/w0_base`, worktree: researchWorktree },
    sourceFn: effectiveSourceFn,
    sourceSyncFn,
    sourceQuotaFn: sourceClient ? () => sourceClient.remainingQuota() : null,
    transcriptPath: join(localArtifactsRoot, 'sessions', researchSessionId, 'TRANSCRIPT.jsonl'),
    progressPath: join(localArtifactsRoot, 'sessions', researchSessionId, 'PROGRESS.json'),
    statePath: researchStatePath,
    resume: doResume,
    waveHandoff: doWaveHandoff,
    pauseOnIncompleteUsage: resolvePauseOnIncompleteUsage(mode, config, { offline: isOffline }),
    contextConfig: config.context || null,
    priorAuditNotes: Array.isArray(config.prior_audit_notes) ? config.prior_audit_notes : [],
    llmFn: effectiveLlm,
    llmConfig,
  });

  // 2) Immutable per-wave freeze FIRST under freeze_waves/<tag>/ (so all embedded paths stay permanently immutable!),
  //    then sync writable latest mirror to freeze/ and lock freeze_waves/<tag>/ read-only (NEVER overwrites prior waves!).
  const baseWaveTag = `wave_${String(researchOut.wave_index || 1).padStart(2, '0')}`;
  let effectiveWaveTag = baseWaveTag;
  let freezeWaveDir = `${labRoot}/freeze_waves/${effectiveWaveTag}`;
  const freezeDir = `${labRoot}/freeze`;
  if (computeCfg.ssh_host) {
    const allocOut = runSsh(
      computeCfg.ssh_host,
      [
        `mkdir -p -- ${shQuote(`${labRoot}/freeze_waves`)}`,
        `tag=${shQuote(baseWaveTag)}`,
        `target=${shQuote(`${labRoot}/freeze_waves`)}/"$tag"`,
        `rev=1`,
        `while [ -e "$target" ]; do rev=$((rev + 1)); tag=${shQuote(baseWaveTag)}"_r$rev"; target=${shQuote(`${labRoot}/freeze_waves`)}/"$tag"; done`,
        `mkdir -p -- "$target"`,
        `printf '%s\\n' "$tag"`,
      ].join(' && '),
    );
    const chosenTag = String(allocOut.stdout || '').trim().split('\n').pop()?.trim();
    if (!chosenTag) {
      throw new Error(`Failed to allocate immutable freeze_waves tag under ${labRoot}/freeze_waves`);
    }
    effectiveWaveTag = chosenTag;
    freezeWaveDir = `${labRoot}/freeze_waves/${effectiveWaveTag}`;
  } else {
    mkdirSync(`${labRoot}/freeze_waves`, { recursive: true });
    let rev = 1;
    while (existsSync(freezeWaveDir)) {
      rev += 1;
      effectiveWaveTag = `${baseWaveTag}_r${rev}`;
      freezeWaveDir = `${labRoot}/freeze_waves/${effectiveWaveTag}`;
    }
    mkdirSync(freezeWaveDir, { recursive: true });
  }

  const freezeArgs = ['freeze', '--root', labRoot, '--worktree', researchWorktree, '--desk', researchDesk, '--scratch', researchScratch, '--out', freezeWaveDir];
  if (researchOut.submission) {
    freezeArgs.push('--submission-json', `${researchScratch}/RESEARCH_SUBMISSION.json`);
  }
  const snap = runComputeCli(computeCfg, freezeArgs);

  // Mirror latest view to freeze/ and lock immutable freezeWaveDir read-only (grouped braces prevent || true swallowing cp failures!)
  if (computeCfg.ssh_host) {
    runSsh(
      computeCfg.ssh_host,
      [
        `rm -rf -- ${shQuote(freezeDir)}`,
        `cp -a -- ${shQuote(freezeWaveDir)} ${shQuote(freezeDir)}`,
        `{ chmod -R a-w -- ${shQuote(freezeWaveDir)} 2>/dev/null || true; }`,
      ].join(' && '),
    );
  } else {
    copyDirCleanLocal(freezeWaveDir, freezeDir);
  }
  snap.freeze_wave_dir = freezeWaveDir;
  snap.freeze_wave_tag = effectiveWaveTag;
  snap.wave_index = researchOut.wave_index;
  if (existsSync(researchStatePath)) {
    try {
      const stDoc = JSON.parse(readFileSync(researchStatePath, 'utf8'));
      stDoc.last_freeze_summary = {
        wave_index: researchOut.wave_index,
        snapshot_id: effectiveWaveTag,
        freeze_wave_dir: freezeWaveDir,
        gate_passed: Boolean(snap.gate_passed),
        has_method_deliverable: Boolean(snap.has_method_deliverable),
        has_substantive_deliverable: Boolean(snap.has_substantive_deliverable),
        has_w1_diff: Boolean(snap.has_w1_diff),
        a1_files: Object.keys(snap.a1_files || {}),
        negative_findings_count: Number(snap.negative_findings_count || 0),
        changed_files: snap.changed_files || [],
        added_files: snap.added_files || [],
        dev_candidates: snap.dev_candidates || [],
      };
      const stTmp = `${researchStatePath}.tmp`;
      writeFileSync(stTmp, JSON.stringify(stDoc, null, 2) + '\n', 'utf8');
      renameSync(stTmp, researchStatePath);
    } catch {
      // ignore non-fatal state enrichment error
    }
  }

  // Build sealed PAIR_PLAN.json & run cold-start A vs B via shared runPairedSnapshotEvaluation (P1-8 & P1-13)
  const protocolDigest = String(preflight.protocol_digest || basePlan.protocol_digest || '');
  const sealedCaseSpecs = (basePlan.cases || []).filter(c => sealedIds.includes(c.case_id));
  const shouldRunPair = Boolean(
    mode !== 'open-research'
    && snap.gate_passed
    && (snap.has_substantive_deliverable ?? snap.has_explicit_deliverable)
    && sealedIds.length > 0
  );
  let sessionCosts = {};
  let judgeResults = [];

  if (shouldRunPair) {
    const pairOut = await runPairedSnapshotEvaluation({
      labRoot,
      evalRoot: labRoot,
      evalId: null,
      experimentId,
      protocolDigest,
      parentCommit: String(preflight.parent_commit || ''),
      preflightMode: String(preflight.preflight_mode || 'mechanism_only'),
      scope: 'sealed_formal',
      snapshotInfo: {
        snapshot_id: effectiveWaveTag,
        freeze_dir: freezeWaveDir,
        snapshot_json: `${freezeWaveDir}/RESEARCH_SNAPSHOT.json`,
        w0_base_dir: `${labRoot}/w0_base`,
        frozen_w1_dir: snap.frozen_w1_dir,
        frozen_a1_dir: snap.frozen_a1_dir,
        w0_tree_sha256: snap.w0_tree_sha256 || preflight.w0_base?.tree_sha256 || null,
        w1_tree_sha256: snap.w1_tree_sha256 || null,
        a1_tree_sha256: snap.a1_tree_sha256 || null,
        has_w1_diff: Boolean(snap.has_w1_diff),
        a1_files: snap.a1_files || {},
        delivered_workbench_files: snap.delivered_workbench_files || [],
      },
      caseSpecs: sealedCaseSpecs,
      solveBudget,
      computeCfg,
      sharedPublicHistoryDir,
      localArtifactsRoot,
      requireLandlock,
      allowedRoles: ['sealed'],
      offline: isOffline,
      skipVisual: mode === 'dry-run' || Boolean(config.skip_visual),
      mechanismOnly: mode === 'dry-run' || isOffline,
      solveVisualCheck: (mode === 'dry-run' || isOffline) ? false : (config.solve_visual_check ?? null),
      pauseOnIncompleteUsage: resolvePauseOnIncompleteUsage(mode, config, { scope: 'sealed_formal', offline: isOffline }),
      requireFreshEvalRoot: false,
      sessionIdPrefix: 'solve',
      transcriptsSubdir: 'sessions',
      writeEvalSummary: false,
      runReport: false,
      emitFeedback: false,
      llmFn: effectiveLlm,
      visualLlmFn: visualLlmFn || effectiveLlm,
      llmConfig,
    });
    sessionCosts = pairOut.session_costs || {};
    judgeResults = pairOut.judge_results || [];
  } else if (sealedIds.length > 0) {
    const pairPlan = {
      schema: 'trajectory.research_pair_plan.v1',
      scope: 'sealed_formal',
      experiment_id: experimentId,
      parent_commit: String(preflight.parent_commit || ''),
      protocol_digest: protocolDigest,
      preflight_mode: String(preflight.preflight_mode || 'mechanism_only'),
      expected_workbench_digests: {
        A: snap.w0_tree_sha256 || preflight.w0_base?.tree_sha256 || null,
        B: snap.w1_tree_sha256 || null,
      },
      cases: sealedCaseSpecs,
    };
    if (computeCfg.ssh_host) {
      runSsh(computeCfg.ssh_host, `cat > ${shQuote(`${labRoot}/PAIR_PLAN.json`)}`, {
        input: JSON.stringify(pairPlan, null, 2) + '\n',
      });
    } else {
      writeFileSync(`${labRoot}/PAIR_PLAN.json`, JSON.stringify(pairPlan, null, 2) + '\n', 'utf8');
    }
  }

  const pilotSummary = {
    schema: 'trajectory.research_pilot_summary.v2',
    mode,
    resume: doResume,
    wave_index: researchOut.wave_index,
    experiment_id: experimentId,
    research_session_id: researchSessionId,
    protocol_digest: protocolDigest,
    active_dev_case_ids: researchOut.active_case_ids || devIds,
    research_cost: researchOut.cost,
    research_wave_cost: researchOut.wave_cost,
    research_stop_reason: researchOut.stop_reason,
    research_stop_summary: researchOut.stop_summary,
    research_stop_findings: researchOut.stop_findings,
    sources_quota: sourceClient ? sourceClient.remainingQuota() : null,
    sources_staged_count: sourceClient ? sourceClient.getStagedIndex().length : 0,
    pending_approvals_count: sourceClient ? sourceClient.getPendingApprovals().length : 0,
    freeze_snapshot: snap,
    session_costs: sessionCosts,
    judge_results: judgeResults,
  };
  const summaryFile = mode === 'open-research' ? `${labRoot}/OPEN_RESEARCH_SUMMARY.json` : `${labRoot}/PILOT_SUMMARY.json`;
  const waveSummaryFile = mode === 'open-research'
    ? `${labRoot}/OPEN_RESEARCH_SUMMARY_${effectiveWaveTag}.json`
    : `${labRoot}/PILOT_SUMMARY_${effectiveWaveTag}.json`;
  const summaryPayload = JSON.stringify(pilotSummary, null, 2) + '\n';
  if (computeCfg.ssh_host) {
    runSsh(computeCfg.ssh_host, `cat > ${shQuote(summaryFile)} && cp -a -- ${shQuote(summaryFile)} ${shQuote(waveSummaryFile)}`, {
      input: summaryPayload,
    });
  } else {
    writeFileSync(summaryFile, summaryPayload, 'utf8');
    writeFileSync(waveSummaryFile, summaryPayload, 'utf8');
  }
  if (mode === 'open-research' || sealedIds.length === 0) {
    return {
      pilot_summary: pilotSummary,
      report: {
        schema: 'trajectory.research_open_report.v1',
        mode,
        experiment_id: experimentId,
        capability_gain_proven: false,
        verdict: 'OPEN_RESEARCH_COMPLETE',
        has_dev_candidates: Boolean(snap.has_dev_candidates),
        dev_candidates: snap.dev_candidates || [],
        has_method_deliverable: Boolean(snap.has_method_deliverable),
        negative_finding_path: snap.negative_finding_path || null,
        gate_passed: Boolean(snap.gate_passed),
        research_stop_reason: researchOut.stop_reason,
      },
    };
  }
  const report = runComputeCli(computeCfg, ['report', '--root', labRoot, '--pair-plan', `${labRoot}/PAIR_PLAN.json`]);
  return { pilot_summary: pilotSummary, report };
}

async function main() {
  const { values } = parseArgs({
    options: {
      config: { type: 'string' },
      mode: { type: 'string', default: 'dry-run' },
      resume: { type: 'boolean', default: false },
      'wave-handoff': { type: 'boolean', default: false },
      'snapshot-id': { type: 'string' },
      'frozen-snapshot': { type: 'string' },
      'eval-id': { type: 'string' },
      'solve-visual-check': { type: 'boolean' },
      'solve-visual-max-checks': { type: 'string' },
      offline: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  });
  if (!values.config) {
    throw new Error(
      'Usage: node pi/research.mjs --config <LAB_CONFIG.json> --mode <dry-run|pilot|open-research|eval-snapshot> [--resume] [--wave-handoff] [--snapshot-id <ID>] [--frozen-snapshot <DIR>] [--eval-id <ID>] [--solve-visual-check] [--solve-visual-max-checks <N>] [--offline]',
    );
  }
  const cfg = JSON.parse(readFileSync(resolve(String(values.config)), 'utf8'));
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
  const out = await runResearchOrchestrator(cfg, {
    mode: String(values.mode || 'dry-run'),
    resume: Boolean(values.resume),
    waveHandoff: Boolean(values['wave-handoff']),
    snapshotId: values['snapshot-id'] ? String(values['snapshot-id']) : null,
    frozenSnapshotDir: values['frozen-snapshot'] ? String(values['frozen-snapshot']) : null,
    evalId: values['eval-id'] ? String(values['eval-id']) : null,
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
