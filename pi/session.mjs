import { existsSync, lstatSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { resolve, dirname } from 'node:path';
import { createJiti } from 'jiti';
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from '@earendil-works/pi-coding-agent';
import { domainTools, invokeDomain, invokeInternalRepairRead, canonical, parseEnvelope, sanitizeBlindText } from './domain.mjs';
import { verifyController } from './release.mjs';
import { localModelRuntime } from './model_runtime.mjs';
import {
  assertModelCapabilities,
  assertProviderAuthConfigured,
  defaultTransportForProvider,
  formatProviderPreflightSummary,
  isCodexSubscriptionProvider,
  normalizeProvider,
  sanitizeCredentialPathForProvider,
} from './provider_auth.mjs';
import { invokeLlmBridge } from './llm_bridge.mjs';
import {
  buildAuthoritativeCompactionBinding,
  contextSettings,
  extractProviderInputTokens,
  isFinishDeliveryResult,
  projectBoundedWorkingMemory,
  reduceReceipt,
  trajectoryContext,
} from './context.mjs';
import { bindModelBudget, chargeTool, verifyBudgetBinding } from './budget.mjs';
import {
  PRODUCTION_SANDBOX_REUSE_GUIDE,
  TURN1_RECON_GUIDANCE,
  WORKBENCH_META_AND_CONVENTIONS,
  WORKBENCH_PITFALLS,
  buildWorkbenchKinReference,
  resolveWorkbenchPromptRouting,
} from './workbench_prompt_reference.mjs';

const here = dirname(new URL('.', import.meta.url).pathname);

export function buildSystemPrompt(routingOrSummary = null) {
  const routing = routingOrSummary === null || routingOrSummary === undefined
    ? { hand3dGtAvailable: true, hasPassiveMechanisms: true }
    : resolveWorkbenchPromptRouting(routingOrSummary);
  const isStrongPrior = routing.hand3dGtAvailable !== false;
  const kinReference = buildWorkbenchKinReference({
    hand3dGtAvailable: routing.hand3dGtAvailable,
    hasPassiveMechanisms: routing.hasPassiveMechanisms,
  });
  const missionAnchor = isStrongPrior
    ? `Real RGB demonstration video is ground truth (Stage 3 \`'ref'\` is only a kinematic prior).`
    : `Real RGB demonstration video is the sole visual ground truth (Stage-3 hand tracks are noisy monocular estimates; compare Real RGB directly against Candidate Sim and do not waste image width or effort inspecting \`'staged'\`).`;
  const showCompareExpr = isStrongPrior ? `compare=('rgb', 'staged', 'sim')` : `compare=('rgb', 'sim')`;
  const showVisionLine = isStrongPrior
    ? `  - \`rec = ctx.show(row, times_s=[t0, t1], *, compare=('rgb', 'staged', 'sim'), scale='manipulation')\` -> 3-way Real RGB vs Stage 3 vs Candidate Sim (pass \`scale='contact_closeup'\` for close contact checks; \`contact_plan\` is optional)`
    : `  - \`rec = ctx.show(row, times_s=[t0, t1], *, compare=('rgb', 'sim'), scale='manipulation')\` -> 2-way Real RGB vs Candidate Sim (pass \`compare=('rgb', 'sim', 'top')\` when checking clearance/depth, \`scale='contact_closeup'\` for close contact checks; omit \`'staged'\`; \`contact_plan\` is optional)`;
  const watchVisionLine = isStrongPrior
    ? `  - \`ctx.watch(t0, t1, *, mode='rgb_and_staged', ref=None)\` (supports \`mode='rgb'\` for pure Real RGB filmstrip, \`mode='rgb_and_candidate'\` with \`ref=row\`, or \`mode='rgb_and_staged'\`)`
    : `  - \`ctx.watch(t0, t1, *, mode='rgb', ref=None)\` (use \`mode='rgb'\` for pure Real RGB filmstrips or \`mode='rgb_and_candidate'\` with \`ref=row\`; skip \`'staged'\`)`;
  const startStepLine = isStrongPrior
    ? `1. **Start**. Reuse the opening \`baseline_eval\` with \`ctx.load_batch(batch_ref)\` when it covers the same head and window. Otherwise evaluate \`ctx.base()\`. Check the first failure, \`ctx.intent(t0, t1, include_staged_reference=True)\` and Real RGB.`
    : `1. **Start**. Reuse the opening \`baseline_eval\` with \`ctx.load_batch(batch_ref)\` when it covers the same head and window. Otherwise evaluate \`ctx.base()\`. Inspect the Real RGB demonstration first via \`ctx.watch(..., mode='rgb')\` alongside the first failure and \`ctx.intent(t0, t1)\`.`;
  const visualCommitLine = isStrongPrior
    ? `3. **3-way visual check & incremental \`commit\`**: Before committing across a contact transition, call \`ctx.show(row, times_s=[...], compare=('rgb', 'staged', 'sim'))\`. Then call \`commit\` and advance incrementally at natural phase boundaries.`
    : `3. **RGB-vs-Sim visual check & incremental \`commit\`**: Before committing across a contact transition, call \`ctx.show(row, times_s=[...], compare=('rgb', 'sim'))\` (add \`'top'\` when checking clearance). Then call \`commit\` and advance incrementally at natural phase boundaries.`;
  return `Synthesize and physically repair Pass 2 bimanual manipulation trajectories from the committed head until \`task_end\` (or \`stop_after_reference_s\`) is committed and \`finish\` completes independent unassisted replay.

## 1. Mission & Success Criteria (Highest Priority)
- **Offline video-to-dataset fidelity**: ${missionAnchor} Success requires BOTH:
  1. **Frozen EvaluationContract physics acceptance** through \`task_end\` in independent unassisted float64 MuJoCo replay.
  2. **Whole-hand visual & kinematic fidelity to Real RGB**: natural wrist pose & elevation, accurate functional contact placement, arm reachability (when enforced on robot-arm scenes), and **faithful posture across EVERY kinematic chain (including all non-contact idle chains)** — never trade object tolerances for unnatural wrist twists or distorted idle chains.
- **No administrative busywork**: Physics acceptance (\`eval_native\` / \`FINAL_REVIEW.json\`) and independent blind visual checks (pre-commit \`midrun_visual_check\` + \`finish\` blind review) run automatically. \`ctx.goal\` is strictly optional (use \`ctx.goal.status()\` to read committed progress vs \`task_end_reference_s\`); do **not** spend turns creating \`operational_goals\`, \`contact_plan\` tables, or \`solver_hypotheses\` forms. Once physics and Real RGB visual fidelity are acceptable, \`commit\` and advance immediately.

## 2. Exact High-Frequency Workbench API (\`python\` tool)
Preloaded globals: \`ctx\`, \`np\`, \`mujoco\`, \`math\`, \`json\`, \`Rotation\`, \`Pose\`, \`diff_contacts\`, \`normalize_contact_plan\`, \`compute_contact_plan_digest\`.
Attributes: \`ctx.model\`, \`ctx.data\`, \`ctx.meta\` (read-only dict — use \`ctx.meta['opening_summary']\`, \`ctx.meta['phase_contract']\`, \`ctx.meta['phase_contract_breakpoints_s']\`, \`ctx.meta['embodiment_card']\`, \`ctx.meta['eval_native_params']\`), \`ctx.workspace\`, \`ctx.goal\`, \`ctx.math\` (\`quat_slerp_wxyz\`, \`quat_hemisphere_align\`, \`smoothstep\`, \`mj_jac_view\`, \`mesh_local_points(ctx.model, body_id, include_primitives=True)\`), \`ctx.kin\`.
${WORKBENCH_META_AND_CONVENTIONS}

- **Candidates & High-Level White-Box Edits (immutable, zero implicit smoothing, \`EditOutcome\` auto-unwraps in \`eval_native\`)**:
  - \`c0 = ctx.base(cid=None, *, tail=None)\` -> \`Candidate\`. The final physical step may extend past the exact reference end.
  - \`c.edit_window(t_range, ramp_s=0.05, wrist_delta=None, joint_delta=None)\` -> \`EditOutcome\` (simultaneous smooth-ramped wrist \`{side: [dx,dy,dz] | [dx,dy,dz,rx,ry,rz] | {pos, rotvec, frame, pivot}}\` + joint \`{chain_id_or_actuator: delta_rad}\` with bound-clipping telemetry; \`out.ok\`, \`out.reason\`, \`out.cand\`, \`out.brief()\`, chainable)
  - \`c.blend_window(other, t_range, alpha=1.0, ramp_s=0.05, scope='all')\` -> \`EditOutcome\` (SLERP-consistent blend toward \`Candidate\`/\`EditOutcome\`/\`'base'\`/\`'video'\`; use \`scope=['chain_3', 'chain_4']\` or \`'wrists'\` to restore idle chains/wrists to Real RGB \`'video'\` in 1 line)
  - Low-level always open: \`ctx.from_dense(wrist_position_world_m, wrist_quaternion_wxyz, actuator_target, actual_time_s, reference_time_s, *, clip_to_bounds=False)\` and \`c.with_dense(dense)\`
- **Parallel Evaluation & Diagnostics**:
  - \`br = ctx.eval_native(cands, window_s=(t0, t1), stop_on_failure=True)\` -> \`BatchResult\` (accepts \`Candidate\` or \`EditOutcome\`; omit \`max_workers\` to auto-use full worker pool; \`br.best\`, \`br.rows\`, \`br.qualified\`, \`br.batch_ref\`; each row \`r\`: \`r.cid\` [pass as \`commit\`'s \`candidate_id\`], \`r.batch_ref\`, \`r.best_checkpoint_id\`, \`r.qualified\`, \`r.max_valid_time_s\`, \`r.first_failure\`, \`r.metrics['diagnostics']\`)
  - \`ctx.diagnose(row_or_batch, t=None, *, detail=True)\` -> \`{first_failure, slip_vec, arm_reachability_violations, all_chain_posture_drift, contact_load_summary, in_hand_stability}\`
  - Each fresh native batch adds an automatic \`[eval]\` line for its best row, even with no print. Check \`video_peak\` against human tracks separately from \`stage3_peak\`, \`smooth\` (executed q / commanded c), \`diag\` (\`idle_max\`/\`act_max\` chain posture drift, \`arm_new_viol\`, \`slip\`), per-object \`load_share\` and \`contact_fraction\`. These are diagnostics. Inspect the actual selected row via \`r.slice_telemetry\`, \`r.contact_telemetry\` and RGB before committing. Unmeasured values remain unknown.
  - \`ctx.intent(t0, t1, *, include_staged_reference=False)\` -> raw video anchor (\`hand_tracks\`/\`ref_track\`, \`anchor_source\`, \`upstream_stage3_vs_raw_video\`)
  - \`ctx.set_state(ref, t)\` / \`ctx.snapshot_state(ref, t)\` / \`ctx.contact_frame(entity_a=None, entity_b=None, *, ref=row, t=t)\` / \`ctx.load_batch(batch_ref, *, load_features=False)\` / \`ctx.history(times_s=...)\`
${kinReference}
${WORKBENCH_PITFALLS}
- **Batch workflow**. When useful, build alternatives with NumPy, evaluate them together and inspect a selected row in the same script. The solver chooses the method. For example, with \`outs\` and \`times\` already defined:
  \`\`\`python
  br = ctx.eval_native(outs, stop_on_failure=True)
  print(ctx.diagnose(br, detail=False)['rows'])
  if br.best is not None and br.best.qualified:
      ctx.show(br.best, times_s=times, ${showCompareExpr})
  \`\`\`
- **Vision (\`ctx.show\` / \`ctx.watch\`)**:
${showVisionLine}
${watchVisionLine}
${PRODUCTION_SANDBOX_REUSE_GUIDE}
- Optional extra details or help search? Call \`print(ctx.help('kin/<name>'))\`, \`print(ctx.help('kin/'))\`, or \`print(ctx.help(search='...'))\`.

## 3. Fast Synthesis & Delivery Flow
- **Position-servo force principle**: Position actuators only apply contact force when \`actuator_target\` is commanded past the contact joint angle (\`tau = kp * (u - q)\`, bounded by \`forcerange\`); copying measured \`qpos\` back into \`actuator_target\` drops contact load and lets the object go.
- **First success first (no plateau grinding)**: Once a candidate passes frozen physics (\`qualified=True\`, no preflight failures), \`ctx.show\` shows no obvious Real RGB defect (including idle chains), and further tweaks hit diminishing returns or oscillation, call \`commit\` immediately instead of over-polishing. Pre-commit \`midrun_visual_check\` is non-destructive and zero-rewind: if approved it locks progress right away; if blocked, committed head stays untouched and it returns the exact \`blocking_axes\` and \`objective_discrepancy\` for a single targeted fix.
- **Round-trip budget**: Every tool round-trip adds model reasoning latency; combine related diagnostics, multi-candidate \`eval_native\` sweeps, \`br.best\` inspection, and \`ctx.show(br.best, ...)\` in the same Python call (\`timeout_s\` defaults to 30 s, explicitly configurable up to 120 s) instead of separate follow-up turns solely for \`load_batch\` printing or \`ctx.show\`. Use \`opening_summary['baseline_eval']['head_geometry']['objects'][oid]['local_aabb_m']\` and \`ctx.math.mesh_local_points\` instead of manually unpacking \`model.mesh_vert\`.
${TURN1_RECON_GUIDANCE}
${startStepLine}
2. **Solve**. Batch related trials when practical to reduce round trips. Keep idle chains close to the demonstration and check load distribution and continuity across seams. For longer scripts set \`timeout_s\` explicitly (default 30 s, up to 120 s).
${visualCommitLine}

## 4. Exact 4 External Tools
- \`python({code, timeout_s?, window_s?})\`: Read-only workbench sandbox (never mutates committed head).
- \`commit({batch_ref, candidate_id, checkpoint_id? | requested_prefix_steps?, expected_head_revision?, commit?, episode_id?})\`: Commits a verified prefix (\`candidate_id=row.cid\`, \`batch_ref=row.batch_ref\`; omit \`requested_prefix_steps\` or pass \`checkpoint_id=row.best_checkpoint_id\` to commit all \`N\` controls / \`N+1\` states; \`commit=False\` previews without mutating head). Check \`actionable_summary\` for progress vs \`task_end\` and seam smoothness.
- \`rewind({before_reference_time_s, reason, expected_head_revision?})\`: Rewinds only to the earliest offending boundary whenever drift, distorted idle chains, or downstream failure occurs.
- \`finish({})\` checks readiness before independent replay and visual review at \`task_end\`. A short-run stop target does not replace the task end. If critical evidence is occluded or a physical constraint is unresolvable (for example, missing scene support in the frozen model after exhausting rewind and alternative contact geometry), inspect adjacent real frames and if still unresolved report \`STOP_REASON: blocked_needs_human\` on its own line.
- Never emit \`STOP_REASON\` early while budget remains and \`rewind\` / alternative contact geometry can advance toward \`task_end\`. Optional read-only research deliverables may appear under \`ctx.workspace.keys('research_offer/')\`; inspect, adapt, or ignore them based strictly on real demonstration and physics verification.`;
}

export const SYSTEM_PROMPT = buildSystemPrompt();

export const READ_ONLY_HANDOFF_TOOLS = Object.freeze(
  new Set([
    'trajectory_repair_read',
    'trajectory_read',
    'trajectory_context_history',
    'trajectory_capabilities',
    'trajectory_memory',
  ])
);

export const HANDOFF_LIMITS = Object.freeze({
  max_frontier_checkpoints: 2,
  max_brief_chars: 4096,
  max_blocked_tool_attempts: 16,
  max_active_candidate_refs: 6,
  max_falsified_hypotheses: 6,
  max_evidence_refs_per_hypothesis: 4,
  max_next_experiment_chars: 320,
  max_hypothesis_chars: 240,
  max_ref_chars: 200,
  max_ref_note_chars: 100,
  max_ref_field_chars: 80,
});

function isDisabledRelayTurnsToken(val) {
  if (val === null || val === undefined || val === false || val === 0) return true;
  if (typeof val === 'string') {
    const norm = val.trim().toLowerCase();
    return norm === '' || norm === '0' || norm === 'none' || norm === 'null' || norm === 'off' || norm === 'disabled';
  }
  return false;
}

export const DEFAULT_MIDRUN_VISUAL_CHECK_POLICY = Object.freeze({
  midrun_visual_check: true,
  thinking: 'medium',
  // Generous hang-guard timeout aligned with verifier/midrun_check.py DEFAULT_MIDRUN_CHECK_TIMEOUT_S = 90.0;
  // callers override explicitly via midrun_visual_check_timeout_ms.
  timeout_ms: 90000,
});

function expandUserOrBasePath(raw, baseDir = null) {
  if (typeof raw !== 'string' || !raw.trim()) return undefined;
  const trimmed = raw.trim();
  if (trimmed === '~' || trimmed.startsWith('~/')) {
    return resolve(homedir(), trimmed.slice(2));
  }
  return baseDir ? resolve(baseDir, trimmed) : resolve(trimmed);
}

export function resolveSessionAuthOptions(config = {}, configPath = null, agentDir = null) {
  const cfgBase = configPath ? dirname(resolve(configPath)) : null;
  const provider = normalizeProvider(config?.model?.provider, 'openai-codex');
  const rawParent = typeof config?.parent_run_dir === 'string' && config.parent_run_dir.trim()
    ? expandUserOrBasePath(config.parent_run_dir, cfgBase)
    : null;
  const prevCtrl = typeof config?.relay_metadata?.previous_controller_dir === 'string' && config.relay_metadata.previous_controller_dir.trim()
    ? expandUserOrBasePath(config.relay_metadata.previous_controller_dir, cfgBase)
    : null;

  let credentialPath = null;
  if (isCodexSubscriptionProvider(provider)) {
    credentialPath = expandUserOrBasePath(config?.codex_auth_path, cfgBase);
    if (!credentialPath) {
      const envCred = expandUserOrBasePath(process.env.CODEX_AUTH_PATH, null);
      if (envCred && existsSync(envCred)) {
        credentialPath = envCred;
      } else {
        const defaultCodex = resolve(homedir(), '.codex', 'auth.json');
        if (existsSync(defaultCodex)) credentialPath = defaultCodex;
      }
    }
    credentialPath = sanitizeCredentialPathForProvider(provider, credentialPath);
  }

  const pickAgentFile = (explicitRaw, filename) => {
    const explicit = expandUserOrBasePath(explicitRaw, cfgBase);
    if (explicit) return explicit;
    if (agentDir) {
      const localFile = resolve(agentDir, filename);
      if (existsSync(localFile)) return localFile;
    }
    for (const parentRoot of [prevCtrl, rawParent]) {
      if (!parentRoot) continue;
      const inherited = resolve(parentRoot, 'pi', filename);
      if (existsSync(inherited)) return inherited;
    }
    return agentDir ? resolve(agentDir, filename) : undefined;
  };

  return {
    provider,
    credentialPath,
    authPath: pickAgentFile(config?.auth_path, 'auth.json'),
    modelsPath: pickAgentFile(config?.models_path, 'models.json'),
    baseUrl: config?.model?.base_url ?? config?.base_url ?? null,
    api: config?.model?.api ?? null,
  };
}

export function normalizeMidrunVisualCheckPolicy(config = {}) {
  let enabled = DEFAULT_MIDRUN_VISUAL_CHECK_POLICY.midrun_visual_check;
  if (config?.midrun_visual_check !== undefined && config?.midrun_visual_check !== null) {
    enabled = Boolean(config.midrun_visual_check);
  } else if (config?.repair?.midrun_visual_check !== undefined && config?.repair?.midrun_visual_check !== null) {
    enabled = Boolean(config.repair.midrun_visual_check);
  }
  const rawTimeout =
    config?.midrun_visual_check_timeout_ms ??
    config?.repair?.midrun_visual_check_timeout_ms ??
    DEFAULT_MIDRUN_VISUAL_CHECK_POLICY.timeout_ms;
  if (typeof rawTimeout === 'boolean' || (typeof rawTimeout === 'string' && !rawTimeout.trim())) {
    throw new RangeError(`midrun_visual_check_timeout_ms must be positive finite, got ${JSON.stringify(rawTimeout)}`);
  }
  const timeoutMs = Number(rawTimeout);
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new RangeError(`midrun_visual_check_timeout_ms must be positive finite, got ${JSON.stringify(rawTimeout)}`);
  }
  return {
    enabled,
    thinking: String(config?.midrun_visual_check_thinking || DEFAULT_MIDRUN_VISUAL_CHECK_POLICY.thinking),
    timeoutMs,
  };
}

function detectBase64ImageMimeType(b64, explicitMime) {
  if (typeof explicitMime === 'string' && explicitMime.trim().toLowerCase().startsWith('image/')) {
    return explicitMime.trim().toLowerCase();
  }
  const s = String(b64 ?? '').trim();
  if (s.startsWith('/9j/')) return 'image/jpeg';
  if (s.startsWith('iVBOR')) return 'image/png';
  return 'image/png';
}

function parseMidrunCheckVerdict(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const status = String(raw.status || '').trim().toUpperCase();
    if (status !== 'PASS' && status !== 'BLOCK' && status !== 'UNKNOWN') {
      throw new Error(`Invalid midrun check status: ${JSON.stringify(raw.status)}`);
    }
    const axes = Array.isArray(raw.blocking_axes)
      ? raw.blocking_axes.map(x => sanitizeBlindText(String(x || '').trim())).filter(Boolean)
      : [];
    const disc = sanitizeBlindText(String(raw.objective_discrepancy || '').trim());
    if (status === 'BLOCK' && !disc) {
      throw new Error('Midrun BLOCK verdict requires objective_discrepancy');
    }
    if (status === 'PASS' && axes.length > 0) {
      return {
        status: 'BLOCK',
        blocking_axes: axes,
        objective_discrepancy: disc && disc.toLowerCase() !== 'none' ? disc : `Blocking axes: ${axes.join(', ')}`,
      };
    }
    if (status === 'UNKNOWN' && !disc) {
      return {
        status: 'UNKNOWN',
        blocking_axes: axes,
        objective_discrepancy: 'Real demonstration contact occluded or unverifiable',
      };
    }
    return {
      status,
      blocking_axes: axes,
      objective_discrepancy: disc || 'none',
    };
  }
  const text = String(raw ?? '').trim();
  if (!text) throw new Error('Empty midrun visual check response');
  let obj = null;
  try {
    obj = JSON.parse(text);
  } catch {
    const firstBrace = text.indexOf('{');
    const lastBrace = text.lastIndexOf('}');
    if (firstBrace >= 0 && lastBrace > firstBrace) {
      obj = JSON.parse(text.slice(firstBrace, lastBrace + 1));
    }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
    throw new Error('Midrun visual check response is not a JSON object');
  }
  return parseMidrunCheckVerdict(obj);
}

export function normalizeRelayPolicy(config = {}) {
  const raw = config?.relay_policy && typeof config.relay_policy === 'object' ? config.relay_policy : {};
  const pick = key => (Object.hasOwn(raw, key) ? raw[key] : config?.[key]);
  const parsePosFloat = val => {
    if (val === null || val === undefined || val === false || val === '') return null;
    const num = Number(val);
    return Number.isFinite(num) && num > 0 ? num : null;
  };
  const parsePosInt = val => {
    if (val === null || val === undefined || val === false || val === '' || typeof val === 'boolean') return null;
    const num = typeof val === 'string' && /^\s*\d+\s*$/.test(val) ? Number(val.trim()) : Number(val);
    return Number.isSafeInteger(num) && num > 0 ? num : null;
  };
  const relay_horizon_s = parsePosFloat(pick('relay_horizon_s'));
  const rawTurns = pick('relay_max_turns');
  const relay_max_turns = isDisabledRelayTurnsToken(rawTurns) ? null : parsePosInt(rawTurns);
  const relay_context_tokens = parsePosInt(pick('relay_context_tokens'));
  return {
    enabled: relay_horizon_s !== null || relay_max_turns !== null || relay_context_tokens !== null,
    relay_horizon_s,
    relay_max_turns,
    relay_context_tokens,
  };
}

export function buildRelaySteeringMessage(reason) {
  return (
    `Session relay threshold reached (${reason}). ` +
    'Do NOT start new searches or commits; write a concise rolling handoff (<= 3500 chars) covering ONLY: ' +
    '(1) unfinished outline & latest 1-2 frontier checkpoints (exact checkpoint_id and active physics issue), ' +
    '(2) a compact ```json``` block with `active_candidate_refs` (<= 6), `falsified_hypotheses` (<= 6, each `{hypothesis, evidence_refs}`), ' +
    'and `next_discriminating_experiment` (concise string or null); leave earlier history in ledger/context index. ' +
    'Stop cleanly so a fresh session can immediately resume from the current committed checkpoint.'
  );
}

function compactText(value, maxChars) {
  if (value === null || value === undefined) return '';
  const text = String(value).replace(/\s+/g, ' ').trim();
  if (!text) return '';
  return text.length <= maxChars ? text : text.slice(0, Math.max(0, maxChars - 3)).trimEnd() + '...';
}

const REF_KEYS = ['candidate_handle', 'candidate_id', 'batch_ref', 'checkpoint_id', 'label', 'note', 'ref', 'id'];
const REF_ID_KEYS = ['candidate_handle', 'candidate_id', 'batch_ref', 'checkpoint_id', 'ref', 'id'];

function normalizeCandidateRef(item) {
  if (typeof item === 'string') return compactText(item, HANDOFF_LIMITS.max_ref_chars) || null;
  if (!item || typeof item !== 'object' || Array.isArray(item)) return null;
  const out = {};
  for (const key of REF_KEYS) {
    const v = item[key];
    if (v === null || v === undefined || (typeof v !== 'string' && typeof v !== 'number')) continue;
    if (typeof v === 'number' && !Number.isFinite(v)) continue;
    const cleaned = compactText(v, key === 'note' || key === 'label' ? HANDOFF_LIMITS.max_ref_note_chars : HANDOFF_LIMITS.max_ref_field_chars);
    if (cleaned) out[key] = cleaned;
  }
  return Object.keys(out).length > 0 ? out : null;
}

function refDedupKey(entry) {
  if (typeof entry === 'string') return `s:${entry}`;
  if (entry.candidate_handle) return `h:${entry.candidate_handle}`;
  if (entry.batch_ref && entry.candidate_id) return `bc:${entry.batch_ref}|${entry.candidate_id}`;
  return `o:${Object.keys(entry).sort().map(k => `${k}=${entry[k]}`).join('|')}`;
}

function isBareBatchRef(entry) {
  return Boolean(entry && typeof entry === 'object' && Object.keys(entry).length === 1 && typeof entry.batch_ref === 'string');
}

function extractRefTokens(text) {
  if (typeof text !== 'string' || !text.trim()) return [];
  const out = [];
  const seen = new Set();
  const add = raw => {
    const cleaned = String(raw || '').replace(/^[`'"([{]+|[`'".,;:!?)\]}]+$/g, '').trim();
    if (!cleaned || cleaned.length < 3 || seen.has(cleaned)) return;
    seen.add(cleaned);
    out.push(compactText(cleaned, 80));
  };
  for (const m of text.matchAll(/\b(?:batch_ref|candidate_id|candidate_handle|checkpoint_id)\s*[:=]\s*([A-Za-z0-9_.:/-]+)/gi)) add(m[1]);
  for (const m of text.matchAll(/\b(?:wb_|cand_|batch_|ckpt_|handle_|art_|trace_)[A-Za-z0-9_.-]+\b/g)) add(m[0]);
  return out;
}

function normalizeFalsifiedHypothesis(item) {
  if (typeof item === 'string') {
    const hypothesis = compactText(item, HANDOFF_LIMITS.max_hypothesis_chars);
    return hypothesis
      ? { hypothesis, evidence_refs: extractRefTokens(hypothesis).slice(0, HANDOFF_LIMITS.max_evidence_refs_per_hypothesis) }
      : null;
  }
  if (!item || typeof item !== 'object' || Array.isArray(item)) return null;
  const hypothesis = compactText(item.hypothesis ?? item.claim ?? item.summary ?? '', HANDOFF_LIMITS.max_hypothesis_chars);
  if (!hypothesis) return null;
  const rawRefs = item.evidence_refs ?? item.evidence ?? item.refs ?? [];
  const list = Array.isArray(rawRefs) ? rawRefs : typeof rawRefs === 'string' ? [rawRefs] : [];
  const evidence_refs = [...new Set(list.map(r => compactText(r, HANDOFF_LIMITS.max_ref_field_chars)).filter(Boolean))].slice(
    0,
    HANDOFF_LIMITS.max_evidence_refs_per_hypothesis
  );
  return { hypothesis, evidence_refs };
}

function parseStructuredHandoffJson(rawText) {
  if (typeof rawText !== 'string' || !rawText.trim()) return null;
  const keys = ['request_stage3_refinement', 'active_candidate_refs', 'falsified_hypotheses', 'next_discriminating_experiment'];
  const valid = obj => Boolean(obj && typeof obj === 'object' && !Array.isArray(obj) && keys.some(k => Object.hasOwn(obj, k)));
  let found = null;
  for (const m of rawText.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)) {
    const body = m[1]?.trim();
    if (!body?.startsWith('{')) continue;
    try {
      const obj = JSON.parse(body);
      if (valid(obj)) found = obj;
    } catch {}
  }
  if (found) return found;
  const trimmed = rawText.trim();
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const obj = JSON.parse(trimmed);
      if (valid(obj)) return obj;
    } catch {}
  }
  return null;
}

function extractPlainSection(rawText, headingRe, inlineRe) {
  if (typeof rawText !== 'string' || !rawText.trim()) return [];
  const items = [];
  let active = false;
  for (const rawLine of rawText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (/^#{1,4}\s+/.test(line)) {
      active = headingRe.test(line);
      continue;
    }
    if (inlineRe?.test(line)) {
      const rest = line.replace(inlineRe, '').trim();
      if (rest) items.push(rest);
      active = false;
      continue;
    }
    if (active) {
      if (/^[A-Za-z][A-Za-z0-9 _-]{1,40}:\s+\S/.test(line) && !/^[-*•]/.test(line)) {
        active = false;
        continue;
      }
      const item = line.replace(/^[-*•]\s+/, '').replace(/^\d+[.)]\s+/, '').trim();
      if (item) items.push(item);
    }
  }
  return items;
}

export function extractDecisionReadyHandoff(rawText, autoCandidateRefs = [], extraFalsified = []) {
  const text = typeof rawText === 'string' ? rawText : '';
  const structured = parseStructuredHandoffJson(text);

  const explicitRefs = Boolean(structured && Array.isArray(structured.active_candidate_refs));
  const rawRefs = explicitRefs
    ? structured.active_candidate_refs
    : [
        ...(Array.isArray(autoCandidateRefs) ? autoCandidateRefs : []),
        ...extractRefTokens(text).filter(t => !t.startsWith('art_') && !t.startsWith('trace_')),
      ];
  const dedupRefs = [];
  const seenKeys = new Set();
  const seenTokens = new Set();
  for (const item of rawRefs) {
    const norm = normalizeCandidateRef(item);
    if (!norm) continue;
    if (typeof norm === 'string' && seenTokens.has(norm)) continue;
    const key = refDedupKey(norm);
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    if (typeof norm === 'string') seenTokens.add(norm);
    else for (const k of REF_ID_KEYS) if (norm[k]) seenTokens.add(norm[k]);
    dedupRefs.push(norm);
  }
  const active_candidate_refs = explicitRefs
    ? dedupRefs.slice(0, HANDOFF_LIMITS.max_active_candidate_refs)
    : dedupRefs.slice(-HANDOFF_LIMITS.max_active_candidate_refs);

  const rawHyps = structured && Array.isArray(structured.falsified_hypotheses)
    ? [...(Array.isArray(extraFalsified) ? extraFalsified : []), ...structured.falsified_hypotheses]
    : [
        ...(Array.isArray(extraFalsified) ? extraFalsified : []),
        ...extractPlainSection(
          text,
          /^#{1,4}\s*(?:ruled[- ]out|falsified)\b/i,
          /^(?:ruled[- ]out(?:\s+hypotheses)?|falsified(?:\s+hypotheses)?)\s*:/i
        ),
      ];
  const dedupHyps = [];
  const hypIdx = new Map();
  for (const item of rawHyps) {
    const norm = normalizeFalsifiedHypothesis(item);
    if (!norm) continue;
    const key = norm.hypothesis.toLowerCase();
    if (hypIdx.has(key)) {
      const existing = dedupHyps[hypIdx.get(key)];
      existing.evidence_refs = [...new Set([...existing.evidence_refs, ...norm.evidence_refs])].slice(
        0,
        HANDOFF_LIMITS.max_evidence_refs_per_hypothesis
      );
    } else {
      hypIdx.set(key, dedupHyps.length);
      dedupHyps.push(norm);
    }
  }
  const falsified_hypotheses = dedupHyps.slice(-HANDOFF_LIMITS.max_falsified_hypotheses);

  let next_discriminating_experiment = null;
  if (structured && Object.hasOwn(structured, 'next_discriminating_experiment')) {
    if (typeof structured.next_discriminating_experiment === 'string') {
      next_discriminating_experiment = compactText(structured.next_discriminating_experiment, HANDOFF_LIMITS.max_next_experiment_chars) || null;
    }
  } else {
    const nextItems = extractPlainSection(
      text,
      /^#{1,4}\s*(?:next\s+discriminating\s+experiment|next\s+experiment|promising\s+next\s+direction|next\s+(?:search\s+)?direction)\b/i,
      /^(?:next\s+discriminating\s+experiment|next\s+experiment|promising\s+next\s+direction|next\s+(?:search\s+)?direction)\s*:/i
    );
    if (nextItems.length > 0) {
      next_discriminating_experiment = compactText(nextItems[0], HANDOFF_LIMITS.max_next_experiment_chars) || null;
    }
  }

  return { active_candidate_refs, falsified_hypotheses, next_discriminating_experiment };
}

function isReadOnlyHandoffToolCall(toolName, input) {
  if (!READ_ONLY_HANDOFF_TOOLS.has(toolName)) return false;
  if (toolName === 'trajectory_memory' && input && Object.hasOwn(input, 'value') && input.value !== undefined && input.value !== null) {
    return false;
  }
  return true;
}

function extractAssistantText(message) {
  if (!message || message.role !== 'assistant') return '';
  if (typeof message.content === 'string') return message.content.trim();
  if (!Array.isArray(message.content)) return '';
  return message.content
    .filter(block => block?.type === 'text' && typeof block.text === 'string')
    .map(block => block.text.trim())
    .filter(Boolean)
    .join('\n')
    .trim();
}

function atomicWriteJsonSync(filePath, value) {
  mkdirSync(dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.tmp`;
  writeFileSync(tmpPath, JSON.stringify(value, null, 2) + '\n', { mode: 0o600 });
  renameSync(tmpPath, filePath);
}

function readWorkingDocSync(workingPath) {
  try {
    if (!workingPath || !existsSync(workingPath)) return null;
    const doc = JSON.parse(readFileSync(workingPath, 'utf8'));
    return doc && typeof doc === 'object' && !Array.isArray(doc) ? doc : null;
  } catch {
    return null;
  }
}

function readWorkingHeadSync(workingPath) {
  try {
    const doc = readWorkingDocSync(workingPath);
    if (!doc) return null;
    const head = doc?.facts?.execution_head ?? null;
    const runtime = doc?.runtime ?? null;
    const timeS = Number.isFinite(head?.start_ref?.reference_time_s)
      ? head.start_ref.reference_time_s
      : Number.isFinite(runtime?.actual_end?.reference_time_s)
        ? runtime.actual_end.reference_time_s
        : null;
    const rev = Number.isSafeInteger(head?.revision)
      ? head.revision
      : Number.isSafeInteger(runtime?.head_revision)
        ? runtime.head_revision
        : null;
    const pendingExecution = head && Object.hasOwn(head, 'pending_execution') ? head.pending_execution ?? null : null;
    const checkpointId = runtime?.checkpoint_artifact_id ?? head?.start_ref?.artifact_ref?.artifact_id ?? null;
    return { timeS, rev, pendingExecution, checkpointId, hasStartRef: timeS !== null };
  } catch {
    return null;
  }
}

function resolveWorkingMaxBytes(config) {
  const raw = config?.context?.maxMemoryBytes;
  return Number.isSafeInteger(raw) && raw > 0 ? raw : 131072;
}

function writeWorkingDocBoundedSync(workingPath, doc, maxBytes, currentHeadRev = 0) {
  if (!workingPath || !doc || typeof doc !== 'object') return false;
  const bounded = projectBoundedWorkingMemory(doc, maxBytes, currentHeadRev);
  mkdirSync(dirname(workingPath), { recursive: true });
  const tmpPath = `${workingPath}.${process.pid}.tmp`;
  writeFileSync(tmpPath, canonical(bounded) + '\n', { mode: 0o600 });
  renameSync(tmpPath, workingPath);
  return true;
}

function collectInheritedWorkingDocs(config, configPath) {
  const dirs = [];
  const addDir = raw => {
    if (typeof raw !== 'string' || !raw.trim()) return;
    if (configPath) dirs.push(resolve(dirname(resolve(configPath)), raw));
    dirs.push(resolve(raw));
  };
  addDir(config?.relay_metadata?.previous_controller_dir);
  const prevHandoffPath = config?.relay_metadata?.previous_handoff_path;
  if (typeof prevHandoffPath === 'string' && prevHandoffPath.trim()) {
    addDir(dirname(prevHandoffPath));
  }
  addDir(config?.parent_run_dir);
  const docs = [];
  const seen = new Set();
  for (const d of dirs) {
    const wp = resolve(d, 'pi', 'context', 'WORKING.json');
    if (seen.has(wp)) continue;
    seen.add(wp);
    const doc = readWorkingDocSync(wp);
    if (doc) docs.push(doc);
  }
  return docs;
}

function readInheritedPrecommitPrompted(config, configPath) {
  const keys = [];
  for (const doc of collectInheritedWorkingDocs(config, configPath)) {
    if (Array.isArray(doc.precommit_review_prompted)) {
      for (const k of doc.precommit_review_prompted) {
        if (typeof k === 'string' && k) keys.push(k);
      }
    }
  }
  return [...new Set(keys)].slice(-256);
}

function readInheritedStopReminders(config, configPath) {
  const merged = new Map();
  for (const doc of collectInheritedWorkingDocs(config, configPath)) {
    const byState = doc.stop_reminders_by_state;
    if (byState && typeof byState === 'object' && !Array.isArray(byState)) {
      for (const [k, v] of Object.entries(byState)) {
        if (typeof k === 'string' && k && Number.isSafeInteger(v) && v > 0) {
          merged.set(k, Math.max(merged.get(k) ?? 0, v));
        }
      }
    }
  }
  return merged;
}

function formatPhaseItem(phase) {
  if (typeof phase === 'string') return phase;
  if (!phase || typeof phase !== 'object') return String(phase);
  const tkind = phase.transition_kind ? `[${phase.transition_kind}]` : '';
  const ent = phase.entity || phase.object || '';
  const role = phase.role || phase.phase || 'phase';
  const rng = Array.isArray(phase.reference_times_s)
    ? `[${phase.reference_times_s.join('..')}s]`
    : Array.isArray(phase.reference_time_range)
      ? `[${phase.reference_time_range.join('..')}s]`
      : '';
  const bnd = Number.isFinite(phase.boundary_time_s) ? `@${phase.boundary_time_s}s` : '';
  return [tkind, ent, role, rng || bnd].filter(Boolean).join(':') || JSON.stringify(phase);
}

export function extractRequestedPrefixSteps(input) {
  const raw = input?.requested_prefix_steps ?? input?.prefix_steps;
  if (Number.isSafeInteger(raw) && raw >= 0) return raw;
  if (typeof raw === 'string' && /^\s*\d+\s*$/.test(raw)) return Number(raw.trim());
  const ckpt = typeof input?.checkpoint_id === 'string' ? input.checkpoint_id.trim() : '';
  if (ckpt) {
    const m = ckpt.match(/^ckpt_(\d+)_[0-9a-f]+$/);
    if (m) return Number(m[1]);
  }
  return null;
}

function formatSliceExtremaSummary(extrema) {
  if (!extrema || typeof extrema !== 'object') return '';
  const byHand = extrema.by_hand && typeof extrema.by_hand === 'object' ? extrema.by_hand : {};
  const parts = [];
  for (const [hand, info] of Object.entries(byHand)) {
    if (!info || typeof info !== 'object') continue;
    const fields = [];
    if (info.max_wrist_pos_drift !== undefined) {
      const mp = info.max_wrist_pos_drift;
      fields.push(`pos_max=${mp && typeof mp === 'object' ? `${mp.value_mm ?? mp.value_m}mm@${mp.ref_time_s}s` : String(mp)}`);
    }
    if (info.max_wrist_rot_drift !== undefined) {
      const mr = info.max_wrist_rot_drift;
      fields.push(`rot_max=${mr && typeof mr === 'object' ? `${mr.value_deg ?? mr.value_rad}deg@${mr.ref_time_s}s` : String(mr)}`);
    }
    if (info.primary_contact_evolution !== undefined) {
      const pc = info.primary_contact_evolution;
      fields.push(
        `load=${
          pc && typeof pc === 'object'
            ? `${pc.start_region ?? 'none'}->${pc.peak_region ?? 'none'}(${pc.peak_normal_force_n ?? 0}N@${pc.peak_ref_time_s ?? '-'}s)->${pc.end_region ?? 'none'}`
            : String(pc)
        }`
      );
    }
    if (typeof info.wrist_qpos_lin_acc_peak_m_s2 === 'number' && Number.isFinite(info.wrist_qpos_lin_acc_peak_m_s2)) {
      fields.push(`lin_acc=${Number(info.wrist_qpos_lin_acc_peak_m_s2.toFixed(2))}m/s2`);
    }
    if (typeof info.wrist_qpos_ang_acc_peak_rad_s2 === 'number' && Number.isFinite(info.wrist_qpos_ang_acc_peak_rad_s2)) {
      fields.push(`ang_acc=${Number(info.wrist_qpos_ang_acc_peak_rad_s2.toFixed(2))}rad/s2`);
    }
    if (typeof info.path_length_ratio === 'number' && Number.isFinite(info.path_length_ratio)) {
      fields.push(`path_ratio=${Number(info.path_length_ratio.toFixed(3))}`);
    }
    if (fields.length > 0) parts.push(`${hand}(${fields.join(',')})`);
  }
  if (Number.isSafeInteger(extrema.debounced_loaded_reversals)) {
    parts.push(`reversals=${extrema.debounced_loaded_reversals}`);
  }
  return parts.join('; ');
}

function extractGoalStateFromRpc(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (raw.goal_state && typeof raw.goal_state === 'object') {
    if (raw.goal_state.goal_state && typeof raw.goal_state.goal_state === 'object' && raw.goal_state.schema !== 'trajectory.goal_state.v1') {
      return raw.goal_state.goal_state;
    }
    return raw.goal_state;
  }
  if (raw.schema === 'trajectory.goal_state.v1') return raw;
  return null;
}

const VALID_CLEAN_STOP_REASONS = new Set(['budget_exhausted', 'blocked_needs_human', 'evidence_insufficient']);

export function extractCleanStopReason(text) {
  if (typeof text !== 'string' || !text.trim()) return null;

  const normalizeToken = raw => {
    if (typeof raw !== 'string') return null;
    const norm = raw.trim().toLowerCase();
    return VALID_CLEAN_STOP_REASONS.has(norm) ? norm : null;
  };

  const extractFromJsonObj = obj => {
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
    return normalizeToken(obj.clean_stop_reason) ?? normalizeToken(obj.stop_reason) ?? null;
  };

  let jsonMatch = null;
  for (const m of text.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)) {
    const body = m[1]?.trim();
    if (!body?.startsWith('{')) continue;
    try {
      const tok = extractFromJsonObj(JSON.parse(body));
      if (tok) jsonMatch = tok;
    } catch {}
  }
  if (jsonMatch) return jsonMatch;
  const trimmed = text.trim();
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const tok = extractFromJsonObj(JSON.parse(trimmed));
      if (tok) return tok;
    } catch {}
  }

  let fenceChar = null;
  let fenceLen = 0;
  for (const rawLine of text.split(/\r?\n/)) {
    const trimmedLine = rawLine.trim();
    const openMatch = !fenceChar && trimmedLine.match(/^(`{3,})[^`]*$|^(~{3,})[^~]*$/);
    if (openMatch) {
      const tok = openMatch[1] || openMatch[2];
      fenceChar = tok[0];
      fenceLen = tok.length;
      continue;
    }
    if (fenceChar) {
      const closeRe = fenceChar === '`' ? new RegExp(`^\`{${fenceLen},}$`) : new RegExp(`^~{${fenceLen},}$`);
      if (closeRe.test(trimmedLine)) {
        fenceChar = null;
        fenceLen = 0;
      }
      continue;
    }
    const line = trimmedLine.replace(/^\*\*([^*]+)\*\*$/, '$1').trim();
    if (!line) continue;
    const lineMatch = line.match(/^(?:STOP_REASON|CLEAN_STOP_REASON)\s*[:=]\s*(budget_exhausted|blocked_needs_human|evidence_insufficient)\s*$/i);
    if (lineMatch) return lineMatch[1].toLowerCase();
  }
  return null;
}

export function filterPrefinishFlaggedGoals(goalState) {
  if (!goalState || typeof goalState !== 'object') return [];
  const opGoals = Array.isArray(goalState.operational_goals) ? goalState.operational_goals : [];
  const ge = goalState.goal_evidence_progress && typeof goalState.goal_evidence_progress === 'object' ? goalState.goal_evidence_progress : {};
  const triadVerifiedIds = Array.isArray(ge.triad_verified_goal_ids) ? new Set(ge.triad_verified_goal_ids) : null;
  return opGoals.filter(g => {
    if (!g || typeof g !== 'object') return false;
    if (g.status === 'superseded') return false;
    if (g.status === 'unresolved' || g.status === 'pending' || g.status === 'in_progress') return true;
    const triComplete = g.tri_evidence_complete === true;
    if (!triComplete) return true;
    const missingParts = Array.isArray(g.triad_missing_parts) ? g.triad_missing_parts : [];
    if (missingParts.length > 0) return true;
    if (triadVerifiedIds && !triadVerifiedIds.has(g.goal_id)) return true;
    const covRatio = typeof g.coverage_ratio === 'number' ? g.coverage_ratio : null;
    if (covRatio !== null && Number.isFinite(covRatio) && covRatio < 1 - 1e-6) return true;
    if (g.plan_vs_actual_status === 'divergent' || g.plan_vs_actual_status === 'unmeasured') return true;
    return false;
  });
}

function matchBatchCandidateForCommit(lastBatch, input, goalState = null) {
  const batches = [];
  if (lastBatch && typeof lastBatch === 'object') batches.push(lastBatch);
  const recent = goalState?.hook_state?.recent_batches;
  if (Array.isArray(recent)) {
    for (const b of recent) {
      if (b && typeof b === 'object' && b !== lastBatch) batches.push(b);
    }
  }
  const inputBatchRef = typeof input?.batch_ref === 'string' && input.batch_ref.trim() ? input.batch_ref.trim() : null;
  const cid = typeof input?.candidate_id === 'string' && input.candidate_id.trim() ? input.candidate_id.trim() : null;
  const chandle = typeof input?.candidate_handle === 'string' && input.candidate_handle.trim() ? input.candidate_handle.trim() : null;
  const cdigest = typeof input?.compiled_digest === 'string' && input.compiled_digest.trim() ? input.compiled_digest.trim() : null;

  for (const batch of batches) {
    const candidates = Array.isArray(batch?.candidates) ? batch.candidates : [];
    if (candidates.length === 0) continue;
    const batchMatches = !inputBatchRef || !batch?.batch_ref || inputBatchRef === batch.batch_ref;
    if (cdigest) {
      const byDigest = candidates.find(c => c?.compiled_digest === cdigest);
      if (byDigest) return { cand: byDigest, batch };
    }
    if (!batchMatches) continue;
    if (cid) {
      const byId = candidates.find(c => c?.candidate_id === cid || c?.candidate_handle === cid);
      if (byId) return { cand: byId, batch };
    }
    if (chandle) {
      const byHandle = candidates.find(c => c?.candidate_handle === chandle || c?.candidate_id === chandle);
      if (byHandle) return { cand: byHandle, batch };
      if (batch?.best_candidate_handle === chandle && batch?.best_candidate_id) {
        const byBest = candidates.find(c => c?.candidate_id === batch.best_candidate_id);
        if (byBest) return { cand: byBest, batch };
      }
      if (candidates.length === 1 && !candidates[0]?.candidate_handle) {
        return { cand: candidates[0], batch };
      }
    }
    if (!cid && !chandle && batch?.best_candidate_id) {
      const byBestId = candidates.find(c => c?.candidate_id === batch.best_candidate_id);
      if (byBestId) return { cand: byBestId, batch };
    }
  }
  return null;
}

export function createSessionRelayController({
  controllerDir,
  agentDir,
  config = {},
  configPath = null,
  invoke = null,
  midrunChecker = null,
  midrunBridge = null,
  getContextMetrics = () => ({}),
  getHand3dGtAvailable = () => true,
} = {}) {
  const policy = normalizeRelayPolicy(config);
  const midrunPolicy = normalizeMidrunVisualCheckPolicy(config);
  const focus = config.alternating_focus;
  const rawStopAfter = config?.stop_after_reference_s ?? config?.relay_policy?.stop_after_reference_s ?? null;
  const stopAfterReferenceS =
    rawStopAfter !== null &&
    rawStopAfter !== undefined &&
    rawStopAfter !== false &&
    rawStopAfter !== '' &&
    Number.isFinite(Number(rawStopAfter)) &&
    Number(rawStopAfter) > 0
      ? Number(rawStopAfter)
      : null;
  if (focus || stopAfterReferenceS !== null) policy.enabled = true;
  let refreshRequested = false;
  const resolvedControllerDir = controllerDir ? resolve(controllerDir) : null;
  const workingPath = agentDir ? resolve(agentDir, 'context', 'WORKING.json') : null;
  const handoffPath = resolvedControllerDir ? resolve(resolvedControllerDir, 'SESSION_HANDOFF.json') : null;
  const controllerStatusPath = resolvedControllerDir ? resolve(resolvedControllerDir, 'CONTROLLER.json') : null;

  const initialWorking = readWorkingHeadSync(workingPath);
  const origin = focus?.origin;
  let hasInitialHeadTime = Number.isFinite(origin?.reference_time_s) || Boolean(initialWorking?.hasStartRef);
  let initialHeadTimeS = origin?.reference_time_s ?? initialWorking?.timeS ?? 0;
  let currentHeadTimeS = initialHeadTimeS;
  let peakCommittedTimeS = initialHeadTimeS;
  let initialHeadRev = origin?.revision ?? initialWorking?.rev ?? 0;
  let currentHeadRev = initialHeadRev;
  let currentCheckpointId = initialWorking?.checkpointId ?? null;
  let committedDeltaS = 0;
  let committedCount = 0;
  let rewindCount = 0;
  let rewoundReferenceSTotal = 0;
  let pendingExecution = (origin ? origin.pending_execution : initialWorking?.pendingExecution) ?? null;

  let sessionTurns = 0;
  let lastTurnProviderTokens = null;
  let lastAssistantText = '';
  let handoffBrief = '';
  let taskFinished = false;
  let cleanStopReason = null;
  let state = 'active'; // 'active' | 'handoff_requested' | 'handoff_complete'
  let relayRequested = false;
  let relayReason = null;
  let triggerKind = null;
  let triggeredThresholds = [];
  let handoffGraceTurns = 0;
  let forcedStopGuard = false;
  const blockedToolAttempts = [];
  const inFlightToolCalls = new Set();
  const workingMaxBytes = resolveWorkingMaxBytes(config);
  const localPrecommitPrompted = new Set(readInheritedPrecommitPrompted(config, configPath));
  const localStopRemindersByState = readInheritedStopReminders(config, configPath);
  let localPrefinishPrompted = false;
  let lastKnownRemoteGoalState = null;

  const canCallRemoteGoalRpc = () =>
    Boolean(typeof invoke === 'function' || (configPath && (config?.ssh?.config || config?.python || config?.repair?.worker_python)));

  const callRemoteGoalRpc = async (params, tag = 'goal-hook') => {
    if (!canCallRemoteGoalRpc()) return null;
    const fn = typeof invoke === 'function' ? invoke : invokeDomain;
    try {
      const res = await invokeInternalRepairRead(config, configPath ?? '', params, { callId: `${tag}:${Date.now()}` }, fn);
      if (!res || res.isError) return null;
      const parsed = parseEnvelope(res);
      return parsed.value ?? res.details?.goal_state ?? null;
    } catch {
      return null;
    }
  };

  const isBudgetExhaustedSync = workingDoc => {
    if (agentDir && existsSync(resolve(agentDir, 'BUDGET_STOP.json'))) return true;
    const rawParent = config?.parent_run_dir;
    if (typeof rawParent === 'string' && rawParent.trim()) {
      const parentStop = configPath
        ? resolve(dirname(resolve(configPath)), rawParent, 'pi', 'BUDGET_STOP.json')
        : resolve(rawParent, 'pi', 'BUDGET_STOP.json');
      if (existsSync(parentStop)) return true;
    }
    const accounts = workingDoc?.facts?.budget_accounts;
    if (accounts && typeof accounts === 'object') {
      for (const acct of Object.values(accounts)) {
        if (!acct || typeof acct !== 'object') continue;
        if (acct.stopped === true) return true;
        if (acct.mode !== 'meter_only' && acct.usage_bound_breached === true) return true;
      }
    }
    return false;
  };

  const MAX_FRONTIER_CHECKPOINTS = HANDOFF_LIMITS.max_frontier_checkpoints;
  const MAX_HANDOFF_BRIEF_CHARS = HANDOFF_LIMITS.max_brief_chars;
  const MAX_BLOCKED_TOOL_ATTEMPTS = HANDOFF_LIMITS.max_blocked_tool_attempts;
  const MAX_ACTIVE_CANDIDATE_REFS = HANDOFF_LIMITS.max_active_candidate_refs;
  const frontierCheckpoints = [];
  let archivedCheckpointCount = 0;
  let earliestArchivedRev = null;
  let latestArchivedRev = null;
  const recentToolCandidateRefs = [];

  const pushRecentCandidateRef = rawRef => {
    const norm = normalizeCandidateRef(rawRef);
    if (!norm) return;
    if (isBareBatchRef(norm)) {
      const richIdx = recentToolCandidateRefs.findIndex(
        entry => entry && typeof entry === 'object' && entry.batch_ref === norm.batch_ref && !isBareBatchRef(entry)
      );
      if (richIdx >= 0) {
        recentToolCandidateRefs.push(recentToolCandidateRefs.splice(richIdx, 1)[0]);
        return;
      }
    } else if (typeof norm === 'object' && norm.batch_ref) {
      const bareIdx = recentToolCandidateRefs.findIndex(entry => isBareBatchRef(entry) && entry.batch_ref === norm.batch_ref);
      if (bareIdx >= 0) recentToolCandidateRefs.splice(bareIdx, 1);
    }
    const key = refDedupKey(norm);
    const existingIdx = recentToolCandidateRefs.findIndex(entry => refDedupKey(entry) === key);
    if (existingIdx >= 0) recentToolCandidateRefs.splice(existingIdx, 1);
    recentToolCandidateRefs.push(norm);
    while (recentToolCandidateRefs.length > MAX_ACTIVE_CANDIDATE_REFS) {
      recentToolCandidateRefs.shift();
    }
  };

  const recordCandidateRefsFromToolResult = (toolName, value, isError, details = null) => {
    const src = value && typeof value === 'object' ? value : details && typeof details === 'object' ? details : null;
    if (!src || typeof src !== 'object') return;
    if (Array.isArray(src.batches)) {
      for (const batch of src.batches) {
        if (typeof batch === 'string' && batch.trim()) {
          pushRecentCandidateRef({ batch_ref: batch.trim() });
        } else if (batch && typeof batch === 'object' && typeof batch.batch_ref === 'string' && batch.batch_ref.trim()) {
          pushRecentCandidateRef({
            batch_ref: batch.batch_ref.trim(),
            candidate_id: batch.best_candidate_id ?? batch.candidate_id,
            checkpoint_id: batch.checkpoint_id,
          });
        }
      }
    }
    if (Array.isArray(src.recent_batch_refs)) {
      for (const ref of src.recent_batch_refs) {
        if (typeof ref === 'string' && ref.trim()) pushRecentCandidateRef({ batch_ref: ref.trim() });
      }
    }
    if (typeof src.last_batch_ref === 'string' && src.last_batch_ref.trim()) {
      pushRecentCandidateRef({ batch_ref: src.last_batch_ref.trim() });
    }
    if (Array.isArray(src.registered_candidates)) {
      for (const item of src.registered_candidates) {
        if (item && typeof item === 'object') {
          pushRecentCandidateRef({
            candidate_handle: item.candidate_handle,
            candidate_id: item.candidate_id,
            batch_ref: item.batch_ref,
            checkpoint_id: item.checkpoint_id,
            label: item.label,
            note: item.note,
          });
        }
      }
    }
    const isWorkbenchTool = toolName === 'python' || toolName === 'trajectory_window_workbench_python';
    const isCommitTool = toolName === 'commit' || toolName === 'trajectory_admit_and_commit';
    if (!isError && (toolName === 'trajectory_keep_candidate' || isWorkbenchTool || (isCommitTool && src.committed !== true))) {
      if (src.candidate_handle || src.candidate_id || src.batch_ref || src.checkpoint_id) {
        pushRecentCandidateRef({
          candidate_handle: src.candidate_handle,
          candidate_id: src.candidate_id,
          batch_ref: src.batch_ref,
          checkpoint_id: src.checkpoint_id,
          label: src.label,
          note: src.note,
        });
      }
    }
  };

  const recordFrontierCheckpoint = (timeS, rev, checkpointId = null) => {
    if (!Number.isFinite(timeS) && !Number.isSafeInteger(rev)) return;
    if (checkpointId) currentCheckpointId = checkpointId;
    const entry = {
      head_revision: Number.isSafeInteger(rev) ? rev : currentHeadRev,
      reference_time_s: Number.isFinite(timeS) ? Number(timeS) : Number(currentHeadTimeS),
      ...(currentCheckpointId ? { checkpoint_id: currentCheckpointId } : {}),
    };
    const last = frontierCheckpoints[frontierCheckpoints.length - 1];
    if (last && last.head_revision === entry.head_revision && last.reference_time_s === entry.reference_time_s) {
      if (entry.checkpoint_id && !last.checkpoint_id) last.checkpoint_id = entry.checkpoint_id;
      return;
    }
    frontierCheckpoints.push(entry);
    while (frontierCheckpoints.length > MAX_FRONTIER_CHECKPOINTS) {
      const evicted = frontierCheckpoints.shift();
      archivedCheckpointCount += 1;
      if (earliestArchivedRev === null || evicted.head_revision < earliestArchivedRev) earliestArchivedRev = evicted.head_revision;
      if (latestArchivedRev === null || evicted.head_revision > latestArchivedRev) latestArchivedRev = evicted.head_revision;
    }
  };
  if (hasInitialHeadTime || initialHeadRev > 0) {
    recordFrontierCheckpoint(initialHeadTimeS, initialHeadRev, currentCheckpointId);
  }

  const updateHeadProgress = (timeS, rev, { isRewind = false, checkpointId = null } = {}) => {
    if (Number.isFinite(timeS)) {
      const prevTimeS = currentHeadTimeS;
      currentHeadTimeS = timeS;
      if (currentHeadTimeS > peakCommittedTimeS) peakCommittedTimeS = currentHeadTimeS;
      if (isRewind) {
        rewindCount += 1;
        if (Number.isFinite(prevTimeS) && prevTimeS > currentHeadTimeS) rewoundReferenceSTotal += prevTimeS - currentHeadTimeS;
      }
      committedDeltaS = currentHeadTimeS - initialHeadTimeS;
    } else if (isRewind) {
      rewindCount += 1;
    }
    if (Number.isSafeInteger(rev)) currentHeadRev = rev;
    recordFrontierCheckpoint(currentHeadTimeS, currentHeadRev, checkpointId);
  };

  const buildHandoffDocument = () => {
    const metrics = getContextMetrics?.() ?? {};
    const exactTokens = lastTurnProviderTokens ?? metrics.exact_provider_token_count ?? null;
    const calibratedTokens = metrics.calibrated_estimated_input_tokens ?? null;
    const rawBrief = (handoffBrief || lastAssistantText || '').trim();
    const boundedBrief = rawBrief.length > MAX_HANDOFF_BRIEF_CHARS ? rawBrief.slice(0, MAX_HANDOFF_BRIEF_CHARS - 20) + '\n...[truncated]' : rawBrief;
    const boundedBlocked =
      blockedToolAttempts.length > MAX_BLOCKED_TOOL_ATTEMPTS ? blockedToolAttempts.slice(-MAX_BLOCKED_TOOL_ATTEMPTS) : [...blockedToolAttempts];
    const workingDoc = readWorkingDocSync(workingPath);
    const authBinding = workingDoc ? buildAuthoritativeCompactionBinding(workingDoc) : null;
    const decisionReady = extractDecisionReadyHandoff(rawBrief, recentToolCandidateRefs, authBinding?.falsified_hypotheses ?? []);
    return {
      schema: 'trajectory.session_handoff.v1',
      relay_requested: true,
      relay_reason: relayReason,
      trigger_kind: triggerKind,
      request_stage3_refinement: refreshRequested || parseStructuredHandoffJson(rawBrief)?.request_stage3_refinement === true,
      triggered_thresholds: triggeredThresholds,
      created_at: new Date().toISOString(),
      run_id: config.run_id ?? null,
      task_id: config.task_id ?? null,
      session_turns: sessionTurns,
      exact_provider_token_count: exactTokens,
      calibrated_estimated_input_tokens: calibratedTokens,
      calibration_factor: metrics.calibration_factor ?? 1.0,
      committed_horizon_start_s: Number(initialHeadTimeS),
      committed_horizon_end_s: Number(currentHeadTimeS),
      committed_horizon_delta_s: Number(committedDeltaS),
      committed_horizon_net_delta_s: Number(committedDeltaS),
      peak_committed_reference_s: Number(peakCommittedTimeS),
      final_committed_reference_s: Number(currentHeadTimeS),
      independent_replay_end_s: null,
      rewind_count: Number(rewindCount),
      rewound_reference_s_total: Number(rewoundReferenceSTotal),
      head_revision_start: initialHeadRev,
      head_revision_end: currentHeadRev,
      head_revision_delta: Number(currentHeadRev - initialHeadRev),
      head_regressed: Boolean(currentHeadTimeS < initialHeadTimeS - 1e-9),
      stop_after_reference_s: stopAfterReferenceS,
      checkpoint_id: authBinding?.checkpoint_id ?? currentCheckpointId ?? null,
      best_candidate: authBinding?.best_candidate ?? null,
      progress_accounting: {
        peak_committed_reference_s: Number(peakCommittedTimeS),
        final_committed_reference_s: Number(currentHeadTimeS),
        independent_replay_end_s: null,
        rewind_count: Number(rewindCount),
        rewound_reference_s_total: Number(rewoundReferenceSTotal),
        committed_horizon_net_delta_s: Number(committedDeltaS),
        head_revision_delta: Number(currentHeadRev - initialHeadRev),
        head_regressed: Boolean(currentHeadTimeS < initialHeadTimeS - 1e-9),
      },
      pending_execution: pendingExecution,
      grace_turn_used: handoffGraceTurns > 0,
      grace_turns_completed: handoffGraceTurns,
      forced_stop_guard: forcedStopGuard,
      blocked_tool_attempts: boundedBlocked,
      rolling_window_policy: {
        max_frontier_checkpoints: MAX_FRONTIER_CHECKPOINTS,
        max_brief_chars: MAX_HANDOFF_BRIEF_CHARS,
        max_active_candidate_refs: HANDOFF_LIMITS.max_active_candidate_refs,
        max_falsified_hypotheses: HANDOFF_LIMITS.max_falsified_hypotheses,
      },
      frontier_checkpoints: frontierCheckpoints.map(cp => ({ ...cp })),
      active_candidate_refs: decisionReady.active_candidate_refs,
      falsified_hypotheses: decisionReady.falsified_hypotheses,
      next_discriminating_experiment: decisionReady.next_discriminating_experiment,
      earlier_history_index: {
        archived_checkpoint_count: archivedCheckpointCount,
        earliest_archived_revision: earliestArchivedRev,
        latest_archived_revision: latestArchivedRev,
        on_demand_hint: 'Earlier checkpoints are preserved in the authoritative run ledger and inspectable inside python.',
      },
      handoff_brief: boundedBrief,
    };
  };

  const isSymlinkSafeFileTarget = targetPath => {
    if (!targetPath) return false;
    try {
      if (resolvedControllerDir && lstatSync(resolvedControllerDir).isSymbolicLink()) return false;
    } catch (err) {
      if (err?.code !== 'ENOENT') return false;
    }
    try {
      if (lstatSync(targetPath).isSymbolicLink()) return false;
    } catch (err) {
      if (err?.code !== 'ENOENT') return false;
    }
    return true;
  };

  const writeHandoffFileSync = () => {
    if (!relayRequested || taskFinished || !handoffPath) return null;
    if (!isSymlinkSafeFileTarget(handoffPath)) return null;
    const doc = buildHandoffDocument();
    atomicWriteJsonSync(handoffPath, doc);
    return doc;
  };

  const readControllerStatusSafeSync = () => {
    if (!isSymlinkSafeFileTarget(controllerStatusPath)) return null;
    if (!existsSync(controllerStatusPath)) return {};
    try {
      const parsed = JSON.parse(readFileSync(controllerStatusPath, 'utf8'));
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
    } catch {
      return {};
    }
  };

  const clearCleanStopControllerStatusSync = () => {
    const existing = readControllerStatusSafeSync();
    if (!existing || !Object.prototype.hasOwnProperty.call(existing, 'clean_stop_reason')) return false;
    const cleaned = { ...existing };
    delete cleaned.clean_stop_reason;
    atomicWriteJsonSync(controllerStatusPath, cleaned);
    return true;
  };

  const writeCleanStopControllerStatusSync = reason => {
    if (!reason || !VALID_CLEAN_STOP_REASONS.has(reason) || relayRequested || taskFinished || !controllerStatusPath) {
      return null;
    }
    const existing = readControllerStatusSafeSync();
    if (existing === null) return null;
    const updated = {
      ...existing,
      status: 'returned',
      returncode: 0,
      run_id: existing.run_id ?? config.run_id ?? null,
      release_id: existing.release_id ?? config.release?.release_id ?? null,
      relay_requested: false,
      clean_stop_reason: reason,
      finished_unix_s: Date.now() / 1000,
    };
    atomicWriteJsonSync(controllerStatusPath, updated);
    return { controllerStatusPath, cleanStopReason: reason };
  };

  const finalizeBudgetExhaustedIfNeeded = () => {
    if (taskFinished || relayRequested) return null;
    if (!cleanStopReason && isBudgetExhaustedSync(readWorkingDocSync(workingPath))) {
      cleanStopReason = 'budget_exhausted';
    }
    if (cleanStopReason) {
      return writeCleanStopControllerStatusSync(cleanStopReason);
    }
    return null;
  };

  const finalizeControllerReturn = () => {
    if (taskFinished) {
      clearCleanStopControllerStatusSync();
      return null;
    }
    if (!relayRequested) {
      return finalizeBudgetExhaustedIfNeeded()
        ? { handoffPath: null, controllerStatusPath, handoff: null, cleanStopReason }
        : null;
    }
    const handoff = writeHandoffFileSync();
    const existing = readControllerStatusSafeSync();
    if (existing !== null) {
      const cleaned = { ...existing };
      delete cleaned.clean_stop_reason;
      const updated = {
        ...cleaned,
        status: 'returned',
        returncode: 0,
        run_id: cleaned.run_id ?? config.run_id ?? null,
        release_id: cleaned.release_id ?? config.release?.release_id ?? null,
        relay_requested: true,
        relay_reason: relayReason,
        trigger_kind: triggerKind,
        session_handoff_path: handoffPath,
        finished_unix_s: Date.now() / 1000,
      };
      atomicWriteJsonSync(controllerStatusPath, updated);
    }
    return { handoffPath, controllerStatusPath, handoff };
  };

  const extension = pi => {
    pi.on('turn_start', () => {
      lastTurnProviderTokens = null;
      lastAssistantText = '';
      if (cleanStopReason) {
        cleanStopReason = null;
        clearCleanStopControllerStatusSync();
      }
    });

    pi.on('message_end', event => {
      const msg = event?.message;
      if (msg?.role !== 'assistant') return;
      if (msg.stopReason === 'error' || msg.stopReason === 'aborted') return;
      const actualTokens = extractProviderInputTokens(msg.usage);
      if (actualTokens !== null) lastTurnProviderTokens = actualTokens;
      const text = extractAssistantText(msg);
      if (text) {
        lastAssistantText = text;
        if (relayRequested) handoffBrief = text;
      }
      if (state === 'active') sessionTurns += 1;
    });

    pi.on('tool_execution_start', event => {
      if (event?.toolCallId) inFlightToolCalls.add(event.toolCallId);
    });

    pi.on('tool_execution_end', event => {
      if (event?.toolCallId) inFlightToolCalls.delete(event.toolCallId);
    });

    pi.on('tool_call', event => {
      if (policy.enabled && state !== 'active') {
        if (state === 'handoff_complete') {
          forcedStopGuard = true;
          if (event?.toolName) blockedToolAttempts.push(event.toolName);
          return {
            block: true,
            reason: 'Session relay handoff already completed; stopping cleanly without executing further tools.',
            terminate: true,
          };
        }
        if (handoffGraceTurns >= 1) {
          forcedStopGuard = true;
          handoffGraceTurns = Math.max(handoffGraceTurns, 1);
          if (event?.toolName) blockedToolAttempts.push(event.toolName);
          state = 'handoff_complete';
          return {
            block: true,
            reason: 'Session relay handoff grace turn limit reached; stopping cleanly at the safe point without duplicating commits.',
            terminate: true,
          };
        }
        if (!isReadOnlyHandoffToolCall(event?.toolName, event?.input)) {
          forcedStopGuard = true;
          handoffGraceTurns = Math.max(handoffGraceTurns, 1);
          if (event?.toolName) blockedToolAttempts.push(event.toolName);
          state = 'handoff_complete';
          return {
            block: true,
            reason: `Session relay handoff is active: tool "${event?.toolName}" is blocked to prevent new searches or duplicate commits. Stopping cleanly at the safe point.`,
            terminate: true,
          };
        }
        return undefined;
      }

      // Hook 1: Pre-commit slice phase-transition soft review (once per {head_revision}:{compiled_digest}:{requested_prefix_steps})
      const isCommitTool = event?.toolName === 'commit' || event?.toolName === 'trajectory_admit_and_commit';
      if (isCommitTool && event?.input?.commit !== false) {
        const evaluateHook1 = (goalState, workingDoc, sliceReview = null) => {
          if (!goalState || typeof goalState !== 'object') return undefined;
          const persistedKeys = Array.isArray(workingDoc?.precommit_review_prompted)
            ? workingDoc.precommit_review_prompted.filter(k => typeof k === 'string' && k)
            : [];

          if (sliceReview && sliceReview.resolved === true) {
            if (sliceReview.review_pending !== true) return undefined;
            const compiledDigest = String(
              sliceReview.compiled_digest ||
                sliceReview.candidate_id ||
                event?.input?.candidate_id ||
                event?.input?.candidate_handle ||
                ''
            );
            if (!compiledDigest) return undefined;
            const effHeadRev = Number.isSafeInteger(sliceReview.head_revision)
              ? sliceReview.head_revision
              : Number.isSafeInteger(goalState?.head_revision)
                ? goalState.head_revision
                : currentHeadRev;
            const effPrefixSteps = Number.isSafeInteger(sliceReview.requested_prefix_steps)
              ? sliceReview.requested_prefix_steps
              : extractRequestedPrefixSteps(event?.input);
            const dedupKey = effPrefixSteps !== null ? `${effHeadRev}:${compiledDigest}:${effPrefixSteps}` : `${effHeadRev}:${compiledDigest}`;
            if (persistedKeys.includes(dedupKey) || localPrecommitPrompted.has(dedupKey)) return undefined;
            localPrecommitPrompted.add(dedupKey);
            if (workingPath) {
              const baseDoc = workingDoc ?? {
                schema: 'trajectory.pi_working_memory.v2',
                notes: { goal: config?.goal ?? '' },
                runtime: {},
                ledger_revision: 0,
                facts: {},
                model_assessments: {},
                active_index: {},
                receipt_ids: [],
                tool_knowledge: {},
                validation_failures: [],
              };
              const nextKeys = [...new Set([...persistedKeys, ...localPrecommitPrompted])].slice(-256);
              writeWorkingDocBoundedSync(workingPath, { ...baseDoc, precommit_review_prompted: nextKeys }, workingMaxBytes, effHeadRev);
            }
            const rawTransitions =
              Array.isArray(sliceReview.slice_phase_transitions) && sliceReview.slice_phase_transitions.length > 0
                ? sliceReview.slice_phase_transitions
                : Array.isArray(sliceReview.new_grasp_phases)
                  ? sliceReview.new_grasp_phases
                  : [];
            const phases = rawTransitions.length > 0 ? rawTransitions.map(formatPhaseItem).join(', ') : 'phase transition';
            const extremaStr = formatSliceExtremaSummary(sliceReview.slice_extrema_facts);
            const winStr =
              Array.isArray(sliceReview.slice_window_s) && sliceReview.slice_window_s.length === 2
                ? ` slice=[${sliceReview.slice_window_s[0]}..${sliceReview.slice_window_s[1]}s]`
                : '';
            const cardText = extremaStr ? ` Extrema (${extremaStr}).` : '';
            const isWeakPrior = getHand3dGtAvailable() === false;
            const showHint = isWeakPrior
              ? "RGB-vs-Sim ctx.show(row, ..., compare=('rgb', 'sim'))"
              : "3-Way ctx.show(row, ..., compare=('rgb', 'staged', 'sim'))";
            const inspectHint = isWeakPrior
              ? 'Inspect Real RGB vs Native Sim visual & contact comparison via python, or re-run commit to confirm.'
              : 'Inspect 3-Way RGB/staged/Native visual & contact comparison via python, or re-run commit to confirm.';
            return {
              block: true,
              reason:
                `Pre-commit soft review (${dedupKey}): commit slice${winStr} crosses ${phases} without candidate-bound ` +
                `${showHint} or positive contact_diff evidence.${cardText} ${inspectHint}`,
            };
          }

          const lastBatch = goalState?.hook_state?.last_batch ?? goalState?.last_batch ?? null;
          const matched = matchBatchCandidateForCommit(lastBatch, event?.input, goalState);
          const cand = matched?.cand ?? null;
          const matchedBatch = matched?.batch ?? lastBatch;
          if (!cand) return undefined;
          const sliceTransitions = Array.isArray(cand.slice_phase_transitions) ? cand.slice_phase_transitions : [];
          const hasTransitions = cand.new_grasp_phase_review_pending === true || sliceTransitions.length > 0;
          if (!hasTransitions) return undefined;
          const compiledDigest = String(cand.compiled_digest || cand.candidate_id || event?.input?.candidate_id || event?.input?.candidate_handle || '');
          const visualDigests = Array.isArray(goalState?.visual_evidence_digests) ? goalState.visual_evidence_digests : [];
          const posPreaimDigests = Array.isArray(goalState?.positive_preaim_diff_digests) ? goalState.positive_preaim_diff_digests : null;
          const negPreaimDigests = Array.isArray(goalState?.negative_preaim_diff_digests) ? goalState.negative_preaim_diff_digests : [];
          const hasPosPreaim = Boolean(
            cand.has_preaim_diff_evidence === true ||
              (compiledDigest && posPreaimDigests && posPreaimDigests.includes(compiledDigest) && !negPreaimDigests.includes(compiledDigest))
          );
          const hasBoundEvidence = Boolean(
            cand.has_3way_show_evidence === true || hasPosPreaim || (compiledDigest && visualDigests.includes(compiledDigest))
          );
          if (hasBoundEvidence || !compiledDigest) return undefined;
          const effHeadRev = Number.isSafeInteger(matchedBatch?.head_revision)
            ? matchedBatch.head_revision
            : Number.isSafeInteger(goalState?.head_revision)
              ? goalState.head_revision
              : currentHeadRev;
          const effPrefixSteps = extractRequestedPrefixSteps(event?.input);
          const dedupKey = effPrefixSteps !== null ? `${effHeadRev}:${compiledDigest}:${effPrefixSteps}` : `${effHeadRev}:${compiledDigest}`;
          if (persistedKeys.includes(dedupKey) || localPrecommitPrompted.has(dedupKey)) return undefined;
          localPrecommitPrompted.add(dedupKey);
          if (workingPath) {
            const baseDoc = workingDoc ?? {
              schema: 'trajectory.pi_working_memory.v2',
              notes: { goal: config?.goal ?? '' },
              runtime: {},
              ledger_revision: 0,
              facts: {},
              model_assessments: {},
              active_index: {},
              receipt_ids: [],
              tool_knowledge: {},
              validation_failures: [],
            };
            const nextKeys = [...new Set([...persistedKeys, ...localPrecommitPrompted])].slice(-256);
            writeWorkingDocBoundedSync(workingPath, { ...baseDoc, precommit_review_prompted: nextKeys }, workingMaxBytes, effHeadRev);
          }
          const rawList = sliceTransitions.length > 0 ? sliceTransitions : Array.isArray(cand.new_grasp_phases) ? cand.new_grasp_phases : [];
          const phases = rawList.length > 0 ? rawList.map(formatPhaseItem).join(', ') : 'new phase transition';
          const extremaStr = formatSliceExtremaSummary(cand.slice_extrema_facts);
          const cardText = extremaStr ? ` Extrema (${extremaStr}).` : '';
          const isWeakPrior2 = getHand3dGtAvailable() === false;
          const showHint2 = isWeakPrior2
            ? "RGB-vs-Sim ctx.show(row, ..., compare=('rgb', 'sim'))"
            : "3-Way ctx.show(row, ..., compare=('rgb', 'staged', 'sim'))";
          const inspectHint2 = isWeakPrior2
            ? 'Inspect Real RGB vs Native Sim visual & contact comparison via python, or re-run commit to confirm.'
            : 'Inspect 3-Way RGB/staged/Native visual & contact comparison via python, or re-run commit to confirm.';
          return {
            block: true,
            reason:
              `Pre-commit soft review (${dedupKey}): candidate enters ${phases} without candidate-bound ` +
              `${showHint2} or positive contact_diff evidence.${cardText} ${inspectHint2}`,
          };
        };

        const evaluateMidrunCheck = async (goalState, sliceReview, remoteRead, workingDoc) => {
          if (!midrunPolicy.enabled) return undefined;
          const effHeadRev = Number.isSafeInteger(sliceReview?.head_revision)
            ? sliceReview.head_revision
            : Number.isSafeInteger(goalState?.head_revision)
              ? goalState.head_revision
              : currentHeadRev;
          const effDigest = String(
            sliceReview?.compiled_digest ||
              event?.input?.compiled_digest ||
              remoteRead?.midrun_bundle?.candidate_binding?.compiled_digest ||
              event?.input?.candidate_id ||
              event?.input?.candidate_handle ||
              ''
          );
          const effPrefixSteps = Number.isSafeInteger(sliceReview?.requested_prefix_steps)
            ? sliceReview.requested_prefix_steps
            : extractRequestedPrefixSteps(event?.input);
          const passKey = `${effHeadRev}:${effDigest}:${effPrefixSteps ?? 'full'}`;
          const persistedPassed = Array.isArray(workingDoc?.midrun_passed_digests)
            ? workingDoc.midrun_passed_digests.filter(k => typeof k === 'string' && k)
            : [];
          if (effDigest && persistedPassed.includes(passKey)) return undefined;

          const recordPassed = () => {
            if (!workingPath || !effDigest) return;
            const baseDoc = readWorkingDocSync(workingPath) ?? workingDoc ?? {
              schema: 'trajectory.pi_working_memory.v2',
              notes: { goal: config?.goal ?? '' },
              runtime: {},
              ledger_revision: 0,
              facts: {},
              model_assessments: {},
              active_index: {},
              receipt_ids: [],
              tool_knowledge: {},
              validation_failures: [],
            };
            const prevPassed = Array.isArray(baseDoc.midrun_passed_digests) ? baseDoc.midrun_passed_digests : [];
            const nextPassed = [...new Set([...prevPassed, passKey])].slice(-256);
            writeWorkingDocBoundedSync(workingPath, { ...baseDoc, midrun_passed_digests: nextPassed }, workingMaxBytes, effHeadRev);
          };

          const recordUnknown = parsed => {
            if (!workingPath || !effDigest) return;
            const baseDoc = readWorkingDocSync(workingPath) ?? workingDoc ?? {
              schema: 'trajectory.pi_working_memory.v2',
              notes: { goal: config?.goal ?? '' },
              runtime: {},
              ledger_revision: 0,
              facts: {},
              model_assessments: {},
              active_index: {},
              receipt_ids: [],
              tool_knowledge: {},
              validation_failures: [],
            };
            const prevUnk = Array.isArray(baseDoc.midrun_unknown_verdicts) ? baseDoc.midrun_unknown_verdicts : [];
            const nextUnk = [
              ...prevUnk.filter(u => u && u.pass_key !== passKey),
              {
                pass_key: passKey,
                status: 'UNKNOWN',
                blocking_axes: parsed.blocking_axes || [],
                objective_discrepancy: parsed.objective_discrepancy || 'unverifiable',
                recorded_at: new Date().toISOString(),
              },
            ].slice(-64);
            writeWorkingDocBoundedSync(workingPath, { ...baseDoc, midrun_unknown_verdicts: nextUnk }, workingMaxBytes, effHeadRev);
          };

          const preVerdict = remoteRead?.midrun_check;
          if (preVerdict && typeof preVerdict === 'object') {
            const st = String(preVerdict.status || '').toLowerCase();
            if (st === 'skipped') return undefined;
            try {
              const parsed = parseMidrunCheckVerdict(preVerdict);
              if (parsed.status === 'PASS') {
                recordPassed();
                return undefined;
              }
              if (parsed.status === 'UNKNOWN') {
                // Preserve UNKNOWN honestly (NEVER record as PASS!); block if blocking_axes present.
                recordUnknown(parsed);
                if (Array.isArray(parsed.blocking_axes) && parsed.blocking_axes.length > 0) {
                  return {
                    block: true,
                    reason:
                      `Mid-run visual check UNKNOWN+BLOCK (${effDigest || 'candidate'}): ` +
                      `[${parsed.blocking_axes.join(', ')}] ${parsed.objective_discrepancy}.`,
                  };
                }
                return undefined;
              }
              return {
                block: true,
                reason:
                  `Mid-run visual check BLOCKED commit (${effDigest || 'candidate'}): ` +
                  `[${parsed.blocking_axes.join(', ') || 'visual_kinematic_mismatch'}] ${parsed.objective_discrepancy}. ` +
                  'Diagnose & refine the candidate before committing.',
              };
            } catch (err) {
              return {
                block: true,
                reason: `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): ${sanitizeBlindText(err?.message || err)}`,
              };
            }
          }

          const bundle = remoteRead?.midrun_bundle;
          if (bundle && typeof bundle === 'object') {
            if (bundle.status === 'skipped') return undefined;
            if (bundle.status !== 'ready') {
              return {
                block: true,
                reason: `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): ${sanitizeBlindText(bundle.objective_discrepancy || bundle.reason || 'bundle not ready')}`,
              };
            }
            // P0-5 & R2 P1-1 fix: verify bundle.candidate_binding strictly matches the exact commit target (fail closed on missing/empty or int-vs-null prefix mismatch).
            const cBind = bundle.candidate_binding && typeof bundle.candidate_binding === 'object' ? bundle.candidate_binding : null;
            if (cBind) {
              const bDig = String(cBind.compiled_digest || '').trim();
              const targetDig = String(sliceReview?.compiled_digest || event?.input?.compiled_digest || '').trim();
              if (targetDig && (!bDig || bDig !== targetDig)) {
                return {
                  block: true,
                  reason: `Mid-run visual check fail-closed BLOCK (${targetDig}): candidate_binding_mismatch (bundle=${sanitizeBlindText(bDig || 'missing')} != target=${sanitizeBlindText(targetDig)})`,
                };
              }
              const bCid = String(cBind.candidate_id || '').trim();
              const targetCid = String(event?.input?.candidate_id || '').trim();
              if (targetCid && (!bCid || bCid !== targetCid)) {
                return {
                  block: true,
                  reason: `Mid-run visual check fail-closed BLOCK (${effDigest || targetCid}): candidate_binding_id_mismatch (bundle=${sanitizeBlindText(bCid || 'missing')} != target=${sanitizeBlindText(targetCid)})`,
                };
              }
              if (Object.prototype.hasOwnProperty.call(cBind, 'requested_prefix_steps')) {
                const rawBindPrefix = cBind.requested_prefix_steps;
                const bindPrefixValid = rawBindPrefix === null || rawBindPrefix === undefined || Number.isSafeInteger(rawBindPrefix);
                const normBindPrefix = rawBindPrefix === undefined ? null : rawBindPrefix;
                const normTargetPrefix = Number.isSafeInteger(effPrefixSteps) ? effPrefixSteps : null;
                if (!bindPrefixValid || normBindPrefix !== normTargetPrefix) {
                  return {
                    block: true,
                    reason: `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): candidate_binding_prefix_mismatch (bundle=${String(rawBindPrefix)} != target=${String(normTargetPrefix)})`,
                  };
                }
              }
            }
            try {
              let rawRes;
              if (typeof midrunChecker === 'function') {
                rawRes = await midrunChecker(bundle, { event, config, configPath, timeoutMs: midrunPolicy.timeoutMs });
              } else {
                const mimes = Array.isArray(bundle.image_mime_types) ? bundle.image_mime_types : [];
                const imgsFromB64 = Array.isArray(bundle.images_b64)
                  ? bundle.images_b64
                      .map((b, idx) => ({ data: String(b ?? '').trim(), mimeType: detectBase64ImageMimeType(b, mimes[idx]) }))
                      .filter(im => im.data.length > 0)
                  : [];
                const imgsFromPaths = Array.isArray(bundle.image_paths)
                  ? bundle.image_paths
                      .map(p => ({ path: String(p ?? '').trim() }))
                      .filter(im => im.path.length > 0)
                  : [];
                const imgs = imgsFromB64.length > 0 ? imgsFromB64 : imgsFromPaths;
                // P0-5 fix: fail-closed when ready bundle carries zero non-empty images (never allow text-only PASS!).
                if (imgs.length === 0) {
                  return {
                    block: true,
                    reason: `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): missing_images in midrun_bundle`,
                  };
                }
                const authOpts = resolveSessionAuthOptions(config, configPath, agentDir);
                const bridgeOpts = {
                  provider: authOpts.provider,
                  model: config.model?.id ?? 'gpt-6.3-astra',
                  thinking: midrunPolicy.thinking,
                  system_prompt: bundle.system_prompt,
                  user_text: bundle.user_text,
                  images: imgs,
                  ...(authOpts.credentialPath ? { credential_path: authOpts.credentialPath } : {}),
                  ...(authOpts.authPath ? { auth_path: authOpts.authPath } : {}),
                  ...(authOpts.modelsPath ? { models_path: authOpts.modelsPath } : {}),
                  ...(authOpts.baseUrl ? { base_url: authOpts.baseUrl } : {}),
                  ...(authOpts.api ? { api: authOpts.api } : {}),
                };
                const bridgeFn = typeof midrunBridge === 'function' ? midrunBridge : invokeLlmBridge;
                const timeoutSig = AbortSignal.timeout(midrunPolicy.timeoutMs);
                let timerId = null;
                const bridgePromise = bridgeFn({ ...bridgeOpts, signal: timeoutSig });
                const timeoutPromise = new Promise((_, reject) => {
                  timerId = setTimeout(
                    () => reject(new Error(`Mid-run visual check timed out after ${midrunPolicy.timeoutMs}ms`)),
                    midrunPolicy.timeoutMs
                  );
                });
                const bridgeRes = await Promise.race([bridgePromise, timeoutPromise]).finally(() => {
                  if (timerId !== null) clearTimeout(timerId);
                });
                rawRes = bridgeRes?.text ?? '';
              }
              const parsed = parseMidrunCheckVerdict(rawRes);
              if (parsed.status === 'PASS') {
                recordPassed();
                return undefined;
              }
              if (parsed.status === 'UNKNOWN') {
                recordUnknown(parsed);
                if (Array.isArray(parsed.blocking_axes) && parsed.blocking_axes.length > 0) {
                  return {
                    block: true,
                    reason:
                      `Mid-run visual check UNKNOWN+BLOCK (${effDigest || 'candidate'}): ` +
                      `[${parsed.blocking_axes.join(', ')}] ${parsed.objective_discrepancy}.`,
                  };
                }
                return undefined;
              }
              return {
                block: true,
                reason:
                  `Mid-run visual check BLOCKED commit (${effDigest || 'candidate'}): ` +
                  `[${parsed.blocking_axes.join(', ') || 'visual_kinematic_mismatch'}] ${parsed.objective_discrepancy}. ` +
                  'Diagnose & refine the candidate before committing.',
              };
            } catch (err) {
              return {
                block: true,
                reason: `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): ${sanitizeBlindText(err?.message || err)}`,
              };
            }
          }

          if (typeof midrunChecker === 'function') {
            try {
              const rawRes = await midrunChecker(
                {
                  anonymous_id: effDigest || String(event?.input?.candidate_id || 'cand'),
                  candidate_id: event?.input?.candidate_id ?? null,
                  compiled_digest: effDigest || null,
                  requested_prefix_steps: effPrefixSteps,
                  slice_review: sliceReview ?? null,
                },
                { event, config, configPath }
              );
              const parsed = parseMidrunCheckVerdict(rawRes);
              if (parsed.status === 'PASS') {
                recordPassed();
                return undefined;
              }
              if (parsed.status === 'UNKNOWN') {
                recordUnknown(parsed);
                if (Array.isArray(parsed.blocking_axes) && parsed.blocking_axes.length > 0) {
                  return {
                    block: true,
                    reason:
                      `Mid-run visual check UNKNOWN+BLOCK (${effDigest || 'candidate'}): ` +
                      `[${parsed.blocking_axes.join(', ')}] ${parsed.objective_discrepancy}.`,
                  };
                }
                return undefined;
              }
              return {
                block: true,
                reason:
                  `Mid-run visual check BLOCKED commit (${effDigest || 'candidate'}): ` +
                  `[${parsed.blocking_axes.join(', ') || 'visual_kinematic_mismatch'}] ${parsed.objective_discrepancy}. ` +
                  'Diagnose & refine the candidate before committing.',
              };
            } catch (err) {
              return {
                block: true,
                reason: `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): ${sanitizeBlindText(err?.message || err)}`,
              };
            }
          }
          return {
            block: true,
            reason:
              `Mid-run visual check fail-closed BLOCK (${effDigest || 'candidate'}): ` +
              'precommit RPC did not supply midrun_bundle/midrun_check while midrun_visual_check=true.',
          };
        };

        const workingDoc = readWorkingDocSync(workingPath);
        if (!canCallRemoteGoalRpc()) {
          const hook1Res = evaluateHook1(workingDoc?.facts?.goal_state ?? null, workingDoc, null);
          if (hook1Res?.block) return hook1Res;
          if (midrunPolicy.enabled) {
            return evaluateMidrunCheck(workingDoc?.facts?.goal_state ?? null, null, null, workingDoc);
          }
          return undefined;
        }
        const commitSliceRequest = {
          ...(event?.input?.batch_ref !== undefined ? { batch_ref: event.input.batch_ref } : {}),
          ...(event?.input?.candidate_id !== undefined ? { candidate_id: event.input.candidate_id } : {}),
          ...(event?.input?.candidate_handle !== undefined ? { candidate_handle: event.input.candidate_handle } : {}),
          ...(event?.input?.checkpoint_id !== undefined ? { checkpoint_id: event.input.checkpoint_id } : {}),
          ...(event?.input?.requested_prefix_steps !== undefined ? { requested_prefix_steps: event.input.requested_prefix_steps } : {}),
          ...(event?.input?.prefix_steps !== undefined ? { prefix_steps: event.input.prefix_steps } : {}),
        };
        return (async () => {
          const remoteRead = await callRemoteGoalRpc(
            {
              view: 'goal_state',
              commit_slice_request: commitSliceRequest,
              ...(midrunPolicy.enabled ? { prepare_midrun_bundle: true } : {}),
            },
            'precommit-read'
          );
          const remoteGoalState = extractGoalStateFromRpc(remoteRead);
          const sliceReview = remoteRead?.slice_review ?? remoteGoalState?.slice_review ?? null;
          if (remoteGoalState) lastKnownRemoteGoalState = remoteGoalState;
          const goalState = remoteGoalState ?? workingDoc?.facts?.goal_state ?? null;
          const hook1Res = evaluateHook1(goalState, workingDoc, sliceReview);
          if (hook1Res?.block) return hook1Res;
          if (midrunPolicy.enabled && remoteRead === null && typeof midrunChecker !== 'function') {
            return {
              block: true,
              reason: 'Mid-run visual check fail-closed BLOCK: precommit RPC unavailable or timed out.',
            };
          }
          return evaluateMidrunCheck(goalState, sliceReview, remoteRead, workingDoc);
        })();
      }

      // Hook 4: One-time Pre-finish soft review when operational goals are unresolved or lack triad evidence
      const isFinishTool = event?.toolName === 'finish' || event?.toolName === 'trajectory_finish';
      if (isFinishTool) {
        const workingDoc = readWorkingDocSync(workingPath);
        if (localPrefinishPrompted || workingDoc?.prefinish_review_prompted === true) return undefined;
        const localGoalState = workingDoc?.facts?.goal_state ?? null;
        if (!localGoalState && !canCallRemoteGoalRpc()) return undefined;
        return (async () => {
          let goalState = localGoalState;
          if (canCallRemoteGoalRpc()) {
            const remoteRead = await callRemoteGoalRpc(
              {
                view: 'goal_state',
                ...(stopAfterReferenceS !== null ? { expected_stop_after_reference_s: stopAfterReferenceS } : {}),
              },
              'prefinish-read'
            );
            const remoteGoalState = extractGoalStateFromRpc(remoteRead);
            if (remoteGoalState) {
              lastKnownRemoteGoalState = remoteGoalState;
              goalState = remoteGoalState;
            }
          }
          if (!goalState || typeof goalState !== 'object') return undefined;
          if (localPrefinishPrompted || workingDoc?.prefinish_review_prompted === true) return undefined;
          const flagged = filterPrefinishFlaggedGoals(goalState);
          if (flagged.length === 0) return undefined;
          const headRev = Number.isSafeInteger(goalState.head_revision) ? goalState.head_revision : currentHeadRev;
          const stateKey = `finish:rev${headRev}:${flagged.map(g => g.goal_id || '?').join(',')}`;
          if (
            goalState?.hook_state?.prefinish_review_prompted === true &&
            (!goalState.hook_state.prefinish_review_state_key || goalState.hook_state.prefinish_review_state_key === stateKey)
          ) {
            localPrefinishPrompted = true;
            return undefined;
          }
          const remoteMark = await callRemoteGoalRpc(
            { view: 'goal_state', goal_action: 'mark_prefinish_review_prompted', state_key: stateKey, prompted: true },
            'prefinish-mark'
          );
          const remoteMarkPayload =
            remoteMark && typeof remoteMark.already_prompted === 'boolean'
              ? remoteMark
              : remoteMark?.goal_state && typeof remoteMark.goal_state.already_prompted === 'boolean'
                ? remoteMark.goal_state
                : null;
          localPrefinishPrompted = true;
          if (workingPath && workingDoc) {
            writeWorkingDocBoundedSync(workingPath, { ...workingDoc, prefinish_review_prompted: true }, workingMaxBytes, headRev);
          }
          if (remoteMarkPayload?.already_prompted === true) return undefined;
          const summary = flagged
            .map(g => {
              const mp = g.triad_missing_parts;
              const pva = g.plan_vs_actual_status;
              const extra = [
                Array.isArray(mp) && mp.length ? `missing:${mp.join('+')}` : '',
                pva && pva !== 'aligned' && pva !== 'pending' ? `plan:${pva}` : '',
              ]
                .filter(Boolean)
                .join(',');
              return `${g.goal_id}(${g.status}${extra ? ';' + extra : ''})`;
            })
            .join(', ');
          return {
            block: true,
            reason:
              `Pre-finish soft review (once before finish): active/unresolved operational goals need verification or candidate-level visual/contact evidence [${summary}]. ` +
              'Inspect whether rewind or additional evidence is needed, or re-run finish to confirm independent replay.',
          };
        })();
      }

      return undefined;
    });

    pi.on('tool_result', event => {
      const envelope = { content: event?.content, details: event?.details, isError: event?.isError };
      const { value, receipt: parsedReceipt } = parseEnvelope(envelope);
      const receipt = parsedReceipt ?? (value?.tool_receipt?.schema === 'trajectory.tool_receipt.v2' ? value.tool_receipt : null);
      const toolMsg = { role: 'toolResult', toolName: event?.toolName, isError: event?.isError, content: event?.content, details: event?.details };
      if (isFinishDeliveryResult(toolMsg)) {
        taskFinished = true;
        cleanStopReason = null;
        clearCleanStopControllerStatusSync();
        return;
      }
      recordCandidateRefsFromToolResult(event?.toolName, value, Boolean(event?.isError), event?.details);
      if (event?.toolName === 'trajectory_repair_read' && !event?.isError) {
        const head = value?.head ?? receipt?.cache_snapshot?.facts?.execution_head ?? null;
        if (head && typeof head === 'object') {
          pendingExecution = head.pending_execution ?? null;
          const timeS = head.start_ref?.reference_time_s;
          const rev = head.revision ?? value?.current_head_revision;
          const ckpt = head.start_ref?.artifact_ref?.artifact_id ?? null;
          if (!hasInitialHeadTime && committedCount === 0 && rewindCount === 0) {
            if (Number.isFinite(timeS)) {
              initialHeadTimeS = timeS;
              currentHeadTimeS = timeS;
              peakCommittedTimeS = timeS;
              hasInitialHeadTime = true;
            }
            if (Number.isSafeInteger(rev)) {
              initialHeadRev = rev;
              currentHeadRev = rev;
            }
            if (ckpt) currentCheckpointId = ckpt;
          } else {
            updateHeadProgress(timeS, rev, { checkpointId: ckpt });
          }
        }
        return;
      }
      if (event?.toolName === 'commit' || event?.toolName === 'trajectory_admit_and_commit') {
        if (!event?.isError) {
          const execEnd = receipt?.execution_event?.actual_end ?? value?.execution_event?.actual_end ?? null;
          if (value?.committed === true || execEnd) {
            committedCount += 1;
            pendingExecution = null;
            const endTime = execEnd?.reference_time_s ?? value?.head?.start_ref?.reference_time_s ?? null;
            const endRev = receipt?.head_revision ?? value?.head_revision ?? receipt?.execution_event?.head_revision ?? null;
            const ckpt = receipt?.execution_event?.end_artifact_id ?? value?.checkpoint_id ?? value?.head?.start_ref?.artifact_ref?.artifact_id ?? null;
            updateHeadProgress(endTime, endRev, { checkpointId: ckpt });
          } else if (value?.head && Object.hasOwn(value.head, 'pending_execution')) {
            pendingExecution = value.head.pending_execution ?? null;
          }
        } else if (!event?.details?.validation_receipt) {
          const errCode = value?.error?.code ?? value?.code ?? null;
          if (value?.pending_execution) pendingExecution = value.pending_execution;
          else if (errCode === 'worker_lost') pendingExecution = 'unresolved_pending_execution';
        }
        return;
      }
      if ((event?.toolName === 'rewind' || event?.toolName === 'trajectory_rewind_checkpoint') && !event?.isError) {
        const head = receipt?.cache_snapshot?.facts?.execution_head ?? value?.head ?? null;
        if (head && typeof head === 'object') {
          pendingExecution = head.pending_execution ?? null;
          updateHeadProgress(head.start_ref?.kind === 'formal_reset' ? 0 : head.start_ref?.reference_time_s, head.revision, {
            isRewind: true,
            checkpointId: head.start_ref?.artifact_ref?.artifact_id ?? null,
          });
        } else if (value && typeof value === 'object') {
          const sr = value.start_ref;
          const t = sr?.kind === 'formal_reset' ? 0 : sr?.reference_time_s;
          updateHeadProgress(t, value.head_revision ?? value.to_head_revision, {
            isRewind: true,
            checkpointId: sr?.artifact_ref?.artifact_id ?? null,
          });
        }
        return;
      }
      if (!event?.isError && receipt?.execution_event?.actual_end) {
        committedCount += 1;
        pendingExecution = null;
        updateHeadProgress(
          receipt.execution_event.actual_end.reference_time_s,
          receipt.head_revision ?? receipt.execution_event.head_revision,
          { checkpointId: receipt.execution_event.end_artifact_id ?? null }
        );
      }
    });

    const evaluateRelayTriggers = workingHead => {
      const headTimeS =
        hasInitialHeadTime || committedCount > 0 || rewindCount > 0
          ? currentHeadTimeS
          : Number.isFinite(workingHead?.timeS)
            ? workingHead.timeS
            : currentHeadTimeS;
      const metrics = getContextMetrics?.() ?? {};
      const effectiveContextTokens =
        lastTurnProviderTokens ?? metrics.calibrated_estimated_input_tokens ?? metrics.exact_provider_token_count ?? 0;

      const triggered = [];
      if (stopAfterReferenceS !== null && headTimeS >= stopAfterReferenceS - 1e-9) {
        triggered.push({
          kind: 'stop_after_reference_s',
          reason: 'stop_after_reference_s_reached',
          detail: `committed_reference_time_s=${headTimeS.toFixed(6)} >= stop_after_reference_s=${stopAfterReferenceS}`,
        });
      }
      if (focus) {
        refreshRequested = parseStructuredHandoffJson(lastAssistantText)?.request_stage3_refinement === true;
        const lo = focus.coverage_reference_s?.[0];
        const hi = focus.coverage_reference_s?.[1];
        const at = focus.breakpoint_reference_s;
        const crossed = committedCount > 0 && Number.isFinite(at) && headTimeS > at + 1e-9;
        const outside = Number.isFinite(lo) && (headTimeS < lo - 1e-9 || headTimeS >= hi - 1e-9);
        const cap = Number.isFinite(focus.stop_reference_s) && headTimeS >= focus.stop_reference_s - 1e-9;
        if (refreshRequested || crossed || outside || cap) {
          const kind = refreshRequested
            ? 'request_stage3_refinement'
            : cap
              ? 'stop_cap'
              : crossed
                ? 'breakpoint_crossed'
                : 'outside_stage3_window';
          triggered.push({ kind, reason: kind, detail: 'committed reference time ' + headTimeS });
        }
      }
      if (policy.relay_horizon_s !== null && committedDeltaS >= policy.relay_horizon_s) {
        triggered.push({
          kind: 'relay_horizon_s',
          reason: 'relay_horizon_s_reached',
          detail: `committed_horizon_delta_s=${committedDeltaS.toFixed(2)} >= ${policy.relay_horizon_s}`,
        });
      }
      if (policy.relay_context_tokens !== null && effectiveContextTokens >= policy.relay_context_tokens) {
        triggered.push({
          kind: 'relay_context_tokens',
          reason: 'relay_context_tokens_reached',
          detail: `context_tokens=${effectiveContextTokens} >= ${policy.relay_context_tokens}`,
        });
      }
      if (policy.relay_max_turns !== null && sessionTurns >= policy.relay_max_turns) {
        triggered.push({
          kind: 'relay_max_turns',
          reason: 'relay_max_turns_reached',
          detail: `session_turns=${sessionTurns} >= ${policy.relay_max_turns}`,
        });
      }
      return triggered;
    };

    pi.on('turn_end', async event => {
      if (!policy.enabled) return;
      if (state === 'handoff_requested' || state === 'handoff_complete') {
        const text = extractAssistantText(event?.message);
        if (text) handoffBrief = text;
        if (state === 'handoff_requested') {
          handoffGraceTurns += 1;
          if (!Array.isArray(event?.toolResults) || event.toolResults.length === 0) state = 'handoff_complete';
        }
        return;
      }
      if (taskFinished) return;
      const outcome =
        event?.outcome ?? (event?.message?.stopReason === 'error' ? 'error' : event?.message?.stopReason === 'aborted' ? 'aborted' : 'completed');
      if (outcome !== 'completed') return;
      if (inFlightToolCalls.size > 0) return;
      const workingHead = readWorkingHeadSync(workingPath);
      if (pendingExecution || workingHead?.pendingExecution) return;

      const triggered = evaluateRelayTriggers(workingHead);
      if (triggered.length === 0) return;

      const primary = triggered[0];
      triggerKind = primary.kind;
      relayReason = primary.reason;
      triggeredThresholds = triggered;
      state = 'handoff_requested';
      relayRequested = true;
      handoffGraceTurns = 0;

      const reasonSummary = triggered.map(t => `${t.reason}: ${t.detail}`).join('; ');
      pi.sendMessage(
        {
          customType: 'trajectory_session_relay',
          content: buildRelaySteeringMessage(reasonSummary),
          display: true,
          details: { relay_reason: relayReason, trigger_kind: triggerKind, triggered_thresholds: triggered },
        },
        { triggerTurn: true, deliverAs: 'steer' }
      );
    });

    // Hook 3: Stop Hook (Pi SDK 1.3.0 agent_before_settle) with strict priority chain:
    // User abort/budget/error > pending_execution > explicit clean_stop_reason > stop_after_reference_s > Relay handoff > Formal delivery > Goal continue reminder
    pi.on('agent_before_settle', async event => {
      if (event?.outcome !== 'completed') {
        if (event?.outcome === 'aborted' && !relayRequested && !taskFinished) {
          const abortedWorkingDoc = readWorkingDocSync(workingPath);
          if (isBudgetExhaustedSync(abortedWorkingDoc)) {
            cleanStopReason = 'budget_exhausted';
            writeCleanStopControllerStatusSync(cleanStopReason);
          }
        }
        return undefined;
      }
      if (inFlightToolCalls.size > 0) return undefined;
      if (Array.isArray(event?.context?.pendingMessages) && event.context.pendingMessages.length > 0) return undefined;
      if (event?.continue === true) return undefined;
      if (event?.context?.canContinue === true) return undefined;

      const workingDoc = readWorkingDocSync(workingPath);
      const workingHead = readWorkingHeadSync(workingPath);

      // 1. User abort / budget exhausted
      if (isBudgetExhaustedSync(workingDoc)) {
        if (!relayRequested && !taskFinished) {
          cleanStopReason = 'budget_exhausted';
          writeCleanStopControllerStatusSync(cleanStopReason);
        }
        return undefined;
      }

      // 2. pending_execution MUST NEVER be preempted by STOP_REASON, stop_after_reference_s, relay, or terminal checks
      const activePendingExec = pendingExecution || workingHead?.pendingExecution || null;
      if (!activePendingExec && !relayRequested && !taskFinished) {
        const extractedStopReason = extractCleanStopReason(lastAssistantText);
        if (extractedStopReason) {
          cleanStopReason = extractedStopReason;
          writeCleanStopControllerStatusSync(cleanStopReason);
          return undefined;
        }
      }

      let goalState = workingDoc?.facts?.goal_state ?? null;
      if (lastKnownRemoteGoalState && Number(lastKnownRemoteGoalState?.head_revision ?? -1) >= Number(goalState?.head_revision ?? -1)) {
        goalState = lastKnownRemoteGoalState;
      }
      if (!taskFinished && canCallRemoteGoalRpc()) {
        const remoteRead = await callRemoteGoalRpc(
          {
            view: 'goal_state',
            ...(stopAfterReferenceS !== null ? { expected_stop_after_reference_s: stopAfterReferenceS } : {}),
          },
          'settle-read'
        );
        const remoteGoalState = extractGoalStateFromRpc(remoteRead);
        if (remoteGoalState) {
          lastKnownRemoteGoalState = remoteGoalState;
          goalState = remoteGoalState;
        }
      }

      if (!activePendingExec) {
        const headTimeS =
          hasInitialHeadTime || committedCount > 0 || rewindCount > 0
            ? currentHeadTimeS
            : Number.isFinite(workingHead?.timeS)
              ? workingHead.timeS
              : currentHeadTimeS;
        const stopReachedLocal = stopAfterReferenceS !== null && headTimeS >= stopAfterReferenceS - 1e-9;
        const stopReachedRemote = Boolean(goalState?.stop_target_reached === true || goalState?.delivery_status === 'stop_target_reached');
        if (stopReachedLocal || stopReachedRemote) {
          if (policy.enabled && !relayRequested) {
            triggerKind = 'stop_after_reference_s';
            relayReason = 'stop_after_reference_s_reached';
            triggeredThresholds = [
              {
                kind: 'stop_after_reference_s',
                reason: 'stop_after_reference_s_reached',
                detail: `committed_reference_time_s=${headTimeS.toFixed(6)} >= stop_after_reference_s=${stopAfterReferenceS ?? goalState?.stop_target_s}`,
              },
            ];
            relayRequested = true;
            state = 'handoff_complete';
            writeHandoffFileSync();
          }
          return undefined;
        }

        if (relayRequested) {
          if (state === 'handoff_requested') state = 'handoff_complete';
          writeHandoffFileSync();
          return undefined;
        }
        if (taskFinished || goalState?.finished === true || goalState?.delivery_status === 'finished') {
          return undefined;
        }
        if (policy.enabled) {
          const triggered = evaluateRelayTriggers(workingHead);
          if (triggered.length > 0) {
            const primary = triggered[0];
            triggerKind = primary.kind;
            relayReason = primary.reason;
            triggeredThresholds = triggered;
            state = 'handoff_requested';
            relayRequested = true;
            handoffGraceTurns = 0;
            const reasonSummary = triggered.map(t => `${t.reason}: ${t.detail}`).join('; ');
            return {
              continue: true,
              entries: [
                ...(Array.isArray(event?.entries) ? event.entries : []),
                {
                  type: 'custom_message',
                  customType: 'trajectory_session_relay',
                  content: buildRelaySteeringMessage(reasonSummary),
                  display: true,
                  details: { relay_reason: relayReason, trigger_kind: triggerKind, triggered_thresholds: triggered },
                },
              ],
            };
          }
        }
      }

      const headTimeS =
        hasInitialHeadTime || committedCount > 0 || rewindCount > 0
          ? currentHeadTimeS
          : Number.isFinite(workingHead?.timeS)
            ? workingHead.timeS
            : currentHeadTimeS;
      if (!goalState && !activePendingExec && !workingDoc?.facts?.execution_head) {
        return undefined;
      }
      const goalRev = Number.isSafeInteger(goalState?.head_revision) ? goalState.head_revision : workingHead?.rev ?? currentHeadRev ?? 0;
      const deliveryStatus = typeof goalState?.delivery_status === 'string' && goalState.delivery_status ? goalState.delivery_status : 'in_progress';
      const opGoals = Array.isArray(goalState?.operational_goals) ? goalState.operational_goals : [];
      const openGoalIds = opGoals.filter(g => g && g.status !== 'verified' && g.status !== 'superseded').map(g => g.goal_id || '?');
      const settleBatch = goalState?.hook_state?.last_batch ?? goalState?.last_batch ?? null;
      const settleBestCandId = settleBatch?.best_candidate_id ?? null;
      const settleCands = Array.isArray(settleBatch?.candidates) ? settleBatch.candidates : [];
      const settleBestCand = settleCands.find(c => c?.candidate_id === settleBestCandId) ?? settleCands[0] ?? null;
      const bestCompiledDigest = settleBestCand?.compiled_digest || goalState?.hook_state?.last_commit?.compiled_digest || 'none';
      const stateKey = activePendingExec ? `pending_exec:${goalRev}:${activePendingExec}` : `goal:${goalRev}:${bestCompiledDigest}`;

      let allowed = false;
      let reminderCount = 1;
      const remoteRes = await callRemoteGoalRpc(
        {
          view: 'goal_state',
          goal_action: 'increment_stop_reminder',
          state_key: stateKey,
          reason: activePendingExec ? 'pending_execution_unresolved' : 'goal_incomplete',
          max_reminders: 1,
        },
        'stop-reminder'
      );
      const remoteStopPayload =
        remoteRes && typeof remoteRes.allowed === 'boolean'
          ? remoteRes
          : remoteRes?.goal_state && typeof remoteRes.goal_state.allowed === 'boolean'
            ? remoteRes.goal_state
            : null;
      if (remoteStopPayload && typeof remoteStopPayload.allowed === 'boolean') {
        allowed = remoteStopPayload.allowed;
        reminderCount = Number.isSafeInteger(remoteStopPayload.count) ? remoteStopPayload.count : 1;
        const prevLocal = localStopRemindersByState.get(stateKey) ?? 0;
        const nextLocalCount = Math.max(prevLocal, reminderCount, 1);
        localStopRemindersByState.set(stateKey, nextLocalCount);
        if (workingPath && workingDoc) {
          const nextByState = { ...(workingDoc.stop_reminders_by_state ?? {}), [stateKey]: nextLocalCount };
          writeWorkingDocBoundedSync(workingPath, { ...workingDoc, stop_reminders_by_state: nextByState }, workingMaxBytes, goalRev);
        }
      } else {
        let priorLocal = Math.max(
          localStopRemindersByState.get(stateKey) ?? 0,
          Number.isSafeInteger(workingDoc?.stop_reminders_by_state?.[stateKey]) ? workingDoc.stop_reminders_by_state[stateKey] : 0
        );
        if (!activePendingExec) {
          const revPrefix = `goal:${goalRev}:`;
          for (const [k, v] of localStopRemindersByState.entries()) {
            if (k.startsWith(revPrefix) && Number.isSafeInteger(v)) priorLocal = Math.max(priorLocal, v);
          }
          if (workingDoc?.stop_reminders_by_state && typeof workingDoc.stop_reminders_by_state === 'object') {
            for (const [k, v] of Object.entries(workingDoc.stop_reminders_by_state)) {
              if (k.startsWith(revPrefix) && Number.isSafeInteger(v)) priorLocal = Math.max(priorLocal, v);
            }
          }
        }
        if (priorLocal < 1) {
          allowed = true;
          reminderCount = priorLocal + 1;
          localStopRemindersByState.set(stateKey, reminderCount);
          if (workingPath && workingDoc) {
            const nextByState = { ...(workingDoc.stop_reminders_by_state ?? {}), [stateKey]: reminderCount };
            writeWorkingDocBoundedSync(workingPath, { ...workingDoc, stop_reminders_by_state: nextByState }, workingMaxBytes, goalRev);
          }
        }
      }
      if (!allowed) return undefined;

      const reminderText = activePendingExec
        ? `Pending execution (${activePendingExec}) at head rev ${goalRev} is unresolved. Inspect committed state and resolve it via commit/rewind before stopping.`
        : `Repair goal is not yet complete (head_rev=${goalRev}, physics_qualified_progress_s=${goalState?.physics_qualified_progress_s ?? headTimeS}, delivery_status=${deliveryStatus}${openGoalIds.length ? `, open_goals=[${openGoalIds.join(', ')}]` : ''}). Continue advancing toward task_end (use rewind if an upstream commit causes excessive drift or downstream failure) and run finish; emit STOP_REASON only if truly blocked after exhausting rewind/re-solve or budget-exhausted.`;

      return {
        continue: true,
        entries: [
          ...(Array.isArray(event?.entries) ? event.entries : []),
          {
            type: 'custom_message',
            customType: 'trajectory_goal_continue',
            content: reminderText,
            display: true,
            details: {
              state_key: stateKey,
              head_revision: goalRev,
              delivery_status: deliveryStatus,
              reminder_count: reminderCount,
              max_reminders: 1,
            },
          },
        ],
      };
    });

    pi.on('agent_end', () => {
      if (relayRequested && !taskFinished) {
        if (state === 'handoff_requested') state = 'handoff_complete';
        writeHandoffFileSync();
      }
    });
  };

  return {
    extension,
    policy,
    handoffPath,
    controllerStatusPath,
    get state() { return state; },
    get relayRequested() { return relayRequested; },
    get relayReason() { return relayReason; },
    get triggerKind() { return triggerKind; },
    get sessionTurns() { return sessionTurns; },
    get committedDeltaS() { return committedDeltaS; },
    get peakCommittedTimeS() { return peakCommittedTimeS; },
    get rewindCount() { return rewindCount; },
    get taskFinished() { return taskFinished; },
    get cleanStopReason() { return cleanStopReason; },
    get forcedStopGuard() { return forcedStopGuard; },
    get handoffBrief() { return handoffBrief; },
    buildHandoffDocument,
    writeHandoffFileSync,
    finalizeBudgetExhaustedIfNeeded,
    finalizeControllerReturn,
  };
}

export async function createTrajectorySession(config, configPath, options = {}) {
  const release = await verifyController(config, configPath);
  const { digest } = await import('./domain.mjs');
  if (
    !config.frozen_controller_policy ||
    config.frozen_controller_policy.mode !== 'agent' ||
    digest(config.model) !== digest(config.frozen_controller_policy.model_config) ||
    digest(config.context) !== digest(config.frozen_controller_policy.context_config)
  ) {
    throw new Error('Controller model/context differs from frozen experiment policy');
  }
  const cwd = resolve(dirname(configPath), config.run_root);
  const agentDir = resolve(cwd, 'pi');
  await mkdir(agentDir, { recursive: true });
  const provider = normalizeProvider(config.model?.provider, 'openai-codex');
  const id = config.model?.id ?? 'gpt-6.3-astra';
  const sessionAuth = resolveSessionAuthOptions(config, configPath, agentDir);
  const modelRuntime =
    options.modelRuntime ??
    (await localModelRuntime({
      provider,
      credentialPath: sessionAuth.credentialPath,
      authPath: sessionAuth.authPath,
      modelsPath: sessionAuth.modelsPath,
      requiredModelId: id,
      baseUrl: sessionAuth.baseUrl,
      api: sessionAuth.api,
    }));
  bindModelBudget(modelRuntime, config, configPath, options.budgetOptions ?? {});
  const model = modelRuntime.getModel(provider, id);
  if (!model) throw new Error(`Pi model interface: ${provider}/${id} is unavailable. Configure this provider through Pi models.json.`);
  const thinkingLevel = config.model?.thinking ?? 'high';
  assertModelCapabilities(model, { thinking: thinkingLevel, requireImage: true });
  if (!options.modelRuntime) {
    assertProviderAuthConfigured(modelRuntime, provider);
    process.stderr.write(
      `${formatProviderPreflightSummary(model, {
        thinking: thinkingLevel,
        maxInputTokens: config.context?.maxInputTokens ?? null,
        maxOutputTokens: model.maxTokens ?? null,
      })}\n`,
    );
  }
  const tools = options.tools ?? (await domainTools(config, configPath));
  let budgetBinding = null;
  if (options.verifyBudget !== false && (!options.tools || options.verifyBudget === true)) {
    budgetBinding = await verifyBudgetBinding(config, configPath, options.budgetOptions ?? {});
    process.stderr.write(
      `[budget_binding] verified account=${budgetBinding.account_id} mode=${budgetBinding.mode} limits=${JSON.stringify(budgetBinding.effective_limits)} elapsed_s=${Number(budgetBinding.elapsed_s ?? 0).toFixed(1)}\n`
    );
  }
  const context = contextSettings(model, config.context);
  const invoke = options.invoke ?? invokeDomain;
  const inheritedPrecommitKeys = readInheritedPrecommitPrompted(config, configPath);
  const inheritedStopReminders = Object.fromEntries(readInheritedStopReminders(config, configPath));
  if ((config.restore_from_head === true || config.restore_episode_id) && !options.resume) {
    const restoreParams = config.restore_episode_id ? { view: 'status', episode_id: config.restore_episode_id } : { view: 'status' };
    const restored = await invokeInternalRepairRead(config, configPath, restoreParams, { callId: `controller-restore:${Date.now()}` }, invoke);
    if (restored.isError || !restored.details?.cache_snapshot) {
      throw new Error('New controller cannot retrieve authoritative ledger snapshot');
    }
    const memory = {
      schema: 'trajectory.pi_working_memory.v2',
      notes: { goal: config.goal },
      runtime: {},
      ledger_revision: 0,
      facts: {},
      model_assessments: {},
      active_index: {},
      receipt_ids: [],
      tool_knowledge: {},
      precommit_review_prompted: inheritedPrecommitKeys,
      ...(Object.keys(inheritedStopReminders).length > 0 ? { stop_reminders_by_state: inheritedStopReminders } : {}),
    };
    reduceReceipt(memory, restored.details, { task_id: config.task_id, run_id: config.run_id, release_id: release.release_id });
    const parsedRestoreBody = parseEnvelope(restored).value;
    if (!memory.facts?.goal_state && parsedRestoreBody?.goal_state && typeof parsedRestoreBody.goal_state === 'object') {
      memory.facts.goal_state = parsedRestoreBody.goal_state;
    }
    const pendingExec = restored.details.cache_snapshot?.facts?.execution_head?.pending_execution;
    if (pendingExec !== undefined && pendingExec !== null && memory.facts?.execution_head && memory.facts.execution_head.pending_execution === undefined) {
      memory.facts.execution_head = { ...memory.facts.execution_head, pending_execution: pendingExec };
    }
    const bounded = projectBoundedWorkingMemory(memory, resolveWorkingMaxBytes(config), memory.facts?.execution_head?.revision ?? 0);
    await mkdir(resolve(agentDir, 'context'), { recursive: true });
    await writeFile(resolve(agentDir, 'context/WORKING.json'), canonical(bounded) + '\n', { flag: 'wx', mode: 0o600 });
  } else if (!options.resume && (inheritedPrecommitKeys.length > 0 || Object.keys(inheritedStopReminders).length > 0)) {
    const workingInitPath = resolve(agentDir, 'context/WORKING.json');
    if (!existsSync(workingInitPath)) {
      await mkdir(resolve(agentDir, 'context'), { recursive: true });
      const memory = {
        schema: 'trajectory.pi_working_memory.v2',
        notes: { goal: config.goal ?? '' },
        runtime: {},
        ledger_revision: 0,
        facts: {},
        model_assessments: {},
        active_index: {},
        receipt_ids: [],
        tool_knowledge: {},
        validation_failures: [],
        precommit_review_prompted: inheritedPrecommitKeys,
        ...(Object.keys(inheritedStopReminders).length > 0 ? { stop_reminders_by_state: inheritedStopReminders } : {}),
      };
      const bounded = projectBoundedWorkingMemory(memory, resolveWorkingMaxBytes(config), 0);
      await writeFile(workingInitPath, canonical(bounded) + '\n', { flag: 'wx', mode: 0o600 });
    }
  }
  const bindingPath = resolve(agentDir, 'SESSION_BINDING.json');
  const sessionBinding = {
    ...release,
    tool_policy_digest: config.tool_policy_digest,
    controller_policy_digest: digest(config.frozen_controller_policy),
    task_id: config.task_id,
    run_id: config.run_id,
    ...(budgetBinding
      ? {
          budget_account_id: budgetBinding.account_id,
          budget_mode: budgetBinding.mode,
          budget_policy_digest: budgetBinding.policy_digest,
          budget_limits: budgetBinding.effective_limits,
        }
      : {}),
  };
  if (options.resume) {
    const prior = JSON.parse(await readFile(bindingPath, 'utf8'));
    if (canonical(prior) !== canonical(sessionBinding)) {
      throw new Error('Incompatible release/catalog on resume. Start a new controller session and import the authoritative decision snapshot.');
    }
  } else {
    await writeFile(bindingPath, canonical(sessionBinding) + '\n', { flag: 'wx', mode: 0o600 });
  }
  const retry = config.model.retry;
  if (!retry || typeof retry.enabled !== 'boolean' || !Number.isInteger(retry.maxRetries) || retry.maxRetries < 0) {
    throw new Error('Frozen model configuration must declare retry.enabled and retry.maxRetries');
  }
  const effectiveTransport = defaultTransportForProvider(provider, config.transport) ?? 'auto';
  const settingsManager = SettingsManager.inMemory({ transport: effectiveTransport, compaction: context.compaction, retry });
  const sol = { observationPack: false, onlineContextCompact: false, evidencePreservingReducer: false, ...config.sol };
  if (sol.onlineContextCompact || sol.evidencePreservingReducer) {
    throw new Error('Unstructured SoL compaction is disabled for ledger DecisionPackets; use the installed structured context reducer.');
  }
  if (sol.actionFusion) {
    throw new Error('SoL-Pi actionFusion exposes coding edit/write tools. Use the frozen repair-plan/decision/execution tools.');
  }
  const factories = [];
  if (sol.observationPack || sol.onlineContextCompact || sol.evidencePreservingReducer) {
    const jiti = createJiti(import.meta.url);
    const { registerConfiguredFeatures } = await jiti.import(resolve(here, 'node_modules/sol-pi/src/sol-pi/index.ts'));
    const { DEFAULT_CONFIG } = await jiti.import(resolve(here, 'node_modules/sol-pi/src/sol-pi/config.ts'));
    factories.push(pi => registerConfiguredFeatures(pi, { ...DEFAULT_CONFIG, ...sol, actionFusion: false }));
  }
  const readOpeningSummaryFromDiskSync = () => {
    const cfgDir = dirname(resolve(configPath));
    const baseDirs = [cwd, config.parent_run_dir, config.root].filter(v => typeof v === 'string' && v.trim().length > 0);
    const seen = new Set();
    for (const dir of baseDirs) {
      const summaryPath = resolve(cfgDir, dir, 'repair', 'OPENING_SUMMARY.json');
      if (seen.has(summaryPath)) continue;
      seen.add(summaryPath);
      try {
        if (!existsSync(summaryPath)) continue;
        const doc = JSON.parse(readFileSync(summaryPath, 'utf8'));
        if (doc && typeof doc === 'object' && !Array.isArray(doc)) return doc;
      } catch {
        // try next candidate base dir
      }
    }
    return null;
  };
  const initialOpeningSummary =
    options.openingSummary && typeof options.openingSummary === 'object'
      ? options.openingSummary
      : readOpeningSummaryFromDiskSync();
  const initialSystemPrompt = initialOpeningSummary ? buildSystemPrompt(initialOpeningSummary) : SYSTEM_PROMPT;

  const contextController = trajectoryContext({
    directory: resolve(agentDir, 'context'),
    config: context.config,
    goal: config.goal,
    binding: {
      task_id: config.task_id,
      run_id: config.run_id,
      release_id: release.release_id,
      tool_policy_digest: config.tool_policy_digest,
    },
    tools: tools.deployment?.definitions ?? tools,
    systemPrompt: initialSystemPrompt,
    chargeTool: (callId, name) => chargeTool(config, configPath, callId, name),
    fetchSnapshot: ({ episode_id, job_id } = {}) =>
      invokeInternalRepairRead(
        config,
        configPath,
        { view: 'status', ...(job_id ? { job_id } : episode_id ? { episode_id } : {}) },
        { callId: `context-snapshot:${Date.now()}` },
        invoke
      ),
  });
  factories.push(contextController);
  const initialRouting = initialOpeningSummary
    ? resolveWorkbenchPromptRouting(initialOpeningSummary)
    : { hand3dGtAvailable: true, hasPassiveMechanisms: true, detected: false };
  let latchedHand3dGtAvailable = initialRouting.hand3dGtAvailable !== false;
  const relayController = createSessionRelayController({
    controllerDir: dirname(resolve(configPath)),
    agentDir,
    config,
    configPath,
    invoke: options.invoke ?? null,
    midrunChecker: options.midrunChecker ?? null,
    midrunBridge: options.midrunBridge ?? null,
    getContextMetrics: () => contextController.getTokenMetrics(),
    getHand3dGtAvailable: () => latchedHand3dGtAvailable,
  });
  factories.push(relayController.extension);
  let latchedRoutedSystemPrompt = initialOpeningSummary ? initialSystemPrompt : null;
  factories.push(pi => {
    pi.on('before_agent_start', event => {
      const promptText = typeof event?.prompt === 'string' ? event.prompt : '';
      if (promptText) {
        const routed = resolveWorkbenchPromptRouting(promptText);
        if (routed.detected) {
          latchedHand3dGtAvailable = routed.hand3dGtAvailable !== false;
          latchedRoutedSystemPrompt = buildSystemPrompt(routed);
        }
      }
      if (!latchedRoutedSystemPrompt) return undefined;
      return { systemPrompt: latchedRoutedSystemPrompt };
    });
  });
  const resourceLoader = new DefaultResourceLoader({
    cwd,
    agentDir,
    settingsManager,
    noExtensions: true,
    noSkills: true,
    noPromptTemplates: true,
    noThemes: true,
    noContextFiles: true,
    extensionFactories: factories,
    systemPrompt: initialSystemPrompt,
  });
  await resourceLoader.reload();
  const errors = resourceLoader.getExtensions().errors;
  if (errors.length) throw new Error(`Pi extension load failed: ${JSON.stringify(errors)}`);
  const sessionManager =
    options.sessionManager ??
    (options.resume
      ? SessionManager.continueRecent(cwd, resolve(agentDir, 'sessions'))
      : SessionManager.create(cwd, resolve(agentDir, 'sessions')));
  const { session } = await createAgentSession({
    cwd,
    agentDir,
    modelRuntime,
    model,
    thinkingLevel,
    noTools: 'builtin',
    customTools: tools,
    resourceLoader,
    sessionManager,
    settingsManager,
  });
  await session.bindExtensions({
    mode: 'rpc',
    onError: error => {
      process.stderr.write(`Pi extension: ${error.message}\n`);
    },
  });
  if (session.model?.id !== id || session.thinkingLevel !== thinkingLevel) {
    session.dispose();
    throw new Error(`Pi changed the requested model/thinking level; expected ${id}/${thinkingLevel}`);
  }
  return { session, modelRuntime, sol, sessionManager, context: context.config, budgetBinding, contextController, relayController, systemPrompt: initialSystemPrompt };
}
