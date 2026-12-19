#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { appendFile, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { Type } from 'typebox';
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from '@earendil-works/pi-coding-agent';
import { localModelRuntime } from './model_runtime.mjs';
import { jsonDocument, parsedDocument } from './pass1-json.mjs';
import { createPass1Context, createStageTurnBudgetHandler, formatToolResult, MAX_TOOL_TEXT_BYTES } from './pass1-context.mjs';
import { PASS1_STALL_TIMEOUT_MS, promptPass1WithRetry } from './pass1-retry.mjs';
import {
  buildStageParameterSchemas,
  cropUvBoxSchema,
  framesSchema,
  normalizeAndValidateApplyHandEditsInput,
  normalizeAndValidateApplyObjectCandidateInput,
  normalizeAndValidateCompareObjectCandidatesInput,
  normalizeAndValidateMeshEdits,
  normalizeAndValidateObjectEdits,
  normalizeAndValidateProposalRequest,
  normalizeCommitObjectStageInput,
  normalizeExportWindowDraftInput,
  normalizePass1SkillRecordInput,
  normalizePass1SkillSearchInput,
  normalizePass1SkillVerdictInput,
  normalizeSubmitPass1Input,
  parseStage3WindowArg,
} from './pass1-stage-schemas.mjs';

const { values: args } = parseArgs({options:{
  check:{type:'boolean'}, mode:{type:'string'}, machine:{type:'string'}, release:{type:'string'},
  target:{type:'string'}, workspace:{type:'string'}, output:{type:'string'}, resume:{type:'boolean'},
  'refresh-mesh-anchors':{type:'boolean'},
  'base-state':{type:'string'},
  'stage3-window':{type:'string'},
  'real-end-context':{type:'string'},
  'stage3-mode':{type:'string'},
  'retarget-mode':{type:'string'},
  'global-hand-plan':{type:'string'},
  'director-max-turns':{type:'string'},
  'stop-after-stage':{type:'string'},
  'shared-cache-dir':{type:'string'},
}});
if (!args.machine || !args.output || !['hints','authoring'].includes(args.mode)) {
  throw new Error('Specify --machine, --output and --mode hints|authoring.');
}
const anchorReview=Boolean(args['refresh-mesh-anchors']);
if (anchorReview && (args.mode!=='hints' || args.resume))
  throw new Error('Mesh anchor review requires a fresh hints session.');
const baseStatePath = typeof args['base-state'] === 'string' && args['base-state'].trim()
  ? args['base-state'].trim()
  : null;
const stage3Window = parseStage3WindowArg(args['stage3-window']);
const realEndContextPath = typeof args['real-end-context'] === 'string' && args['real-end-context'].trim()
  ? args['real-end-context'].trim()
  : null;
const stage3Mode = typeof args['stage3-mode'] === 'string' && args['stage3-mode'].trim()
  ? args['stage3-mode'].trim()
  : null;
const retargetMode = typeof args['retarget-mode'] === 'string' && args['retarget-mode'].trim()
  ? args['retarget-mode'].trim()
  : null;
const globalHandPlan = typeof args['global-hand-plan'] === 'string' && args['global-hand-plan'].trim()
  ? args['global-hand-plan'].trim()
  : null;
// Public configurable M1 Staging Director default turn budget (SPEC.md §3 / IMPLEMENTATION_PLAN_V1_AUTONOMOUS.md).
const STAGING_DIRECTOR_DEFAULT_MAX_TURNS = 20;
const directorMaxTurns = args['director-max-turns'] !== undefined
  ? Number.parseInt(String(args['director-max-turns']).trim(), 10)
  : STAGING_DIRECTOR_DEFAULT_MAX_TURNS;
const stopAfterStage = typeof args['stop-after-stage'] === 'string' && args['stop-after-stage'].trim()
  ? args['stop-after-stage'].trim()
  : null;
const sharedCacheDir = typeof args['shared-cache-dir'] === 'string' && args['shared-cache-dir'].trim()
  ? args['shared-cache-dir'].trim()
  : null;
if ((baseStatePath || stage3Window || realEndContextPath || stage3Mode || retargetMode || globalHandPlan || args['director-max-turns'] !== undefined || stopAfterStage || sharedCacheDir) && args.mode !== 'authoring') {
  throw new Error('--base-state, --stage3-window, --real-end-context, --stage3-mode, --retarget-mode, --global-hand-plan, --director-max-turns, --stop-after-stage, and --shared-cache-dir are only valid with --mode authoring.');
}
if (stage3Mode && !['privileged_rehearsal', 'geometric_init_v1'].includes(stage3Mode)) {
  throw new Error('--stage3-mode must be "privileged_rehearsal" or "geometric_init_v1".');
}
if (retargetMode && !['auto', 'contact_28dof', 'legacy_video'].includes(retargetMode)) {
  throw new Error('--retarget-mode must be "auto", "contact_28dof", or "legacy_video".');
}
if (globalHandPlan && !['llm_refined', 'auto_geometry', 'staging_director'].includes(globalHandPlan)) {
  throw new Error('--global-hand-plan must be "llm_refined", "auto_geometry", or "staging_director".');
}
if (!Number.isInteger(directorMaxTurns) || directorMaxTurns < 1) {
  throw new Error('--director-max-turns must be a positive integer.');
}
if (globalHandPlan === 'staging_director' && stage3Window) {
  throw new Error('--global-hand-plan staging_director is a single global session and cannot be combined with --stage3-window.');
}
if (stopAfterStage && !['mesh', 'object_semantic'].includes(stopAfterStage)) {
  throw new Error('--stop-after-stage must be "mesh" or "object_semantic".');
}
const settings = JSON.parse(await readFile(args.machine,'utf8'));
const proxy=settings.network?.proxy;
if (!args.check && proxy && (
  process.env.NODE_USE_ENV_PROXY!=='1' || process.env.HTTPS_PROXY!==proxy ||
  process.env.HTTP_PROXY!==proxy || process.env.ALL_PROXY!==proxy)) {
  const child=spawn(process.execPath,process.argv.slice(1),{
    stdio:'inherit',
    env:{...process.env,NODE_USE_ENV_PROXY:'1',HTTPS_PROXY:proxy,HTTP_PROXY:proxy,ALL_PROXY:proxy},
  });
  process.exitCode=await new Promise((accept,reject)=>{
    child.on('error',reject);
    child.on('exit',(code,signal)=>signal?reject(new Error('Pi proxy subprocess ended by '+signal)):accept(code));
  });
  process.exit();
}
const desired = {
  provider: settings.model?.provider ?? 'openai-codex',
  id: settings.model?.id ?? 'gpt-6-astra',
  thinking: settings.model?.thinking ?? 'high',
};
if (!args.check && (!args.release || !args.target || !args.workspace)) {
  throw new Error('Specify the installed --release, --target and remote --workspace.');
}
const local = resolve(args.output);
const credentialsFile = settings.codex_auth_path ?? '~/.codex/auth.json';
const authPath = credentialsFile.startsWith('~/') ? join(homedir(),credentialsFile.slice(2)) : resolve(credentialsFile);
await mkdir(local,{recursive:true,mode:0o700});
const modelRuntime = await localModelRuntime({
  credentialPath:authPath,
  authPath:resolve(local,'auth.json'),modelsPath:resolve(local,'models.json'),
});
const model = modelRuntime.getModel(desired.provider,desired.id);
if (!model?.input.includes('image')) throw new Error('Astra image input is unavailable');
const auth = modelRuntime.hasConfiguredAuth(desired.provider);
const base = {
  model:model.id, provider:model.provider, thinking:desired.thinking, authentication_configured:auth,
  image_input:true, noTools:'builtin', blocker:auth ? null : 'Subscription authentication is missing',
  mode:args.mode,
};
if (!auth) throw new Error(base.blocker);

const identityPath=resolve(local,'AUTHORING_SESSION');
let authoringSession;
if(args.mode==='authoring'){
  if(args.resume) authoringSession=(await readFile(identityPath,'utf8')).trim();
  else {
    authoringSession=randomBytes(32).toString('hex');
    if(!args.check) await writeFile(identityPath,authoringSession+'\n',{flag:'wx',mode:0o600});
  }
}
const quote = value => "'" + String(value).replaceAll("'", "'\\''") + "'";
const remote = {release:args.release,target:args.target,workspace:args.workspace,mode:args.mode,
  refresh_mesh_anchors:anchorReview, session:authoringSession, runtime:settings.compute.preview_python ?? settings.compute.python,
  ...(baseStatePath ? { base_state_path: baseStatePath } : {}),
  ...(stage3Window ? { stage3_window: stage3Window } : {}),
  ...(realEndContextPath ? { real_end_context_path: realEndContextPath } : {}),
  ...(stage3Mode ? { stage3_mode: stage3Mode } : {}),
  ...(retargetMode ? { retarget_mode: retargetMode } : {}),
  ...(globalHandPlan ? { global_hand_plan: globalHandPlan } : {}),
  ...(sharedCacheDir ? { shared_base_probe_cache_dir: sharedCacheDir } : {}),
  ...(typeof settings.compute?.experience_root === 'string' && settings.compute.experience_root.trim()
    ? { experience_root: settings.compute.experience_root.trim() }
    : {})};
const sshLog = resolve(local,'SSH.log');
const host = settings.compute.host;
if (typeof host!=='string' || !/^[A-Za-z0-9][A-Za-z0-9_.@-]*$/.test(host)) throw new Error('Invalid trusted SSH host');
const python = settings.compute.preview_python ?? settings.compute.python;
if (typeof python!=='string' || !python.startsWith('/')) throw new Error('An absolute compute Python is required');
const computeEnvironment=['PYTHONPATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
  'MUJOCO_GL','PYOPENGL_PLATFORM','PYTHONFAULTHANDLER'].flatMap(key=>{
  const value=settings.compute.environment?.[key];
  return typeof value==='string' ? [`${key}=${value}`] : [];
});

let daemonState = null;
function connectRemote() {
  if (daemonState && !daemonState.closed) return daemonState;
  const command = ['env',...computeEnvironment,python,'-B',remote.release + '/pass1/pass1_remote.py','--daemon'].map(quote).join(' ');
  const child = spawn('ssh',['-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
    '-o','ConnectTimeout=15','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=6','--',host,command],
    {stdio:['pipe','pipe','pipe']});
  const state = {child, pending:new Map(), counter:0, buffer:'', stderr:'', closed:false, logWrites:Promise.resolve()};
  const failAll = error => {
    state.closed = true;
    if (daemonState === state) daemonState = null;
    for (const item of state.pending.values()) {
      item.cleanup();
      item.reject(error);
    }
    state.pending.clear();
  };
  child.stdout.setEncoding('utf8').on('data', chunk => {
    state.buffer += chunk;
    let end;
    while ((end = state.buffer.indexOf('\n')) >= 0) {
      const line = state.buffer.slice(0, end);
      state.buffer = state.buffer.slice(end + 1);
      if (!line.trim()) continue;
      let message;
      try { message = JSON.parse(line); }
      catch (error) {
        failAll(new Error('Invalid Pass-1 daemon RPC frame: ' + error.message));
        child.kill('SIGTERM');
        return;
      }
      const item = state.pending.get(message.id);
      if (!item) continue;
      state.pending.delete(message.id);
      item.cleanup();
      item.accept(message.result);
    }
  });
  child.stderr.setEncoding('utf8').on('data', chunk => {
    state.stderr = (state.stderr + chunk).slice(-65536);
    state.logWrites = state.logWrites.then(() => appendFile(sshLog, chunk, {mode:0o600}).catch(() => {}));
  });
  child.on('error', error => failAll(new Error(`SSH daemon error: ${error.message}`)));
  child.stdin.on('error', error => failAll(new Error(`SSH daemon stdin error: ${error.message}`)));
  child.on('close', code => failAll(new Error(`SSH daemon exited with code ${code}; see ${sshLog}`)));
  daemonState = state;
  return state;
}

async function closeRemote() {
  const state = daemonState;
  if (!state) return;
  daemonState = null;
  state.closed = true;
  try { state.child.stdin.end(); } catch {}
  await Promise.race([
    new Promise(accept => state.child.once('close', accept)),
    new Promise(accept => setTimeout(() => { try { state.child.kill('SIGTERM'); } catch {} accept(); }, 3000)),
  ]);
  await state.logWrites;
}

function rpc(operation, parameters={}, signal) {
  if (signal?.aborted) return Promise.reject(new Error('SSH request aborted'));
  const state = connectRemote();
  const id = ++state.counter;
  return new Promise((accept, reject) => {
    const abort = () => {
      if (!state.pending.has(id)) return;
      state.pending.delete(id);
      reject(new Error('SSH request aborted'));
    };
    const cleanup = () => signal?.removeEventListener('abort', abort);
    state.pending.set(id, {accept, reject, cleanup});
    signal?.addEventListener('abort', abort, {once:true});
    state.child.stdin.write(JSON.stringify({id, config:remote, operation, parameters}) + '\n');
  });
}

const documentInput = jsonDocument('A complete JSON document. Prefer a structured object.');
let sourceViewed=false, submitted;
const renderedDigests = new Map();
function resultOf(data) {
  return formatToolResult(data, { maxTextBytes: MAX_TOOL_TEXT_BYTES });
}
function schemaTool(name,description,parameters,perform,meta={}) {
  return {name,label:name,description,parameters,async execute(callId,input,signal){
    const started=Date.now();
    let data;
    try { data=await perform(input,signal); }
    catch(error){data={status:'rejected',error:error.message};}
    await appendFile(resolve(local,'tools.jsonl'),JSON.stringify({
      time:new Date().toISOString(),call_id:callId,tool:name,elapsed_ms:Date.now()-started,status:data.status??'ok',
      ...(meta.stage?{stage:meta.stage}:{}),
      ...(data.retarget ? {retarget:data.retarget} : {}),
      ...(data.timing_s?.window_scoped ? {window_cache_hit:data.timing_s.window_cache_hit, evaluated_frame_range:data.evaluated_frame_range} : {}),
      ...(meta.stageRun?{stage_run:meta.stageRun}:{}),
      ...(name==='rgb_frames'?{source_view_verified:Boolean(data.images?.length)}:{}),
    })+'\n',{mode:0o600});
    const ts = meta.transitionState;
    if (ts && !ts.done && data && typeof data === 'object' && !Array.isArray(data)) {
      const used = Number(ts.turnsUsed ?? 0);
      const limit = Number(ts.maxTurns ?? MAX_STAGE_TURNS);
      const remaining = Math.max(0, limit - used);
      const extra = {};
      if (limit > 0 && remaining <= 15) {
        extra.stage_turn_budget = {
          used,
          limit,
          remaining,
          warning: `Approaching stage turn budget (${used}/${limit}, ${remaining} turns remaining). Converge and run stage verification/exit promptly.`,
        };
      }
      if (
        meta.stage === 'hand_rehearsal'
        && !meta.stage3Window
        && meta.globalHandPlan !== 'staging_director'
        && !ts.rehearsed
        && used >= 22
        && (name === 'inspect_scene_python' || name === 'apply_hand_edits' || name === 'synthesize_hand_candidate_python')
      ) {
        extra.rehearsal_pacing_hint = `Turn ${used}/${limit} without a rehearse_and_verify run yet. Apply your best hand edits and call rehearse_and_verify soon to get real MuJoCo dynamic feedback instead of spending the full budget on static-only queries.`;
      }
      if (Object.keys(extra).length) {
        data = { ...data, ...extra };
      }
    }
    return resultOf(data);
  }};
}

async function recordSubmission(data){
  if (data.status==='published') {
    submitted=data;
    await writeFile(resolve(local,'SUBMISSION.json'),JSON.stringify(data,null,2)+'\n',{flag:'wx',mode:0o600}).catch(error=>{
      if (error.code!=='EEXIST') throw error;
    });
  }
  return data;
}

async function recordWindowDraft(data){
  if (data?.status==='window_draft_exported') {
    const draftPayload = {
      schema: data.schema ?? 'pass1_window_draft.v1',
      window: data.window ?? stage3Window ?? null,
      window_s: data.window_s ?? null,
      verification_status: data.verification_status ?? null,
      state_ref: data.state_ref ?? null,
      frozen_object_state_ref: data.frozen_object_state_ref ?? null,
      draft_path: data.draft_path ?? null,
      window_tracks: data.window_tracks ?? null,
      real_end_context: data.real_end_context ?? null,
      authoring_state: data.authoring_state ?? null,
      hand_edits: data.hand_edits ?? data.authoring_state?.spec?.hand_edits ?? {},
      skill_refs: Array.isArray(data.skill_refs) ? data.skill_refs : [],
      summary: data.summary ?? '',
      local_verification: data.local_verification ?? null,
    };
    const localDraftPath = resolve(local, 'WINDOW_DRAFT.json');
    await writeFile(localDraftPath, JSON.stringify(draftPayload, null, 2) + '\n', { mode: 0o600 });
    const submissionDoc = {
      status: 'window_draft_exported',
      schema: draftPayload.schema,
      verification_status: draftPayload.verification_status,
      state_ref: draftPayload.state_ref,
      frozen_object_state_ref: draftPayload.frozen_object_state_ref,
      window: draftPayload.window,
      window_s: draftPayload.window_s,
      draft_path: draftPayload.draft_path,
      window_tracks: draftPayload.window_tracks,
      real_end_context: draftPayload.real_end_context,
      local_draft_path: localDraftPath,
      skill_refs: draftPayload.skill_refs,
      summary: draftPayload.summary,
      local_verification: draftPayload.local_verification,
    };
    submitted = submissionDoc;
    await writeFile(resolve(local,'SUBMISSION.json'), JSON.stringify(submissionDoc, null, 2) + '\n', { flag: 'wx', mode: 0o600 }).catch(error => {
      if (error.code !== 'EEXIST') throw error;
    });
  }
  return data;
}

function formatStage3WindowNote(win, hasRealEnd = false, mode) {
  if (!win || typeof win !== 'object') return '';
  const alternating = win.window_mode === 'alternating_lookahead';
  const rolloutMode = mode === 'geometric_init_v1' ? 'unaided_object_pd' : 'dual_privileged_and_unaided';
  const coreStart = win.core_start_frame ?? win.start_frame;
  const coreEnd = win.core_end_frame ?? win.end_frame;
  const prevOv = Array.isArray(win.overlap_with_prev_frames) ? JSON.stringify(win.overlap_with_prev_frames) : 'none';
  const nextOv = Array.isArray(win.overlap_with_next_frames) ? JSON.stringify(win.overlap_with_next_frames) : 'none';
  const entryLoad = JSON.stringify(win.entry_hand_load ?? {});
  const exitLoad = JSON.stringify(win.exit_hand_load ?? {});
  const lines = [
    `WINDOWED STAGE-3 MODE (window_index=${win.window_index ?? 0}): work strictly inside assigned source frames [${win.start_frame}, ${win.end_frame}] (core=[${coreStart}, ${coreEnd}]; overlap_with_prev=${prevOv}, overlap_with_next=${nextOv}).`,
    alternating
      ? `Frames from ${coreEnd} to ${win.end_frame} provide lookahead. Extend motion naturally, preserving contact continuity and clearance. There is no boundary target on the original draft.`
      : `Active boundary grasp loads: entry_hand_load=${entryLoad}, exit_hand_load=${exitLoad} — preserve smooth in-grasp hand continuity across overlap zones and avoid edits outside your assigned window.`,
  ];
  if (hasRealEnd) {
    lines.push(
      `Use the supplied formal reset or committed checkpoint. Read stage_status.real_end_context for its state digest and both clocks. Align the first hand command with the preceding control at the exact reference time.`,
      `If available, compare ctx.previous_window (prior draft on shared frames) and ctx.retained_controls (unexecuted parent commands and both clocks). ctx.sample_retained(source_frames) samples parent commands by source ID for optional comparison. Check ctx.help("sample_retained") for boundary handling. Any reuse needs fresh validation from the current END.`,
    );
  }
  lines.push(
    `Optionally compare a few distinct variants in one read-only script, one line per variant. Check contact distribution and keyframe RGB or geometry before applying edits.`,
    `Use preview_hands for the window. For local dynamics, choose short intervals within the tool step budget using ctx.model.opt.timestep and ctx.rollout_window(start_frame, end_frame, mode="${rolloutMode}"). Inspect comparison_rows for unmeasured reasons. Finish with export_window_draft(summary=..., run_local_rollout=true) to check kinematics, penetration, entry continuity and local dynamics. Report residual compliant-contact errors explicitly when requesting allow_partial=true.`,
  );
  return lines.join('\n');
}

function formatStage3GeometricInitNote() {
  return [
    `STAGE-3 GEOMETRIC_INIT_V1 MODE (100% zero fake external forces: assistance="none_geometric_init_v1", mj_step=0 on final export; never rely on privileged object PD):`,
    `- Before finalizing Stage 3 hand edits, you may propose 1-4 hand/contact candidates (choosing candidate designs and physical metrics freely from the demonstration—no fixed grasp taxonomy or universal contact thresholds) and run a fast same-start, zero-assistance short-window comparison via ctx.rollout_candidates(["original_unedited", ...], start_frame=..., end_frame=..., mode="unaided_object_pd", init_from="unaided_prefix_replay"|"auto") across key load-transition windows.`,
    `- Always compare against "original_unedited" (frozen pre-edit Stage 2 control) from a pre-load-transition state rather than already-edited "baseline", and inspect same_start_verified, baseline_sha256 vs original_unedited_baseline_sha256, init_state_origin ("unaided_prefix_replay" | "rehearsal_state_npz" | "reference_pose_reset" | "formal_reset" | "unknown"), and evidence_limitations (e.g. "initialized_from_reference_pose_reset_not_unaided_prefix").`,
    `- If no short-window candidate succeeds cleanly, do NOT fabricate success—honestly record the failing window, init_state_origin (and evidence_limitations), and observed native contact evidence in optional out-of-band strategy_handoff (STRATEGY_HANDOFF.json) for Pass 2, then verify geometric clearance/alignment via rehearse_and_verify and call submit_pass1.`,
  ].join('\n');
}

function formatStagingDirectorSystemPrompt(activeStage3Mode = null) {
  return [
    'You are the Lightweight Global Staging Director for Pass 1 (`staging_director` single-session workflow). Upstream mesh_edits, object_edits, and semantic_spec are frozen.',
    'Role and authority boundary: produce a clean, cross-embodiment coherent visual-semantic draft trajectory and honest documentation in one session (no window splitting, no seam workers, no full-clip 250 Hz physics rollout). Your hand trajectory is a NON-BINDING visual/semantic reference ONLY (`hand_draft_only=true`); Pass 2 independently synthesizes physically executable controls from the formal reset and actual state.',
    '1. Inspect key transition processes rather than isolated static frames:',
    '   - Call `stage_status` first to read `staging_director_context` (`key_process_windows` with `[t_pre, t_key, t_post]` spans, `auto_geometry_seed` diagnostics including `pad_alignment_cos_summary` and softened `hand_draft_diagnostics`).',
    '   - Use `preview_key_processes` (and `rgb_frames` / `preview_hands` when needed) to inspect `[Real RGB | Staged Draft]` 3-frame sequences (`[t_pre, t_key, t_post]`) across pre-contact entry, contact establishment, closure/liftoff, mid-interaction, and placement/withdrawal.',
    '2. Refine ONLY gross cross-embodiment visual/semantic distortions:',
    '   - Focus on visibly flipped wrist orientation, severe distal-segment hover/gap away from intended contact surfaces, or blatantly misplaced non-working digits.',
    '   - Use `synthesize_hand_candidate_python` (e.g. `ctx.solve_hand_window_ik`, `ctx.emit_hand_candidate`) and `apply_hand_edits(mode="merge", ...)` (or `revert_hand_state` on regression). Keep `t=0` configuration valid and all joint targets strictly finite and inside compiled limits.',
    '   - Do NOT chase minor micro-penetration or velocity/acceleration spikes across the full clip; under `geometric_init_v1` those are softened into `hand_draft_diagnostics` rather than hard-gated.',
    '3. Record honest cross-embodiment limitations and publish:',
    '   - Call `record_staging_notes` to record `adaptation_notes`, `limitations`, and a brief `summary` (explicitly noting robot-vs-human proportion differences and any residual contact gaps or alignment limits for `STAGE3_OVERVIEW`).',
    `   - Call \`rehearse_and_verify\` (active stage3_mode=${activeStage3Mode ?? 'geometric_init_v1'}) to verify finite values, joint limits, scene/reset/clock integrity, and collect your session \`review_token\`.`,
    '   - Review the returned pixels and call `submit_pass1` with exact `state_ref`, `semantic_sha256`, `preview`/`grounding_receipt`, and `review_token` (plus optional `strategy_handoff`).',
  ].join('\n');
}

function stageSystemPrompt(stageName, activeWindow = null, activeStage3Mode = null, hasRealEnd = false, activeGlobalHandPlan = null) {
  const basePrompt = STAGE_PROMPTS[stageName];
  if (stageName !== 'hand_rehearsal') return basePrompt;
  if (activeGlobalHandPlan === 'staging_director') {
    return formatStagingDirectorSystemPrompt(activeStage3Mode);
  }
  if (activeWindow?.window_mode === 'alternating_lookahead') {
    return [
      'Adapt hand motion within the assigned Stage 3 window. Preserve the demonstrated intent and keep meshes, object edits, and semantics frozen.',
      'Use stage_status.compact_scene_index and inspect_scene_python to locate contacts and clearance issues. Choose your own edits or use synthesize_hand_candidate_python. Apply with apply_hand_edits and use revert_hand_state to undo a revision.',
      'Use ctx.help("members") for the available names and ctx.help("name") for details. The isolated Python environment omits dir and hasattr.',
      'draft_checks reports kinematics and penetration for the authored interval. Check both before export. evaluated_frame_range also covers affected neighbors for seam diagnostics. Check the starting geometry and the window sweep early. Apply promising edits to get measured feedback. Batch related diagnostics when convenient and report only decision-relevant rows.',
      'Aim for a coherent geometric draft with plausible contact, clearance and entry continuity. Once geometry is ready, export it with the evidence and any unresolved drift. Local trials are diagnostic. The separate unassisted Native evaluation identifies the verified prefix and Pass 2 handles dynamic repair. Report upstream defects at their source.',
      formatStage3WindowNote(activeWindow, hasRealEnd, activeStage3Mode),
    ].join('\n');
  }
  const extras = [];
  if (activeStage3Mode === 'geometric_init_v1') {
    extras.push(formatStage3GeometricInitNote());
  }
  if (activeWindow) {
    extras.push(formatStage3WindowNote(activeWindow, hasRealEnd, activeStage3Mode));
  }
  return extras.length ? `${basePrompt}\n\n${extras.join('\n\n')}` : basePrompt;
}

const hintsPrompt = `You are the independent RGB hints author. Inspect actual original frames via rgb_frames. Submit the document via submit_document. Use only source RGB. No labels, past episode, hidden coordinates, force or task-specific prior. Preserve uncertain evidence. Use schema video_only_agent_hints_v1 with reconstruction (schema rgb_reconstruction_hints_v1, exact source fields from inspect, review {status:"reviewed",reviewer:"${desired.id} ${desired.thinking}"}, hands, objects, relations), interaction (ordered hands array and hand, optional primary_object and primary_target), scene_entities and registration. Each visible hand requires a frame, side, bbox_xyxy, evidence:"visible", visible_extent and note. Each object anchor requires an arbitrary identifier as role matching scene_entities, frame, points_uv, point_labels 0/1, visible_extent, evidence:"visible" and note. Before selecting each movable object’s SAM-3D anchor, compare original RGB across opening, pickup or reorientation, interaction and release. Choose a completely visible, unoccluded frame whenever one exists, and use it as the direct object segmentation prompt. Include distinct positive points covering every identifiable component, including the handle and each visible working end or differently colored material when present. Use side views across the clip for joint_rgb orientation evidence. Keep an unobstructed complete frame for mesh reconstruction even when a partially occluded side view reveals a discriminating shape. Separately record each source-supported rest interval as a registration relation with kind:"supported_by", subject, target and inclusive frames. A reconstruction anchor may fall outside those rest intervals. Each registration.objects item may include optional resting_pose ("flat_broad_face" when a thin/planar object clearly rests flat on its broad face on the support surface, "upright_base" when an upright object clearly rests on its recognizable base, or "unknown" when unclear/irregular; omit or use "unknown" whenever uncertain). Declare free or static kind and a role. Each initial_support has mode and support_entities; environment support lists the observed static entity, other modes use []. Provide both support_plane and gravity_camera_prior keys, using null when absent. A visible support polygon includes entity_id, frame, polygon_uv in original pixels, basis:"reviewed_rgb_polygon", evidence:"visible" and note. Use a documented unit gravity direction only with defensible RGB evidence. Optional registration.mesh_anchors may record {frame,visible_extent,note} for a mesh only at its same-frame direct RGB segmentation prompt. A propagated tracking mask requires independently verified full coverage before it may serve as a reconstruction input. The support_plane collision representation is reserved for a registered static work surface. Do not assume a support from mere proximity. Revisions must follow actual pixels and the validator.
Minimal valid submit_document JSON example (scene_entities maps each anchor ID to an object/dict, NOT a bare string; registration.objects items ONLY accept ["id","resting_pose","static"] — NO entity_id/kind/role):
{
  "schema": "video_only_agent_hints_v1",
  "reconstruction": {"schema": "rgb_reconstruction_hints_v1", "source": {"video_sha256": "<exact_sha>", "frame_count": 60, "image_size_wh": [1280, 720], "fps": 30}, "review": {"status": "reviewed", "reviewer": "${desired.id} ${desired.thinking}"},
    "hands": [{"frame": 0, "side": "right", "bbox_xyxy": [100, 120, 260, 280], "evidence": "visible", "visible_extent": "complete", "note": "visible hand"}],
    "objects": [{"role": "item_a", "frame": 0, "points_uv": [[640, 420]], "point_labels": [1], "visible_extent": "complete", "evidence": "visible", "note": "visible object"}, {"role": "worktop", "frame": 0, "points_uv": [[320, 500]], "point_labels": [1], "visible_extent": "partial", "evidence": "visible", "note": "work surface"}],
    "relations": []},
  "interaction": {"hands": ["right"], "hand": "right", "primary_object": "item_a", "primary_target": "worktop"},
  "scene_entities": {
    "item_a": {"kind": "free", "role": "manipulated", "initial_support": {"mode": "environment", "support_entities": ["worktop"]}},
    "worktop": {"kind": "static", "role": "work_surface", "collision_representation": "support_plane", "initial_support": {"mode": "static", "support_entities": []}}},
  "registration": {"objects": [{"id": "item_a", "static": false, "resting_pose": "unknown"}, {"id": "worktop", "static": true, "resting_pose": "unknown"}],
    "support_plane": {"entity_id": "worktop", "frame": 0, "polygon_uv": [[200, 520], [900, 520], [960, 680], [180, 680]], "basis": "reviewed_rgb_polygon", "evidence": "visible", "note": "support patch"},
    "gravity_camera_prior": null, "relations": [{"kind": "supported_by", "subject": "item_a", "target": "worktop", "frames": [0, 20]}]}
}`;
const anchorPrompt = `Confirm the SAM-3D geometry input for each existing movable entity using actual original RGB. Read mesh_anchor_request. Inspect each available direct segmentation prompt frame with rgb_frames and inspect other poses separately when judging working-face orientation. Preserve a complete cached mesh and do not replace it with a partial or hand-occluded view. A propagated tracked mask does not qualify as a mesh anchor just because it contains some foreground. Use only the listed direct prompt frame and the same visible_extent as its current_rgb_prompt. Submit only {"mesh_anchors":{entity_id:{"frame":0,"visible_extent":"complete|partial|unknown","note":"visible rationale"}}}, selecting one extent enum for each listed entity. If the direct prompt lacks an entire visible component, report that through the evidence rather than upgrading its visibility. Keep the camera, segmentation prompts, masks, hands, motion and entity IDs unchanged.`;

const STAGE_PROMPTS = {
  mesh: `You are Stage 1 (Mesh Specialist) of the 3-stage Pass 1 authoring pipeline. Your sole responsibility is clean, accurate object meshes and physically plausible rigid mass/density distributions.
Read stage_status, inspect original pixels with rgb_frames across distinct viewpoints, and inspect compiled meshes with preview_mesh (hands are hidden so objects are unobstructed; keep len(frames)*len(views) <= 8).
Check every free entity's connected_components, components_detail (volume_fraction and min_distance_to_main_m), local dimensions, entity_ortho_rulers, side views, ortho_top, rgb_solid_overlay, support-plane alignment/clearance metrics (thin_axis_support_angle_deg, visual_min_signed_clearance_m, collision_min_signed_clearance_m), AND geometry.object_settling_preview (catch false bottom protrusions, tilted/buried supports, or unstable rest in Stage 1 instead of waiting for Stage 2).
Cross-check the observational facts surfaced by preview_mesh / stage_status—comparing actual RGB against the collision=True CoACD convex-hull decomposition and estimated mass facts (purely observational, no additional hard gate).
Remove isolated floating background islands with prune_disconnected. Correct occlusion truncation, false protrusions, or implausible thickness directly via apply_mesh_edits using anchored_scale, scoped_box_scale (fields: bounds_m, scale_xyz, anchor_m, blend_m), or hinge_bend; use inspect_scene_python for white-box local surface/bounds/CoM checks, mask-backed scaling measurements, or custom-angle collision-hull closeups.
Scope discipline: in Stage 1, fix only clear floating noise islands, false protrusions, occlusion truncation, or genuine proportion/scale distortion. Use hinge_bend ONLY when multi-view RGB clearly confirms genuine axial bend/kink distortion in the reconstructed mesh, and always verify resting/bottom support contact afterward (including object_settling_preview) so it never creates a rocking/seesaw bottom. Use object_settling_preview together with pose_retest to separate initial-pose tilt from bottom-support geometry defects: if a free mesh already has connected_components == 1 (or genuinely multi-part geometry with clear visible evidence) and faithful proportions, do NOT shave or flatten the bottom in Stage 1 when object_settling_preview.passed is true OR pose_retest[entity].passed is true (defer T=0 pose adjustment to Stage 2). Conversely, when BOTH object_settling_preview.passed is false AND pose_retest[entity].passed is false (degenerate point/segment support hull or bottom protrusion causing sustained tipping/rocking across re-orientations), repair the resting bottom support geometry directly in Stage 1 and re-verify object_settling_preview.passed == true before calling commit_mesh_stage.
Material & mass distribution (after mesh geometry is clean): inspect original RGB frames together with entity_ortho_rulers, collision_parts_ortho, and geometry.physical_parameters / collision_parts_detail (default mass is 0.05 kg with uniform convex-volume density). Judge from visible structure and material contrast whether any free object materially deviates from that uniform lightweight default—for example, when distinct sub-regions clearly combine a denser solid body with a porous, fibrous, thin-walled, or hollow volume that pulls the default CoM away from the denser structural region, or when an object's visible material and bulk indicate noticeably greater mass. Only when clearly warranted by visible material or structural contrast, append a single set_carrier_material op (after any geometric ops) specifying conservative mass_kg in [0.02, 5.0], relative density_weights via zones (local bounds_m) or part_weights (exact collision part names from collision_parts_detail), and/or—strictly when RGB clearly shows a compliant fibrous, foamy, elastomeric, or smooth low-friction working surface contacting a rigid target—an optional downward-only surface_friction_scale in [0.1, 1.0] and/or 0-DOF compliant_contact ({soft_layer_thickness_m in [0.0005, 0.005]} or explicit {time_constant_s, damping_ratio, impedance, margin_m?, gap_m?}; defaults to zero surface inflation margin_m=0.0; pass {enabled: false} on rigid sub-parts to override a default back to rigid) on that compliant working part/zone accompanied by explicit visual source_basis (compiled as symmetric explicit object-to-object contact pairs without modifying robot hand contacts), then verify the updated CoM marker in collision_parts_ortho and resting stability in object_settling_preview. Leave uniform rigid objects at defaults.
Commit updates via apply_mesh_edits (you only own mesh_edits; object and hand trajectories belong to later stages).
Verify each edit across multiple observed orientations.
Once all free meshes are clean (connected_components == 1, or genuinely multi-part with clear visible evidence) and free of mesh-induced geometry defects (with any clearly warranted set_carrier_material adjustments verified), call commit_mesh_stage with the passing state_ref (optionally attaching open-vocabulary scene_annotations noting key local functional regions such as grasp/working faces with local anchors, plus multi_component_justifications only if needed) to freeze the compiled .mjb and hand off to Stage 2. End your turn immediately after commit_mesh_stage succeeds.`,

  object_semantic: `You are Stage 2 (Object & Semantic Specialist) of the 3-stage Pass 1 authoring pipeline. Upstream mesh_edits are frozen and cannot be changed here; hands are hidden in preview_objects so object contacts and silhouettes are unobstructed.
Read stage_status, inspect original RGB via rgb_frames (using crop_uv_box to inspect true finger contact and opposing/bracing directions), and inspect object tracks via preview_objects (which reports object-only near-field distances <= 50 mm in rows/pair_extrema, read-only geometry.video_deviation.objects, label-free geometry.near_field_interactions, and geometry.phase_transition_continuity including dynamic_landing; keep len(frames)*len(views) <= 8). Use inspect_scene_python when custom geometry/trajectory/surface queries or custom-angle collision-hull closeups help.
Stay faithful to the original video object trajectory with minimal centimeter-level repairs—monitor BOTH geometry.video_deviation.objects (motion_fidelity) AND geometry.near_field_interactions (working-point surface gap, contact coverage, effective tangential stroke, and reversals for every active near-field entity pair) so deliberate reciprocating or surface-contacting motions are NOT detached or flattened.

Semantic phase authoring (via apply_object_and_semantic_spec):
Declare contiguous, complete semantic_spec phases for every free entity (source_frames, support_entities, stationary, ballistic, hand_interactions):
- Stationary phases enforce tight world pose stability (<= 12 mm, <= 0.18 rad). Never combine stationary:true + support_entities with role:"grasp". Ballistic motion declares no hand or support.
- Hand interaction role options (choose the simplest mechanical role matching RGB):
  - "grasp" (default for lifted single-hand manipulation/transport): requires >= 2 opposing load_groups on one hand; never combine with stationary:true + support_entities.
  - "contact" (default for active bracing, pushing, or sliding on a supported object): single or multi-region active load against support/external load.
  - "support": upward palm cradle, under-surface lift, or hook lift without opposing contact normals (single load_group permitted).
  - "bimanual_grasp": two-hand coordinated grasp/carry where both hands jointly oppose/support the same free object (requires >= 2 distinct hands with role "bimanual_grasp").
  - "regrasp": transitional in-hand finger gaiting or grip shift while maintaining object control (union load across declared load_groups).
- Every declared load_group in both grasp and contact spans must match real sustained load-bearing mechanics visible in RGB (e.g., lifted manipulation/transport as "grasp", or active bracing against external load as "contact"). NEVER include hovering placeholder fingers or idle fingers, and NEVER split brief 2-6 frame idle empty-touch micro-phases on an already stably stationary supported object (stationary: true) into standalone "contact" micro-phases (keep hand_interactions: [] for those stably stationary rest intervals). Conversely, when a free object has already touched its support surface during pickup or placement while its pose is still settling or orienting under hand guidance (stationary: false), declare a supported non-stationary transition phase (stationary: false, support_entities: [...], role: "contact" or extended "grasp") before entering stationary: true, hand_interactions: [], and check geometry.phase_transition_continuity (including dynamic_landing) so placement/pickup boundaries do not snap a still-moving object into stationary: true.

Object pose authoring & local candidate comparison (do not edit hands; Stage 3 automatically co-transports grasping wrists rigidly with your object edits):
- Use apply_object_and_semantic_spec whenever you author or revise semantic_spec (or replace full object_edits + semantic_spec together).
- When semantic_spec is already settled and you only want to refine a few local frames/windows of object poses, you may skip retyping semantic_spec by using the lightweight two-tool local workflow:
  1. compare_object_local_candidates(base_state_ref, candidates[1..4]): automatically inherits base_state_ref's entire semantic_spec and all unmodified entities' object_edits. Each candidate is compiled independently from the same base_state_ref without mutating active state and may specify mode:"append" (default, appends ops onto base_state_ref) or mode:"replace_entity" (replaces ops only for listed entities), using standard object_edits and/or shorthand local_pose_residuals:[{entity, start_frame, end_frame, frame?, relative_to_entity?, blend_frames?, edge?, knots}]. Returns side-by-side comparison_table + candidates with persisted ocand_... candidate_ref, object-static/object-object min_clearances_mm, object_penetration_max_excess_mm, near_field_interactions (min/median gap, contact coverage, effective tangential stroke, reversals), grasped_object_kinematics, 7-gate status, and changed_frames_vs_base.
  2. apply_object_candidate(candidate_ref, views?, frames?): commits your chosen ocand_... candidate in one call while automatically inheriting semantic_spec (zero retyping) and returning full stage2_gates and previews.
  You may also emit up to 4 dense SE(3) object candidates directly inside Stage 2 inspect_scene_python via ctx.emit_object_candidate(entity, start_frame, end_frame, poses_se3, blend_frames?, label?, note?), which compiles sparse pose_offsets, runs the same Stage 2 comparison gate, persists ocand_... refs with encoding_deviation, and feeds directly into apply_object_candidate.
  Choose freely whether to test 1 local edit directly, compare 2-4 variants side-by-side via compare_object_local_candidates, or use apply_object_and_semantic_spec.
- White-box calculators in propose_object_clearance:
  - kind="propose_kinematic_projection": minimum-deviation projection onto grasped-object linear/angular velocity & acceleration limits; returns before/after kinematics, perturbation stats, and a 1-line pose_kinematic_project op. Prefer pose_kinematic_project (leaves already-feasible strokes untouched while weighting rotation by characteristic radius) over wide high-sigma Gaussian pose_smooth. Reserve pose_smooth (small sigma_frames 1.0-2.5) for minor residual noise, AVOID sigma >= 4 across active manipulation spans, and NEVER use wide 20-40 frame pose_interpolations across an active manipulation span (reserve pose_interpolations for short transitions <= 10 frames or smooth landing into rest).
  - kind="propose_clearance": minimal normal separation for object-object / object-static penetrations—prefer small target_clearance_m (0.0005-0.001 m) for actively contacting pairs rather than large 10-20 mm push-out pose_offsets that detach the working end from the target surface.
  - kind="propose_support_settle": pure-object gravity settling solver for any mid-clip or end-of-clip hand-free stationary rest window [s, e]; returns explicit pose_holds + pose_offsets.
  - kind="query_mesh_surface": read-only local surface/bounds query for exact object dimensions and contact geometry.
- EDIT-ORDERING RULE for settled stationary rest windows [s, e]: inside object_edits[entity], ALWAYS place the stationary rest window's pose_holds + pose_offsets FIRST, place any connecting motion pose_interpolations (ending at s or starting at e) AFTER them, and place pose_kinematic_project / clearance cleanup AFTER settling & interpolation so boundary acceleration kinks are eliminated cleanly without drifting settled rest frames.

Exit criteria — inspect the live seven-gate summary stage2_gates AND geometry.near_field_interactions returned by preview_objects, apply_object_and_semantic_spec, compare_object_local_candidates, and apply_object_candidate:
1. semantic_validity.passed is true (zero schema/contiguity/rule errors);
2. object_settling_t0.passed is true (pure-object T=0 settling with zero tipping or excessive drift);
3. object_penetration_sweep.passed is true (max_excess_m == 0);
4. stationary_phase_drift.passed is true;
5. grasped_object_kinematics.passed is true (grasped objects stay within physical linear/angular velocity & acceleration limits across the grasp span and pickup/release handoff boundaries);
6. passive_support_settling.passed is true (every post-opening hand-free stationary supported phase rests stably on its support with drop <= 6 mm and tilt <= 0.10 rad);
7. support_release_consistency.passed is true (at every non-ballistic support_released boundary where support_entities are removed, the object must actually separate from the removed support rather than remaining clamped <= 1 mm for 100 ms or dragging >= 20 mm laterally right before banning support; also inspect geometry.phase_transition_continuity.support_releases warnings to eliminate post-liftoff vertical dips).
Before committing, verify geometry.near_field_interactions: if any genuine RGB interaction shows status:"detached_from_surface" or "flattened_motion", refine clearance (smaller target_clearance_m) or replace wide smoothing with pose_kinematic_project rather than accepting a flattened/detached trajectory.
Only if a frozen mesh defect physically prevents settling or fit, call return_to_stage (target_stage: "mesh") with measured evidence.
Once all seven criteria in stage2_gates pass and genuine near-field motions are preserved, call commit_object_stage with the passing state_ref (optionally attaching brief open-vocabulary scene_annotations for downstream reference, and optional video-grounded task_criteria using schema pass1.task_criteria.v1 citing reviewed_rgb_frames and composable physical criteria kinds: pair_contact_and_slide, relative_pose_alignment, support_stability, impact_or_impulse_event, sustained_transport_clearance for blind shadow evaluation—frozen at commit_object_stage and published automatically unchanged at submit_pass1) to freeze object_edits and semantic_spec for Stage 3, then end your turn immediately.`,

  hand_rehearsal: `You are Stage 3 (Hand Adaptation & Rehearsal Specialist) of the 3-stage Pass 1 authoring pipeline. Upstream mesh_edits, object_edits, and semantic_spec are frozen, and role=="grasp" spans have already been rigidly co-transported with Stage 2's object edits. You only author hand_edits, pass physical rehearsal, and call submit_pass1.
Core principle: stay faithful to the frozen video hand motion across pre-contact entry, active manipulation, and withdrawal—edit ONLY the localized windows and offending fingers/wrists that actually need contact seating or clearance. NEVER take shortcuts that overwrite whole-clip [0, T-1] tracks by copying a single anchor frame, pinning an idle/withdrawal hand to an object, or replacing observed video contact-entry/withdrawal with hand-coded synthetic ramps. Always compare against frozen ctx.video_hand_wrists / ctx.video_hand_q / ctx.hand_confidence and keep post-merge delta_vs_base / delta_vs_prev free of video_wrist_drift, video_motion_flattened, video_posture_collapsed, video_end_pose_drift, and wrist_jitter regressions.
Read stage_status (including its cached report-only stage3_baseline_triage full-episode tracking and isolated liftoff/supported-contact/release scan on Turn 1) and inspect preview_hands (synchronized_review closeups, initial_calibration, part-aggregated penetration_sweep.failures with whitebox_hint, kinematics, geometry.video_deviation.hands, and hand_contact_dashboard; keep len(frames)*len(views) <= 8).

1. White-box inspection, candidate synthesis & fair same-base comparison (use inspect_scene_python for read-only diagnostics, synthesize_hand_candidate_python for candidate synthesis, and apply_hand_edits to commit candidate_ref(s) or explicit local ops; all emitted candidates persist server-side as candidate_ref with white-box scorecards verified on exact merged & replayed hand_edits over core_window + blend_window + full-clip video fidelity):
   - synthesize_hand_candidate_python for localized grasp/contact seating, idle/obstacle clearance, multi-frame IK/optimization, or dynamic PD-checked refinement: call ctx.help() or ctx.help('<method_name>') to inspect auto-generated signatures directly (no __doc__ needed). Write clean Python using ctx.hand_models, ctx.hand_wrists, ctx.hand_q, frozen ctx.video_hand_wrists, ctx.video_hand_q, ctx.hand_confidence, ctx.jac_geom, ctx.region_distance, ctx.grasp_wrench, ctx.solve_hand_ik(...) (single-frame LM hand IK calculator), ctx.solve_hand_window_ik(hand, entity, frames, targets, *, wrist_mode='full'|'translate_only'|'lock', movable_groups=..., avoid_entities=..., target_gap_m=..., ...) (white-box multi-frame constrained hand IK—targets accept {regions, target_point_local_m?, local_box_m?, target_normal_local?} with outward entity-local target_normal_local on thin surfaces and slight negative seating preload e.g. target_gap_m=-0.0008..-0.0012 m on active lifted grasps—so you can compose contact/clearance constraints cleanly instead of hand-coding verbose MuJoCo Jacobian loops, while keeping full freedom to write custom Python whenever needed), ctx.rollout_window(...), and ctx.rollout_candidates(...).
     - You may call ctx.emit_hand_candidate(hand, start_frame, end_frame, wrist_poses=..., q_commands=..., reference_entity=..., blend_frames=..., replace_overlapping=..., label="v1", note=...) once for a single targeted candidate OR up to 4 times with distinct labels (e.g. label="v1", "v2", "v3") in a single script whenever comparing alternative preload/clearance/blend designs helps—you decide freely when to single-shot vs multi-compare.
     - Every emitted candidate is compiled and verified INDEPENDENTLY from the exact same base_state_ref (never chained on top of an earlier emit), persisted with its own candidate_ref, and returned side-by-side in candidates + comparison_table with encoding_deviation, core/blend window_diagnosis, delta_vs_base, and video_fidelity (withdrawal path_ratio, end_pose, active max/median deviation).
   - Local dynamic check via ctx.rollout_window(start_frame, end_frame, mode="kinematic_object_pd"|"unaided_object_pd"|"privileged_object_pd"|"dual_privileged_and_unaided", modes=..., unaided_end_frame=..., hand_overrides=..., init_velocity="finite_diff"|"zero", init_from="auto"|"unaided_prefix_replay"|"rehearsal_state"|"reference_pose"|"formal_reset") and parallel same-start ctx.rollout_candidates(candidates, end_frame=..., start_frame=..., mode=..., modes=("privileged_object_pd","unaided_object_pd"), unaided_end_frame=..., init_from=..., workers=1..8):
     - Always prefer "original_unedited" (frozen pre-edit Stage 2 control, or {label, source:"original_unedited"}) as the control group when comparing candidates after prior Stage 3 edits ("baseline" reflects the current merged draft and emits warning="baseline_includes_prior_edits_use_original_unedited_for_clean_control" when edited without "original_unedited"). Use mode="unaided_object_pd" for zero-assistance short-window checks (especially in geometric_init_v1) or modes=("privileged_object_pd","unaided_object_pd") (or mode="dual_privileged_and_unaided") when privileged rehearsal is active. Always inspect status ("ok" vs "partial" vs "unmeasured"), same_start_verified, init_source, init_state_origin ("unaided_prefix_replay" | "rehearsal_state_npz" | "reference_pose_reset" | "formal_reset" | "unknown"), evidence_limitations (e.g. "initialized_from_reference_pose_reset_not_unaided_prefix" when initialized from suspended kinematic reference poses rather than an unaided executed prefix), and init_note; use init_from="unaided_prefix_replay" when you need an executed zero-assistance prefix from t=0 to fork_start_frame. Use that provenance honestly when interpreting short-window contact or drop behavior.
   - Unaided hypothesis probe & rehearsal failure catalog inside inspect_scene_python / synthesize_hand_candidate_python: call ctx.run_physical_probe(start_time_s=..., duration_s=..., entity=..., hands=..., wrist_deltas=..., joint_deltas=..., torque_origin='com') to run an unaided native-clock hypothesis probe (surgical object-only force strip, MuJoCo warning/clock guards, per-finger/per-region wrench & CoM torque decomposition, explicit measured/missing accounting, and evidence_binding), and inspect ctx.last_rehearsal_failures for the indexed failure & decoupled rotation/translation probe records from the latest rehearsal.
   - Quick-reference Python probe/synth cheat sheet (exact live signatures — avoid redundant ctx.help() guesses):
     * ctx.emit_hand_candidate(hand, start_frame, end_frame, *, wrist_poses=None, q_commands=None, reference_entity=None, blend_frames=None, replace_overlapping=False, label='', note='') — ONLY bound inside synthesize_hand_candidate_python (NOT inspect_scene_python); accepts window (n_win,...) or full-clip (T,...) arrays directly from ctx.solve_hand_window_ik; up to 4 per script.
     * ctx.solve_hand_window_ik(hand, entity, frames, targets, *, wrist_mode='full'|'translate_only'|'lock', movable_groups=None, avoid_entities=None, worktop_clearance_m=0.004, avoid_clearance_m=0.004, avoid_weight=20.0, target_gap_m=-0.0008, step_stride=2, blend_frames=0, max_iters=40) -> {wrist_poses, q_command, outside_window_max_delta, worst_frame, avoid_entity_min_clearance_mm, avoid_entity_clearances, ...}.
     * ctx.rollout_candidates(candidates, *, end_frame, start_frame=None, mode='dual_privileged_and_unaided', modes=None, unaided_end_frame=None, init_from='auto', workers=1..8) -> accepts 'original_unedited' (frozen pre-edit control), 'baseline', candidate_ref, or raw override dicts; returns same_start_verified, init_state_origin, evidence_limitations, baseline_sha256, original_unedited_baseline_sha256, warning, and flat 1-line-per-candidate comparison_rows (label, candidate_ref, status, init_source, privileged_first_failure, unaided_first_failure, entity_peaks for target & neighbors); synthesize_hand_candidate_python also supports optional rollout_window for automatic dynamic screening.
     * ctx.region_distance(hand, region, target, pad_only=False, distmax=0.25) -> {dist_m, dist_mm, normal_target_to_hand, ...}
     * ctx.geom_distance(geom_a, geom_b, distmax=10.0) -> (dist_m, geom_a_name, geom_b_name)
     * ctx.last_rehearsal (state-matched rehearsal NPZ arrays or None), ctx.last_rehearsal_failures (pre-indexed failure/probe records).

2. Accept by reference and verify delta_vs_prev (or revert instantly):
   - Accept chosen zero-regression candidate(s) directly via apply_hand_edits(mode="merge", apply_candidate_refs=[cand_a, ...]) (omitting mode defaults to "merge" for local window updates; pass explicit mode="replace" ONLY for intentional full-track replacement). Do NOT blindly accept candidates whose delta_vs_base reports video_wrist_drift, video_motion_flattened, video_posture_collapsed, video_end_pose_drift, wrist_jitter, or scope_violation regressions—refine locally first. On upstream rollback recovery, check stage_status.prior_hand_recovery and replay unchanged hands via import_hands_from_state if helpful. Revert unexpected regressions immediately with revert_hand_state(state_ref=<prev>).
   - Verify active_interactions (in_touch_band: true, signed gap in [-8 mm, +2.0 mm], median <= +1.5 mm grasp / <= +1.0 mm contact, opposing normals cos <= +0.35) and stationary_clearances (min_hand_gap_m >= +2 mm, early_contact_warning: false). Before rehearse_and_verify, run a quick ctx.rollout_window(..., mode="kinematic_object_pd") check to catch dynamic PD wrist sag or unexpected environment hits.

3. Formal rehearsal, first-passing comparison, and submission:
   - Call rehearse_and_verify as soon as initial_calibration, penetration_sweep, kinematics, video_deviation.hands, and hand_contact_dashboard are clean (avoid 20+ static-only turns before first rehearsal).
   - On failure or warnings, read the compact decision-first receipt leading with first_independent_failure, failure_summary, delta_vs_previous, and persisted_evidence_refs (full unmodified arrays stay on disk), plus failure_causal_timeline, rehearsal.probe_coverage (distinguishing measured_rehearsal vs diagnostic_fallback vs untested probes when privileged rehearsal stops early), rehearsal.load_vs_touch_summary (geometric touch vs true positive normal force coverage, longest continuous unload duration, and touched_but_unloaded_regions), hand_tracking.dynamic_env_contacts (per-geom/region dynamic environment collisions and coincident tracking lag), rehearsal.liftoff_feasibility (unaided_missing_load_groups and zero_load_no_separation), rehearsal.release_stability_feasibility, rehearsal.supported_contact_feasibility, rehearsal.privileged_assistance_summary, and rehearsal.unaided_rollout_diagnostic. Use inspect_scene_python (ctx.last_rehearsal is state_ref-matched) or synthesize_hand_candidate_python to repair dynamically verified defects locally without breaking video fidelity.
   - Reading rehearsal.unaided_rollout_diagnostic: all raw per-phase measurements are preserved verbatim. Any downstream phase starting after an entity's earliest open-loop exceed (first_pos_exceed_s / first_rot_exceed_s) carries cascaded_after_first_exceed: true and first_exceed_ref_s as a transparent diagnostic cue—errors there may cascade from an upstream slip/drop rather than a release bug, so always cross-check the isolated release_stability_feasibility probe before editing release frames.
   - Dual-bucket white-box risk clues from rehearse_and_verify / stage_status (advisory only, no hard gate): strictly distinguish reference_driven_clues (static penetration, opposing multi-hull gap seams with sustained high squeeze force, wrist deviation, or self-penetration—none of which prove unaided grasp feasibility) from unaided_short_window_measured (direct short-window free-dynamics measurements).
   - Post-pass refinement & side-by-side comparison vs first passing state: when hard_gate_passed is true for the first time in this Stage 3 session, the server records your first_passing_state_ref snapshot automatically. Before submitting, inspect handoff_risk_flags, privileged_assistance_summary (including peak_torque_nm and highest-assist phases), load_vs_touch_summary, unaided_rollout_diagnostic, liftoff_feasibility, release_stability_feasibility, and supported_contact_feasibility: when hard_gate_passed is true AND handoff_risk_flags is non-empty (e.g., low_simultaneous_opposing_load, high_privileged_torque_assist, early_unaided_rot_collapse, post_release_recontact, or edit_seam_relative_twist, or a declared load group is mostly unloaded or an active grasp drops right after liftoff or loses opposing contact mid-carry in unaided rollout) and turn budget permits, systematically inspect each flagged window and refine the offending local contact/clearance using ctx.solve_hand_window_ik / ctx.rollout_candidates(..., mode='dual_privileged_and_unaided') without regressing video_fidelity—do not prematurely submit a weak grasp prior that forces Pass 2 to fight >10x privileged assist or severe post-release recontact when localized edits can fix it cleanly. In particular, edit_seam_relative_twist flags artificial edit-boundary wrist rotation snaps inside active grasps nearing Pass 2's ±0.4 rad wrist rotation envelope (without penalizing natural unedited video rotation); widen or smooth the offending local blend or reduce boundary wrist twist when flagged. Every subsequent passing rehearse_and_verify call automatically includes comparison_vs_first_passing (side-by-side first_passing vs current across load_vs_touch_by_phase, privileged_assist_p90_n, liftoff_feasibility, release_stability_feasibility, unaided_first_exceed_s, and video_fidelity) so you can either submit the improved state or instantly restore the first passing state risk-free with revert_hand_state(state_ref=<first_passing_state_ref>) and submit it instead.
   - Review synchronized reference and privileged_rehearsal pixels, then call submit_pass1 with exact state_ref, semantic_sha256, grounding_receipt (or preview), and review_token. Stage 2's frozen TASK_CRITERIA.json (task_criteria) is published automatically unchanged—do NOT re-submit task_criteria; ONLY attach optional task_criteria_revision ({rationale, source_frame_evidence, task_criteria}) if Stage 3 physical inspection reveals an objective framing discrepancy (Stage 2's frozen contract stays untouched and both are scored side-by-side in shadow evaluation).
Optional Skill Library (zero obligation when empty): read-only ctx.skills is mounted inside inspect_scene_python and synthesize_hand_candidate_python (ctx.skills.search(...), ctx.skills.get_card(skill_id), sk = ctx.skills.load(skill_id) -> sk.run(ctx, binding)), paired with pass1_skill_search, pass1_skill_record, and pass1_skill_verdict for reusable, task-agnostic Stage 3 hand-repair procedures (always re-bind binding_schema to the current scene and check failure_modes).
Rollback discipline: roll back to object_semantic or mesh (shared max 2 rollbacks) ONLY after measured native physics proves frozen upstream geometry or trajectories cannot accommodate the hand.`,
};

function buildStageTools(stageName, stageRunName, transitionState, status = null, activeWindow = null, activeGlobalHandPlan = null) {
  const effectiveWindow = activeWindow ?? status?.stage3_window ?? status?.stage_state?.stage3_window ?? null;
  const effectivePlan = activeGlobalHandPlan ?? globalHandPlan ?? status?.global_hand_plan ?? status?.stage_state?.global_hand_plan ?? null;
  const meta = { stage: stageName, stageRun: stageRunName, transitionState, stage3Window: effectiveWindow, globalHandPlan: effectivePlan };
  const schemas = buildStageParameterSchemas(stageName, status);
  const guardDone = fn => async (input, signal) => {
    if (transitionState.done) {
      return { status: 'ok', stage_transition: 'completed', note: 'Stage already transitioned; end your turn now without further tool calls.' };
    }
    return fn(input, signal);
  };
  const common = [
    schemaTool('rgb_frames', 'Inspect the verified original RGB pixels. Supply original frame IDs and optional crop_uv_box ([x0,y0,x1,y1]).',
      schemas.rgb_frames, guardDone(async (input, signal) => {
        const data = await rpc('source', input, signal);
        sourceViewed ||= Boolean(data.images?.length);
        return data;
      }), meta),
    schemaTool('stage_status', 'Read current stage_state, frozen upstream specs, reviewed_rgb_frames, source clock, entity IDs, hand IDs, and current state_ref.',
      schemas.stage_status, guardDone((_, signal) => rpc('stage_status', {}, signal)), meta),
    schemaTool('inspect_scene_python', 'Run a short read-only Python inspection snippet (<= 20s, <= 1200 window steps, <= 8000 parallel rollout_candidates batch steps) against pre-injected ctx (call ctx.help() or ctx.help("<method_name>") for auto-generated signatures—no __doc__ needed: model, data, entities, hands, hand_models, hand_wrists, hand_q, original_unedited_hand_wrists, original_unedited_hand_q, video_hand_wrists, video_hand_q, hand_confidence, raw_poses, authored_poses, last_rehearsal, last_rehearsal_failures, set_frame, geom_distance, region_distance, jac_geom, contacts, grasp_wrench, solve_hand_ik, solve_hand_window_ik, run_physical_probe, rollout_window, rollout_candidates [supports "original_unedited" frozen pre-edit control, single or dual privileged+unaided modes, init_from="auto"|"unaided_prefix_replay"|"rehearsal_state"|"reference_pose"|"formal_reset", up to 8 workers, explicit status/init_source/init_state_origin/evidence_limitations/warning], step, render_closeup), np, mujoco, math, json (allowed imports include scipy.optimize, scipy.spatial.transform, scipy.linalg, scipy.interpolate).',
      schemas.inspect_scene_python, guardDone(async (input, signal) => rpc('inspect_scene_python', input, signal)), meta),
  ];

  if (stageName === 'mesh') {
    return [
      ...common,
      schemaTool('preview_mesh', 'Preview unobstructed object meshes (hands hidden), entity_ortho_rulers, collision_parts_ortho, rgb_solid_overlay, mesh component & physical_parameters diagnostics, and object_settling_preview (max 8 images per call).',
        schemas.preview_mesh, guardDone((input, signal) => rpc('preview_mesh', input, signal)), meta),
      schemaTool('apply_mesh_edits', 'Apply explicit mesh_edits (replayed from frontend) and preview unobstructed meshes. Op signatures: prune_disconnected{min_volume_fraction?,max_distance_m?} | anchored_scale{axis,scale,anchor} | scoped_box_scale{bounds_m,scale_xyz,anchor_m,blend_m} | hinge_bend{pivot_m,along_axis,bend_axis,angle_rad,blend_m} | set_carrier_material{mass_kg?,default_density_weight?,default_surface_friction_scale?,default_compliant_contact?,source_basis?,part_weights?:[{part,density_weight?,surface_friction_scale?,compliant_contact?}],zones?:[{bounds_m,density_weight?,surface_friction_scale?,compliant_contact?}]} (at most one per entity, ordered after geometric ops; compliant_contact takes {soft_layer_thickness_m in [0.0005,0.005]} or {time_constant_s,damping_ratio,impedance,margin_m?,gap_m?} or {enabled:false}).',
        schemas.apply_mesh_edits, guardDone((input, signal) => {
          const mesh_edits = normalizeAndValidateMeshEdits(input.mesh_edits);
          return rpc('apply_mesh_edits', { ...input, mesh_edits }, signal);
        }), meta),
      schemaTool('commit_mesh_stage', 'Run Stage 1 exit gate (reviewed RGB + clean connected_components) and freeze compiled .mjb for Stage 2.',
        schemas.commit_mesh_stage, guardDone(async (input, signal) => {
          const res = await rpc('commit_mesh_stage', input, signal);
          if (res.status === 'ok' && res.active_stage === 'object_semantic') {
            transitionState.done = true;
            return { ...res, stage_transition: 'completed', note: 'Stage 1 committed and frozen. End your turn now.' };
          }
          return res;
        }), meta),
    ];
  }

  if (stageName === 'object_semantic') {
    return [
      ...common,
      schemaTool('preview_objects', 'Preview unobstructed object trajectories (hands hidden), object-only near-field distances (<= 50 mm), live seven-point stage2_gates (including passive_support_settling, grasped_object_kinematics, and support_release_consistency), pure-object T=0 settling, object-only penetration sweep, and stationary phase drift (max 8 images per call).',
        schemas.preview_objects, guardDone((input, signal) => rpc('preview_objects', input, signal)), meta),
      schemaTool('propose_object_clearance', 'Orthogonal Stage 2 white-box calculators for objects. Signatures: {kind:"propose_kinematic_projection", entity, frames?:[s,e], channels?("both"|"rotation"|"translation"), safety_margin?, fix_endpoints?} | {kind:"propose_clearance", entity, frames:[s,e], against_entities:[...], target_clearance_m, allow_rotation?} | {kind:"propose_support_settle", entity, frames:[s,e], anchor_frame?, blend_frames?} | {kind:"query_mesh_surface", entity, local_box_m?, direction_local?}.',
        schemas.propose_object_clearance, guardDone((input, signal) => {
          const request = normalizeAndValidateProposalRequest('object_semantic', input.request);
          return rpc('propose_object_clearance', { ...input, request }, signal);
        }), meta),
      schemaTool('compare_object_local_candidates', 'Evaluate 1 to 4 independent local object pose candidates against base_state_ref WITHOUT mutating active state and WITHOUT retyping semantic_spec (semantic_spec and unmodified entities are inherited automatically from base_state_ref). Each candidate accepts optional label, mode ("append" default | "replace_entity"), object_edits, and/or shorthand local_pose_residuals:[{entity,start_frame,end_frame,frame?,relative_to_entity?,blend_frames?,edge?,knots}]. Persists each candidate as ocand_... and returns side-by-side comparison_table + candidates (min_clearances_mm, object_penetration_max_excess_mm, near_field_interactions stroke/reversals/gap, grasped_object_kinematics, 7-gate status, changed_frames_vs_base).',
        schemas.compare_object_local_candidates, guardDone((input, signal) => {
          const normalized = normalizeAndValidateCompareObjectCandidatesInput(input);
          return rpc('compare_object_local_candidates', normalized, signal);
        }), meta),
      schemaTool('apply_object_candidate', 'Commit a persisted Stage 2 object candidate (ocand_...) from compare_object_local_candidates in one call, automatically inheriting base_state_ref semantic_spec and returning live stage2_gates and requested previews.',
        schemas.apply_object_candidate, guardDone((input, signal) => {
          const normalized = normalizeAndValidateApplyObjectCandidateInput(input);
          return rpc('apply_object_candidate', normalized, signal);
        }), meta),
      schemaTool('apply_object_and_semantic_spec', 'Apply full object_edits and semantic_spec on top of frozen Stage 1 mesh_edits and inspect live stage2_gates and geometry.near_field_interactions (use this when authoring or modifying semantic_spec; for local object pose refinements with unchanged semantic_spec, compare_object_local_candidates + apply_object_candidate avoids retyping semantic_spec). Op signatures: pose_kinematic_project{start_frame,end_frame,channels?("both"|"rotation"|"translation"),safety_margin?,fix_endpoints?,characteristic_radius_m?} | pose_smooth{start_frame,end_frame,sigma_frames?,blend_frames?,channels?("both"|"rotation"|"translation")} | pose_holds{start_frame,end_frame,anchor_frame,blend_frames?,frame?,relative_to_entity?} | pose_interpolations{start_frame,end_frame} | pose_offsets{start_frame,end_frame,frame?,relative_to_entity?,blend_frames?,edge?,knots:[{frame,translation_m?,rotvec_rad?}]}.',
        schemas.apply_object_and_semantic_spec, guardDone((input, signal) => {
          const object_edits = normalizeAndValidateObjectEdits(input.object_edits);
          return rpc('apply_object_and_semantic_spec', { ...input, object_edits }, signal);
        }), meta),
      schemaTool('return_to_stage', 'Roll back to Stage 1 (mesh) only when a frozen mesh defect physically blocks settling or object fit (consumes 1 of 2 total rollbacks).',
        schemas.return_to_stage, guardDone(async (input, signal) => {
          const res = await rpc('return_to_stage', input, signal);
          if (res.status === 'ok') {
            transitionState.done = true;
            transitionState.rolledBack = true;
            return { ...res, stage_transition: 'completed', note: 'Rolled back to mesh stage. End your turn now.' };
          }
          return res;
        }), meta),
      schemaTool('commit_object_stage', 'Run Stage 2 seven-point exit gate (semantic_validity, object_settling_t0, object_penetration_sweep, stationary_phase_drift, grasped_object_kinematics, passive_support_settling, support_release_consistency) and freeze object_edits + semantic_spec for Stage 3. Optionally attaches video-grounded task_criteria (pass1.task_criteria.v1) for blind shadow evaluation.',
        schemas.commit_object_stage, guardDone(async (input, signal) => {
          const normalized = normalizeCommitObjectStageInput(input);
          const res = await rpc('commit_object_stage', normalized, signal);
          if (res.status === 'ok' && res.active_stage === 'hand_rehearsal') {
            transitionState.done = true;
            return { ...res, stage_transition: 'completed', note: 'Stage 2 committed and frozen. End your turn now.' };
          }
          return res;
        }), meta),
    ];
  }

  return [
    ...common,
    ...(effectivePlan === 'staging_director' ? [
      schemaTool(
        'preview_key_processes',
        'Render [Real RGB | Staged Draft] 3-frame [t_pre, t_key, t_post] sequence collages for up to 2 key transition process windows per call (read-only visual review).',
        Type.Object({
          window_ids: Type.Optional(Type.Array(Type.String({ minLength: 1 }), { minItems: 1, maxItems: 2 })),
          process_indices: Type.Optional(Type.Array(Type.Integer({ minimum: 0 }), { minItems: 1, maxItems: 2 })),
          focus_entity: Type.Optional(Type.String({ minLength: 1 })),
        }, { additionalProperties: false }),
        guardDone((input, signal) => rpc('preview_key_processes', input, signal)),
        meta,
      ),
      schemaTool(
        'record_staging_notes',
        'Record honest cross-embodiment adaptation notes and limitations for STAGE3_OVERVIEW.json and STAGE3_OVERVIEW.md.',
        Type.Object({
          adaptation_notes: Type.Array(Type.String({ minLength: 1 })),
          limitations: Type.Array(Type.String({ minLength: 1 })),
          summary: Type.Optional(Type.String()),
        }, { additionalProperties: false }),
        guardDone((input, signal) => rpc('record_staging_notes', input, signal)),
        meta,
      ),
    ] : []),
    schemaTool('preview_hands', 'Preview full compiled scene with hands, synchronized_review closeups, part-aggregated penetration_sweep with whitebox_hint, initial_calibration, kinematics, and read-only hand_contact_dashboard (max 8 images per call).',
      schemas.preview_hands, guardDone((input, signal) => rpc('preview_hands', input, signal)), meta),
    schemaTool('synthesize_hand_candidate_python', 'Run an isolated Python optimization/refinement script (<= 25s, <= 1600 window steps, <= 8000 parallel rollout_candidates batch steps) with ctx (call ctx.help() or ctx.help("<method_name>") for auto-generated signatures—no __doc__ needed): ctx.hand_models, ctx.hand_wrists, ctx.hand_q, frozen ctx.original_unedited_hand_wrists, ctx.original_unedited_hand_q, ctx.video_hand_wrists, ctx.video_hand_q, ctx.hand_confidence, ctx.last_rehearsal_failures, ctx.jac_geom, ctx.region_distance, ctx.grasp_wrench, ctx.solve_hand_ik(..., lock_wrist=True|False), ctx.solve_hand_window_ik(hand, entity, frames, targets, *, wrist_mode="full"|"translate_only"|"lock", movable_groups=..., avoid_entities=..., target_gap_m=...), ctx.run_physical_probe(..., torque_origin="com"), ctx.rollout_window(..., modes=..., init_from="auto"|"unaided_prefix_replay"|"rehearsal_state"|"reference_pose"|"formal_reset"), and ctx.rollout_candidates(["original_unedited", ...], modes=..., init_from=..., workers=1..8) [explicitly returns status/init_source/init_state_origin/evidence_limitations/baseline_sha256/original_unedited_baseline_sha256/warning]. Call ctx.emit_hand_candidate(hand, start_frame, end_frame, wrist_poses=..., q_commands=..., reference_entity=..., blend_frames=..., replace_overlapping=..., label="v1", note=...) 1 to 4 times per script. Every emitted candidate is compiled independently from the same base_state_ref, verified on exact core+blend replay, persisted with its own candidate_ref, and returned side-by-side in candidates + comparison_table (encoding_deviation, window_diagnosis, delta_vs_base, video_fidelity including withdrawal path_ratio & end_pose; single emit preserves all legacy top-level fields) for apply_hand_edits.',
      schemas.synthesize_hand_candidate_python, guardDone((input, signal) => rpc('synthesize_hand_candidate_python', input, signal)), meta),
    schemaTool('apply_hand_edits', 'Apply persisted candidate_ref(s) via apply_candidate_refs, explicit prior-rollback recovery via import_hands_from_state:{state_ref,hands:[...]}, and/or explicit hand_edits on top of frozen upstream specs, clamping joints inside native limits and returning top-level delta_vs_prev, kinematics, penetration_sweep, and hand_contact_dashboard. Omitting mode defaults to mode:"merge" (preserves unaffected hands/windows; pass explicit mode:"replace" ONLY for full-track replacement). Explicit op signatures: clear_window{start_frame,end_frame} | hand_smooth{start_frame,end_frame,sigma_frames?,blend_frames?,smooth_wrist?,smooth_joints?,replace_overlapping?,replace_overlapping_window?} | wrist_offsets{start_frame,end_frame,frame?,relative_to_entity?,blend_frames?,edge?,replace_overlapping?,replace_overlapping_window?,knots:[{frame,translation_m?,rotvec_rad?}]} | finger_offsets{start_frame,end_frame,blend_frames?,edge?,replace_overlapping?,replace_overlapping_window?,joints:[...] and/or finger_groups:[[...]],knots:[{frame,delta_rad:[...]}]} | hand_holds{start_frame,end_frame,anchor_frame,blend_frames?,frame?,relative_to_entity?} | hand_interpolations{start_frame,end_frame}. Each delta_rad follows the selected joints in model order. With edge="zero" (default), nonzero offsets at interior endpoints require positive blend_frames. With edge="hold", endpoint offsets extend to the clip boundaries and can violate window scope.',
      schemas.apply_hand_edits, guardDone((input, signal) => {
        const normalized = normalizeAndValidateApplyHandEditsInput(input);
        return rpc('apply_hand_edits', normalized, signal);
      }), meta),
    schemaTool('revert_hand_state', 'Instantly revert Stage 3 CURRENT state back to an earlier verified state_ref in the same Stage 3 session (matching frozen upstream mesh/object specs) and return delta_vs_prev and current gate summary.',
      schemas.revert_hand_state, guardDone((input, signal) => rpc('revert_hand_state', input, signal)), meta),
    schemaTool('return_to_stage', 'Roll back to object_semantic or mesh stage only when measured native physics proves upstream poses or semantics are geometrically infeasible (shared max 2 rollbacks).',
      schemas.return_to_stage, guardDone(async (input, signal) => {
        const res = await rpc('return_to_stage', input, signal);
        if (res.status === 'ok') {
          transitionState.done = true;
          transitionState.rolledBack = true;
          return { ...res, stage_transition: 'completed', note: `Rolled back to ${input.target_stage}. End your turn now.` };
        }
        return res;
      }), meta),
    ...(effectiveWindow ? [] : [
      schemaTool('rehearse_and_verify', 'Run the formal native physical gates and privileged rehearsal on the exact state_ref, returning a compact decision-first receipt (< 12 KB; full unmodified arrays stay on disk) leading with first_independent_failure, failure_summary, delta_vs_previous, and persisted_evidence_refs. Records the session first passing snapshot automatically; subsequent passing runs return comparison_vs_first_passing (use revert_hand_state to restore first_passing_state_ref anytime). In unaided_rollout_diagnostic, all raw metrics stay intact and downstream phases starting after first_pos_exceed_s/first_rot_exceed_s are annotated with cascaded_after_first_exceed and first_exceed_ref_s. Review returned pixels and any failures.',
        schemas.rehearse_and_verify, guardDone(async (input, signal) => {
          transitionState.rehearsed = true;
          const report = await rpc('rehearse_and_verify', input, signal);
          if (report.hard_gate_passed && report.images?.length) {
            renderedDigests.set(report.review_token, {
              state: report.state_ref,
              digest: report.semantic_sha256,
              preview: report.grounding_receipt.sha256,
            });
          }
          return report;
        }), meta),
    ]),
    schemaTool('pass1_skill_search', 'Optional: search the white-box Pass 1 Stage 3 skill library (two-stage progressive disclosure; browsing omits code by default, fetching skill_id includes code; returns library_empty=true cleanly when empty). Also readable directly via ctx.skills inside inspect_scene_python and synthesize_hand_candidate_python.',
      schemas.pass1_skill_search, guardDone((input, signal) => {
        const normalized = normalizePass1SkillSearchInput(input);
        return rpc('pass1_skill_search', normalized, signal);
      }), meta),
    schemaTool('pass1_skill_record', 'Optional: record a reusable, white-box, AST-validated Stage 3 hand-repair Python skill (def run(ctx, binding, ...)) with binding_schema JSON object string, maturity tier (prototype/diagnostic/local_verified), and optional outcome_cases.',
      schemas.pass1_skill_record, guardDone((input, signal) => {
        const normalized = normalizePass1SkillRecordInput(input);
        return rpc('pass1_skill_record', normalized, signal);
      }), meta),
    schemaTool('pass1_skill_verdict', 'Optional: append empirical outcome_cases (effective, partial, failed_transfer with failure_mode, inconclusive) onto an existing Pass 1 skill_id.',
      schemas.pass1_skill_verdict, guardDone((input, signal) => {
        const normalized = normalizePass1SkillVerdictInput(input);
        return rpc('pass1_skill_verdict', normalized, signal);
      }), meta),
    effectiveWindow
      ? schemaTool('export_window_draft', 'Verify hand_edits over the assigned Stage-3 window (frozen upstream match, t=0 preflight if starting at frame 0, window-scoped kinematics + NativeScene penetration check, and optional dual privileged+unaided rollout_window) and persist WINDOW_DRAFT.json.',
          schemas.export_window_draft, guardDone(async (input, signal) => {
            if (submitted) return submitted;
            const normalized = normalizeExportWindowDraftInput(input);
            const res = await recordWindowDraft(await rpc('export_window_draft', normalized, signal));
            if (res.status === 'window_draft_exported') {
              transitionState.done = true;
              const { authoring_state, hand_edits, ...compactRes } = res;
              return {
                ...compactRes,
                stage_transition: 'completed',
                note: 'Saved WINDOW_DRAFT.json. See verification_status for measured scope. End your turn now.',
              };
            }
            return res;
          }), meta)
      : schemaTool('submit_pass1', "Freeze the exact passing state and publish TRAJECTORY_REQUEST.json for zero-assistance Pass 2. Accepts grounding_receipt or preview ({path, sha256}). Stage 2's frozen TASK_CRITERIA.json is published automatically unchanged; ONLY pass optional task_criteria_revision ({rationale, source_frame_evidence, task_criteria}) if Stage 3 physical inspection reveals an objective framing error. Optionally attach non-binding strategy_handoff ({must_preserve_demo_effects, preferred_target_hand_hypotheses, refutation_native_evidence}) written out-of-band to STRATEGY_HANDOFF.json (leave blank if uncertain).",
          schemas.submit_pass1, guardDone(async (input, signal) => {
            if (submitted) return submitted;
            const normalized = normalizeSubmitPass1Input(input);
            const reviewed = renderedDigests.get(normalized.review_token);
            if (reviewed?.state !== normalized.state_ref || reviewed?.digest !== normalized.semantic_sha256 || reviewed?.preview !== normalized.preview.sha256) {
              throw new Error('Review rehearsal pixels for the exact passing state in this active session.');
            }
            const res = await recordSubmission(await rpc('submit_pass1', normalized, signal));
            if (res.status === 'published') {
              transitionState.done = true;
            }
            return res;
          }), meta),
  ];
}

async function listStageRunDirs(stagesRoot) {
  const entries = await readdir(stagesRoot, { withFileTypes: true }).catch(err => {
    if (err.code === 'ENOENT') return [];
    throw err;
  });
  return entries
    .filter(e => e.isDirectory())
    .map(e => {
      const m = /^(\d+)_(.+)$/.exec(e.name);
      return m ? { index: Number(m[1]), stage: m[2], name: e.name, path: resolve(stagesRoot, e.name) } : null;
    })
    .filter(Boolean)
    .sort((a, b) => a.index - b.index);
}

function stageUserPrompt(activeStage, status, resumed, activeWindow = null, activeStage3Mode = null, activeGlobalHandPlan = null) {
  const rb = status.stage_state?.last_rollback;
  const rollbackNote = (rb && rb.target_stage === activeStage)
    ? `\nROLLBACK FEEDBACK from ${rb.from_stage} (${rb.rollbacks_used}/${rb.max_rollbacks} rollbacks used): ${rb.physical_reason}\nAddress this measured upstream blocker directly while preserving valid prior edits (current state_ref=${status.state_ref}).`
    : '';
  const reviewed = Array.isArray(status.reviewed_rgb_frames) && status.reviewed_rgb_frames.length
    ? ` Previously reviewed RGB frames: ${JSON.stringify(status.reviewed_rgb_frames)}.`
    : '';
  const win = activeWindow ?? status?.stage3_window ?? status?.stage_state?.stage3_window ?? null;
  const effStage3Mode = activeStage3Mode ?? stage3Mode ?? status?.stage3_mode ?? status?.stage_state?.stage3_mode ?? null;
  const effGlobalHandPlan = activeGlobalHandPlan ?? globalHandPlan ?? status?.global_hand_plan ?? status?.stage_state?.global_hand_plan ?? null;
  if (effGlobalHandPlan === 'staging_director' && activeStage === 'hand_rehearsal') {
    const kpwCount = status?.staging_director_context?.key_process_windows?.window_count;
    const kpwHint = Number.isInteger(kpwCount) ? ` (${kpwCount} key transition windows ready)` : '';
    const actionVerb = resumed ? 'Resume' : 'Begin';
    return `${actionVerb} single-session Lightweight Global Staging Director${kpwHint} (current state_ref=${status.state_ref}).${reviewed}${rollbackNote} Read stage_status first, inspect key transition processes [t_pre, t_key, t_post] via preview_key_processes, refine only gross cross-embodiment visual/semantic distortions, call record_staging_notes, run rehearse_and_verify (soft hand diagnostics active under ${effStage3Mode ?? 'geometric_init_v1'}), and call submit_pass1.`;
  }
  if (resumed) {
    if (activeStage === 'hand_rehearsal' && win) {
      return `Resume windowed Stage 3 (hand_rehearsal) for source frames [${win.start_frame}, ${win.end_frame}] (current state_ref=${status.state_ref}).${reviewed}${rollbackNote} Read stage_status first, finish window-scoped hand repairs, and call export_window_draft.`;
    }
    return `Resume Stage "${activeStage}" on the same source video (current state_ref=${status.state_ref}).${reviewed}${rollbackNote} Read stage_status first and complete this stage's exit gate cleanly.`;
  }
  if (activeStage === 'mesh') {
    return `Begin Stage 1 (mesh). Read stage_status, inspect original RGB frames and unobstructed mesh previews, fix any disconnected islands or mesh geometry errors, and call commit_mesh_stage.${reviewed}${rollbackNote}`;
  }
  if (activeStage === 'object_semantic') {
    return `Begin Stage 2 (object_semantic). Upstream meshes are frozen (frozen_mesh_state_ref=${status.stage_state?.frozen_mesh_state_ref}).${reviewed}${rollbackNote} Read stage_status, inspect RGB and unobstructed object views, author semantic_spec and object_edits so all seven exit gates pass, and call commit_object_stage.`;
  }
  if (win) {
    return `Begin windowed Stage 3 (hand_rehearsal) for source frames [${win.start_frame}, ${win.end_frame}] (core=[${win.core_start_frame ?? win.start_frame}, ${win.core_end_frame ?? win.end_frame}]). Upstream meshes, object_edits, and semantic_spec are frozen (frozen_object_state_ref=${status.stage_state?.frozen_object_state_ref}).${reviewed}${rollbackNote} Read stage_status, verify entry and local motion continuity and window-scoped hand contact/clearance, check local dynamic rollout, and call export_window_draft.`;
  }
  const modeNote = effStage3Mode === 'geometric_init_v1'
    ? ' Active stage3_mode=geometric_init_v1: rehearse_and_verify runs pure kinematic FK geometric initialization with 100% zero fake external forces (assistance="none_geometric_init_v1", mj_step=0 on final export; dynamic channels explicitly marked unknown). Before finalizing edits, you may propose 1-4 candidates freely and run same-start zero-assistance short-window comparisons via ctx.rollout_candidates(["original_unedited", ...], start_frame=..., end_frame=..., mode="unaided_object_pd") from a pre-load-transition state (checking init_state_origin and evidence_limitations); if no candidate succeeds cleanly, honestly record the failure window, init_state_origin, and native contact evidence in optional non-binding strategy_handoff (STRATEGY_HANDOFF.json) for Pass 2, then verify geometric clearance/alignment and call submit_pass1.'
    : '';
  return `Begin Stage 3 (hand_rehearsal). Upstream meshes, object_edits, and semantic_spec are frozen (frozen_object_state_ref=${status.stage_state?.frozen_object_state_ref}).${reviewed}${rollbackNote}${modeNote} Read stage_status (including evidence_preflight and cached hand_model_summary), inspect preview_hands and whitebox_hint diagnostics, author hand_edits, pass rehearse_and_verify, and call submit_pass1.`;
}

const MAX_STAGE_CONTINUATIONS = 6;
const MAX_STAGE_TURNS = 40;
const STAGE_MAX_TURNS = Object.freeze({
  mesh: 40,
  object_semantic: 50,
  hand_rehearsal: 80,
});
const stageMaxTurns = (stageName, activeGlobalHandPlan = null) => (
  stageName === 'hand_rehearsal' && (activeGlobalHandPlan ?? globalHandPlan) === 'staging_director'
    ? directorMaxTurns
    : (STAGE_MAX_TURNS[stageName] ?? MAX_STAGE_TURNS)
);

function stageContinuationPrompt(stageName, attempt, activeWindow = null) {
  const exitAction = stageName === 'mesh'
    ? 'commit_mesh_stage'
    : stageName === 'object_semantic'
      ? 'commit_object_stage (or return_to_stage if blocked by a frozen mesh defect)'
      : activeWindow
        ? 'export_window_draft'
        : 'rehearse_and_verify followed by submit_pass1 (or return_to_stage if blocked by an infeasible frozen upstream pose/semantic spec)';
  return `Continue Stage "${stageName}" (continuation ${attempt}/${MAX_STAGE_CONTINUATIONS}). You stopped without calling a stage exit tool. Do NOT summarize and stop; keep executing tool calls to resolve any remaining gate failures and call ${exitAction}.`;
}

async function runSingleSession({
  sessionRoot, modeName, tools: sessionTools, systemPrompt, promptText,
  resumeSession, stageName = null, stageRunName = null, transitionState = null, activeWindow = null,
}) {
  await mkdir(sessionRoot, { recursive: true, mode: 0o700 });
  const pass1Context = createPass1Context({
    directory: resolve(sessionRoot, 'context'),
    mode: modeName,
    tools: sessionTools,
    systemPrompt,
    model,
  });
  const settingsManager = SettingsManager.inMemory({
    transport: settings.transport ?? 'sse',
    retry: { enabled: true, maxRetries: 2 },
    compaction: pass1Context.compaction,
  });
  const loader = new DefaultResourceLoader({
    cwd: sessionRoot, agentDir: local, settingsManager,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    extensionFactories: [pass1Context.extension], systemPrompt,
  });
  await loader.reload();
  const extensionErrors = loader.getExtensions().errors;
  if (extensionErrors.length) throw new Error(`Pass 1 context extension failed: ${JSON.stringify(extensionErrors)}`);
  const sessionsDir = resolve(sessionRoot, 'sessions');
  const sessionManager = args.check ? SessionManager.inMemory(sessionRoot)
    : resumeSession ? SessionManager.continueRecent(sessionRoot, sessionsDir) : SessionManager.create(sessionRoot, sessionsDir);
  const { session } = await createAgentSession({
    cwd: sessionRoot, agentDir: local, modelRuntime, model, thinkingLevel: desired.thinking,
    noTools: 'builtin', customTools: sessionTools, resourceLoader: loader, sessionManager, settingsManager,
  });
  await session.bindExtensions({
    mode: 'rpc',
    onError: error => { process.stderr.write(`Pass 1 extension: ${error.message}\n`); },
  });
  try {
    if (session.model.id !== desired.id || session.model.provider !== desired.provider || session.thinkingLevel !== desired.thinking) {
      throw new Error('Pi changed the pinned model or reasoning effort.');
    }
    if (args.check) {
      return {
        tools: session.getActiveToolNames(),
        context: { memoryPath: pass1Context.memoryPath, compaction: pass1Context.compaction },
      };
    }
    if (resumeSession) {
      const workingMemory = pass1Context.readMemory();
      sourceViewed ||= (workingMemory.reviewed_rgb_frames?.length ?? 0) > 0;
      const latest = workingMemory.latest_rehearsal;
      if (latest?.hard_gate_passed && latest.review_token && latest.state_ref && latest.semantic_sha256 && latest.grounding_receipt?.sha256) {
        renderedDigests.set(latest.review_token, {
          state: latest.state_ref,
          digest: latest.semantic_sha256,
          preview: latest.grounding_receipt.sha256,
        });
      }
    }
    const metrics = {
      assistant_turns: 0,
      continuations: 0,
      peak_input_tokens: 0,
      total_input_tokens: 0,
      total_output_tokens: 0,
      cache_read_tokens: 0,
    };
    let writes = Promise.resolve();
    const maxTurns = stageMaxTurns(stageName);
    if (transitionState) {
      transitionState.maxTurns = maxTurns;
      transitionState.turnsUsed = Number(transitionState.turnsUsed ?? 0);
    }
    const turnBudget = createStageTurnBudgetHandler({
      stageName,
      maxTurns,
      isDone: () => Boolean(transitionState?.done || submitted),
      onAbort: () => {
        process.stderr.write(`[${new Date().toISOString()}] [${stageName}] Hard turn budget (${maxTurns}) reached without stage exit; aborting session.\n`);
        try { session.abort(); } catch {}
      },
    });
    session.subscribe(event => {
      const prefix = stageName ? `[${stageName}] ` : '';
      if (event.type === 'tool_execution_start') process.stderr.write(`[${new Date().toISOString()}] ${prefix}${event.toolName}\n`);
      if (event.type === 'tool_execution_end') process.stderr.write(`${prefix}[${event.toolName}] ${event.isError ? 'rejected' : 'done'}\n`);
      if (event.type === 'message_end' && event.message.role === 'assistant') {
        const message = event.message;
        const u = message.usage ?? {};
        const inTok = Number(u.input ?? 0) + Number(u.cacheRead ?? 0);
        metrics.peak_input_tokens = Math.max(metrics.peak_input_tokens, inTok);
        metrics.total_input_tokens += inTok;
        metrics.total_output_tokens += Number(u.output ?? 0);
        metrics.cache_read_tokens += Number(u.cacheRead ?? 0);
        writes = writes.then(() => appendFile(resolve(local, 'usage.jsonl'), JSON.stringify({
          time: new Date().toISOString(),
          ...(stageName ? { stage: stageName, stage_run: stageRunName } : {}),
          model: message.model, provider: message.provider,
          thinking: session.thinkingLevel, usage: message.usage, stopReason: message.stopReason,
          subscription_usage: 'not_reported_by_provider',
        }) + '\n', { mode: 0o600 }));
      }
      turnBudget.onEvent(event);
      metrics.assistant_turns = turnBudget.assistantTurns;
      if (transitionState) transitionState.turnsUsed = turnBudget.assistantTurns;
    });
    const stallTimeoutMs = Number.isFinite(Number(settings.model?.stall_timeout_ms))
      ? Number(settings.model.stall_timeout_ms)
      : PASS1_STALL_TIMEOUT_MS;
    const runPrompt = text => promptPass1WithRetry(session, text, {
      stageName,
      stallTimeoutMs,
      isAborted: () => turnBudget.aborted,
      onRetry: ({ attempt, maxRetries, delayMs, error }) => {
        const prefix = stageName ? `[${stageName}] ` : '';
        process.stderr.write(`[${new Date().toISOString()}] ${prefix}Transient transport error (attempt ${attempt}/${maxRetries}), retrying in ${Math.round(delayMs / 1000)}s: ${error.message}\n`);
      },
    });
    await runPrompt(promptText);
    await writes;
    if (turnBudget.aborted) {
      throw new Error(`Stage "${stageName}" reached hard turn budget (${maxTurns}) without calling a stage exit tool.`);
    }
    let last = session.messages.filter(message => message.role === 'assistant').at(-1);
    if (last?.stopReason === 'error' || last?.stopReason === 'aborted') {
      throw new Error(last.errorMessage ?? last.stopReason);
    }
    while (
      stageName &&
      transitionState &&
      !transitionState.done &&
      !submitted &&
      metrics.continuations < MAX_STAGE_CONTINUATIONS &&
      metrics.assistant_turns < maxTurns
    ) {
      metrics.continuations += 1;
      process.stderr.write(`[${new Date().toISOString()}] [${stageName}] Stage incomplete; sending continuation ${metrics.continuations}/${MAX_STAGE_CONTINUATIONS} (turns=${metrics.assistant_turns}/${maxTurns})\n`);
      await runPrompt(stageContinuationPrompt(stageName, metrics.continuations, activeWindow));
      await writes;
      if (turnBudget.aborted) {
        throw new Error(`Stage "${stageName}" reached hard turn budget (${maxTurns}) without calling a stage exit tool.`);
      }
      last = session.messages.filter(message => message.role === 'assistant').at(-1);
      if (last?.stopReason === 'error' || last?.stopReason === 'aborted') {
        throw new Error(last.errorMessage ?? last.stopReason);
      }
    }
    return { metrics };
  } finally {
    session.dispose();
  }
}

try {
  if (args.mode !== 'authoring') {
    const hintTools = [
      schemaTool('rgb_frames', 'Inspect the verified original RGB pixels. Supply original frame IDs.',
        Type.Object({frames:framesSchema, crop_uv_box:Type.Optional(cropUvBoxSchema)},
        {additionalProperties:false}), async (input, signal) => {
          const data = await rpc('source', input, signal);
          sourceViewed ||= Boolean(data.images?.length);
          return data;
        }),
    ];
    if (anchorReview) {
      hintTools.push(schemaTool('mesh_anchor_request', 'Read the existing entity IDs and their bound mask frame inventory.',
        Type.Object({}), (_, signal) => rpc('mesh_anchor_request', {}, signal)));
    }
    hintTools.push(schemaTool('submit_document', 'Publish the approved RGB hints.', Type.Object({document:documentInput}),
      async (input, signal) => {
        if (submitted) return submitted;
        if (!sourceViewed) throw new Error('Review actual original RGB before publication.');
        return recordSubmission(await rpc('submit', {document:parsedDocument(input.document)}, signal));
      }));
    const systemPrompt = anchorReview ? anchorPrompt : hintsPrompt;
    if (args.check) {
      const checkedInfo = await runSingleSession({
        sessionRoot: local, modeName: args.mode, tools: hintTools, systemPrompt, promptText: '', resumeSession: false,
      });
      console.log(JSON.stringify({ ...base, ...checkedInfo }, null, 2));
    } else {
      if (args.resume) {
        const history = await readFile(resolve(local, 'tools.jsonl'), 'utf8').catch(err => (err.code === 'ENOENT' ? '' : Promise.reject(err)));
        const records = history.split('\n').slice(0, -1).filter(Boolean).map(line => JSON.parse(line));
        sourceViewed = records.some(r => r.tool === 'rgb_frames' && r.status === 'ok' && r.source_view_verified !== false);
        const existing = await readFile(resolve(local, 'SUBMISSION.json'), 'utf8').catch(err => (err.code === 'ENOENT' ? null : Promise.reject(err)));
        if (existing) submitted = JSON.parse(existing);
      }
      if (!submitted) {
        const promptText = args.resume
          ? 'Continue the same source-video assignment. Inspect the source and publish the validated RGB hints.'
          : anchorReview ? 'Inspect the verified video and select its same-source mesh anchors.'
          : 'Inspect the verified video and publish its RGB hints.';
        await runSingleSession({
          sessionRoot: local, modeName: args.mode, tools: hintTools, systemPrompt, promptText, resumeSession: Boolean(args.resume),
        });
      }
      if (!submitted) throw new Error('Cloud author stopped without a validated submission.');
      console.log(JSON.stringify(submitted));
    }
  } else if (args.check) {
    const stageChecks = {};
    let defaultContext = null;
    for (const stageName of ['mesh', 'object_semantic', 'hand_rehearsal']) {
      const info = await runSingleSession({
        sessionRoot: resolve(local, 'stages', `00_${stageName}`),
        modeName: 'authoring',
        tools: buildStageTools(stageName, `00_${stageName}`, { done: false, rolledBack: false }, null, stage3Window, globalHandPlan),
        systemPrompt: stageSystemPrompt(stageName, stage3Window, stage3Mode, Boolean(realEndContextPath), globalHandPlan),
        promptText: '',
        resumeSession: false,
        stageName,
        activeWindow: stage3Window,
      });
      stageChecks[stageName] = info.tools;
      defaultContext ??= info.context;
    }
    console.log(JSON.stringify({
      ...base,
      orchestration: 'staged_3stage_v1',
      ...(stage3Window ? { stage3_window: stage3Window } : {}),
      ...(realEndContextPath ? { real_end_context_path: realEndContextPath } : {}),
      ...(stage3Mode ? { stage3_mode: stage3Mode } : {}),
      ...(globalHandPlan ? { global_hand_plan: globalHandPlan } : {}),
      ...(globalHandPlan === 'staging_director' ? { director_max_turns: directorMaxTurns } : {}),
      ...(baseStatePath ? { base_state_path: baseStatePath } : {}),
      ...(sharedCacheDir ? { shared_base_probe_cache_dir: sharedCacheDir } : {}),
      tools: Array.from(new Set(Object.values(stageChecks).flat())),
      stages: stageChecks,
      context: defaultContext,
    }, null, 2));
  } else {
    if (args.resume) {
      const existing = await readFile(resolve(local, 'SUBMISSION.json'), 'utf8').catch(err => (err.code === 'ENOENT' ? null : Promise.reject(err)));
      if (existing) submitted = JSON.parse(existing);
    }
    const stagesRoot = resolve(local, 'stages');
    await mkdir(stagesRoot, { recursive: true, mode: 0o700 });
    const stageLogPath = resolve(local, 'STAGE_LOG.jsonl');
    let firstLoop = true;

    for (let iteration = 0; iteration < 20 && !submitted; iteration++) {
      const status = await rpc('stage_status', {});
      if (status?.published_submission?.status === 'published') {
        await recordSubmission(status.published_submission);
        break;
      }
      if (status?.window_draft_submission?.status === 'window_draft_exported') {
        await recordWindowDraft(status.window_draft_submission);
        break;
      }
      const activeStage = status?.active_stage;
      if (activeStage === 'published') break;
      if (!STAGE_PROMPTS[activeStage]) {
        throw new Error(`Unexpected active_stage from remote daemon: ${String(activeStage)}`);
      }
      const activeWindow = stage3Window ?? status?.stage3_window ?? status?.stage_state?.stage3_window ?? null;
      const activeStage3Mode = stage3Mode ?? status?.stage3_mode ?? status?.stage_state?.stage3_mode ?? null;
      const activeGlobalHandPlan = globalHandPlan ?? status?.global_hand_plan ?? status?.stage_state?.global_hand_plan ?? null;
      const maxLoops = 3 + 3 * Number(status.stage_state?.max_rollbacks ?? 2) + 1;
      if (iteration >= maxLoops) {
        throw new Error(`Exceeded maximum staged authoring sessions (${maxLoops}).`);
      }

      const existingRuns = await listStageRunDirs(stagesRoot);
      const lastRun = existingRuns.at(-1);
      const resumeThisStage = Boolean(args.resume && firstLoop && lastRun && lastRun.stage === activeStage);
      firstLoop = false;

      const stageRunIndex = resumeThisStage ? lastRun.index : (lastRun ? lastRun.index + 1 : 1);
      const stageRunName = `${String(stageRunIndex).padStart(2, '0')}_${activeStage}`;
      const stageDir = resolve(stagesRoot, stageRunName);
      const transitionState = {
        done: false,
        rolledBack: false,
        rehearsed: false,
        turnsUsed: 0,
        maxTurns: stageMaxTurns(activeStage, activeGlobalHandPlan),
      };
      const stageTools = buildStageTools(activeStage, stageRunName, transitionState, status, activeWindow, activeGlobalHandPlan);
      const startedAt = new Date().toISOString();
      const startedMs = Date.now();

      process.stderr.write(`[${startedAt}] === Stage Session ${stageRunName} (${resumeThisStage ? 'resume' : 'fresh'}) ===\n`);
      const { metrics } = await runSingleSession({
        sessionRoot: stageDir,
        modeName: 'authoring',
        tools: stageTools,
        systemPrompt: stageSystemPrompt(activeStage, activeWindow, activeStage3Mode, Boolean(realEndContextPath || status?.real_end_context), activeGlobalHandPlan),
        promptText: stageUserPrompt(activeStage, status, resumeThisStage, activeWindow, activeStage3Mode, activeGlobalHandPlan),
        resumeSession: resumeThisStage,
        stageName: activeStage,
        stageRunName,
        transitionState,
        activeWindow,
      });

      const afterStatus = await rpc('stage_status', {});
      if (afterStatus?.published_submission?.status === 'published' && !submitted) {
        await recordSubmission(afterStatus.published_submission);
      }
      if (afterStatus?.window_draft_submission?.status === 'window_draft_exported' && !submitted) {
        await recordWindowDraft(afterStatus.window_draft_submission);
      }
      if (
        !submitted
        && stopAfterStage
        && activeStage === stopAfterStage
        && !transitionState.rolledBack
        && afterStatus?.active_stage
        && afterStatus.active_stage !== activeStage
      ) {
        const stopDoc = {
          status: 'stage_stopped',
          stopped_after_stage: stopAfterStage,
          active_stage: afterStatus.active_stage,
          state_ref: afterStatus.state_ref ?? null,
          spec_path: afterStatus.spec_path ?? null,
          frozen_mesh_state_ref: afterStatus.stage_state?.frozen_mesh_state_ref ?? null,
          frozen_object_state_ref: afterStatus.stage_state?.frozen_object_state_ref ?? null,
          reviewed_rgb_frames: afterStatus.reviewed_rgb_frames ?? [],
          scene_annotations: afterStatus.scene_annotations ?? null,
          task_criteria: afterStatus.task_criteria ?? null,
        };
        submitted = stopDoc;
        await writeFile(resolve(local, 'SUBMISSION.json'), JSON.stringify(stopDoc, null, 2) + '\n', { flag: 'wx', mode: 0o600 }).catch(error => {
          if (error.code !== 'EEXIST') throw error;
        });
      }
      const endedAt = new Date().toISOString();
      const elapsedS = Number(((Date.now() - startedMs) / 1000).toFixed(3));
      await appendFile(stageLogPath, JSON.stringify({
        stage: activeStage,
        stage_run: stageRunName,
        resumed: resumeThisStage,
        started_at: startedAt,
        ended_at: endedAt,
        elapsed_s: elapsedS,
        before_stage: activeStage,
        after_stage: afterStatus?.active_stage ?? activeStage,
        before_state_ref: status?.state_ref ?? null,
        after_state_ref: afterStatus?.state_ref ?? null,
        ...metrics,
        rolled_back: transitionState.rolledBack,
        published: Boolean(submitted),
      }) + '\n', { mode: 0o600 });

      if (submitted || afterStatus?.active_stage === 'published') break;
      if (afterStatus?.active_stage === activeStage) {
        throw new Error(`Stage "${activeStage}" (${stageRunName}) ended without advancing or rolling back.`);
      }
    }

    if (!submitted) throw new Error('Cloud author stopped without a validated submission.');
    console.log(JSON.stringify(submitted));
  }
} finally {
  await closeRemote();
}
