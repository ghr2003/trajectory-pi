/**
 * Optional read-only opening workbench summary + reusable short-window baseline_eval injection.
 *
 * Uses ``maxWaitMs`` when ``run_baseline_eval=true`` (cold-start MuJoCo + Pass 1 + baseline eval)
 * and ``requestTimeoutMs`` on read-only relay/resume hops so cold starts never hit short timeouts
 * and relays never trigger blind recomputation.
 */
import { invokeInternalRepairRead } from './domain.mjs';

const SUMMARY_MARKER = 'Opening Workbench Summary (';

export async function maybeInjectOpeningSummary(
  config,
  configPath,
  prompt,
  { resume = false, relay = false, hasCliImages = false, invoke = invokeInternalRepairRead, stderr = process.stderr } = {},
) {
  if (config?.opening_summary === false || config?.repair?.opening_summary === false) {
    return { prompt, injected: false, runBaselineEval: false, overviewImage: null, skippedReason: 'disabled' };
  }
  if (typeof prompt === 'string' && prompt.includes(SUMMARY_MARKER)) {
    return { prompt, injected: false, runBaselineEval: false, overviewImage: null, skippedReason: 'already_present' };
  }
  const isRestoredOrRelay =
    Boolean(resume) ||
    Boolean(relay) ||
    config?.restore_from_head === true ||
    String(config?.restore_episode_id ?? '').trim().length > 0;
  const shouldRunBaseline =
    (config?.opening_baseline_eval === true || config?.repair?.opening_baseline_eval === true) &&
    !isRestoredOrRelay;
  const shouldIncludeOverview =
    !isRestoredOrRelay &&
    !hasCliImages &&
    config?.opening_overview_image !== false &&
    config?.repair?.opening_overview_image !== false;
  const timeoutMs = shouldRunBaseline
    ? (Number.isFinite(config?.domain?.maxWaitMs) && config.domain.maxWaitMs > 0
      ? config.domain.maxWaitMs
      : config?.domain?.requestTimeoutMs)
    : config?.domain?.requestTimeoutMs;

  try {
    const rpcOpts = { callId: `opening-summary:${Date.now()}` };
    if (Number.isFinite(timeoutMs) && timeoutMs > 0) rpcOpts.timeoutMs = timeoutMs;
    const osEnv = await invoke(
      config,
      configPath,
      {
        view: 'opening_summary',
        run_baseline_eval: shouldRunBaseline,
        include_overview_image: shouldIncludeOverview,
      },
      rpcOpts,
    );
    const rawOs = osEnv?.content?.[0]?.text;
    if (!osEnv?.isError && rawOs) {
      const osDoc = JSON.parse(rawOs);
      const checkupLines = Array.isArray(osDoc.opening_checkup_lines)
        ? osDoc.opening_checkup_lines.filter(ln => typeof ln === 'string' && ln.trim().length > 0)
        : [];
      const compactOs = {
        head_revision: osDoc.head_revision,
        task_clock: osDoc.task_clock,
        objects: osDoc.objects,
        hand_chains: osDoc.hand_chains,
        command_shapes: osDoc.command_shapes,
        physics_card: osDoc.physics_card,
        ...(osDoc.source_trust && typeof osDoc.source_trust === 'object' && Object.keys(osDoc.source_trust).length > 0
          ? { source_trust: osDoc.source_trust }
          : {}),
        ...(osDoc.acceptance_contract && Object.keys(osDoc.acceptance_contract).length > 0
          ? { acceptance_contract: osDoc.acceptance_contract }
          : {}),
        ...(osDoc.evidence_preflight && Object.keys(osDoc.evidence_preflight).length > 0
          ? { evidence_preflight: osDoc.evidence_preflight }
          : {}),
        ...(checkupLines.length > 0 ? { opening_checkup_lines: checkupLines } : {}),
        phases: osDoc.phases,
        ...(osDoc.total_phases !== undefined ? { total_phases: osDoc.total_phases } : {}),
        ...(osDoc.phases_truncated === true ? { phases_truncated: true } : {}),
        ...(osDoc.baseline_eval ? { baseline_eval: osDoc.baseline_eval } : {}),
        ...(osDoc.baseline_skipped_reason ? { baseline_skipped_reason: osDoc.baseline_skipped_reason } : {}),
      };
      let overviewImage = null;
      if (shouldIncludeOverview) {
        const rawOv = osEnv?.details?.opening_overview_image;
        if (
          rawOv &&
          typeof rawOv === 'object' &&
          rawOv.role === 'overview_only' &&
          typeof rawOv.base64_data === 'string' &&
          rawOv.base64_data.trim().length > 0 &&
          typeof rawOv.mime_type === 'string' &&
          rawOv.mime_type.trim().length > 0
        ) {
          overviewImage = {
            role: rawOv.role,
            banner: typeof rawOv.banner === 'string' ? rawOv.banner : '',
            mime_type: rawOv.mime_type,
            base64_data: rawOv.base64_data,
            path: typeof rawOv.path === 'string' ? rawOv.path : null,
            size_wh: Array.isArray(rawOv.size_wh) ? rawOv.size_wh : null,
            times_s: Array.isArray(rawOv.times_s) ? rawOv.times_s : null,
          };
        }
      }
      const checkupBlock = checkupLines.length > 0 ? `${checkupLines.join('\n')}\n` : '';
      const nextPrompt = `${String(prompt).trimEnd()}\n\n${SUMMARY_MARKER}read-only; baseline_eval is reusable via ctx.load_batch when present):\n${checkupBlock}${JSON.stringify(compactOs)}\n`;
      return {
        prompt: nextPrompt,
        injected: true,
        runBaselineEval: shouldRunBaseline,
        summary: compactOs,
        overviewImage,
        skippedReason: null,
      };
    }
    return {
      prompt,
      injected: false,
      runBaselineEval: shouldRunBaseline,
      overviewImage: null,
      skippedReason: 'empty_or_error_envelope',
    };
  } catch (err) {
    stderr?.write?.(`[opening_summary] skipped (${err?.message || err})\n`);
    return {
      prompt,
      injected: false,
      runBaselineEval: shouldRunBaseline,
      overviewImage: null,
      skippedReason: String(err?.message || err),
    };
  }
}
