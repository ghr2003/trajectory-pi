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
  { resume = false, invoke = invokeInternalRepairRead, stderr = process.stderr } = {},
) {
  if (!(config?.opening_baseline_eval === true || config?.repair?.opening_baseline_eval === true)) {
    return { prompt, injected: false, runBaselineEval: false, skippedReason: null };
  }
  if (typeof prompt === 'string' && prompt.includes(SUMMARY_MARKER)) {
    return { prompt, injected: false, runBaselineEval: false, skippedReason: 'already_present' };
  }
  const shouldRunBaseline = config.restore_from_head !== true && !resume;
  const timeoutMs = shouldRunBaseline
    ? (Number.isFinite(config.domain?.maxWaitMs) && config.domain.maxWaitMs > 0
      ? config.domain.maxWaitMs
      : config.domain?.requestTimeoutMs)
    : config.domain?.requestTimeoutMs;

  try {
    const rpcOpts = { callId: `opening-summary:${Date.now()}` };
    if (Number.isFinite(timeoutMs) && timeoutMs > 0) rpcOpts.timeoutMs = timeoutMs;
    const osEnv = await invoke(
      config,
      configPath,
      { view: 'opening_summary', run_baseline_eval: shouldRunBaseline },
      rpcOpts,
    );
    const rawOs = osEnv?.content?.[0]?.text;
    if (!osEnv?.isError && rawOs) {
      const osDoc = JSON.parse(rawOs);
      const compactOs = {
        head_revision: osDoc.head_revision,
        task_clock: osDoc.task_clock,
        objects: osDoc.objects,
        hand_chains: osDoc.hand_chains,
        command_shapes: osDoc.command_shapes,
        physics_card: osDoc.physics_card,
        ...(osDoc.acceptance_contract && Object.keys(osDoc.acceptance_contract).length > 0
          ? { acceptance_contract: osDoc.acceptance_contract }
          : {}),
        phases: osDoc.phases,
        ...(osDoc.total_phases !== undefined ? { total_phases: osDoc.total_phases } : {}),
        ...(osDoc.phases_truncated === true ? { phases_truncated: true } : {}),
        ...(osDoc.baseline_eval ? { baseline_eval: osDoc.baseline_eval } : {}),
        ...(osDoc.baseline_skipped_reason ? { baseline_skipped_reason: osDoc.baseline_skipped_reason } : {}),
      };
      const nextPrompt = `${String(prompt).trimEnd()}\n\n${SUMMARY_MARKER}read-only; baseline_eval is reusable via ctx.load_batch when present):\n${JSON.stringify(compactOs)}\n`;
      return { prompt: nextPrompt, injected: true, runBaselineEval: shouldRunBaseline, summary: compactOs, skippedReason: null };
    }
    return { prompt, injected: false, runBaselineEval: shouldRunBaseline, skippedReason: 'empty_or_error_envelope' };
  } catch (err) {
    stderr?.write?.(`[opening_summary] skipped (${err?.message || err})\n`);
    return { prompt, injected: false, runBaselineEval: shouldRunBaseline, skippedReason: String(err?.message || err) };
  }
}
