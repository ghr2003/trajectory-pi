import { setTimeout } from 'node:timers/promises';
import { transientTransportFailure } from './domain.mjs';

const reconnectPrompt =
  'Continue this same formal run after the temporary provider interruption. Read saved job status and the current decision snapshot before taking action. Preserve the existing job identity, accepted work, and consumed budget.';

function transientProviderFailure(error) {
  if (transientTransportFailure(error)) return true;
  return (
    /^(fetch failed|terminated|socket hang up|connection reset|connection timed out)$/i.test(error?.message ?? '') ||
    ['ECONNRESET', 'UND_ERR_SOCKET', 'ETIMEDOUT', 'EAI_AGAIN'].includes(error?.code ?? error?.cause?.code)
  );
}

export async function promptWithReconnect(session, prompt, options, config, watchdog, pause = setTimeout) {
  let retry = 0;
  for (;;) {
    if (watchdog?.error) throw watchdog.error;
    let failure;
    try {
      await session.prompt(retry ? reconnectPrompt : prompt, retry ? {} : options);
    } catch (error) {
      failure = error;
    }
    if (watchdog?.error) throw watchdog.error;
    const last = session.messages.filter(message => message.role === 'assistant').at(-1);
    if (!failure && ['error', 'aborted'].includes(last?.stopReason)) {
      failure = new Error(last.errorMessage ?? last.stopReason);
    }
    if (!failure) return;
    if (last?.stopReason === 'aborted' || !transientProviderFailure(failure)) throw failure;
    retry++;
    process.stderr.write(`[controller_reconnect] attempt ${retry}: ${failure.message}\n`);
    await pause(Math.min(30000, config.domain.pollIntervalMs * 2 ** Math.min(retry - 1, 5)));
  }
}
