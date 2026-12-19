/** Deterministic bounded retry for transient Pass 1 provider/SSE transport failures. */
import { clearTimeout as clearTimer, setTimeout as setTimer } from 'node:timers';
import { setTimeout as sleep } from 'node:timers/promises';

export const PASS1_TRANSIENT_RETRY_DELAYS_MS = Object.freeze([5000, 15000, 30000]);
export const PASS1_STALL_TIMEOUT_MS = 240_000;

const NON_RETRYABLE_PATTERNS = [
  /insufficient_quota/i,
  /quota\s+exceeded/i,
  /out\s+of\s+budget/i,
  /billing/i,
  /GoUsageLimitError/i,
  /FreeUsageLimitError/i,
  /Monthly\s+usage\s+limit\s+reached/i,
  /subscription_sharing_usage_limit_exceeded/i,
  /invalid[_\s-]?api[_\s-]?key/i,
  /authentication/i,
  /unauthorized/i,
  /forbidden/i,
  /context[_\s-]?length[_\s-]?exceeded/i,
  /hard\s+turn\s+budget/i,
  /\b(400|401|403|404|422)\b/,
];

// Strip numeric HTTP/2 stream identifiers (e.g. "stream ID 401", "last_stream_id=401",
// "LastStreamID=403", "stream 401", "streamId=401") before checking HTTP 4xx status codes,
// while leaving real HTTP status codes (e.g. "HTTP/2 401 Unauthorized", "SSE stream: 401",
// "upstream 403", or a 4xx status appearing alongside a stream ID) intact.
const HTTP2_STREAM_ID_PATTERN =
  /\b(?:(?:(?:last|max|next|peer|highest)[\s_-]*)?stream[\s_-]*id(?:\s*[:=#]\s*|\s+#?)|stream(?:\s*[=#([]\s*|\s+#?))\d+\b/gi;

const TRANSIENT_ERROR_CODES = new Set([
  'ECONNRESET',
  'ETIMEDOUT',
  'EPIPE',
  'ECONNREFUSED',
  'EAI_AGAIN',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ENETUNREACH',
  'UND_ERR_HEADERS_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_SOCKET',
  'ERR_HTTP2_STREAM_CANCEL',
  'ERR_HTTP2_STREAM_ERROR',
  'ERR_HTTP2_SESSION_ERROR',
  'ERR_HTTP2_GOAWAY_SESSION',
  'ERR_HTTP2_ERROR',
  'ERR_STREAM_PREMATURE_CLOSE',
]);

const TRANSIENT_MESSAGE_PATTERNS = [
  /sse\s+response\s+headers\s+timed?\s+out/i,
  /headers?\s+timeout/i,
  /body\s+timeout/i,
  /\btimed?\s+out\b/i,
  /\btimeout\b/i,
  /\beconnreset\b/i,
  /\bepipe\b/i,
  /broken\s+pipe/i,
  /connection\s+reset/i,
  /reset\s+before\s+headers/i,
  /socket\s+hang\s+up/i,
  /socket\s+connection\s+was\s+closed/i,
  /other\s+side\s+closed/i,
  /premature\s+close/i,
  /stream\s+ended\s+before/i,
  /ended\s+without/i,
  /fetch\s+failed/i,
  /network[\s_-]?error/i,
  /connection[\s_-]?(error|lost|refused)/i,
  /upstream[\s_-]?connect/i,
  /pending\s+stream\s+has\s+been\s+canceled/i,
  /http2\s+request\s+did\s+not\s+get\s+a\s+response/i,
  /\b(?:nghttp2_)?protocol_error\b/i,
  /\bnghttp2_(?:protocol_error|internal_error|flow_control_error|settings_timeout|stream_closed|frame_size_error|refused_stream|cancel|connect_error|enhance_your_calm)\b/i,
  /\b(?:http\/?2|h2)\b[^.\n]*(?:protocol[_\s-]?error|stream[_\s-]?error|stream[_\s-]?reset|rst_stream|goaway|internal[_\s-]?error|refused[_\s-]?stream|closed|reset|disconnect)/i,
  /\bstream\s+error:\s*stream\s+id\s+\d+/i,
  /\b(?:rst_stream|refused_stream|enhance_your_calm|goaway|err_http2_(?:stream|session|goaway|error)_?[a-z_]*)\b/i,
  /websocket[\s_-]?(closed|error)/i,
  /\b(429|500|502|503|504|520|522|524)\b/,
  /rate[\s_-]?limit/i,
  /too\s+many\s+requests/i,
  /overloaded/i,
  /server[\s_-]?busy/i,
  /service(?:\s+is)?(?:\s+temporarily)?\s+unavailable/i,
  /bad\s+gateway/i,
  /gateway\s+timeout/i,
  /unable\s+to\s+forward\s+upstream/i,
  /backend\s+error:\s*(?:stream\s+error|connection\s+reset|broken\s+pipe|eof)\b/i,
  /\beof\s*\(tunnel\b/i,
  /provider\s+returned(?:\s+an)?\s+error/i,
  /please\s+retry\s+your\s+request/i,
  /try\s+your\s+request\s+again/i,
  /you\s+can\s+retry\s+your\s+request/i,
  /^terminated$/i,
];

function collectErrorText(error) {
  const parts = [];
  const seen = new Set();
  const queue = [error];
  while (queue.length > 0 && seen.size < 24 && parts.length < 16) {
    const cur = queue.shift();
    if (!cur || seen.has(cur)) continue;
    if (typeof cur === 'string') {
      seen.add(cur);
      parts.push(cur);
      continue;
    }
    if (typeof cur !== 'object') continue;
    seen.add(cur);
    if (typeof cur.message === 'string' && cur.message) parts.push(cur.message);
    if (typeof cur.code === 'string' && cur.code) parts.push(cur.code);
    if (typeof cur.type === 'string' && cur.type) parts.push(cur.type);
    for (const nextKey of ['cause', 'error', 'response']) {
      const next = cur[nextKey];
      if (next && !seen.has(next)) queue.push(next);
    }
  }
  return parts.join(' | ');
}

function collectErrorCodes(error) {
  const codes = [];
  const seen = new Set();
  const queue = [error];
  while (queue.length > 0 && seen.size < 24 && codes.length < 12) {
    const cur = queue.shift();
    if (!cur || typeof cur !== 'object' || seen.has(cur)) continue;
    seen.add(cur);
    if (typeof cur.code === 'string' && cur.code) codes.push(cur.code);
    for (const nextKey of ['cause', 'error', 'response']) {
      const next = cur[nextKey];
      if (next && typeof next === 'object' && !seen.has(next)) queue.push(next);
    }
  }
  return codes;
}

const TRANSIENT_HTTP_STATUSES = new Set([408, 429, 500, 502, 503, 504, 520, 522, 524]);

function isNonRetryableHttpStatus(status) {
  return status >= 400 && status < 500 && status !== 408 && status !== 429;
}

function parseHttpStatusValue(value) {
  let num = NaN;
  if (typeof value === 'number') {
    num = value;
  } else if (typeof value === 'string' && /^\d{3}$/.test(value.trim())) {
    num = Number(value.trim());
  }
  return Number.isInteger(num) && num >= 100 && num <= 599 ? num : null;
}

/** Collect finite integer HTTP status codes across error / cause / response chains (with cycle guard). */
export function collectHttpStatuses(error) {
  const statuses = [];
  if (!error || typeof error !== 'object') return statuses;
  const seen = new Set();
  const queue = [error];
  let visited = 0;
  while (queue.length > 0 && visited < 24) {
    const cur = queue.shift();
    if (!cur || typeof cur !== 'object' || seen.has(cur)) continue;
    seen.add(cur);
    visited += 1;
    for (const key of ['status', 'statusCode', 'httpStatus', 'httpStatusCode']) {
      const parsed = parseHttpStatusValue(cur[key]);
      if (parsed !== null) statuses.push(parsed);
    }
    for (const nextKey of ['response', 'cause', 'error']) {
      const next = cur[nextKey];
      if (next && typeof next === 'object' && !seen.has(next)) {
        queue.push(next);
      }
    }
  }
  return statuses;
}

/** Classify transient upstream/network transport failures eligible for bounded retry. */
export function isTransientTransportError(error) {
  if (!error) return false;
  const statuses = collectHttpStatuses(error);
  if (statuses.some(isNonRetryableHttpStatus)) {
    return false;
  }
  const text = collectErrorText(error);
  const nonRetryableText = text.replace(HTTP2_STREAM_ID_PATTERN, '<http2_stream_id>');
  if (NON_RETRYABLE_PATTERNS.some(pattern => pattern.test(nonRetryableText))) {
    return false;
  }
  if (statuses.some(status => TRANSIENT_HTTP_STATUSES.has(status))) {
    return true;
  }
  if (collectErrorCodes(error).some(code => TRANSIENT_ERROR_CODES.has(code))) {
    return true;
  }
  return TRANSIENT_MESSAGE_PATTERNS.some(pattern => pattern.test(text));
}

function defaultRetryPrompt(stageName) {
  if (stageName) {
    return `Continue Stage "${stageName}" after the temporary network interruption. Resume directly from the current tool history and state_ref without repeating already completed work.`;
  }
  return 'Continue this same source-video assignment after the temporary network interruption without repeating already completed work.';
}

function waitBounded(promise, ms) {
  let timer = null;
  const timeout = new Promise(resolve => {
    timer = setTimer(resolve, ms);
    if (typeof timer?.unref === 'function') timer.unref();
  });
  return Promise.race([promise.catch(() => {}), timeout]).finally(() => {
    if (timer !== null) clearTimer(timer);
  });
}

/**
 * Run `session.prompt(...)` with bounded exponential backoff on transient transport errors
 * and a per-turn inactivity stall watchdog (paused during active tool execution).
 * Never retries turn-budget aborts, explicit aborts, validation/config errors, or quota errors.
 */
export async function promptPass1WithRetry(session, promptText, {
  stageName = null,
  retryPrompt = defaultRetryPrompt(stageName),
  delaysMs = PASS1_TRANSIENT_RETRY_DELAYS_MS,
  stallTimeoutMs = PASS1_STALL_TIMEOUT_MS,
  isAborted = null,
  onRetry = null,
  pause = sleep,
} = {}) {
  let attempt = 0;
  for (;;) {
    const prevCount = Array.isArray(session.messages) ? session.messages.length : 0;
    const hasPriorUser = Array.isArray(session.messages) && session.messages.some(m => m?.role === 'user');
    const textToSend = (attempt === 0 || !hasPriorUser) ? promptText : retryPrompt;

    const watchdogEnabled = Number.isFinite(stallTimeoutMs) && stallTimeoutMs > 0;
    let stallTimer = null;
    let abortGraceTimer = null;
    let activeTools = 0;
    let stalled = false;
    let settledStallReject = false;
    let abortPromise = null;
    let unsub = null;
    let rejectStall = null;

    const stallPromise = new Promise((_, reject) => {
      rejectStall = reject;
    });
    stallPromise.catch(() => {});

    const clearWatchdog = () => {
      if (stallTimer !== null) {
        clearTimer(stallTimer);
        stallTimer = null;
      }
    };
    const clearAbortGrace = () => {
      if (abortGraceTimer !== null) {
        clearTimer(abortGraceTimer);
        abortGraceTimer = null;
      }
    };

    const triggerStall = () => {
      stallTimer = null;
      if (activeTools > 0 || stalled) return;
      stalled = true;
      const err = new Error('Provider stream stalled without activity (timeout)');
      const completeStall = () => {
        if (settledStallReject) return;
        settledStallReject = true;
        clearAbortGrace();
        rejectStall?.(err);
      };
      if (typeof session.abort === 'function') {
        try {
          abortPromise = Promise.resolve(session.abort());
          abortGraceTimer = setTimer(completeStall, Math.min(5000, Math.max(50, stallTimeoutMs)));
          if (typeof abortGraceTimer?.unref === 'function') abortGraceTimer.unref();
          abortPromise.then(completeStall, completeStall);
        } catch {
          completeStall();
        }
      } else {
        completeStall();
      }
    };

    const armWatchdog = () => {
      clearWatchdog();
      if (!watchdogEnabled || activeTools > 0 || stalled) return;
      stallTimer = setTimer(triggerStall, stallTimeoutMs);
      if (typeof stallTimer?.unref === 'function') stallTimer.unref();
    };

    if (watchdogEnabled && typeof session.subscribe === 'function') {
      unsub = session.subscribe(event => {
        if (!event || typeof event !== 'object') return;
        if (event.type === 'tool_execution_start') {
          activeTools += 1;
          clearWatchdog();
          return;
        }
        if (event.type === 'tool_execution_end') {
          activeTools = Math.max(0, activeTools - 1);
          if (activeTools === 0) armWatchdog();
          return;
        }
        if (event.type === 'agent_end') {
          clearWatchdog();
          return;
        }
        if (activeTools === 0) {
          armWatchdog();
        }
      });
    }

    let failure = null;
    try {
      armWatchdog();
      const promptRun = Promise.resolve().then(() => session.prompt(textToSend));
      promptRun.catch(() => {});
      await Promise.race([promptRun, stallPromise]);
    } catch (error) {
      failure = error;
    } finally {
      clearWatchdog();
      clearAbortGrace();
      if (typeof unsub === 'function') {
        try { unsub(); } catch {}
      }
      if (stalled && abortPromise) {
        await waitBounded(abortPromise, Math.min(5000, Math.max(50, stallTimeoutMs)));
      }
    }

    if (typeof isAborted === 'function' && isAborted()) {
      return { retries: attempt };
    }

    const messages = Array.isArray(session.messages) ? session.messages : [];
    const newAssistants = messages.slice(prevCount).filter(m => m?.role === 'assistant');
    const last = newAssistants.at(-1) ?? messages.filter(m => m?.role === 'assistant').at(-1);

    if (stalled) {
      failure = new Error('Provider stream stalled without activity (timeout)');
    } else {
      if (!failure && last?.stopReason === 'aborted') {
        throw new Error(last.errorMessage ?? 'aborted');
      }
      if (!failure && last?.stopReason === 'error') {
        failure = new Error(last.errorMessage ?? 'error');
      }
    }
    if (!failure) {
      return { retries: attempt };
    }
    if ((!stalled && last?.stopReason === 'aborted') || !isTransientTransportError(failure) || attempt >= delaysMs.length) {
      throw failure;
    }

    const delayMs = delaysMs[attempt];
    attempt += 1;
    if (typeof onRetry === 'function') {
      onRetry({ attempt, maxRetries: delaysMs.length, delayMs, error: failure, stageName });
    }
    await pause(delayMs);
  }
}
