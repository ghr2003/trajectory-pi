/** Fixed domain transport for the 4-tool harness RPC server. Never calls a model. */
import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, posix as posixPath, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { redactSecretText } from './provider_auth.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const quote = value => "'" + String(value).replaceAll("'", "'\\''") + "'";

export function resolveUsageLogPath(config, configPath) {
  return resolve(dirname(configPath), config?.root ?? config?.run_root ?? '.', 'usage.jsonl');
}

export function canonical(value) {
  if (value === null) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new RangeError('Nonfinite canonical number');
    return Object.is(value, -0) ? '0' : String(value);
  }
  if (typeof value === 'string') return JSON.stringify(value);
  if (Array.isArray(value)) return '[' + value.map(item => canonical(item)).join(',') + ']';
  if (typeof value === 'object') {
    const keys = Object.keys(value).filter(key => value[key] !== undefined).sort();
    return '{' + keys.map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}';
  }
  throw new TypeError('Unsupported canonical value: ' + typeof value);
}

export const digest = value => createHash('sha256').update(canonical(value)).digest('hex');

const transports = new Map();

export class DomainRequestTimeout extends Error {
  constructor() {
    super('transport_unknown: daemon request exceeded its response timeout');
  }
}

function resolveRpcModule(config) {
  return config?.rpc_module || 'harness.rpc_server';
}

function resolveRemoteRpcModule(remote, config) {
  return remote?.rpc_module || config?.rpc_module || 'harness.rpc_server';
}

const SSH_TRANSIENT_STDERR_RE =
  /\b(?:connection\s+(?:closed|reset|refused|timed\s*out)|broken\s+pipe|operation\s+timed\s*out|temporary\s+failure\s+in\s+name\s+resolution|could\s+not\s+resolve\s+hostname|(?:kex|ssh)_exchange_identification|no\s+route\s+to\s+host|network\s+is\s+unreachable|client_loop:\s*send\s+disconnect|ssh:\s*connect\s+to\s+host)/i;

const SSH_BENIGN_WARNING_LINE_RE =
  /^(?:Warning:\s+(?:Identity file|Permanently added)\b.*|Failed to add the host to the list of known hosts\b.*)$/gim;

const TRANSIENT_RUNTIME_HINT_RE =
  /\b(?:temporar(?:y|ily)|timed?\s*out|connection\s+(?:reset|refused|closed|aborted)|broken\s+pipe|try\s+again|resource\s+temporarily\s+unavailable)\b/i;

const DETERMINISTIC_STARTUP_STDERR_RE = new RegExp(
  '(?:' +
    '(?:^|\\n)\\s*(?:[A-Za-z_][\\w.]*\\.)?(?:' +
      'FileNotFoundError|ModuleNotFoundError|ImportError|SyntaxError|IndentationError|' +
      'NameError|TypeError|ValueError|KeyError|PermissionError|IsADirectoryError|' +
      'NotADirectoryError|JSONDecodeError|AttributeError|AssertionError|' +
      'UnicodeDecodeError|ProtocolError|OperationalError|DatabaseError|IntegrityError' +
    ')\\s*:' +
    '|\\bNo module named\\b' +
    "|can't open file\\b" +
    '|\\b(?:unrecognized arguments|the following arguments are required)\\b' +
    '|(?:^|\\n)\\s*(?:env|sh|bash|zsh|dash|python(?:\\d+(?:\\.\\d+)*)?):[^\\n]*No such file or directory' +
  ')',
  'i'
);

const DETERMINISTIC_RUNTIME_OS_ERR_RE = /(?:^|\n)\s*(?:[A-Za-z_][\w.]*\.)?(?:RuntimeError|OSError)\s*:/;

const DEFAULT_SUBPROCESS_KILL_GRACE_MS = 1500;
const STDIN_EPIPE_CODES = new Set(['EPIPE', 'ERR_STREAM_DESTROYED', 'ECONNRESET']);

/**
 * Classify daemon process exit before/after receiving any valid JSON-RPC response.
 * Genuine network/SSH drops and mid-session exits stay `transport_unknown:` (retryable);
 * deterministic pre-response startup/config/import failures become `fatal_daemon_startup:` (fail-fast).
 */
export function classifyDaemonCloseError(code, signalCode, stderr, receivedResponse = false) {
  const errText = String(stderr ?? '');
  const isPostResponse = Boolean(receivedResponse);
  const isSignalOrCleanOrSshTransportExit =
    Boolean(signalCode) || code === null || code === undefined || code === 0 || code === 255;
  if (isPostResponse || isSignalOrCleanOrSshTransportExit || SSH_TRANSIENT_STDERR_RE.test(errText)) {
    return new Error(`transport_unknown: daemon exited ${code}; ${errText}`);
  }
  const cleanedStderr = errText.replace(SSH_BENIGN_WARNING_LINE_RE, '');
  const isDeterministicRuntimeOrOsErr =
    DETERMINISTIC_RUNTIME_OS_ERR_RE.test(cleanedStderr) && !TRANSIENT_RUNTIME_HINT_RE.test(cleanedStderr);
  if (code === 126 || code === 127 || DETERMINISTIC_STARTUP_STDERR_RE.test(cleanedStderr) || isDeterministicRuntimeOrOsErr) {
    return new Error(`fatal_daemon_startup: daemon exited ${code}; ${errText}`);
  }
  return new Error(`transport_unknown: daemon exited ${code}; ${errText}`);
}

function classifyDaemonSpawnError(error) {
  if (error?.code === 'ENOENT' || error?.code === 'EACCES') {
    return new Error(`fatal_daemon_startup: daemon launch failed (${error.code}): ${error.message}`, { cause: error });
  }
  return new Error(`transport_unknown: daemon launch or connection failed: ${error.message}`, { cause: error });
}

function connectDomain(config, configPath) {
  const key = resolve(configPath);
  if (transports.has(key)) return transports.get(key);
  let command = config.repair?.worker_python ?? config.python ?? 'python3';
  if (command.includes('/')) command = resolve(dirname(configPath), command);
  const rpcModule = resolveRpcModule(config);
  const pythonPathRoot = root;
  let args = ['-B', '-m', rpcModule, '--config', configPath];
  const env = { ...process.env, PYTHONPATH: [pythonPathRoot, process.env.PYTHONPATH].filter(Boolean).join(':') };
  if (config.ssh) {
    const remote = config.ssh;
    if (!remote.host || remote.host.startsWith('-') || !remote.source_root || !remote.python || !remote.config) {
      throw new Error('Incomplete trusted SSH configuration');
    }
    command = 'ssh';
    const remoteRpc = resolveRemoteRpcModule(remote, config);
    const argv = [
      'env',
      'MUJOCO_GL=egl',
      'PYOPENGL_PLATFORM=egl',
      `PYTHONPATH=${remote.source_root}`,
      remote.worker_python ?? remote.python,
      '-B',
      '-m',
      remoteRpc,
      '--config',
      remote.config,
    ];
    args = [
      '-T',
      '-o',
      'BatchMode=yes',
      '-o',
      'StrictHostKeyChecking=yes',
      '-o',
      'ConnectTimeout=15',
      '-o',
      'ServerAliveInterval=15',
      '-o',
      'ServerAliveCountMax=3',
      '--',
      remote.host,
      argv.map(quote).join(' '),
    ];
  }
  const child = spawn(command, args, { env, stdio: ['pipe', 'pipe', 'pipe'] });
  const state = {
    child,
    pending: new Map(),
    counter: 0,
    buffer: '',
    stderr: '',
    closed: false,
    receivedResponse: false,
    stdinError: null,
    stdinCloseTimer: null,
  };
  const close = (error, { terminate = false } = {}) => {
    state.closed = true;
    if (state.stdinCloseTimer) {
      clearTimeout(state.stdinCloseTimer);
      state.stdinCloseTimer = null;
    }
    if (transports.get(key) === state) transports.delete(key);
    for (const item of state.pending.values()) {
      clearTimeout(item.timer);
      item.cleanup();
      item.reject(error);
    }
    state.pending.clear();
    if (terminate && child.exitCode === null && child.signalCode === null) {
      try { child.stdin.end(); } catch {}
      try { child.kill('SIGTERM'); } catch {}
    }
  };
  child.stdout.setEncoding('utf8').on('data', chunk => {
    state.buffer += chunk;
    let end;
    while ((end = state.buffer.indexOf('\n')) >= 0) {
      const line = state.buffer.slice(0, end);
      state.buffer = state.buffer.slice(end + 1);
      let message;
      try {
        message = JSON.parse(line);
      } catch (error) {
        close(new Error('Invalid daemon RPC: ' + error.message), { terminate: true });
        return;
      }
      state.receivedResponse = true;
      const item = state.pending.get(message.id);
      if (!item) continue; // A timed-out call remains durably queryable by call_id.
      state.pending.delete(message.id);
      clearTimeout(item.timer);
      item.cleanup();
      if (message.error) item.reject(new Error(JSON.stringify(message.error)));
      else item.accept(message.result);
    }
  });
  child.stderr.setEncoding('utf8').on('data', chunk => {
    state.stderr = (state.stderr + chunk).slice(-16000);
  });
  child.on('error', error =>
    close(classifyDaemonSpawnError(error), {
      terminate: true,
    })
  );
  child.on('close', (code, signalCode) =>
    close(classifyDaemonCloseError(code, signalCode, state.stderr, state.receivedResponse))
  );
  child.stdin.on('error', error => {
    if (state.closed) return;
    if (STDIN_EPIPE_CODES.has(error?.code)) {
      // Do not pre-empt `child.on('close')` with `transport_unknown` on EPIPE when a daemon
      // crashes during startup (e.g., large request payload); evict from transport pool and wait
      // up to DEFAULT_SUBPROCESS_KILL_GRACE_MS for `close` to deliver full stderr + exit code.
      state.stdinError = error;
      if (transports.get(key) === state) transports.delete(key);
      if (!state.stdinCloseTimer) {
        state.stdinCloseTimer = setTimeout(() => {
          state.stdinCloseTimer = null;
          if (!state.closed) {
            close(new Error(`transport_unknown: daemon stdin failed: ${error.message}`, { cause: error }), {
              terminate: true,
            });
          }
        }, DEFAULT_SUBPROCESS_KILL_GRACE_MS);
        state.stdinCloseTimer.unref?.();
      }
      return;
    }
    close(new Error(`transport_unknown: daemon stdin failed: ${error.message}`, { cause: error }), { terminate: true });
  });
  transports.set(key, state);
  return state;
}

export async function invokeDomain(config, configPath, request, mode = false, options = {}) {
  for (const key of ['requestTimeoutMs', 'maxWaitMs', 'pollIntervalMs']) {
    if (!Number.isFinite(config.domain?.[key]) || config.domain[key] <= 0) {
      throw new Error('Externally configured domain.' + key + ' is required');
    }
  }
  if (options.signal?.aborted) throw new Error('transport_wait_aborted');
  const state = connectDomain(config, configPath);
  const id = ++state.counter;
  const began = performance.now();
  const method =
    mode === true
      ? 'catalog'
      : mode === 'release'
        ? 'release'
        : mode === 'budget'
          ? 'budget'
          : mode === 'job'
            ? 'trajectory_job'
            : mode === 'internal_repair_read'
              ? 'internal_repair_read'
              : 'call';
  const result = await new Promise((accept, reject) => {
    const abort = () => {
      const item = state.pending.get(id);
      if (!item) return;
      state.pending.delete(id);
      clearTimeout(item.timer);
      reject(new Error('transport_wait_aborted: daemon job continues; retain call_id'));
    };
    const timer = setTimeout(() => {
      state.pending.delete(id);
      options.signal?.removeEventListener('abort', abort);
      reject(new DomainRequestTimeout());
    }, options.timeoutMs ?? config.domain.requestTimeoutMs);
    state.pending.set(id, { accept, reject, timer, cleanup: () => options.signal?.removeEventListener('abort', abort) });
    options.signal?.addEventListener('abort', abort, { once: true });
    state.child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params: request ?? {} }) + '\n');
    if (options.signal?.aborted) abort();
  });
  if (method === 'catalog') Object.defineProperty(result, 'catalogDigest', { value: digest(result), enumerable: false });
  else if (result && typeof result === 'object') {
    result.transport_measurements = {
      ...(result.transport_measurements ?? {}),
      tool_total_ms: performance.now() - began,
      transport_mode: config.ssh ? 'persistent_ssh' : 'persistent_pipe',
    };
  }
  return result;
}

async function shutdownTransport(key, state, { graceMs = 3000, killMs = DEFAULT_SUBPROCESS_KILL_GRACE_MS } = {}) {
  if (transports.get(key) === state) transports.delete(key);
  const { child } = state;
  if (state.closed || child.exitCode !== null || child.signalCode !== null) return;
  await new Promise(resolveClose => {
    let settled = false;
    let termTimer = null;
    let killTimer = null;
    const finish = () => {
      if (settled) return;
      settled = true;
      if (termTimer) clearTimeout(termTimer);
      if (killTimer) clearTimeout(killTimer);
      child.removeListener('close', finish);
      child.removeListener('exit', finish);
      child.removeListener('error', finish);
      resolveClose();
    };
    child.once('close', finish);
    child.once('exit', finish);
    child.once('error', finish);
    termTimer = setTimeout(() => {
      if (child.exitCode === null && child.signalCode === null) {
        try { child.kill('SIGTERM'); } catch {}
      }
      killTimer = setTimeout(() => {
        if (child.exitCode === null && child.signalCode === null) {
          try { child.kill('SIGKILL'); } catch {}
        }
        finish();
      }, killMs);
      killTimer.unref?.();
    }, graceMs);
    termTimer.unref?.();
    try { child.stdin.end(); } catch {}
    if (child.exitCode !== null || child.signalCode !== null) finish();
  });
}

export async function closeDomain(configPath) {
  if (configPath == null) {
    const entries = [...transports.entries()];
    await Promise.all(entries.map(([key, state]) => shutdownTransport(key, state)));
    return;
  }
  const key = resolve(configPath);
  const state = transports.get(key);
  if (!state) return;
  await shutdownTransport(key, state);
}

export function parseEnvelope(result) {
  if (!result || !Array.isArray(result.content)) throw new Error('Invalid domain envelope');
  const first = result.content[0];
  if (!first || first.type !== 'text') return { value: null, receipt: null };
  let value;
  try {
    value = JSON.parse(first.text);
  } catch {
    return { value: null, receipt: null };
  }
  const receipt = result.details?.schema === 'trajectory.tool_receipt.v2' ? result.details : null;
  return { value, receipt };
}

const sleep = (milliseconds, signal) =>
  new Promise(resolveWait => {
    const finish = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', finish);
      resolveWait();
    };
    const timer = setTimeout(finish, milliseconds);
    signal?.addEventListener('abort', finish, { once: true });
    if (signal?.aborted) finish();
  });

async function durableRequest(config, configPath, request) {
  const directory = resolve(dirname(configPath), config.run_root, 'pi', 'requests');
  await mkdir(directory, { recursive: true, mode: 0o700 });
  const path = resolve(directory, createHash('sha256').update(request.call_id).digest('hex') + '.json');
  const frozen = { request, endpoint: config.ssh ?? { python: config.python, config: configPath }, release: config.release };
  try {
    const prior = JSON.parse(await readFile(path, 'utf8'));
    if (canonical(prior) !== canonical(frozen)) {
      throw new Error('idempotency_conflict: saved call_id has a different request/endpoint/release');
    }
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    await writeFile(path, canonical(frozen) + '\n', { flag: 'wx', mode: 0o600 });
  }
  return path;
}

export const transientTransportFailure = error =>
  error instanceof DomainRequestTimeout || error?.message?.startsWith('transport_unknown:');
const reconnectDelay = (config, attempts) => Math.min(30000, config.domain.pollIntervalMs * 2 ** Math.min(attempts, 5));

export async function retryDomain(config, operation, signal) {
  const deadline = performance.now() + config.domain.maxWaitMs;
  let attempts = 0;
  for (;;) {
    try {
      return await operation();
    } catch (error) {
      const remaining = deadline - performance.now();
      if (!transientTransportFailure(error) || signal?.aborted || remaining <= 0) throw error;
      await sleep(Math.min(remaining, reconnectDelay(config, attempts++)), signal);
      if (signal?.aborted || performance.now() >= deadline) throw error;
    }
  }
}

const directTools = new Set(['python', 'commit', 'rewind', 'finish']);
const nonRetryDirect = new Set(['python', 'commit', 'rewind', 'finish']);

function isMethodNotFoundError(error) {
  const msg = String(error?.message ?? '');
  return msg.includes('-32601') || /method\s+not\s+found/i.test(msg) || /unknown\s+daemon\s+method/i.test(msg);
}

/** Host-internal authoritative status/snapshot RPC bypassing model tool_allowlist, with -32601 fallback for legacy mocks. */
export async function invokeInternalRepairRead(
  config,
  configPath,
  parameters = {},
  options = {},
  invoke = invokeDomain,
) {
  const { callId, ...rpcOptions } = options ?? {};
  const params = parameters && typeof parameters === 'object' ? parameters : {};
  try {
    return await invoke(config, configPath, params, 'internal_repair_read', rpcOptions);
  } catch (error) {
    if (!isMethodNotFoundError(error)) throw error;
    return invoke(
      config,
      configPath,
      {
        name: 'trajectory_repair_read',
        parameters: params,
        call_id: callId ?? `internal-repair-read:${Date.now()}`,
      },
      false,
      rpcOptions,
    );
  }
}

export async function invokeTool(config, configPath, request, signal, onUpdate, invoke = invokeDomain) {
  const began = performance.now();
  const direct = directTools.has(request.name);
  try {
    return await invoke(config, configPath, request, false, {
      signal,
      timeoutMs: direct ? config.domain.maxWaitMs : undefined,
    });
  } catch (error) {
    if (
      signal?.aborted ||
      !transientTransportFailure(error) ||
      nonRetryDirect.has(request.name)
    ) {
      throw error;
    }
  }
  const jobId = 'pi_' + createHash('sha256').update(request.call_id).digest('hex').slice(0, 24);
  const deadline = began + config.domain.maxWaitMs;
  let status = 'unknown';
  while (performance.now() < deadline && !signal?.aborted) {
    const remaining = deadline - performance.now();
    try {
      const envelope = await invoke(config, configPath, { job_id: jobId }, 'job', {
        signal,
        timeoutMs: Math.min(config.domain.requestTimeoutMs, remaining),
      });
      const job = parseEnvelope(envelope).value;
      if (envelope.isError || !job || (job.status !== 'not_found' && (job.job_id !== jobId || job.tool !== request.name))) {
        throw new Error('Durable domain job identity differs');
      }
      status = job.status;
      if (job.response) {
        if (!Array.isArray(job.response.content)) throw new Error('Invalid saved domain response');
        return {
          ...job.response,
          transport_measurements: {
            ...(envelope.transport_measurements ?? {}),
            tool_total_ms: performance.now() - began,
            recovered_job_id: jobId,
          },
        };
      }
    } catch (error) {
      if (signal?.aborted) break;
      if (!transientTransportFailure(error)) throw error;
    }
    onUpdate?.({ content: [{ type: 'text', text: JSON.stringify({ job_id: jobId, status, waiting_without_model_call: true }) }], details: {} });
    await sleep(Math.max(0, Math.min(config.domain.pollIntervalMs, deadline - performance.now())), signal);
  }
  throw new Error(`${signal?.aborted ? 'transport_wait_aborted' : 'transport_wait_limit'}: durable job ${jobId} (${status}) may still be running`);
}

// Derived directly from downstream serial stage timeouts (zero arbitrary constants):
// - cli/replay_review.py (`run_remote_replay_review` / `_default_ssh_runner`): ssh_timeout_s = 900 s
// - cli/replay_review.py (`_default_scp_runner`): timeout = 120 s
// - verifier/adapter.py (`IndependentVisualVerifierAdapter`): timeout_s = 240 s
// Serial sum: 900 + 120 + 240 = 1260 s = 1_260_000 ms.
const DEFAULT_REMOTE_REPLAY_SSH_TIMEOUT_S = 900;
const DEFAULT_REMOTE_REPLAY_SCP_TIMEOUT_S = 120;
const DEFAULT_VERIFIER_ADAPTER_TIMEOUT_S = 240;
const DEFAULT_ONLINE_VERIFIER_LOCAL_HEADROOM_MS =
  (DEFAULT_REMOTE_REPLAY_SCP_TIMEOUT_S + DEFAULT_VERIFIER_ADAPTER_TIMEOUT_S) * 1000;

export const DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY = Object.freeze({
  online_visual_verifier: true,
  max_online_verifier_attempts: 2,
  // Publicly audited cumulative cap across rewinds: 2 * max_online_verifier_attempts + 1 = 5
  // (covers 2 full per-prefix retry cycles plus 1 final verification while hard-stopping runaway rewind loops).
  max_online_verifier_total_attempts: 5,
  output_subdir: 'online_finish_review',
  timeout_ms:
    (DEFAULT_REMOTE_REPLAY_SSH_TIMEOUT_S +
      DEFAULT_REMOTE_REPLAY_SCP_TIMEOUT_S +
      DEFAULT_VERIFIER_ADAPTER_TIMEOUT_S) *
    1000,
});

function parseStrictNumericInput(raw, label) {
  if (typeof raw !== 'number' && (typeof raw !== 'string' || raw.trim() === '')) {
    throw new RangeError(`${label}, got ${JSON.stringify(raw)}`);
  }
  return Number(raw);
}

export function deriveRemoteReplaySshTimeoutS(timeoutMs) {
  const ms = parseStrictNumericInput(timeoutMs, 'timeoutMs must be positive finite');
  if (!Number.isFinite(ms) || ms <= 0) {
    throw new RangeError(`timeoutMs must be positive finite, got ${JSON.stringify(timeoutMs)}`);
  }
  const reservedLocalMs = Math.min(DEFAULT_ONLINE_VERIFIER_LOCAL_HEADROOM_MS, Math.floor(ms / 2));
  return Math.max(1, Math.floor((ms - reservedLocalMs) / 1000));
}

const FORBIDDEN_VERIFIER_LEAK_KEYS = new Set([
  'run_id',
  'version',
  'version_tag',
  'release_id',
  'elapsed_s',
  'elapsed_time_s',
  'demo_fidelity_verdict',
  'human_review',
  'automatic_pass',
  'solver_rationale',
  'solver_notes',
  'task_specific_rule',
  'method_name',
  'review_deviation_report',
]);

export function normalizeOnlineVisualVerifierPolicy(config = {}) {
  let rawEnabled = DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY.online_visual_verifier;
  if (config?.online_visual_verifier !== undefined && config?.online_visual_verifier !== null) {
    rawEnabled = Boolean(config.online_visual_verifier);
  } else if (config?.repair?.online_visual_verifier !== undefined && config?.repair?.online_visual_verifier !== null) {
    rawEnabled = Boolean(config.repair.online_visual_verifier);
  }
  const rawMax =
    config?.max_online_verifier_attempts !== undefined && config?.max_online_verifier_attempts !== null
      ? config.max_online_verifier_attempts
      : config?.repair?.max_online_verifier_attempts !== undefined && config?.repair?.max_online_verifier_attempts !== null
        ? config.repair.max_online_verifier_attempts
        : DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY.max_online_verifier_attempts;
  const maxAttempts = parseStrictNumericInput(rawMax, 'max_online_verifier_attempts must be a non-negative integer');
  if (!Number.isInteger(maxAttempts) || maxAttempts < 0) {
    throw new RangeError(`max_online_verifier_attempts must be a non-negative integer, got ${JSON.stringify(rawMax)}`);
  }
  const hasExplicitTotal =
    (config?.max_online_verifier_total_attempts !== undefined && config?.max_online_verifier_total_attempts !== null) ||
    (config?.repair?.max_online_verifier_total_attempts !== undefined &&
      config?.repair?.max_online_verifier_total_attempts !== null);
  // Principled cumulative cap across rewind cycles when not explicitly overridden:
  // 0 when per-prefix cap is 0, else (2 * maxAttempts + 1) — covers 2 full per-prefix retry cycles
  // plus 1 final repaired verification (e.g. 5 when maxAttempts=2) while hard-stopping runaway rewind loops.
  const rawMaxTotal =
    config?.max_online_verifier_total_attempts !== undefined && config?.max_online_verifier_total_attempts !== null
      ? config.max_online_verifier_total_attempts
      : config?.repair?.max_online_verifier_total_attempts !== undefined &&
          config?.repair?.max_online_verifier_total_attempts !== null
        ? config.repair.max_online_verifier_total_attempts
        : maxAttempts === 0
          ? 0
          : maxAttempts === DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY.max_online_verifier_attempts
            ? DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY.max_online_verifier_total_attempts
            : 2 * maxAttempts + 1;
  const maxTotalAttempts = parseStrictNumericInput(
    rawMaxTotal,
    'max_online_verifier_total_attempts must be a non-negative integer'
  );
  if (!Number.isInteger(maxTotalAttempts) || maxTotalAttempts < 0) {
    throw new RangeError(
      `max_online_verifier_total_attempts must be a non-negative integer, got ${JSON.stringify(rawMaxTotal)}`
    );
  }
  const rawTimeout =
    config?.online_visual_verifier_timeout_ms !== undefined && config?.online_visual_verifier_timeout_ms !== null
      ? config.online_visual_verifier_timeout_ms
      : config?.repair?.online_visual_verifier_timeout_ms !== undefined && config?.repair?.online_visual_verifier_timeout_ms !== null
        ? config.repair.online_visual_verifier_timeout_ms
        : DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY.timeout_ms;
  const timeoutMs = parseStrictNumericInput(rawTimeout, 'online_visual_verifier_timeout_ms must be positive finite');
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new RangeError(`online_visual_verifier_timeout_ms must be positive finite, got ${JSON.stringify(rawTimeout)}`);
  }
  return {
    enabled: Boolean(rawEnabled),
    maxAttempts,
    maxTotalAttempts,
    hasExplicitTotalCap: hasExplicitTotal,
    outputSubdir: String(config?.online_visual_verifier_subdir || DEFAULT_ONLINE_VISUAL_VERIFIER_POLICY.output_subdir),
    python: String(config?.online_visual_verifier_python || config?.python || 'python3'),
    command: Array.isArray(config?.online_visual_verifier_command) ? config.online_visual_verifier_command.map(String) : null,
    timeoutMs,
  };
}

const FORBIDDEN_BLIND_WORDS_RE = new RegExp(
  '\\b(?:curls?|spreads?|pinch(?:es|ing)?|approach|close_grasp|' +
    'thumb|index|middle|ring|pinky|digit_?\\d+|' +
    'spoon|mug|cup|bowl|shadow[ _-]?hand|allegro[ _-]?hand|inspire[ _-]?hand)\\b',
  'gi'
);
const FORBIDDEN_BLIND_FINGER_COUNT_RE = /\b\d+\s*[- ]?\s*fingers?\b|\b(?:one|two|three|four|five)\s*[- ]?\s*fingers?\b/gi;
const FORBIDDEN_PATH_RE = new RegExp('/(?:Users|root|home)/[^\\s"\'\\)\\],;}]*', 'g');
const FORBIDDEN_LEAK_FRAGMENT_RE =
  /\b(?:run_id|version|version_tag|release_id|elapsed_s|elapsed_time_s|demo_fidelity_verdict|human_review|automatic_pass|solver_rationale|solver_notes|task_specific_rule|method_name|review_deviation_report)\b(?:\s*[:=]\s*[^\s,;}\]]+)?/gi;

export function sanitizeBlindText(value) {
  let text = String(value ?? '');
  text = text.replace(FORBIDDEN_PATH_RE, '[REDACTED_PATH]');
  text = text.replace(FORBIDDEN_LEAK_FRAGMENT_RE, '[REDACTED]');
  text = text.replace(FORBIDDEN_BLIND_WORDS_RE, '[REDACTED]');
  text = text.replace(FORBIDDEN_BLIND_FINGER_COUNT_RE, '[REDACTED]');
  return text;
}

export function sanitizeOnlineVerifierVerdict(verdictDoc = {}) {
  const overallStatus = sanitizeBlindText(String(verdictDoc?.overall_status || 'UNKNOWN')).trim().toUpperCase() || 'UNKNOWN';
  const rawFindings = Array.isArray(verdictDoc?.findings) ? verdictDoc.findings : [];
  const blocking = [];
  const unknownFindings = [];
  for (const raw of rawFindings) {
    if (!raw || typeof raw !== 'object') continue;
    const sev = String(raw.severity || '').trim().toUpperCase();
    if (sev !== 'BLOCKING' && sev !== 'UNKNOWN') continue;
    let t0 = 0.0;
    let t1 = 0.0;
    if (Array.isArray(raw.time_range_s) && raw.time_range_s.length >= 2) {
      const c0 = Number(raw.time_range_s[0]);
      const c1 = Number(raw.time_range_s[1]);
      if (Number.isFinite(c0) && Number.isFinite(c1)) {
        t0 = c0;
        t1 = c1 >= c0 ? c1 : c0;
      }
    }
    const cleanEntry = {
      time_range_s: [t0, t1],
      objective_discrepancy: sanitizeBlindText(raw.objective_discrepancy || ''),
      evidence_refs: Array.isArray(raw.evidence_refs)
        ? raw.evidence_refs.map(r => sanitizeBlindText(r).trim()).filter(Boolean)
        : [],
    };
    for (const k of Object.keys(cleanEntry)) {
      if (FORBIDDEN_VERIFIER_LEAK_KEYS.has(k)) delete cleanEntry[k];
    }
    if (sev === 'BLOCKING') {
      blocking.push(cleanEntry);
    } else {
      unknownFindings.push(cleanEntry);
    }
  }
  return {
    overall_status: overallStatus,
    blocking_findings: blocking,
    unknown_findings: unknownFindings,
  };
}

function terminateSubprocessTree(child) {
  const isPosixGroup = process.platform !== 'win32' && Number.isInteger(child.pid) && child.pid > 0;
  const sendGroupOrChild = sig => {
    if (isPosixGroup) {
      try {
        process.kill(-child.pid, sig);
      } catch {}
    }
    if (child.exitCode === null && child.signalCode === null) {
      try { child.kill(sig); } catch {}
    }
  };
  sendGroupOrChild('SIGTERM');
  const killTimer = setTimeout(() => {
    sendGroupOrChild('SIGKILL');
  }, DEFAULT_SUBPROCESS_KILL_GRACE_MS);
  killTimer.unref?.();
  child.once('close', () => {
    if (!isPosixGroup) {
      clearTimeout(killTimer);
      return;
    }
    // Clear early only if the entire process group has already exited; keep armed if a
    // grandchild ignored SIGTERM and survived after the direct child exited.
    try {
      process.kill(-child.pid, 0);
    } catch (err) {
      if (err?.code === 'ESRCH') clearTimeout(killTimer);
    }
  });
}

async function runSubprocessCapture(command, args, { env, timeoutMs, signal }) {
  return await new Promise((resolveRun, rejectRun) => {
    const child = spawn(command, args, {
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
    });
    let stdout = '';
    let stderr = '';
    let settled = false;
    const done = (fn, val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      fn(val);
    };
    const onAbort = () => {
      terminateSubprocessTree(child);
      done(rejectRun, new Error('online_visual_verifier aborted'));
    };
    const timer = setTimeout(() => {
      terminateSubprocessTree(child);
      done(rejectRun, new Error(`online_visual_verifier timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    signal?.addEventListener('abort', onAbort, { once: true });
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', chunk => { stdout += chunk; });
    child.stderr.on('data', chunk => { stderr += chunk; });
    child.on('error', err => done(rejectRun, err));
    child.on('close', code => done(resolveRun, { code: code ?? 1, stdout, stderr }));
  });
}

async function defaultOnlineVerifierRunner(config, configPath, policy, signal) {
  const localRunDir = resolve(dirname(configPath), config.root ?? config.run_root ?? '.');
  const localOutDir = resolve(localRunDir, 'outputs', policy.outputSubdir);
  await mkdir(localOutDir, { recursive: true, mode: 0o700 });
  const env = { ...process.env, PYTHONPATH: [root, process.env.PYTHONPATH].filter(Boolean).join(':') };

  let command;
  let args;
  if (policy.command && policy.command.length > 0) {
    command = policy.command[0].includes('/') ? resolve(dirname(configPath), policy.command[0]) : policy.command[0];
    args = policy.command.slice(1);
  } else {
    command = policy.python.includes('/') ? resolve(dirname(configPath), policy.python) : policy.python;
    if (config.ssh) {
      const remote = config.ssh;
      if (!remote.host || remote.host.startsWith('-')) {
        throw new Error('Incomplete trusted SSH configuration for online_visual_verifier');
      }
      const remoteRunDir =
        remote.remote_run_dir ||
        remote.run_dir ||
        (remote.config ? posixPath.dirname(String(remote.config)) : null);
      if (!remoteRunDir) {
        throw new Error('Remote online_visual_verifier requires ssh.remote_run_dir or ssh.config');
      }
      args = [
        '-B',
        '-m',
        'cli.replay_review',
        '--ssh-host',
        String(remote.host),
        '--remote-run-dir',
        String(remoteRunDir),
        '--local-out-dir',
        localOutDir,
        '--output-subdir',
        policy.outputSubdir,
      ];
      const remotePy = remote.worker_python ?? remote.python;
      if (remotePy) args.push('--remote-python', String(remotePy));
      const remoteSrc = remote.source_root ?? remote.remote_source_root;
      if (remoteSrc) args.push('--remote-source-root', String(remoteSrc));
      args.push('--ssh-timeout-s', String(deriveRemoteReplaySshTimeoutS(policy.timeoutMs)));
    } else {
      args = [
        '-B',
        '-m',
        'cli.replay_review',
        '--run-dir',
        localRunDir,
        '--output-subdir',
        policy.outputSubdir,
      ];
    }
    const rawStopS =
      config.online_visual_verifier_stop_after_s ??
      config.stop_after_reference_s ??
      config.repair?.stop_after_reference_s;
    if (rawStopS !== undefined && rawStopS !== null && rawStopS !== false && rawStopS !== '') {
      const stopS = Number(rawStopS);
      if (!Number.isFinite(stopS) || stopS <= 0) {
        throw new RangeError(`online_visual_verifier stop_after_s must be positive finite, got ${JSON.stringify(rawStopS)}`);
      }
      args.push('--stop-after-s', String(stopS));
    }
    const nodeExe = config.node_path
      ? resolve(dirname(configPath), String(config.node_path))
      : (process.env.NODE_BIN || process.execPath);
    args.push('--node', nodeExe);
    const expandAuthPath = raw => {
      const s = String(raw ?? '').trim();
      if (!s) return null;
      if (s === '~' || s.startsWith('~/')) return resolve(homedir(), s.slice(2));
      return resolve(dirname(configPath), s);
    };
    const vProvider = config.model?.provider;
    const vModel = config.model?.id;
    const vThinking = config.model?.thinking;
    if (typeof vProvider === 'string' && vProvider.trim()) args.push('--provider', vProvider.trim());
    if (typeof vModel === 'string' && vModel.trim()) args.push('--model', vModel.trim());
    if (typeof vThinking === 'string' && vThinking.trim()) args.push('--thinking', vThinking.trim());
    const vAuthPath = expandAuthPath(config.auth_path);
    if (vAuthPath) args.push('--auth-path', vAuthPath);
    const vModelsPath = expandAuthPath(config.models_path);
    if (vModelsPath) args.push('--models-path', vModelsPath);
    const vBaseUrl = config.model?.base_url ?? config.base_url;
    if (typeof vBaseUrl === 'string' && vBaseUrl.trim()) args.push('--base-url', vBaseUrl.trim());
    const vApi = config.model?.api;
    if (typeof vApi === 'string' && vApi.trim()) args.push('--api', vApi.trim());
  }

  const proc = await runSubprocessCapture(command, args, { env, timeoutMs: policy.timeoutMs, signal });
  if (proc.code !== 0) {
    const safeOut = redactSecretText((proc.stderr || proc.stdout || '').trim()).slice(0, 500);
    throw new Error(`online_visual_verifier exited ${proc.code}: ${safeOut}`);
  }

  const verdictDiskPath = resolve(localOutDir, 'INDEPENDENT_VERIFIER_VERDICT.json');
  try {
    const raw = await readFile(verdictDiskPath, 'utf8');
    return JSON.parse(raw);
  } catch {}

  const lines = String(proc.stdout || '')
    .split(/\r?\n/)
    .map(l => l.trim())
    .filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    try {
      const parsed = JSON.parse(lines[i]);
      if (parsed && typeof parsed === 'object') {
        return parsed.verdict && typeof parsed.verdict === 'object' ? parsed.verdict : parsed;
      }
    } catch {}
  }
  throw new Error('online_visual_verifier produced neither INDEPENDENT_VERIFIER_VERDICT.json nor JSON verdict stdout');
}

async function readOnlineVerifierState(statePath) {
  try {
    const doc = JSON.parse(await readFile(statePath, 'utf8'));
    if (!doc || typeof doc !== 'object') return { attempts: 0, total_attempts: 0 };
    const count = Number(doc.attempts ?? 0);
    const totalCount = Number(doc.total_attempts ?? count);
    return {
      ...doc,
      attempts: Number.isInteger(count) && count >= 0 ? count : 0,
      total_attempts: Number.isInteger(totalCount) && totalCount >= 0 ? totalCount : 0,
    };
  } catch (error) {
    if (error?.code === 'ENOENT') return { attempts: 0, total_attempts: 0 };
    return { attempts: 0, total_attempts: 0 };
  }
}

function isVisualOcclusionDiscrepancy(text) {
  const s = String(text || '');
  if (!s.trim()) return false;
  if (
    /(missing[\s_-]+(?:composite_triptych|images?|telemetry|evidence)|images?\s+(?:is\s+|are\s+|was\s+)?missing|telemetry\s+(?:is\s+|was\s+|are\s+)?(?:missing|unavailable|unmeasured)|post_commit_tail[^.]{0,40}unmeasured|unmeasured\s+(?:telemetry|post_commit_tail|evidence)|verifier_invocation_or_parse_error|timed?\s*out|parse\s+error|subprocess|unavailable)/i.test(
      s
    )
  ) {
    return false;
  }
  return /(occlud|occlusion|obstruct|obscur|conceal|(?:real\s+rgb|rgb|image|frame|camera|view|panel\s*0)[^;\n]{0,48}does\s+not\s+resolve|insufficient\s+visual|blocked\s+view|out\s+of\s+frame|not\s+visible|visibility|cannot\s+see|camera\s+angle|hidden\s+behind|unobservable|view\s+blocked)/i.test(
    s
  );
}

async function writeOnlineVerifierState(statePath, doc) {
  await mkdir(dirname(statePath), { recursive: true, mode: 0o700 });
  await writeFile(statePath, canonical(doc) + '\n', { mode: 0o600 });
}

async function fetchFinishPreflight(config, configPath, parameters, signal, invoke) {
  const env = await invokeInternalRepairRead(
    config, configPath, { view: 'finish_preflight', parameters: parameters ?? {} }, { signal }, invoke,
  );
  const { value } = parseEnvelope(env);
  if (env.isError || value?.schema !== 'trajectory.finish_preflight.v1' ||
      typeof value.ready !== 'boolean' || !Number.isSafeInteger(value.head_revision) ||
      ![value.prefix_chain_digest, value.goal_state_digest].every(v => typeof v === 'string' && v.trim())) {
    throw new Error('Invalid finish_preflight response. Check the controller and daemon versions.');
  }
  return value;
}

async function runOnlineVisualVerifierPreFinishGate(config, configPath, signal, customRunner, preflightSig = null) {
  const policy = normalizeOnlineVisualVerifierPolicy(config);
  if (!policy.enabled) return null;

  const localRunDir = resolve(dirname(configPath), config.root ?? config.run_root ?? '.');
  const statePath = resolve(localRunDir, 'pi', 'online_verifier_state.json');
  const prevState = await readOnlineVerifierState(statePath);
  const samePrefixChain = Boolean(
    preflightSig &&
    prevState.last_prefix_chain_digest &&
    prevState.last_prefix_chain_digest === preflightSig.prefix_chain_digest
  );
  // Per-prefix-chain attempt counter when finish_preflight supplies prefix_chain_digest
  // (resets to 0 after a genuine rewind + new committed prefix); falls back to cumulative counter in legacy mocks.
  const prevAttempts = preflightSig ? (samePrefixChain ? prevState.attempts : 0) : prevState.attempts;
  const prevTotalAttempts = prevState.total_attempts ?? prevState.attempts;

  // Hard short-circuit BEFORE invoking expensive verifier when per-prefix cap OR cumulative total cap is reached.
  const totalCapReached =
    policy.maxTotalAttempts === 0 ||
    (prevTotalAttempts >= policy.maxTotalAttempts && !(samePrefixChain && prevState.last_status === 'PASS'));
  const prefixCapReached =
    policy.maxAttempts === 0 ||
    (samePrefixChain && prevAttempts >= policy.maxAttempts && prevState.last_status !== 'PASS');
  if (totalCapReached || prefixCapReached) {
    const reasonMsg =
      policy.maxAttempts === 0 || policy.maxTotalAttempts === 0
        ? 'Online visual verifier attempt cap is 0 (fail-closed: 0 verifier calls made).'
        : totalCapReached
          ? `Online visual verifier cumulative cap (${policy.maxTotalAttempts} total failed/non-pass calls across rewinds) reached (0 additional verifier calls). Stop cleanly with STOP_REASON: blocked_needs_human and summarize the remaining visual/physics blockers.`
          : `Online visual verifier attempt cap (${policy.maxAttempts}) already reached on unchanged prefix chain (0 additional verifier calls). Rewind to fix defects or stop cleanly (STOP_REASON: blocked_needs_human).`;
    return {
      isError: true,
      content: [
        {
          type: 'text',
          text: JSON.stringify(
            {
              gate: 'online_visual_verifier',
              overall_status: prevState.last_status || 'UNKNOWN',
              triage_status: totalCapReached ? 'total_attempt_cap_exceeded' : prevState.last_triage_status || 'attempt_cap_exceeded',
              attempts: prevAttempts,
              attempt: prevAttempts,
              total_attempts: prevTotalAttempts,
              max_attempts: policy.maxAttempts,
              max_total_attempts: policy.maxTotalAttempts,
              attempt_cap_exceeded: true,
              total_attempt_cap_exceeded: totalCapReached,
              short_circuited_before_verifier: true,
              action_required: reasonMsg,
            },
            null,
            2
          ),
        },
      ],
      details: {
        schema: 'trajectory.online_visual_verifier_gate.v1',
        blocked: true,
        attempts: prevAttempts,
        attempt: prevAttempts,
        total_attempts: prevTotalAttempts,
        max_attempts: policy.maxAttempts,
        max_total_attempts: policy.maxTotalAttempts,
        attempt_cap_exceeded: true,
        total_attempt_cap_exceeded: totalCapReached,
        short_circuited_before_verifier: true,
        overall_status: prevState.last_status || 'UNKNOWN',
        triage_status: totalCapReached ? 'total_attempt_cap_exceeded' : prevState.last_triage_status || 'attempt_cap_exceeded',
      },
    };
  }

  const runner = customRunner ?? defaultOnlineVerifierRunner;

  let rawVerdict;
  try {
    rawVerdict = await runner(config, configPath, policy, signal);
  } catch (error) {
    const nextAttempts = prevAttempts + 1;
    const nextTotal = prevTotalAttempts + 1;
    const totalCapExhausted = policy.maxTotalAttempts === 0 || nextTotal >= policy.maxTotalAttempts;
    const totalCapExceeded = policy.maxTotalAttempts === 0 || nextTotal > policy.maxTotalAttempts;
    const capExceeded = policy.maxAttempts === 0 || nextAttempts > policy.maxAttempts || totalCapExceeded;
    const cleanErr = sanitizeBlindText(String(error?.message || error));
    await writeOnlineVerifierState(statePath, {
      attempts: nextAttempts,
      total_attempts: nextTotal,
      max_attempts: policy.maxAttempts,
      max_total_attempts: policy.maxTotalAttempts,
      attempt_cap_exceeded: capExceeded,
      total_attempt_cap_exceeded: totalCapExceeded,
      total_attempt_cap_reached: totalCapExhausted,
      last_status: 'ERROR',
      last_error: cleanErr,
      last_prefix_chain_digest: preflightSig?.prefix_chain_digest ?? null,
    });
    return {
      isError: true,
      content: [
        {
          type: 'text',
          text: JSON.stringify(
            {
              gate: 'online_visual_verifier',
              overall_status: 'ERROR',
              attempts: nextAttempts,
              attempt: nextAttempts,
              total_attempts: nextTotal,
              max_attempts: policy.maxAttempts,
              max_total_attempts: policy.maxTotalAttempts,
              attempt_cap_exceeded: capExceeded,
              total_attempt_cap_exceeded: totalCapExceeded,
              total_attempt_cap_reached: totalCapExhausted,
              message: `Online visual verifier failed before finish (fail-closed): ${cleanErr}`,
              ...(totalCapExhausted
                ? {
                    action_required: `Online visual verifier cumulative cap (${nextTotal}/${policy.maxTotalAttempts}) reached on ERROR (fail-closed: further finish calls will be short-circuited). Stop cleanly with STOP_REASON: blocked_needs_human.`,
                  }
                : {}),
            },
            null,
            2
          ),
        },
      ],
      details: {
        schema: 'trajectory.online_visual_verifier_gate.v1',
        blocked: true,
        error: true,
        attempts: nextAttempts,
        attempt: nextAttempts,
        total_attempts: nextTotal,
        max_attempts: policy.maxAttempts,
        max_total_attempts: policy.maxTotalAttempts,
        attempt_cap_exceeded: capExceeded,
        total_attempt_cap_exceeded: totalCapExceeded,
        total_attempt_cap_reached: totalCapExhausted,
      },
    };
  }

  const sanitized = sanitizeOnlineVerifierVerdict(rawVerdict);
  const skippedMeta = rawVerdict?.skipped === true;
  const demoVerdictNorm = String(rawVerdict?.demo_fidelity_verdict || '').trim().toLowerCase();
  const nonVerifiedDemoMeta = Boolean(demoVerdictNorm) && demoVerdictNorm !== 'demo_fidelity_verified';
  const rejectedMeta = skippedMeta || nonVerifiedDemoMeta;
  const isFallbackErrorUnknown =
    rawVerdict?.fallback_on_error === true ||
    Boolean(rawVerdict?.reason && String(rawVerdict.reason).trim().length > 0);
  let effectiveStatus = sanitized.overall_status;
  if (sanitized.blocking_findings.length > 0) {
    effectiveStatus = 'NEEDS_REVISION';
  } else if (effectiveStatus === 'PASS' && (rejectedMeta || isFallbackErrorUnknown || sanitized.unknown_findings.length > 0)) {
    effectiveStatus = 'UNKNOWN';
  }
  const hasBlocking = effectiveStatus === 'NEEDS_REVISION' && sanitized.blocking_findings.length > 0;
  const allUnknownsAreVisualOcclusion =
    sanitized.unknown_findings.length > 0 &&
    sanitized.unknown_findings.every(f => isVisualOcclusionDiscrepancy(f.objective_discrepancy));
  // Real verifier/adapter.py normalizes PASS+UNKNOWN -> overall_status='UNKNOWN' with
  // demo_fidelity_verdict='pending_independent_review' (skipped=false). Only genuine
  // overall_status==='UNKNOWN' verdicts (not contradictory raw PASS wire payloads) qualify
  // for needs_human_review_occlusion; contradictory raw PASS payloads stay blocked_unknown.
  const isOcclusionUnknown =
    !skippedMeta &&
    demoVerdictNorm !== 'rejected' &&
    !isFallbackErrorUnknown &&
    sanitized.overall_status === 'UNKNOWN' &&
    effectiveStatus === 'UNKNOWN' &&
    sanitized.blocking_findings.length === 0 &&
    allUnknownsAreVisualOcclusion;
  const passed = !rejectedMeta && effectiveStatus === 'PASS' && sanitized.blocking_findings.length === 0;
  const cacheHit = rawVerdict?.cache_hit === true;
  if (passed) {
    await writeOnlineVerifierState(statePath, {
      attempts: prevAttempts,
      total_attempts: prevTotalAttempts,
      max_attempts: policy.maxAttempts,
      max_total_attempts: policy.maxTotalAttempts,
      attempt_cap_exceeded: false,
      total_attempt_cap_exceeded: false,
      last_status: 'PASS',
      last_triage_status: 'passed',
      last_prefix_chain_digest: preflightSig?.prefix_chain_digest ?? null,
      last_goal_state_digest: preflightSig?.goal_state_digest ?? null,
    });
    return null;
  }

  const triageStatus = isOcclusionUnknown
    ? 'needs_human_review_occlusion'
    : hasBlocking
      ? 'needs_motion_revision'
      : 'blocked_unknown';
  // Count every non-pass finish gate invocation against both per-prefix and cumulative caps
  // (even when cache_hit=true) so an unchanged failing prefix can never spin replay_review indefinitely.
  const nextAttempts = prevAttempts + 1;
  const nextTotal = prevTotalAttempts + 1;
  const totalCapExhausted = policy.maxTotalAttempts === 0 || nextTotal >= policy.maxTotalAttempts;
  const totalCapExceeded = policy.maxTotalAttempts === 0 || nextTotal > policy.maxTotalAttempts;
  const capExceeded = policy.maxAttempts === 0 || nextAttempts > policy.maxAttempts || totalCapExceeded;
  await writeOnlineVerifierState(statePath, {
    attempts: nextAttempts,
    total_attempts: nextTotal,
    max_attempts: policy.maxAttempts,
    max_total_attempts: policy.maxTotalAttempts,
    attempt_cap_exceeded: capExceeded,
    total_attempt_cap_exceeded: totalCapExceeded,
    total_attempt_cap_reached: totalCapExhausted,
    last_status: effectiveStatus,
    last_triage_status: triageStatus,
    blocking_count: sanitized.blocking_findings.length,
    unknown_count: sanitized.unknown_findings.length,
    last_prefix_chain_digest: preflightSig?.prefix_chain_digest ?? null,
    last_goal_state_digest: preflightSig?.goal_state_digest ?? null,
  });

  const earliestT = sanitized.blocking_findings.reduce((minT, f) => {
    const t0 = Number(f.time_range_s?.[0]);
    if (!Number.isFinite(t0)) return minT;
    return minT === null || t0 < minT ? t0 : minT;
  }, null);

  const payload = {
    gate: 'online_visual_verifier',
    overall_status: effectiveStatus,
    triage_status: triageStatus,
    cache_hit: cacheHit,
    attempts: nextAttempts,
    attempt: nextAttempts,
    total_attempts: nextTotal,
    max_attempts: policy.maxAttempts,
    max_total_attempts: policy.maxTotalAttempts,
    attempt_cap_exceeded: capExceeded,
    total_attempt_cap_exceeded: totalCapExceeded,
    total_attempt_cap_reached: totalCapExhausted,
    blocking_findings: sanitized.blocking_findings,
    ...(effectiveStatus === 'UNKNOWN' && sanitized.unknown_findings.length > 0 ? { unknown_findings: sanitized.unknown_findings } : {}),
    action_required: totalCapExhausted
      ? `Online visual verifier cumulative cap (${nextTotal}/${policy.maxTotalAttempts} total failed/non-pass calls) reached with ${effectiveStatus} (fail-closed: further finish calls will be short-circuited even after rewind). Do NOT spend another rewind cycle; stop cleanly with STOP_REASON: blocked_needs_human and report the remaining visual/physics blockers.`
      : capExceeded
        ? `Online visual verifier per-prefix attempt cap (${policy.maxAttempts}) exceeded with ${effectiveStatus} (fail-closed: finish remains blocked). Rewind and resolve all BLOCKING findings or stop cleanly (STOP_REASON: blocked_needs_human).`
        : hasBlocking
          ? `Rewind before reference time ${earliestT !== null ? earliestT.toFixed(6) : '0.000000'}s, resolve every BLOCKING discrepancy (check drift_by_hand, smoothness/jerk, seam continuity, and ctx.show 3-way alignment), re-commit, and call finish again.`
          : isOcclusionUnknown
            ? `Online visual verifier returned UNKNOWN with 0 BLOCKING motion defects (triage: needs_human_review_occlusion, fail-closed). Do NOT blindly rewind or re-solve the trajectory. Inspect adjacent unoccluded real frames or an alternative real camera view if available; otherwise stop cleanly for human visual review (STOP_REASON: blocked_needs_human).`
            : `Online visual verifier returned ${effectiveStatus} (expected PASS with 0 BLOCKING findings; fail-closed). Inspect committed prefix and visual alignment before calling finish again.`,
  };
  return {
    isError: true,
    content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }],
    details: {
      schema: 'trajectory.online_visual_verifier_gate.v1',
      blocked: true,
      attempts: nextAttempts,
      attempt: nextAttempts,
      total_attempts: nextTotal,
      max_attempts: policy.maxAttempts,
      max_total_attempts: policy.maxTotalAttempts,
      attempt_cap_exceeded: capExceeded,
      total_attempt_cap_exceeded: totalCapExceeded,
      total_attempt_cap_reached: totalCapExhausted,
      overall_status: effectiveStatus,
      triage_status: triageStatus,
      cache_hit: cacheHit,
      blocking_count: sanitized.blocking_findings.length,
      unknown_count: sanitized.unknown_findings.length,
    },
  };
}

export async function domainTools(config, configPath, options = {}) {
  const invoke = options?.invoke ?? invokeDomain;
  const onlineVerifierRunner = options?.onlineVerifierRunner;
  const definitions = await retryDomain(config, () => invoke(config, configPath, undefined, true));
  if (!Array.isArray(definitions)) throw new Error('Domain catalog must be a list');
  const actualDigest = definitions.catalogDigest;
  const actualPolicyDigest = digest({ server: definitions, local_controller_tools: config.context?.localToolAllowlist ?? [] });
  const release = await retryDomain(config, () => invoke(config, configPath, undefined, 'release'));
  if (
    !config.release ||
    release.release_id !== config.release.release_id ||
    (config.tool_policy_digest ? actualPolicyDigest !== config.tool_policy_digest : actualDigest !== config.release.catalog_digest) ||
    release.catalog_digest !== config.release.catalog_digest ||
    release.protocol_digest !== config.release.protocol_digest
  ) {
    throw new Error(
      'release_mismatch: SESSION, controller and server catalog must come from one manifest; create a new controller session for incompatible upgrades'
    );
  }
  const tools = definitions.map(definition => ({
    ...definition,
    label: definition.name,
    async execute(callId, parameters, signal, onUpdate) {
      const request = { name: definition.name, parameters, call_id: callId };
      const { chargeTool } = await import('./budget.mjs');
      await chargeTool(config, configPath, callId, definition.name, options?.invoke ? { invoke: options.invoke } : undefined);
      const localRequest = await durableRequest(config, configPath, request);
      if (definition.name === 'finish' || definition.name === 'trajectory_finish') {
        const preflight = await fetchFinishPreflight(config, configPath, parameters, signal, invoke);
        if (!preflight.ready) {
          return {
            isError: true,
            content: [
              {
                type: 'text',
                text: JSON.stringify(
                  {
                    gate: 'finish_preflight',
                    ready: false,
                    head_revision: preflight.head_revision,
                    progress_s: preflight.progress_s,
                    task_end_reference_s: preflight.task_end_reference_s,
                    actionable_summary: preflight.actionable_summary,
                    blocking_gaps: preflight.blocking_gaps,
                  },
                  null,
                  2
                ),
              },
            ],
            details: {
              schema: 'trajectory.finish_preflight.v1',
              blocked: true,
              preflight_blocked: true,
              head_revision: preflight.head_revision,
              blocking_count: Array.isArray(preflight.blocking_gaps) ? preflight.blocking_gaps.length : 1,
            },
          };
        }
        const blockedResult = await runOnlineVisualVerifierPreFinishGate(
          config,
          configPath,
          signal,
          onlineVerifierRunner,
          preflight
        );
        if (blockedResult) return blockedResult;
        // Re-verify head, prefix chain, and goal state have not drifted before final finish invocation.
        {
          const postPreflight = await fetchFinishPreflight(config, configPath, parameters, signal, invoke);
          if (
            postPreflight.ready !== true ||
            postPreflight.head_revision !== preflight.head_revision ||
            postPreflight.prefix_chain_digest !== preflight.prefix_chain_digest ||
            postPreflight.goal_state_digest !== preflight.goal_state_digest
          ) {
            return {
              isError: true,
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(
                    {
                      gate: 'finish_preflight',
                      ready: false,
                      reason: 'stale_head_or_goal_state_changed_during_verification',
                      actionable_summary:
                        postPreflight?.actionable_summary ||
                        'Execution head or goal state changed during verification; re-run finish against current state.',
                    },
                    null,
                    2
                  ),
                },
              ],
              details: {
                schema: 'trajectory.finish_preflight.v1',
                blocked: true,
                stale_after_verifier: true,
              },
            };
          }
        }
      }
      let result;
      try {
        result = await invokeTool(config, configPath, request, signal, onUpdate, invoke);
      } catch (error) {
        throw new Error(`${error.message}; original request saved at ${localRequest}`);
      }
      await writeFile(
        localRequest + '.response.json',
        canonical({ call_id: callId, transport_measurements: result.transport_measurements ?? null }) + '\n',
        { mode: 0o600 }
      );
      return result;
    },
  }));
  Object.defineProperty(tools, 'deployment', { value: { ...release, catalog_digest: actualDigest, definitions }, enumerable: false });
  return tools;
}
