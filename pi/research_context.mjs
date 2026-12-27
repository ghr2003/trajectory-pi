/**
 * Workbench-grade context management, native tool definitions, and safe-point wave handoff
 * for autonomous research & cold-start solver sessions.
 *
 * Aligns `pi/research.mjs` with Pass-2 workbench invariants (`pi/context.mjs`, `pi/pass1-context.mjs`,
 * `pi/session.mjs`) without coupling research sessions into Pass-2 ledger/commit hooks:
 * 1. Native Tool Calling schemas (`python`, `materialize_case`, `source`, `stop`) to eliminate
 *    free-text JSON trailing-whitespace degeneration at the protocol level.
 * 2. 32 KB abnormal-single-packet text guardrail (`MAX_RESEARCH_TOOL_TEXT_BYTES = 32768`,
 *    UTF-8 byte-bounded head+tail preservation) instead of narrow 12 KB hard clipping.
 * 3. Prefix KV-Cache-friendly high-watermark batch archiving calibrated against real API prompt usage
 *    (`DEFAULT_SOFT_ARCHIVE_TOKENS = 185000`, `DEFAULT_IMAGE_HIGH_WATERMARK = 16`, matching
 *    `pi/context.mjs` on 272k context models): prefix stays byte-identical below watermark, then
 *    archives oldest images and bulky historical outputs in one batch while preserving toolCall/toolResult pairing.
 * 4. Automatic safe-point Wave Relay (`DEFAULT_RELAY_CONTEXT_TOKENS = 200000`, matching
 *    `pi/session.mjs`) carrying forward complete `summary`, all `findings`, and active cases.
 */

export const MAX_RESEARCH_TOOL_TEXT_BYTES = 32 * 1024; // 32 KB abnormal single-packet text guardrail (head+tail preserved)
export const DEFAULT_SOFT_ARCHIVE_TOKENS = 185000; // Aligned with pi/context.mjs high watermark on 272k models
export const DEFAULT_RELAY_CONTEXT_TOKENS = 200000; // Aligned with cli/run_pass2.py DEFAULT_PASS2_RELAY_CONTEXT_TOKENS
export const DEFAULT_IMAGE_HIGH_WATERMARK = 16; // Aligned with pi/context.mjs:DEFAULT_IMAGE_HIGH_WATERMARK
export const DEFAULT_IMAGE_LOW_WATERMARK = 6; // Aligned with pi/context.mjs:DEFAULT_IMAGE_LOW_WATERMARK
export const DEFAULT_KEEP_RECENT_TURNS = 6;
export const DEFAULT_ARCHIVE_TEXT_THRESHOLD_CHARS = 4096;
export const DEFAULT_EST_TOKENS_PER_IMAGE = 1600; // Aligned with pi/context.mjs vision estimate
export const DEFAULT_ARCHIVE_COOLDOWN_TURNS = 3; // Hysteresis between soft token-driven batch archives to protect Prefix KV-Cache

export function buildResearchTools({ mode = 'research', enableSource = false } = {}) {
  const pythonTool = {
    name: 'python',
    description:
      'Execute isolated Python inside the sandboxed research/solve worker. Globals: lab, files, np, mujoco, math, json, Rotation, Pose. Reuse helpers across turns by writing desk/<module>.py and importing it in subsequent turns.',
    parameters: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'Python source code to execute in this isolated turn.',
        },
        ...(mode === 'research'
          ? {
              workbench_alias: {
                type: 'string',
                enum: ['worktree', 'w0'],
                description: 'Optional workbench copy to load ("worktree" editable copy or "w0" frozen baseline for same-input A/B comparison).',
              },
            }
          : {}),
      },
      required: ['code'],
      additionalProperties: false,
    },
  };

  const stopTool = {
    name: 'stop',
    description:
      'Finish the current research/solve session (or emit a clean handoff summary when requested). Always report honest, evidence-backed findings including negative or unverified results.',
    parameters: {
      type: 'object',
      properties: {
        summary: {
          type: 'string',
          description: 'Concise factual summary of what was tested, submitted, or falsified.',
        },
        findings: {
          type: 'array',
          items: { type: 'string' },
          description: 'Ordered list of evidence-backed findings, quantitative measurements, caveats, and negative results.',
        },
      },
      required: ['summary'],
      additionalProperties: false,
    },
  };

  if (mode !== 'research') {
    return [pythonTool, stopTool];
  }

  const tools = [
    pythonTool,
    {
      name: 'materialize_case',
      description:
        'Trusted host-side action: materialize a new read-only dev case from any verified ancestor checkpoint, historical branch, or intermediate step (optionally re-integrating modified upstream controls from desk/ or scratch/).',
      parameters: {
        type: 'object',
        properties: {
          base_case_id: { type: 'string', description: 'Authorized base dev case_id.' },
          branch_ref: {
            type: 'string',
            description: 'Branch selector: "base", "checkpoint:<id>", "execution:<id>", or "batch:<batch>/<cand>".',
          },
          start_step: { anyOf: [{ type: 'integer' }, { type: 'null' }], description: 'Optional target native start step (integer).' },
          start_reference_time_s: { anyOf: [{ type: 'number' }, { type: 'null' }], description: 'Optional target start reference time in seconds.' },
          checkpoint_id: { anyOf: [{ type: 'string' }, { type: 'null' }], description: 'Optional explicit ancestor checkpoint_id.' },
          end_reference_time_s: { type: 'number', description: 'Target window end reference time in seconds.' },
          upstream_controls_rel: { anyOf: [{ type: 'string' }, { type: 'null' }], description: 'Optional desk/ or scratch/ relative .npz path to re-integrate from divergence.' },
          draft_controls_rel: { anyOf: [{ type: 'string' }, { type: 'null' }], description: 'Optional desk/ or scratch/ relative .npz path for the new case draft controls.' },
          stop_on_upstream_failure: { type: 'boolean', description: 'Stop upstream re-integration early on failure if true.' },
          case_id: { anyOf: [{ type: 'string' }, { type: 'null' }], description: 'Optional explicit new dynamic case_id.' },
        },
        required: ['base_case_id', 'end_reference_time_s'],
        additionalProperties: false,
      },
    },
  ];

  if (enableSource) {
    tools.push({
      name: 'source',
      description: 'Trusted host-side external literature/repository/dataset acquisition within authorized providers and quota.',
      parameters: {
        type: 'object',
        properties: {
          op: { type: 'string', enum: ['search', 'read', 'sample'], description: 'Source operation.' },
          kind: { type: 'string', enum: ['paper', 'repo', 'dataset'], description: 'Material kind for search.' },
          provider: { type: 'string', description: 'Optional explicit provider (arxiv, github, huggingface).' },
          query: { type: 'string', description: 'Search query string.' },
          ref: { type: 'string', description: 'Material reference ID/URL returned by search.' },
          selection: { type: 'object', description: 'Optional slice/file/line/row selection for read/sample.' },
          requests: { type: 'array', items: { type: 'object' }, description: 'Optional batch of read/sample requests.' },
          limit: { type: 'integer', description: 'Optional search result limit.' },
          start: { type: 'integer', description: 'Optional search offset.' },
          refresh: { type: 'boolean', description: 'Bypass local cache if true.' },
        },
        required: ['op'],
        additionalProperties: false,
      },
    });
  }

  tools.push(stopTool);
  return tools;
}

function sliceUtf8Head(str, maxBytes) {
  const buf = Buffer.from(str, 'utf8');
  if (buf.length <= maxBytes) return str;
  let end = Math.max(0, maxBytes);
  // Step back over UTF-8 continuation bytes (10xxxxxx) so we never split a multibyte codepoint
  while (end > 0 && (buf[end] & 0xc0) === 0x80) end -= 1;
  return buf.subarray(0, end).toString('utf8');
}

function sliceUtf8Tail(str, maxBytes) {
  const buf = Buffer.from(str, 'utf8');
  if (buf.length <= maxBytes) return str;
  let start = Math.max(0, buf.length - maxBytes);
  while (start < buf.length && (buf[start] & 0xc0) === 0x80) start += 1;
  return buf.subarray(start).toString('utf8');
}

/**
 * Guard abnormal oversized single-packet text outputs at 32 KB UTF-8 bytes (head + tail preserved)
 * while leaving normal <= 32 KB outputs completely intact.
 */
export function guardResearchToolOutput(text, maxBytes = MAX_RESEARCH_TOOL_TEXT_BYTES) {
  const raw = String(text ?? '');
  const limit = Math.max(2048, Number(maxBytes) || MAX_RESEARCH_TOOL_TEXT_BYTES);
  const byteLen = Buffer.byteLength(raw, 'utf8');
  if (byteLen <= limit) {
    return { text: raw, truncated: false, rawBytes: byteLen, deliveredBytes: byteLen };
  }
  const markerReserve = 256;
  const usable = Math.max(1024, limit - markerReserve);
  const headBudget = Math.max(512, Math.floor(usable * 0.72));
  const tailBudget = Math.max(256, usable - headBudget);
  const head = sliceUtf8Head(raw, headBudget);
  const tail = sliceUtf8Tail(raw, tailBudget);
  const omittedChars = Math.max(0, raw.length - head.length - tail.length);
  const guarded = `${head}\n... [omitted ${omittedChars} chars; total ${byteLen} bytes > ${limit} B single-packet guardrail; slice with files.read_lines/read_npz if needed] ...\n${tail}`;
  return {
    text: guarded,
    truncated: true,
    rawBytes: byteLen,
    deliveredBytes: Buffer.byteLength(guarded, 'utf8'),
  };
}

export function estimatePromptFixedOverheadTokens(systemPrompt = '', tools = []) {
  const sysChars = String(systemPrompt || '').length;
  const toolsChars = Array.isArray(tools) && tools.length > 0 ? JSON.stringify(tools).length : 0;
  return Math.ceil((sysChars + toolsChars) / 3.5) + 64;
}

export function estimateResearchMessageTokens(message) {
  if (!message || typeof message !== 'object') return 0;
  let chars = 0;
  let images = 0;
  const content = message.content;
  if (typeof content === 'string') {
    chars += content.length;
  } else if (Array.isArray(content)) {
    for (const blk of content) {
      if (!blk || typeof blk !== 'object') continue;
      if (blk.type === 'text' && typeof blk.text === 'string') {
        chars += blk.text.length;
      } else if (blk.type === 'image') {
        images += 1;
      } else if (blk.type === 'toolCall') {
        chars += String(blk.name || '').length + JSON.stringify(blk.arguments || {}).length + 24;
      } else if (blk.type === 'thinking' && typeof blk.thinking === 'string') {
        chars += Math.min(blk.thinking.length, 4096);
      }
    }
  }
  return Math.ceil(chars / 3.5) + images * DEFAULT_EST_TOKENS_PER_IMAGE + 16;
}

function isTurnZeroOpeningImageBlock(msg, msgIdx, blk) {
  if (!blk || blk.type !== 'image') return false;
  return Boolean(
    msgIdx === 0
    || blk.is_opening_image === true
    || (msg?.role === 'user' && blk.role === 'overview_only')
  );
}

export function countLiveImages(messages, { excludeOpening = false } = {}) {
  let n = 0;
  for (let idx = 0; idx < (messages || []).length; idx += 1) {
    const m = messages[idx];
    if (!Array.isArray(m?.content)) continue;
    for (const blk of m.content) {
      if (blk?.type !== 'image') continue;
      if (excludeOpening && isTurnZeroOpeningImageBlock(m, idx, blk)) continue;
      n += 1;
    }
  }
  return n;
}

export function countLiveToolImages(messages) {
  return countLiveImages(messages, { excludeOpening: true });
}

/**
 * KV-Cache-friendly in-session high-watermark batch archiver.
 *
 * - Below BOTH token soft watermark and image high watermark: returns `mutated=false` without
 *   touching a single historical byte, maximizing Prefix KV-Cache hits.
 * - Above watermark: archives oldest images down to `imageLowWatermark` (replacing each image
 *   block with a structured `[archived_image ...]` pointer) and trims bulky historical tool outputs
 *   older than the last `keepRecentMessages` messages, while strictly preserving every
 *   `assistant(toolCall)` <-> `toolResult` pairing.
 */
export function applyHighWatermarkBatchArchive(
  messages,
  {
    softArchiveTokens = DEFAULT_SOFT_ARCHIVE_TOKENS,
    imageHighWatermark = DEFAULT_IMAGE_HIGH_WATERMARK,
    imageLowWatermark = DEFAULT_IMAGE_LOW_WATERMARK,
    keepRecentMessages = DEFAULT_KEEP_RECENT_TURNS * 2,
    archiveTextThresholdChars = DEFAULT_ARCHIVE_TEXT_THRESHOLD_CHARS,
    calibrationRatio = 1.0,
    lastApiPromptTokens = 0,
    anchorRawTokens = 0,
    fixedOverheadTokens = 0,
    allowSoftTokenArchive = true,
  } = {},
) {
  if (!Array.isArray(messages) || messages.length <= 2) {
    return { messages, mutated: false, archivedImages: 0, archivedTexts: 0, estimatedTokens: 0, rawTokens: 0 };
  }
  const rawEst = Math.max(0, Number(fixedOverheadTokens) || 0)
    + messages.reduce((acc, m) => acc + estimateResearchMessageTokens(m), 0);
  const effScale = Number.isFinite(calibrationRatio) && calibrationRatio > 0.4 && calibrationRatio < 4.0 ? calibrationRatio : 1.0;
  // Only anchor to lastApiPromptTokens when rawEst has NOT shrunk since the API observation (prevents stale re-archiving!)
  const anchorValid = Number(lastApiPromptTokens) > 0 && rawEst >= Math.max(0, Number(anchorRawTokens) || 0);
  const calibratedEst = anchorValid
    ? Math.max(Math.round(rawEst * effScale), Math.round(Number(lastApiPromptTokens)))
    : Math.round(rawEst * effScale);
  // Exclude pinned Turn-0 user overview images from toolResult image watermark counting & eviction!
  const liveImages = countLiveToolImages(messages);

  const needImagePrune = liveImages >= imageHighWatermark;
  const needTokenPrune = Boolean(allowSoftTokenArchive) && calibratedEst >= softArchiveTokens;
  if (!needImagePrune && !needTokenPrune) {
    return { messages, mutated: false, archivedImages: 0, archivedTexts: 0, estimatedTokens: calibratedEst, rawTokens: rawEst };
  }

  const protectedStartIdx = Math.max(1, messages.length - Math.max(2, keepRecentMessages));
  const targetLowImages = Math.min(imageLowWatermark, Math.max(1, imageHighWatermark - 1));
  let imagesToDrop = (needImagePrune || liveImages > targetLowImages)
    ? Math.max(0, liveImages - targetLowImages)
    : 0;
  let archivedImages = 0;
  let archivedTexts = 0;

  const nextMessages = messages.map((m, idx) => {
    // Always pin opening user prompt (idx === 0) untouched
    if (idx === 0 || !m || !Array.isArray(m.content)) return m;
    const isResultMsg = m.role === 'user' || m.role === 'toolResult';
    if (!isResultMsg) return m;

    let changed = false;
    const newBlocks = [];
    for (const blk of m.content) {
      if (blk?.type === 'image' && !isTurnZeroOpeningImageBlock(m, idx, blk) && idx < protectedStartIdx && imagesToDrop > 0) {
        imagesToDrop -= 1;
        archivedImages += 1;
        changed = true;
        const metaParts = [];
        if (blk.artifact_id) metaParts.push(`artifact_id=${blk.artifact_id}`);
        if (blk.source_path || blk.path) metaParts.push(`path=${blk.source_path || blk.path}`);
        if (blk.caption) metaParts.push(`caption=${JSON.stringify(blk.caption)}`);
        if (Array.isArray(blk.times_s) && blk.times_s.length > 0) {
          metaParts.push(`times_s=${JSON.stringify(blk.times_s)}`);
        }
        const metaStr = metaParts.length > 0 ? ` ${metaParts.join(', ')}` : '';
        newBlocks.push({
          type: 'text',
          text: `[archived_image${metaStr}; re-inspect via python ctx.show/ctx.read_rgb/lab.attach_image]`,
        });
        continue;
      }
      if (
        needTokenPrune
        && idx < protectedStartIdx
        && blk?.type === 'text'
        && typeof blk.text === 'string'
        && blk.text.length > archiveTextThresholdChars
        && !blk.text.includes('[archived_output:')
      ) {
        archivedTexts += 1;
        changed = true;
        const head = blk.text.slice(0, 1200);
        const tail = blk.text.slice(-600);
        const omitted = blk.text.length - head.length - tail.length;
        newBlocks.push({
          type: 'text',
          text: `${head}\n... [archived_output: ${omitted} chars folded at high-watermark; raw files remain under source/, history/, desk/, scratch/] ...\n${tail}`,
        });
        continue;
      }
      newBlocks.push(blk);
    }
    return changed ? { ...m, content: newBlocks } : m;
  });

  const postRaw = Math.max(0, Number(fixedOverheadTokens) || 0)
    + nextMessages.reduce((acc, m) => acc + estimateResearchMessageTokens(m), 0);
  const postEst = Math.round(postRaw * effScale);
  return {
    messages: nextMessages,
    mutated: archivedImages > 0 || archivedTexts > 0,
    archivedImages,
    archivedTexts,
    estimatedTokens: postEst,
    rawTokens: postRaw,
  };
}

/**
 * Build an authoritative wave handoff opening prompt that NEVER drops prior findings,
 * negative results, or prior freeze/audit evidence pointers.
 */
export function buildWaveHandoffPrompt({
  openingPrompt,
  waveIndex,
  turnsCompletedPrev,
  maxTurns,
  usedCands,
  maxCands,
  usedSteps,
  maxSteps,
  activeCaseIds = [],
  stopSummary = '',
  stopFindings = [],
  priorFreezeSummary = null,
  priorAuditNotes = [],
}) {
  const lines = [
    openingPrompt,
    '',
    `[Wave ${waveIndex} Handoff | completed_turns=${turnsCompletedPrev}/${maxTurns} | used_cands=${usedCands}/${maxCands} | used_steps=${usedSteps}/${maxSteps} | active_cases=${JSON.stringify(activeCaseIds)}]`,
    'Your previous `worktree/` edits, `desk/` files, and materialized dev cases are preserved on disk. Inspect `files.list(\'desk\')` and `lab.list_cases()` to continue cleanly.',
  ];
  if (stopSummary) {
    lines.push('', '### Previous Wave Summary', String(stopSummary));
  }
  const cleanFindings = Array.isArray(stopFindings) ? stopFindings.map(x => String(x || '').trim()).filter(Boolean) : [];
  if (cleanFindings.length > 0) {
    lines.push('', '### Previous Wave Findings & Caveats (Preserved Verbatim)');
    for (const f of cleanFindings) {
      lines.push(`- ${f}`);
    }
  }
  if (priorFreezeSummary && typeof priorFreezeSummary === 'object') {
    lines.push('', '### Previous Wave Frozen Baseline');
    if (priorFreezeSummary.freeze_wave_dir) lines.push(`- Immutable archive: \`${priorFreezeSummary.freeze_wave_dir}\``);
    if (priorFreezeSummary.snapshot_id) lines.push(`- Snapshot ID: \`${priorFreezeSummary.snapshot_id}\``);
    if (priorFreezeSummary.has_method_deliverable !== undefined) {
      lines.push(
        `- Method deliverable: \`has_method_deliverable=${Boolean(priorFreezeSummary.has_method_deliverable)}\`, \`has_w1_diff=${Boolean(priorFreezeSummary.has_w1_diff)}\`, \`a1_files=${JSON.stringify(priorFreezeSummary.a1_files || [])}\``
      );
    }
    if (Number(priorFreezeSummary.negative_findings_count || 0) > 0) {
      lines.push(`- Archived negative findings: \`${priorFreezeSummary.negative_findings_count}\``);
    }
    if (Array.isArray(priorFreezeSummary.changed_files) && priorFreezeSummary.changed_files.length > 0) {
      lines.push(`- Worktree modified files: ${JSON.stringify(priorFreezeSummary.changed_files)}`);
    }
    if (Array.isArray(priorFreezeSummary.added_files) && priorFreezeSummary.added_files.length > 0) {
      lines.push(`- Worktree added files: ${JSON.stringify(priorFreezeSummary.added_files)}`);
    }
    if (Array.isArray(priorFreezeSummary.dev_candidates) && priorFreezeSummary.dev_candidates.length > 0) {
      for (const dc of priorFreezeSummary.dev_candidates) {
        lines.push(
          `- Dev candidate evidence \`${dc.case_id}\`: window=${JSON.stringify(dc.reference_window_s)}, qualified=${dc.independent_replay?.physics_qualified}, scope=${dc.scope}`
        );
      }
    }
  }
  const cleanNotes = Array.isArray(priorAuditNotes) ? priorAuditNotes.map(x => String(x || '').trim()).filter(Boolean) : [];
  if (cleanNotes.length > 0) {
    lines.push('', '### Independent Review & Audit Facts');
    for (const n of cleanNotes) {
      lines.push(`- ${n}`);
    }
  }
  return lines.join('\n');
}
