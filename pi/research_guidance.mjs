/**
 * Pluggable Turn-0 physical corpus discovery & cross-task research guidance composer.
 *
 * Strictly unidirectional dependencies (zero imports from `./research.mjs`).
 * Responsibilities:
 * - Safely read and summarize `PHYSICAL_PANORAMA.json` (semantic-free physical inventory)
 *   and `CORPUS_INDEX.json` without symlink traversal or oversized reads.
 * - Invert Turn-0 gravity when a multimodal physical corpus is present (putting the physical
 *   data mine ahead of local dev cases and wiring `config.open_research_goal`).
 * - Guide scientific process (offline empirical discovery + leave-one-out cross-task validation)
 *   without ever prescribing representation form, neural training, or fixed schemas.
 */
import { existsSync, lstatSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { sep } from 'node:path';

export const MAX_CORPUS_INDEX_READ_BYTES = 2 * 1024 * 1024;

export function summarizePhysicalCorpusIndex(indexDoc) {
  if (!indexDoc || typeof indexDoc !== 'object' || Array.isArray(indexDoc) || !Array.isArray(indexDoc.entries) || indexDoc.entries.length === 0) {
    return null;
  }
  const entries = indexDoc.entries.filter(e => e && typeof e === 'object' && !Array.isArray(e));
  if (entries.length === 0) return null;
  const ids = entries.map(e => String(e.entry_id || e.rel_dir || '?')).filter(Boolean);
  const shownIds = ids.slice(0, 12);
  const idSuffix = ids.length > shownIds.length ? `, ... (+${ids.length - shownIds.length} more)` : '';
  const passedCount = entries.filter(e => e.objective_passed === true).length;
  const ctrlLabels = new Set();
  const arrayKeys = new Set();
  for (const e of entries) {
    if (e.controls && typeof e.controls === 'object' && !Array.isArray(e.controls)) {
      for (const lbl of Object.keys(e.controls)) ctrlLabels.add(lbl);
    }
    if (e.physics_fields && typeof e.physics_fields === 'object' && !Array.isArray(e.physics_fields)) {
      for (const pf of Object.values(e.physics_fields)) {
        if (pf && typeof pf === 'object' && !Array.isArray(pf) && pf.array_shapes && typeof pf.array_shapes === 'object' && !Array.isArray(pf.array_shapes)) {
          for (const ak of Object.keys(pf.array_shapes)) arrayKeys.add(ak);
        }
      }
    }
  }
  const sortedCtrls = [...ctrlLabels].sort();
  const sortedArrays = [...arrayKeys].sort().slice(0, 16);
  const arrSuffix = arrayKeys.size > sortedArrays.length ? `, ... (+${arrayKeys.size - sortedArrays.length})` : '';
  const summary = [
    `Physical corpus index at \`history/physical_corpus/CORPUS_INDEX.json\` (read via \`files.read\` / \`files.read_npz\`):`,
    `${entries.length} entries (${passedCount} objective_passed)`,
    `ids=[${shownIds.join(', ')}${idSuffix}]`,
    ...(sortedCtrls.length > 0 ? [`controls=[${sortedCtrls.join(', ')}]`] : []),
    ...(sortedArrays.length > 0 ? [`physics_arrays=[${sortedArrays.join(', ')}${arrSuffix}]`] : []),
  ].join(' | ');
  return summary.length <= 1200 ? summary : `${summary.slice(0, 1197)}...`;
}

export function summarizePhysicalCorpusPanorama(panoramaDoc) {
  if (
    !panoramaDoc
    || typeof panoramaDoc !== 'object'
    || Array.isArray(panoramaDoc)
    || Number(panoramaDoc.n_entries || 0) <= 0
  ) {
    return null;
  }
  const nEntries = Number(panoramaDoc.n_entries || 0);
  const nPassed = Number(panoramaDoc.n_objective_passed || 0);
  const nDiff = Number(panoramaDoc.n_paired_draft_and_passed || 0);
  const nMeshes = Number(panoramaDoc.total_geometry_meshes || 0);
  const nContacts = Number(panoramaDoc.total_contacts_recorded || 0);
  const dur = panoramaDoc.duration_s_stats && typeof panoramaDoc.duration_s_stats === 'object' ? panoramaDoc.duration_s_stats : {};
  const fSt = panoramaDoc.peak_wrist_force_n_stats && typeof panoramaDoc.peak_wrist_force_n_stats === 'object' ? panoramaDoc.peak_wrist_force_n_stats : {};
  const tSt = panoramaDoc.peak_wrist_torque_nm_stats && typeof panoramaDoc.peak_wrist_torque_nm_stats === 'object' ? panoramaDoc.peak_wrist_torque_nm_stats : {};
  const arrays = Array.isArray(panoramaDoc.available_physics_arrays) ? panoramaDoc.available_physics_arrays.slice(0, 16) : [];
  const arrExtra = Array.isArray(panoramaDoc.available_physics_arrays) && panoramaDoc.available_physics_arrays.length > arrays.length
    ? `, ... (+${panoramaDoc.available_physics_arrays.length - arrays.length})`
    : '';

  const parts = [
    `Semantic-free physical corpus panorama at \`history/physical_corpus/PHYSICAL_PANORAMA.json\` (load tensors via \`files.read_npz\`):`,
    `${nEntries} trajectories (${nPassed} objective_passed, ${nDiff} paired draft-vs-passed diffs)`,
    `hands_hist=${JSON.stringify(panoramaDoc.hand_count_histogram || {})}`,
    `objects_hist=${JSON.stringify(panoramaDoc.object_count_histogram || {})}`,
    `meshes=${nMeshes}, contacts=${nContacts}`,
  ];
  if (dur.min !== null && dur.min !== undefined && dur.max !== null && dur.max !== undefined) {
    parts.push(`duration_s=[${dur.min}..${dur.max}] (med=${dur.median})`);
  }
  if (fSt.max !== null && fSt.max !== undefined) {
    parts.push(`peak_wrist_force_n=[${fSt.min}..${fSt.max}]`);
  }
  if (tSt.max !== null && tSt.max !== undefined) {
    parts.push(`peak_wrist_torque_nm=[${tSt.min}..${tSt.max}]`);
  }
  if (arrays.length > 0) {
    parts.push(`physics_arrays=[${arrays.join(', ')}${arrExtra}]`);
  }
  const text = parts.join(' | ');
  return text.length <= 1200 ? text : `${text.slice(0, 1197)}...`;
}

export function buildRemoteCorpusReadScript(
  maxBytes = MAX_CORPUS_INDEX_READ_BYTES,
  fileName = 'CORPUS_INDEX.json',
) {
  const cap = Math.max(1, Math.floor(Number(maxBytes) || MAX_CORPUS_INDEX_READ_BYTES));
  const safeName = String(fileName || 'CORPUS_INDEX.json').replace(/[^A-Za-z0-9._-]/g, '');
  return [
    'import sys',
    'from pathlib import Path',
    'hist = Path(sys.argv[1])',
    'corp = hist / "physical_corpus"',
    `idx = corp / ${JSON.stringify(safeName)}`,
    'if hist.is_symlink() or corp.is_symlink() or idx.is_symlink() or not idx.is_file():',
    '    sys.exit(0)',
    'rh, ri = hist.resolve(), idx.resolve()',
    'try:',
    '    ri.relative_to(rh)',
    'except ValueError:',
    '    sys.exit(0)',
    `if idx.stat().st_size > ${cap}:`,
    '    sys.exit(0)',
    'sys.stdout.write(idx.read_text(encoding="utf-8"))',
  ].join('\n');
}

function readCorpusJsonFile(computeCfg, researchHistoryDir, fileName, { runSsh, shQuote }) {
  const histDir = String(researchHistoryDir || '');
  const corpusDir = `${histDir}/physical_corpus`;
  const targetPath = `${corpusDir}/${fileName}`;
  try {
    let rawTxt = '';
    if (computeCfg?.ssh_host) {
      const pyBin = String(computeCfg.python_bin || 'python3');
      const pyCheck = buildRemoteCorpusReadScript(MAX_CORPUS_INDEX_READ_BYTES, fileName);
      const out = runSsh(
        computeCfg.ssh_host,
        `${shQuote(pyBin)} -c ${shQuote(pyCheck)} ${shQuote(histDir)}`,
      );
      rawTxt = String(out.stdout || '').trim();
    } else {
      if (!existsSync(histDir) || lstatSync(histDir).isSymbolicLink()) return null;
      if (!existsSync(corpusDir) || lstatSync(corpusDir).isSymbolicLink()) return null;
      if (!existsSync(targetPath) || lstatSync(targetPath).isSymbolicLink()) return null;
      const st = statSync(targetPath);
      if (!st.isFile() || st.size > MAX_CORPUS_INDEX_READ_BYTES) return null;
      const realHist = realpathSync(histDir);
      const realTarget = realpathSync(targetPath);
      const prefix = realHist.endsWith(sep) ? realHist : `${realHist}${sep}`;
      if (!realTarget.startsWith(prefix)) return null;
      rawTxt = readFileSync(realTarget, 'utf8').trim();
    }
    if (!rawTxt) return null;
    return JSON.parse(rawTxt);
  } catch {
    return null;
  }
}

export function summarizeDevFailurePanorama(panoramaDoc) {
  if (
    !panoramaDoc
    || typeof panoramaDoc !== 'object'
    || Array.isArray(panoramaDoc)
    || Number(panoramaDoc.n_dev_slices || 0) <= 0
  ) {
    return null;
  }
  const nSlices = Number(panoramaDoc.n_dev_slices || 0);
  const condHist = panoramaDoc.failure_condition_histogram && typeof panoramaDoc.failure_condition_histogram === 'object'
    ? panoramaDoc.failure_condition_histogram
    : {};
  const mechHist = panoramaDoc.mechanism_histogram && typeof panoramaDoc.mechanism_histogram === 'object'
    ? panoramaDoc.mechanism_histogram
    : {};
  const durRange = Array.isArray(panoramaDoc.slice_duration_s_range) ? panoramaDoc.slice_duration_s_range : null;
  const parts = [
    `Tier-0 Dev failure panorama at \`history/DEV_FAILURE_PANORAMA.json\` (no reference solutions—real failing windows only):`,
    `${nSlices} failing dev slices`,
    `failure_conditions=${JSON.stringify(condHist)}`,
    `mechanisms=${JSON.stringify(mechHist)}`,
  ];
  if (durRange && durRange.length === 2) {
    parts.push(`slice_duration_s=[${durRange[0]}..${durRange[1]}]`);
  }
  const text = parts.join(' | ');
  return text.length <= 1200 ? text : `${text.slice(0, 1197)}...`;
}

export function buildRemoteHistoryJsonReadScript(
  maxBytes = MAX_CORPUS_INDEX_READ_BYTES,
  fileName = 'DEV_FAILURE_PANORAMA.json',
) {
  const cap = Math.max(1, Math.floor(Number(maxBytes) || MAX_CORPUS_INDEX_READ_BYTES));
  const safeName = String(fileName || 'DEV_FAILURE_PANORAMA.json').replace(/[^A-Za-z0-9._-]/g, '');
  return [
    'import sys',
    'from pathlib import Path',
    'hist = Path(sys.argv[1])',
    `target = hist / ${JSON.stringify(safeName)}`,
    'if hist.is_symlink() or target.is_symlink() or not target.is_file():',
    '    sys.exit(0)',
    'rh, rt = hist.resolve(), target.resolve()',
    'try:',
    '    rt.relative_to(rh)',
    'except ValueError:',
    '    sys.exit(0)',
    `if target.stat().st_size > ${cap}:`,
    '    sys.exit(0)',
    'sys.stdout.write(target.read_text(encoding="utf-8"))',
  ].join('\n');
}

function readHistoryRootJsonFile(computeCfg, researchHistoryDir, fileName, { runSsh, shQuote }) {
  const histDir = String(researchHistoryDir || '');
  const targetPath = `${histDir}/${fileName}`;
  try {
    let rawTxt = '';
    if (computeCfg?.ssh_host) {
      const pyBin = String(computeCfg.python_bin || 'python3');
      const pyCheck = buildRemoteHistoryJsonReadScript(MAX_CORPUS_INDEX_READ_BYTES, fileName);
      const out = runSsh(
        computeCfg.ssh_host,
        `${shQuote(pyBin)} -c ${shQuote(pyCheck)} ${shQuote(histDir)}`,
      );
      rawTxt = String(out.stdout || '').trim();
    } else {
      if (!existsSync(histDir) || lstatSync(histDir).isSymbolicLink()) return null;
      if (!existsSync(targetPath) || lstatSync(targetPath).isSymbolicLink()) return null;
      const st = statSync(targetPath);
      if (!st.isFile() || st.size > MAX_CORPUS_INDEX_READ_BYTES) return null;
      const realHist = realpathSync(histDir);
      const realTarget = realpathSync(targetPath);
      const prefix = realHist.endsWith(sep) ? realHist : `${realHist}${sep}`;
      if (!realTarget.startsWith(prefix)) return null;
      rawTxt = readFileSync(realTarget, 'utf8').trim();
    }
    if (!rawTxt) return null;
    return JSON.parse(rawTxt);
  } catch {
    return null;
  }
}

export function readResearchCorpusSummaries(computeCfg, researchHistoryDir, deps) {
  const panoramaDoc = readCorpusJsonFile(computeCfg, researchHistoryDir, 'PHYSICAL_PANORAMA.json', deps);
  const indexDoc = readCorpusJsonFile(computeCfg, researchHistoryDir, 'CORPUS_INDEX.json', deps);
  const devFailureDoc = readHistoryRootJsonFile(computeCfg, researchHistoryDir, 'DEV_FAILURE_PANORAMA.json', deps);
  return {
    panoramaLine: summarizePhysicalCorpusPanorama(panoramaDoc),
    indexLine: summarizePhysicalCorpusIndex(indexDoc),
    devFailurePanoramaLine: summarizeDevFailurePanorama(devFailureDoc),
  };
}

export function buildResearchOpeningPrompt({
  devIds = [],
  corpusPanoramaLine = null,
  corpusIndexLine = null,
  devFailurePanoramaLine = null,
  sourceLine = '',
  researchBudget = {},
  openResearchGoal = '',
  researchProtocol = '',
  evalScope = '',
  blindValCount = 0,
} = {}) {
  const normScope = String(evalScope || '').trim().toLowerCase();
  const normProto = String(researchProtocol || '').trim().toLowerCase();
  const isBlindProtocol = normScope === 'blind_val_loop' || normProto === 'cross_task_physics_discovery';
  const lines = [];

  if (typeof openResearchGoal === 'string' && openResearchGoal.trim()) {
    lines.push('### Research Mission', openResearchGoal.trim(), '');
  }

  // Invert Turn-0 gravity when physical corpus or Tier-0 dev failure panorama exists.
  if (devFailurePanoramaLine) {
    lines.push(devFailurePanoramaLine);
  }
  if (corpusPanoramaLine) {
    lines.push(corpusPanoramaLine);
  } else if (corpusIndexLine) {
    lines.push(corpusIndexLine);
  }

  if (isBlindProtocol) {
    const blindDesc = Number(blindValCount) > 0 ? `${Number(blindValCount)} unseen held-out blind validation task(s)` : 'unseen held-out blind validation tasks';
    lines.push(
      `Blind evaluation protocol (\`scope=${normScope || 'blind_val_loop'}\`): every frozen deliverable is evaluated by fresh cold-start Solvers on ${blindDesc} that you CANNOT inspect or fork. Wave feedback returns strictly aggregate cross-task metrics and anonymized failure-mode counts—overfitting local dev cases or timing thresholds will fail blind transfer.`,
      `Scientific workflow (process guidance ONLY—experience representation & trigger form are 100% yours to invent):`,
      `1. Empirical Cross-Task Discovery: inspect the physical corpus (\`history/physical_corpus/PHYSICAL_PANORAMA.json\`, \`physics_fields_*.npz\`, \`geometry/*.obj\`) and historical Pass-2 turn traces (\`feedback/observations/obs_*/TURN_LOG.md\`). Use leave-one-trajectory-out / cross-task validation (without relying on task or object names) to verify whether non-semantic physical, geometric, contact-topology, wrench-closure, motion-spectrum, or draft-vs-passed delta signals predict high-leverage solver decisions better than fixed defaults or text-only rules.`,
      `2. Model-Native Experience & Delivery: no neural encoder/decoder training is required and human readability is NOT required. Invent whatever compact, white-box, model-native representation, trigger, prior, or workbench upgrade lets a fresh cold-start model converge in minimal turns with zero regressions on unseen blind tasks (within bounded Turn-0 context). Submit evidenced negative findings (\`track="negative_finding"\`) honestly if a cross-task hypothesis fails leave-one-out verification.`,
    );
  }

  if (Array.isArray(devIds) && devIds.length > 0) {
    lines.push(
      isBlindProtocol
        ? `Authorized local training/sandbox cases (strictly disjoint from blind evaluation): ${JSON.stringify(devIds)}.`
        : `Authorized development cases: ${JSON.stringify(devIds)}.`,
    );
  } else {
    lines.push('Authorized local development cases: [] (corpus-and-observations discovery mode; inspect `history/physical_corpus/` and `feedback/observations/`).');
  }

  lines.push(
    `Read \`source/PROJECT.md\` for the live project map, mounted directories, cross-turn helper imports, dynamic \`materialize_case\` branching, and minimal runnable example.`,
  );
  if (corpusPanoramaLine && corpusIndexLine) {
    lines.push(`Full corpus index (with per-entry paths and array shapes): \`history/physical_corpus/CORPUS_INDEX.json\`.`);
  }
  if (sourceLine) {
    lines.push(sourceLine);
  }
  lines.push(
    `Budget: max_turns=${researchBudget.max_turns}, max_candidates=${researchBudget.max_candidates}, max_controlled_steps=${researchBudget.max_controlled_steps}.`,
    `Target high-leverage, task-agnostic primitives or workbench upgrades backed by real before-vs-after \`ctx.eval_native\` receipts across >=2 dev slices (the host records unforgeable per-.py SHA-256 \`eval_receipts\` in \`TRIALS.jsonl\`). Explicitly submit reusable deliverables for cold-start Solvers/Researchers (\`lab.submit(include=[...], include_workbench=True/False, track="method_workbench")\`), evidenced negative findings (\`lab.submit(track="negative_finding", ...)\`), and/or local dev verification trajectories (\`lab.submit(cand, case_id=..., track="dev_candidate")\`).`,
  );
  return lines.join('\n');
}
