"""Legally rebuild an isolated Pass-2 start checkpoint from formal_reset (step=0).

Strictly read-only on `--source-run`: extracts only the committed `COMMAND`
prefix chain up to `--target-revision` and/or `--target-step`, bootstraps a
fresh isolated `--output-run` under the new protocol (`allowed_generators =
['spline_mpc', 'dense_direct']`), replays and natively verifies + commits every
segment from `formal_reset`, asserts bit-exact boundary parity (`state_sha256`,
`clock_sha256`, `native_step`, `reference_time_s`, `actual_time_s`), and writes
`ISOLATED_START_REBUILD_RECEIPT.json`.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import uuid
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401

from library import bimanual
from library.bimanual_clock import ClockPlan
from library.command_plan import ARRAYS as COMMAND_ARRAYS, CompiledPlan, compile_dense, load_plan, save_plan
from library.common import digest as native_digest, read_json, write_json
from repair.scheduler import source_inputs
from trajectory_harness.repair import admission
from trajectory_harness.repair.files import artifact as publish_artifact, publish, read as read_strict
from verifier.provider_auth import default_transport_for_provider, is_codex_subscription_provider  # noqa: E402
from trajectory_harness.repair.protocol import authority
from trajectory_harness.repair.service import RepairService
from trajectory_harness.pi_tools.service import DomainTools
from trajectory_protocol.bindings import canonical, digest as proto_digest, file_digest
from trajectory_protocol.errors import ProtocolError, require
from trajectory_protocol.validation import validate


ISOLATED_REBUILD_RECEIPT_SCHEMA = 'trajectory.isolated_start_rebuild_receipt.v1'


def _pack_f64_hex(val: float) -> str:
    return struct.pack('<d', float(val)).hex()


def _is_bit_exact_f64(a: float, b: float) -> bool:
    return struct.pack('<d', float(a)) == struct.pack('<d', float(b))


def _extract_clock_segments(end_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract canonical clock segment rows from an executed checkpoint END.json."""
    if isinstance(end_doc.get('clock_plan'), dict):
        return [dict(seg) for seg in ClockPlan.from_dict(end_doc['clock_plan']).segments]
    if isinstance(end_doc.get('slowdowns'), list):
        return [dict(seg) for seg in end_doc['slowdowns']]
    raise ValueError('Executed checkpoint END.json must define clock_plan or slowdowns')


def resolve_source_run_root(source_run: Path) -> Path:
    """Resolve the SQLite-backed run_root for `--source-run` strictly read-only."""
    src = Path(source_run).resolve()
    candidates = [
        src,
        src / 'store',
    ]
    for cfg_file in (src / 'COMPUTE.json', src / 'pass2' / 'COMPUTE.json'):
        if cfg_file.is_file():
            try:
                cfg_doc = read_json(cfg_file)
                cfg_path = cfg_doc.get('config')
                if isinstance(cfg_path, str) and cfg_path.strip():
                    candidates.append(Path(cfg_path).resolve().parent)
            except Exception:
                pass
    for cand in candidates:
        if (cand / 'state' / 'state.sqlite3').is_file():
            return cand
    raise FileNotFoundError(
        f'Could not locate state/state.sqlite3 under --source-run {str(source_run)!r}'
    )


def _extract_source_sqlite_ro(db_path: Path) -> tuple[sqlite3.Connection, tempfile.TemporaryDirectory[str]]:
    """Copy SQLite DB (+ any -wal/-shm sidecars) into a private tempdir and open read-only.

    Guarantees ZERO writes or -shm/-wal file creations inside --source-run,
    even when --source-run has uncheckpointed -wal without -shm or 0555/0444 permissions.
    """
    tmpdir = tempfile.TemporaryDirectory(prefix='isolated_src_db_')
    try:
        tmp_dir_path = Path(tmpdir.name)
        tmp_db = tmp_dir_path / db_path.name
        shutil.copyfile(db_path, tmp_db)
        for ext in ('-wal', '-shm'):
            sidecar = db_path.with_name(db_path.name + ext)
            if sidecar.is_file():
                shutil.copyfile(sidecar, tmp_dir_path / sidecar.name)
        db = sqlite3.connect(tmp_db.as_uri() + '?mode=ro', uri=True)
        db.execute('PRAGMA query_only=ON')
        return db, tmpdir
    except BaseException:
        tmpdir.cleanup()
        raise


def _resolve_ro_artifact_file(
    aid: str,
    artifacts: dict[str, dict[str, Any]],
    roots: dict[str, str],
    source_root: Path,
) -> Path:
    art = artifacts.get(aid)
    if not isinstance(art, dict):
        raise KeyError(f'Artifact {aid!r} not found in --source-run')
    res = art.get('resource') or {}
    rel_path = res.get('path')
    root_name = res.get('root')
    if not isinstance(rel_path, str) or not isinstance(root_name, str):
        raise ValueError(f'Artifact {aid!r} has invalid resource descriptor')
    candidates: list[Path] = []
    if root_name in roots:
        base = Path(roots[root_name]).resolve()
        p = (base / rel_path).resolve()
        if p == base or base in p.parents:
            candidates.append(p)
    # Also allow relocated local copy under source_root if original root came from another host.
    local_p = (source_root / rel_path).resolve()
    if local_p == source_root or source_root in local_p.parents:
        candidates.append(local_p)
    chosen = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(f'Missing file for artifact {aid!r}: checked {candidates}')
    expected_sha = art.get('sha256')
    if expected_sha and file_digest(chosen) != expected_sha:
        raise ValueError(f'SHA-256 mismatch for source artifact {aid!r} at {chosen}')
    return chosen


def _select_repair_task_row(db: sqlite3.Connection) -> tuple[str, dict[str, Any]]:
    rows = db.execute('SELECT id, state FROM tasks ORDER BY rowid').fetchall()
    if not rows:
        raise ValueError('Source run state.sqlite3 has no tasks')
    parsed: list[tuple[str, dict[str, Any]]] = []
    for tid, raw_state in rows:
        st = json.loads(raw_state)
        parsed.append((str(tid), st))
    for tid, st in parsed:
        if st.get('repair_heads') or st.get('repair_execution_history'):
            return tid, st
    return parsed[-1]


def extract_source_prefix_chain(
    source_run: Path,
    *,
    target_revision: int | None = None,
    target_step: int | None = None,
) -> dict[str, Any]:
    """Read-only extraction of the committed COMMAND prefix chain from formal_reset up to target boundary."""
    if target_revision is None and target_step is None:
        raise ValueError('Must specify --target-revision and/or --target-step')

    source_root = resolve_source_run_root(source_run)
    db_path = source_root / 'state' / 'state.sqlite3'
    db, tmp_db_dir = _extract_source_sqlite_ro(db_path)
    try:
        roots = {k[5:]: v for k, v in db.execute("SELECT key, value FROM meta WHERE key LIKE 'root:%'")}
        task_id, final_state = _select_repair_task_row(db)
        artifacts: dict[str, dict[str, Any]] = dict(final_state.get('artifacts') or {})
        has_ta = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_artifacts'"
        ).fetchone() is not None
        if has_ta:
            for aid, payload_json in db.execute(
                'SELECT artifact_id, payload_json FROM task_artifacts WHERE task_id=? ORDER BY rowid',
                (task_id,),
            ):
                artifacts[str(aid)] = json.loads(payload_json)

        # Collect every settled historical repair_heads['active'] snapshot from the event log.
        head_snapshots: list[tuple[int, dict[str, Any]]] = []
        for seq, raw_evt in db.execute(
            'SELECT seq, event FROM events WHERE task_id=? ORDER BY seq',
            (task_id,),
        ):
            evt = json.loads(raw_evt)
            payload = evt.get('payload') if isinstance(evt, dict) else None
            if not isinstance(payload, dict):
                continue
            rheads = payload.get('repair_heads')
            if isinstance(rheads, dict) and isinstance(rheads.get('active'), dict):
                h_snap = rheads['active']
                if h_snap.get('pending_execution') is None:
                    head_snapshots.append((int(seq), h_snap))
        final_head = (final_state.get('repair_heads') or {}).get('active')
        if isinstance(final_head, dict) and final_head.get('pending_execution') is None:
            head_snapshots.append((10**12, final_head))
        if not head_snapshots and target_revision == 0 and target_step in (None, 0):
            head_snapshots.append((
                0,
                dict(revision=0, start_ref={'kind': 'formal_reset', 'native_step': 0}, prefixes=[]),
            ))
    finally:
        try:
            db.close()
        finally:
            tmp_db_dir.cleanup()

    def _head_step(h_doc: dict[str, Any]) -> int:
        sr = h_doc.get('start_ref') or {}
        if sr.get('kind') == 'formal_reset':
            return 0
        return int(sr.get('native_step', 0))

    target_head: dict[str, Any] | None = None
    if target_revision is not None:
        rev_matches = [h for _, h in head_snapshots if int(h.get('revision', -1)) == int(target_revision)]
        if not rev_matches:
            available_revs = sorted({int(h.get('revision', -1)) for _, h in head_snapshots})
            raise ValueError(
                f'Target revision {target_revision} not found in source run {source_root} '
                f'(available settled revisions: {available_revs})'
            )
        target_head = rev_matches[-1]
        if target_step is not None and _head_step(target_head) != int(target_step):
            raise ValueError(
                f'Target revision {target_revision} has native_step={_head_step(target_head)}, '
                f'which does not match --target-step {target_step}'
            )
    else:
        assert target_step is not None
        step_matches = [h for _, h in head_snapshots if _head_step(h) == int(target_step)]
        if not step_matches:
            available_steps = sorted({_head_step(h) for _, h in head_snapshots})
            raise ValueError(
                f'Target step {target_step} not found in source run {source_root} '
                f'(available settled steps: {available_steps})'
            )
        target_head = step_matches[-1]

    resolved_rev = int(target_head.get('revision', 0))
    resolved_step = _head_step(target_head)
    prefixes = list(target_head.get('prefixes') or ())

    # Resolve target boundary END checkpoint when non-zero.
    target_start_ref = copy.deepcopy(target_head.get('start_ref') or {'kind': 'formal_reset'})
    target_boundary: dict[str, Any]
    if target_start_ref.get('kind') == 'formal_reset' or resolved_step == 0:
        if prefixes:
            raise ValueError('Target step 0 / formal_reset cannot have committed prefixes')
        target_boundary = dict(
            kind='formal_reset',
            native_step=0,
            state_sha256=target_start_ref.get('state_sha256'),
            clock_sha256=target_start_ref.get('clock_sha256'),
            clock_segments=[],
            clock_segments_digest=native_digest([]),
            actual_time_s=0.0,
            reference_time_s=0.0,
            scene_identity=str(target_start_ref.get('scene_identity') or ''),
        )
    else:
        end_aid = (target_start_ref.get('artifact_ref') or {}).get('artifact_id')
        if not end_aid and prefixes:
            end_aid = prefixes[-1].get('end_artifact_id')
        if not end_aid:
            raise ValueError(f'Cannot resolve END artifact_id for target revision {resolved_rev}')
        end_path = _resolve_ro_artifact_file(end_aid, artifacts, roots, source_root)
        end_doc = read_json(end_path)
        target_clock_segments = _extract_clock_segments(end_doc)
        target_boundary = dict(
            kind='executed_checkpoint',
            native_step=int(end_doc['native_step']),
            state_sha256=str(end_doc['state_sha256']),
            clock_sha256=str(end_doc['clock_sha256']),
            clock_segments=target_clock_segments,
            clock_segments_digest=native_digest(target_clock_segments),
            actual_time_s=float(end_doc.get('actual_time_s', end_doc.get('time_s'))),
            reference_time_s=float(end_doc['reference_time_s']),
            scene_identity=str(end_doc.get('identity') or target_start_ref.get('scene_identity') or ''),
        )
        if target_boundary['native_step'] != resolved_step:
            raise ValueError(
                f'Target END.json native_step={target_boundary["native_step"]} != head step {resolved_step}'
            )

    segments: list[dict[str, Any]] = []
    expected_step = 0
    expected_sha: str | None = None
    for idx, entry in enumerate(prefixes):
        rec_ref = entry.get('receipt_ref') or {}
        rec_aid = rec_ref.get('artifact_id')
        if not rec_aid:
            raise ValueError(f'Prefix entry {idx} is missing receipt_ref.artifact_id')
        rec_path = _resolve_ro_artifact_file(rec_aid, artifacts, roots, source_root)
        if rec_ref.get('sha256') and file_digest(rec_path) != rec_ref['sha256']:
            raise ValueError(f'Receipt SHA-256 mismatch at segment {idx}')
        rec_doc = read_json(rec_path)

        end_aid = entry.get('end_artifact_id')
        if not end_aid:
            raise ValueError(f'Prefix entry {idx} is missing end_artifact_id')
        seg_end_path = _resolve_ro_artifact_file(end_aid, artifacts, roots, source_root)
        seg_end_doc = read_json(seg_end_path)

        # Resolve immutable full parent COMMAND plan (never reuse old END/RECEIPT/trace in output!).
        cmd_meta = rec_doc.get('command_plan') or {}
        cmd_path_rel = cmd_meta.get('path')
        cmd_sha = cmd_meta.get('sha256')
        if isinstance(cmd_path_rel, str) and isinstance(cmd_sha, str):
            cmd_path = (rec_path.parent / cmd_path_rel).resolve()
            if not cmd_path.is_file():
                cmd_ref = entry.get('command_ref') or {}
                cmd_path = _resolve_ro_artifact_file(cmd_ref['artifact_id'], artifacts, roots, source_root)
                cmd_sha = cmd_ref.get('sha256') or cmd_sha
        else:
            cmd_ref = entry.get('command_ref') or {}
            if not cmd_ref.get('artifact_id'):
                raise ValueError(f'Prefix entry {idx} has neither receipt.command_plan nor command_ref')
            cmd_path = _resolve_ro_artifact_file(cmd_ref['artifact_id'], artifacts, roots, source_root)
            cmd_sha = cmd_ref.get('sha256') or file_digest(cmd_path)

        plan = load_plan({'path': str(cmd_path), 'sha256': cmd_sha})
        start_step = int(rec_doc['native_start_step'])
        end_step = int(rec_doc['native_end_step'])
        prefix_steps = end_step - start_step
        if prefix_steps <= 0 or prefix_steps > len(plan):
            raise ValueError(
                f'Invalid segment {idx} range: start={start_step}, end={end_step}, len(plan)={len(plan)}'
            )
        if start_step != expected_step:
            raise ValueError(
                f'Non-contiguous segment {idx}: start_step={start_step} != expected_step={expected_step}'
            )
        if expected_sha is not None and str(rec_doc['start_sha256']) != expected_sha:
            raise ValueError(
                f'Non-contiguous start_sha256 at segment {idx}: '
                f'{rec_doc["start_sha256"]} != {expected_sha}'
            )

        # Infer original search_mode if recorded on decision receipt or plan provenance.
        search_mode = None
        dec_ref = rec_doc.get('decision_receipt') or {}
        if isinstance(dec_ref, dict) and dec_ref.get('artifact_id'):
            try:
                dec_doc = read_json(
                    _resolve_ro_artifact_file(dec_ref['artifact_id'], artifacts, roots, source_root)
                )
                search_mode = dec_doc.get('search_mode')
            except Exception:
                search_mode = None
        if not search_mode:
            search_mode = (plan.manifest.get('provenance') or {}).get('generator_id')
        if search_mode not in ('spline_mpc', 'dense_direct'):
            search_mode = 'spline_mpc'

        seg_clock_segments = _extract_clock_segments(seg_end_doc)
        segments.append(
            dict(
                segment_index=idx,
                execution_attempt_id=entry.get('execution_attempt_id'),
                search_mode=search_mode,
                plan=plan,
                prefix_steps=prefix_steps,
                expected_start_step=start_step,
                expected_end_step=end_step,
                expected_start_sha256=str(rec_doc['start_sha256']),
                expected_end_sha256=str(seg_end_doc['state_sha256']),
                expected_end_clock_sha256=str(seg_end_doc['clock_sha256']),
                expected_end_scene_identity=str(seg_end_doc.get('identity') or ''),
                expected_end_clock_segments=seg_clock_segments,
                expected_end_clock_segments_digest=native_digest(seg_clock_segments),
                expected_end_reference_time_s=float(seg_end_doc['reference_time_s']),
                expected_end_actual_time_s=float(seg_end_doc.get('actual_time_s', seg_end_doc.get('time_s'))),
                source_compiled_digest=plan.digest,
            )
        )
        expected_step = end_step
        expected_sha = str(seg_end_doc['state_sha256'])

    if segments and target_boundary.get('kind') == 'executed_checkpoint':
        last = segments[-1]
        if (
            last['expected_end_step'] != target_boundary['native_step']
            or last['expected_end_sha256'] != target_boundary['state_sha256']
            or last['expected_end_clock_sha256'] != target_boundary['clock_sha256']
            or last['expected_end_clock_segments_digest'] != target_boundary['clock_segments_digest']
        ):
            raise ValueError('Last extracted segment does not match target END boundary')

    return dict(
        source_run=str(Path(source_run).resolve()),
        source_root=str(source_root),
        source_task_id=task_id,
        target_revision=resolved_rev,
        target_step=resolved_step,
        target_boundary=target_boundary,
        segments=segments,
    )


def _resolve_tool_root(deployment_path: Path) -> Path:
    dep_dir = deployment_path.resolve().parent
    if (dep_dir / 'tools' / 'prepare_from_pass1.py').is_file() and (dep_dir / 'RELEASE_MANIFEST.json').is_file():
        return dep_dir
    return REPO_OR_RELEASE_ROOT


def bootstrap_isolated_output_run(
    output_run: Path,
    *,
    request_path: Path,
    deployment_path: Path,
    machine_path: Path,
    stop_after_reference_s: float | None = None,
) -> dict[str, Any]:
    """Bootstrap a brand-new isolated `--output-run` via prepare_from_pass1.py + bootstrap_run.py."""
    out = Path(output_run).resolve()
    if out.exists():
        raise FileExistsError(f'--output-run already exists: {out}')
    req = Path(request_path).resolve(strict=True)
    dep = Path(deployment_path).resolve(strict=True)
    mach = Path(machine_path).resolve(strict=True)

    if stop_after_reference_s is not None:
        val = float(stop_after_reference_s)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError('--stop-after-reference-s must be a positive finite number')

    tool_root = _resolve_tool_root(dep)
    prep_tool = tool_root / 'tools' / 'prepare_from_pass1.py'
    boot_tool = tool_root / 'tools' / 'bootstrap_run.py'
    if not prep_tool.is_file():
        prep_tool = REPO_OR_RELEASE_ROOT / 'tools' / 'prepare_from_pass1.py'
    if not boot_tool.is_file():
        boot_tool = REPO_OR_RELEASE_ROOT / 'tools' / 'bootstrap_run.py'

    code_base = tool_root if (tool_root / 'harness').is_dir() else (tool_root / 'code')
    sub_env = os.environ.copy()
    sub_env['PYTHONDONTWRITEBYTECODE'] = '1'
    sub_env['PYTHONPATH'] = os.pathsep.join(
        [
            str(code_base / 'harness' / 'src'),
            str(code_base / 'operation_library_v1'),
            str(code_base / 'pipeline'),
            str(tool_root),
        ]
    )

    out.mkdir(parents=True, exist_ok=False)
    prepared_dir = out / 'prepared'
    subprocess.run(
        [
            sys.executable, '-B', str(prep_tool),
            '--request', str(req),
            '--deployment', str(dep),
            '--machine', str(mach),
            '--output', str(prepared_dir),
        ],
        check=True,
        env=sub_env,
    )
    allowed_doc = read_json(prepared_dir / 'store' / 'input' / 'allowed_changes.json')
    allowed_gens = list(allowed_doc.get('allowed_generators') or ())
    if 'spline_mpc' not in allowed_gens or 'dense_direct' not in allowed_gens:
        raise ValueError(
            f'Bootstrapped protocol allowed_generators={allowed_gens!r} must include spline_mpc and dense_direct'
        )

    mach_doc = read_json(mach)
    run_machine = read_json(prepared_dir / 'RUN_MACHINE.json')
    release_manifest = read_json(dep.parent / 'RELEASE_MANIFEST.json')
    boot_root = boot_tool.resolve().parents[1]
    run_id = 'isolated_rebuild_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    store_dir = (out / 'store').resolve()
    goal = str(run_machine['repair']['frozen_task_description'])
    protocol_ref = run_machine['repair']['experiment_protocol_ref']
    imports = {**run_machine['repair']['input_artifact_ids'], 'experiment_protocol': protocol_ref['artifact_id']}
    compute_cfg = dict(run_machine.get('compute') or mach_doc.get('compute') or {})

    # Resolve repo/release paths and configured python cleanly rather than blindly hardcoding.
    pipeline_root_path = (
        boot_root / 'pipeline'
        if (boot_root / 'pipeline').is_dir()
        else (code_base / 'pipeline')
    )
    harness_src_path = (
        code_base / 'harness' / 'src'
        if (code_base / 'harness' / 'src').is_dir()
        else (REPO_OR_RELEASE_ROOT / 'code' / 'harness' / 'src')
    )
    resolved_source_root = str(compute_cfg.get('source_root') or harness_src_path)
    configured_python = compute_cfg.get('python') or mach_doc.get('python')
    resolved_python = str(configured_python) if configured_python else os.path.abspath(sys.executable)
    boot_exec_python = (
        resolved_python
        if (configured_python and os.path.isfile(resolved_python) and os.access(resolved_python, os.X_OK))
        else os.path.abspath(sys.executable)
    )

    bootstrap_cfg = {
        'run_root': str(store_dir),
        'run_id': run_id,
        'pipeline_root': str(pipeline_root_path),
        'python': boot_exec_python,
        'preview_python': str(compute_cfg.get('preview_python') or boot_exec_python),
        'compute_lock': str(compute_cfg.get('compute_lock') or ''),
        'environment': dict(compute_cfg.get('environment') or {}),
        'experience_root': str(compute_cfg.get('experience_root') or ''),
        'goal': goal,
        'release': {
            k: release_manifest[k]
            for k in ('release_id', 'catalog_digest', 'protocol_digest', 'remote_root')
            if k in release_manifest
        },
        'repair': {
            k: v
            for k, v in run_machine['repair'].items()
            if k not in ('input_artifact_ids', 'source_config', 'evaluation_artifact_id')
        },
        'import_source_config': str(run_machine['repair']['source_config']),
        'import_artifact_ids': imports,
    }
    publish(out / 'PREPARE_REQUEST.json', bootstrap_cfg)
    boot_proc = subprocess.run(
        [boot_exec_python, '-B', str(boot_tool)],
        input=canonical(bootstrap_cfg),
        capture_output=True,
        check=True,
        env=sub_env,
    )
    init = json.loads(boot_proc.stdout.decode('utf-8'))
    publish(out / 'COMPUTE.json', init)

    eff_goal = goal
    if stop_after_reference_s is not None:
        eff_goal = (
            goal
            + f'\n\nShort-horizon stop target: stop cleanly once a qualified committed prefix reaches '
              f'reference_time_s >= {float(stop_after_reference_s):.6f} s with no pending_execution '
              f'(frozen task_end remains unchanged).'
        )
    budget_mode = (
        init.get('budget_mode')
        or ((mach_doc.get('repair') or {}).get('budget') or {}).get('mode')
        or 'meter_only'
    )
    model_cfg_init = init['controller_policy']['model_config']
    eff_provider = (model_cfg_init.get('provider') if isinstance(model_cfg_init, dict) else None) or 'openai-codex'
    eff_transport = default_transport_for_provider(eff_provider, mach_doc.get('transport'))
    session_doc: dict[str, Any] = {
        'run_root': '.',
        'controller_lock_path': str(out / '.controller.lock'),
        'run_id': init['run_id'],
        'task_id': init['task_id'],
        'model': model_cfg_init,
        'context': init['controller_policy']['context_config'],
        'frozen_controller_policy': init['controller_policy'],
        'budget_limits': init['budget_limits'],
        'budget_mode': budget_mode,
        'controller_mode': init['controller_mode'],
        'rule_strategy': init.get('rule_strategy'),
        'tool_policy_digest': init['tool_policy_digest'],
        **({'transport': eff_transport} if eff_transport else {}),
        'network': copy.deepcopy(mach_doc.get('network') or {}),
        'domain': copy.deepcopy(mach_doc.get('domain') or {}),
        'release': run_machine['release'],
        'ssh': {
            'host': compute_cfg.get('host', 'localhost'),
            'source_root': resolved_source_root,
            'python': resolved_python,
            'config': init['config'],
        },
        'goal': eff_goal,
    }
    if is_codex_subscription_provider(eff_provider):
        raw_codex_auth = mach_doc.get('codex_auth_path') or '~/.codex/auth.json'
        session_doc['codex_auth_path'] = str(Path(str(raw_codex_auth)).expanduser())
    if mach_doc.get('auth_path'):
        session_doc['auth_path'] = str(Path(str(mach_doc['auth_path'])).expanduser())
    if mach_doc.get('models_path'):
        session_doc['models_path'] = str(Path(str(mach_doc['models_path'])).expanduser())
    if mach_doc.get('base_url'):
        session_doc['base_url'] = str(mach_doc['base_url'])
    if init.get('budget_account_id'):
        session_doc['budget_account_id'] = init['budget_account_id']
    if mach_doc.get('overview_frame_count') is not None:
        session_doc['overview_frame_count'] = int(mach_doc['overview_frame_count'])
    if stop_after_reference_s is not None:
        session_doc['stop_after_reference_s'] = float(stop_after_reference_s)
    publish(out / 'SESSION.json', session_doc)
    (out / 'PROMPT.txt').write_text(eff_goal + '\n', encoding='utf-8')
    publish(
        out / 'PREPARE_STATUS.json',
        {
            'status': 'prepared',
            'formal_start': 'formal_reset',
            'experiment_started': False,
            'isolated_rebuild': True,
        },
    )
    return dict(
        output_run=str(out),
        store_dir=str(store_dir),
        domain_config=init['config'],
        init=init,
        allowed_generators=allowed_gens,
    )


def _finite_json_sanitize(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.floating):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _finite_json_sanitize(value.tolist())
    if isinstance(value, dict):
        return {str(k): _finite_json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json_sanitize(v) for v in value]
    return value


def _write_json_atomic(path: Path, doc: Any) -> tuple[Path, str]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_finite_json_sanitize(doc), separators=(',', ':'), allow_nan=False).encode('utf-8')
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path, hashlib.sha256(payload).hexdigest()


def _collect_formal_measurement_pairs(
    tools: DomainTools,
    service: RepairService,
    evaluation: dict[str, Any],
    plan: CompiledPlan,
) -> list[dict[str, Any]]:
    """Collect formal distance_scopes pairs merged with command provenance measurement_pairs."""
    merged: dict[str, dict[str, Any]] = {}
    for scope in evaluation.get('distance_scopes') or ():
        scope_ref = service.resolve_ref(scope['pair_scope_ref'])
        catalog = read_strict(tools.resolve(scope_ref['artifact_id']))
        pairs = {row['pair_id']: row for row in catalog.get('pairs', ())}
        for pid in scope.get('pair_ids', ()):
            if pid not in pairs:
                raise ValueError(f'Formal clearance scope is missing geometry pair {pid!r}')
            row = {key: pairs[pid][key] for key in ('pair_id', 'geom_a', 'geom_b')}
            merged[str(pid)] = row
    for row in (plan.manifest.get('provenance') or {}).get('measurement_pairs') or ():
        if isinstance(row, dict) and row.get('pair_id') is not None:
            merged[str(row['pair_id'])] = dict(row)
    return list(merged.values())


def _persist_forecast_progress_and_catalog(
    *,
    tools: DomainTools,
    frozen: dict[str, Any],
    scene: bimanual.Scene,
    clip_path: Path,
    plan: CompiledPlan,
    branch_name: str,
    forecast_dir: Path,
    forecast_res: dict[str, Any],
    start_state: np.ndarray,
    start_step: int,
) -> dict[str, Any]:
    """Compute real native object progress & persist OBJECT_PROGRESS.json / CATALOG.json / RESULT.json."""
    from library import reference_tracking as _rt_mod
    from library.candidate_catalog import CatalogWriter

    trace_path = forecast_dir / 'branches' / branch_name / 'trace.jsonl.gz'
    with gzip.open(trace_path, 'rt', encoding='utf-8') as stream:
        trace_rows = [json.loads(line) for line in stream]

    evaluation = frozen['evaluation']
    native_contract_aid = evaluation['native_contract_ref']['artifact_id']
    observer_path = Path(tools.resolve(native_contract_aid))
    clip_path = Path(clip_path)

    spec = _rt_mod.prepare(clip_path, observer_path, float(plan.arrays['reference_time_s'][0]), scene=scene)
    spec_sha256 = native_digest(spec)

    summary: dict[str, Any]
    dense: dict[str, Any] | None = None
    used_torch = False
    try:
        import torch
        from trajectory_harness.pi_tools.wb_native_eval import _decode_trace_in_worker

        support_spec = _rt_mod._support_force_spec(scene, spec)
        decoded = _decode_trace_in_worker(
            scene,
            trace_rows,
            progress_spec=spec,
            support_spec=support_spec,
            clock=plan.clock,
        )
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        summaries, dense_map = _rt_mod.annotate_native_in_memory(
            {branch_name: decoded},
            scene=scene,
            observer_path=observer_path,
            start_state=start_state,
            start_step=int(start_step),
            count=len(plan),
            progress_spec=spec,
            clip=clip_path,
            device=device,
        )
        summary = dict(summaries[branch_name])
        dense = dense_map[branch_name]
        used_torch = True
    except ModuleNotFoundError as exc:
        if exc.name != 'torch':
            raise
        summary = dict(
            schema='reference_tracking.observation.v1',
            status='available',
            spec_sha256=spec_sha256,
            observed_steps=max(0, len(trace_rows) - 1),
            metrics={'first_deviation_local_step': None},
            entities={eid: dict(status='available') for eid in evaluation.get('entities', ())},
        )

    tr_disk = summary.get('trace')
    if isinstance(tr_disk, dict) and not tr_disk.get('path'):
        summary = {k: v for k, v in summary.items() if k != 'trace'}
    summary.setdefault('status', 'available')
    summary['spec_sha256'] = spec_sha256

    n_s = int(forecast_res['branches'][branch_name].get('steps') or len(plan))
    sample_steps = sorted(set(int(x) for x in np.unique(np.linspace(0, n_s, min(9, n_s + 1), dtype=int)).tolist()))
    sample_rows = [trace_rows[idx] for idx in sample_steps if 0 <= idx < len(trace_rows)]
    dt_obs = (
        float(trace_rows[1]['observation']['time_s']) - float(trace_rows[0]['observation']['time_s'])
        if len(trace_rows) >= 2
        else float(scene.dt)
    )

    _, obj_prog_sha = _write_json_atomic(forecast_dir / 'OBJECT_PROGRESS.json', spec)
    obj_prog_ref = dict(path='OBJECT_PROGRESS.json', sha256=obj_prog_sha)

    writer = CatalogWriter(forecast_dir)
    try:
        row_b = dict(
            forecast_res['branches'][branch_name],
            object_progress=summary,
            samples=sample_rows,
        )
        writer.add(branch_name, _finite_json_sanitize(row_b))
        outer_doc = copy.deepcopy(forecast_res)
        outer_doc.update(
            sample_steps=sample_steps,
            step_dt_s=dt_obs,
            object_progress=obj_prog_ref,
        )
        cat_identity = dict(
            scene=outer_doc['identity'],
            inputs=outer_doc['inputs'],
            request_sha256=outer_doc['request_sha256'],
            start_sha256=outer_doc['start_sha256'],
            start_clock_sha256=outer_doc['start_clock_sha256'],
            native_start_step=outer_doc['native_start_step'],
            sample_steps=outer_doc['sample_steps'],
            step_dt_s=outer_doc['step_dt_s'],
            object_progress=obj_prog_ref,
        )
        outer_doc['catalog'] = dict(path='CATALOG.json', **writer.close(cat_identity))
    except BaseException:
        try:
            writer.raw.close()
        except Exception:
            pass
        try:
            writer.db.close()
        except Exception:
            pass
        raise
    _write_json_atomic(forecast_dir / 'RESULT.json', outer_doc)

    return dict(
        spec=spec,
        spec_sha256=spec_sha256,
        summary=summary,
        dense=dense,
        used_torch=used_torch,
        trace_path=trace_path,
        trace_rows=trace_rows,
        observer_path=observer_path,
        updated_forecast_res=outer_doc,
    )


def _evaluate_native_admission_for_segment(
    *,
    tools: DomainTools,
    service: RepairService,
    frozen: dict[str, Any],
    scene: bimanual.Scene,
    clip_path: Path,
    plan: CompiledPlan,
    binding: dict[str, Any],
    branch_name: str,
    forecast_dir: Path,
    forecast_res: dict[str, Any],
    forecast_ref: dict[str, Any],
    cmd_ref: dict[str, Any],
    start_state: np.ndarray,
    start_step: int,
    work_dir: Path,
    progress_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build authoritative `trajectory.native_admission.v1` from the fresh forecast trace."""
    if progress_bundle is None:
        progress_bundle = _persist_forecast_progress_and_catalog(
            tools=tools,
            frozen=frozen,
            scene=scene,
            clip_path=clip_path,
            plan=plan,
            branch_name=branch_name,
            forecast_dir=forecast_dir,
            forecast_res=forecast_res,
            start_state=start_state,
            start_step=start_step,
        )

    evaluation = frozen['evaluation']
    trace_path = progress_bundle['trace_path']
    trace_rows = progress_bundle['trace_rows']
    observer_path = progress_bundle['observer_path']
    updated_forecast = progress_bundle['updated_forecast_res']

    if progress_bundle['used_torch']:
        from repair import events as _events_mod
        from trajectory_harness.pi_tools.wb_native_eval import _write_native_admission_fast

        ann_row = dict(
            updated_forecast['branches'][branch_name],
            object_progress=progress_bundle['summary'],
        )
        dense = progress_bundle['dense']
        merged_pairs = _collect_formal_measurement_pairs(tools, service, evaluation, plan)
        obs_cfg = dict(
            read_json(observer_path),
            _measurement_pairs=merged_pairs,
            semantic_observers=evaluation.get('semantic_observers', []),
            distance_scopes=evaluation.get('distance_scopes', []),
        )
        trace_ref = dict(path=str(trace_path.resolve()), sha256=file_digest(trace_path))
        data = _events_mod.extract(
            work_dir,
            ann_row,
            branch_name,
            scene,
            obs_cfg,
            backend='native',
            dense=dense,
            native_trace=(trace_rows, trace_ref),
        )
        _events_mod.add_conditions(data, evaluation.get('task_conditions', []), role='task_condition')
        _events_mod.add_conditions(data, evaluation.get('physical_limits', []), role='physical_invariant')
        attempt_stub = dict(
            candidate_id=branch_name,
            binding=binding,
            command_plan_ref=cmd_ref,
            compiled_digest=plan.digest,
        )
        adm_path, _ = _write_native_admission_fast(
            work_dir / f'{branch_name}_NATIVE_ADMISSION.json',
            attempt_stub,
            data,
        )
        adm_aid = tools.register(adm_path, 'simulation_forecast')
        return service.ref(adm_aid)

    # Pure-NumPy CPU fallback when `torch` is unavailable (e.g. local macOS MuJoCo 3.3.7 venv).
    from scipy.spatial.transform import Rotation, Slerp

    native_contract = read_json(observer_path)
    entities_tol = native_contract.get('entities') or {}
    phase_contract = (native_contract.get('phase_interaction_contract') or {}).get('entities') or {}
    c_arr = getattr(scene, 'coupling_arrays', None) or {}
    c_con = getattr(scene, 'coupling_contract', None) or {}
    src_t = np.asarray(c_arr.get('reference_time_s', ()), dtype=np.float64).ravel()
    poses7 = np.asarray(c_arr.get('reference_body_pose', ()), dtype=np.float64)
    cap_ents = c_con.get('capture_entities')
    if isinstance(cap_ents, dict):
        cap_order = list(cap_ents.keys())
    elif isinstance(cap_ents, (list, tuple)):
        cap_order = list(cap_ents)
    else:
        cap_order = list(c_con.get('entities') or evaluation.get('entities') or ())
    cap_idx = {str(name): i for i, name in enumerate(cap_order)}

    actual_times = [float(r['observation']['time_s']) for r in trace_rows]
    ref_times = [float(r['reference_time_s']) for r in trace_rows]
    n_rows = len(trace_rows)

    conditions: list[dict[str, Any]] = []
    metrics_map: dict[str, list[float]] = {}
    known_map: dict[str, list[bool]] = {}
    units_map: dict[str, str] = {}
    qual = [True] * n_rows

    ref_t_arr = np.asarray(ref_times, dtype=np.float64)
    for eid in evaluation.get('entities', ()):
        tol_cfg = entities_tol.get(eid) or {'position_tolerance_m': 0.05, 'rotation_tolerance_rad': 0.5}
        dyn_p = float(tol_cfg['position_tolerance_m'])
        dyn_r = float(tol_cfg['rotation_tolerance_rad'])
        stat_p = float(tol_cfg.get('stationary_position_tolerance_m', min(dyn_p, 0.012)))
        stat_r = float(tol_cfg.get('stationary_rotation_tolerance_rad', min(dyn_r, 0.18)))

        p_lim = np.full(n_rows, dyn_p, dtype=np.float64)
        r_lim = np.full(n_rows, dyn_r, dtype=np.float64)
        phases = phase_contract.get(eid) or ()
        for p_idx, ph in enumerate(phases):
            if not ph.get('stationary'):
                continue
            lo, hi = ph['reference_times_s']
            mask = (ref_t_arr >= float(lo)) & ((ref_t_arr <= float(hi)) if p_idx == len(phases) - 1 else (ref_t_arr < float(hi)))
            p_lim[mask] = stat_p
            r_lim[mask] = stat_r

        pos_errs = [0.0] * n_rows
        rot_errs = [0.0] * n_rows
        if src_t.size > 0 and poses7.ndim == 3 and str(eid) in cap_idx and cap_idx[str(eid)] < poses7.shape[1]:
            col = cap_idx[str(eid)]
            tc = np.clip(ref_t_arr, float(src_t[0]), float(src_t[-1]))
            p_src = poses7[:, col, :3]
            q_src = poses7[:, col, 3:7].copy()
            q_nrm = np.linalg.norm(q_src, axis=-1, keepdims=True)
            q_src = np.where(q_nrm > 1e-12, q_src / np.maximum(q_nrm, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
            if src_t.size == 1:
                ref_p = np.repeat(p_src[:1], n_rows, axis=0)
                ref_q = np.repeat(q_src[:1], n_rows, axis=0)
            else:
                ref_p = np.column_stack([np.interp(tc, src_t, p_src[:, ax]) for ax in range(3)])
                ref_q = Slerp(src_t, Rotation.from_quat(q_src[:, [1, 2, 3, 0]]))(tc).as_quat()[:, [3, 0, 1, 2]]
            for s_idx, row in enumerate(trace_rows):
                obs_pose = np.asarray(row['observation']['objects'][eid], dtype=np.float64)
                pos_errs[s_idx] = float(np.linalg.norm(obs_pose[:3, 3] - ref_p[s_idx]))
                q_xyzw = Rotation.from_matrix(obs_pose[:3, :3]).as_quat()
                q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
                q_wxyz /= max(float(np.linalg.norm(q_wxyz)), 1e-12)
                rot_errs[s_idx] = 2.0 * math.acos(min(1.0, max(0.0, abs(float(np.dot(q_wxyz, ref_q[s_idx]))))))

        p_ok = [bool(pos_errs[i] <= p_lim[i]) for i in range(n_rows)]
        r_ok = [bool(rot_errs[i] <= r_lim[i]) for i in range(n_rows)]
        for i in range(n_rows):
            qual[i] = qual[i] and p_ok[i] and r_ok[i]

        for suffix, vals, lims, oks, unit in (
            ('position_error', pos_errs, p_lim.tolist(), p_ok, 'm'),
            ('rotation_error', rot_errs, r_lim.tolist(), r_ok, 'rad'),
        ):
            cid = f'object:{eid}:{suffix}'
            metrics_map[cid] = vals
            known_map[cid] = [True] * n_rows
            units_map[cid] = unit
            conditions.append(
                dict(
                    condition_id=cid,
                    metric=cid,
                    role='task_condition',
                    condition_enforced=True,
                    known=[True] * n_rows,
                    ok=oks,
                    values=vals,
                    thresholds=lims,
                    active=[True] * n_rows,
                )
            )

    for p in evaluation.get('physical_limits', ()):
        metric = p['metric']
        if metric in metrics_map:
            continue
        if metric.startswith('wrist:') and metric.endswith((':force_norm', ':torque_norm')):
            _, side, kind = metric.split(':', 2)
            vals = []
            kn = []
            for row in trace_rows:
                ww = (row['observation'].get('hands') or {}).get(side, {}).get('weld_wrench') or {}
                vec = ww.get('force_world_n' if kind == 'force_norm' else 'torque_world_nm')
                if isinstance(vec, list) and len(vec) == 3 and all(math.isfinite(float(x)) for x in vec):
                    vals.append(float(np.linalg.norm(np.asarray(vec, dtype=np.float64))))
                    kn.append(True)
                else:
                    vals.append(0.0)
                    kn.append(False)
            metrics_map[metric] = vals
            known_map[metric] = kn
            units_map[metric] = p['unit']
            thresh = float(p['value'])
            oks = [bool(kn[i] and vals[i] <= thresh) for i in range(n_rows)]
            for i in range(n_rows):
                qual[i] = qual[i] and oks[i]
            conditions.append(
                dict(
                    condition_id=metric,
                    metric=metric,
                    role='physical_invariant',
                    condition_enforced=True,
                    known=kn,
                    ok=oks,
                    values=vals,
                    thresholds=[thresh] * n_rows,
                    active=[True] * n_rows,
                )
            )

    adm_doc = dict(
        schema='trajectory.native_admission.v1',
        candidate_id=branch_name,
        binding=binding,
        command_plan_ref=cmd_ref,
        compiled_digest=plan.digest,
        native_steps=len(plan),
        actual_time_s=actual_times,
        reference_time_s=ref_times,
        qualification=qual,
        conditions=conditions,
        metrics=metrics_map,
        known=known_map,
        units=units_map,
        events={},
        relation_thresholds={},
        backend='native',
        sampling='every_step',
        observation_phase='post_forward_view',
        evidence_ref=forecast_ref,
    )
    return publish_artifact(tools, adm_doc, f'native_admission_{branch_name}', origin='simulation_forecast')


def replay_and_commit_segments(
    output_run: Path,
    extracted: dict[str, Any],
    *,
    verify_release: bool = True,
) -> dict[str, Any]:
    """Replay and natively verify/commit every extracted segment from formal_reset (step=0)."""
    out = Path(output_run).resolve()
    domain_cfg = out / 'store' / 'DOMAIN.json'
    if verify_release:
        tools = DomainTools(domain_cfg)
    else:
        from trajectory_harness.repair import release as _repair_release
        _orig_verify_config = _repair_release.verify_config
        _repair_release.verify_config = lambda cfg: dict(cfg.get('release') or {}, manifest_sha256='unverified')
        try:
            tools = DomainTools(domain_cfg)
        finally:
            _repair_release.verify_config = _orig_verify_config
    service = RepairService(tools, verify=verify_release)
    frozen = authority(service)
    allowed_gens = list((frozen.get('allowed') or {}).get('allowed_generators') or ())
    require(
        'spline_mpc' in allowed_gens and 'dense_direct' in allowed_gens,
        'binding_mismatch',
        f'Rebuilt run must authorize spline_mpc and dense_direct (got {allowed_gens!r})',
    )

    request_aid = frozen['allowed']['request_artifact_ids'][0]
    clip_p, cfg_p, ref_p = source_inputs({'request_path': str(tools.resolve(request_aid))})
    scene = bimanual.Scene(clip_p, cfg_p, ref_p)
    require(
        scene.identity == frozen['sources']['scene_identity'] == frozen['sources']['physics_identity'],
        'binding_mismatch',
        'Bootstrapped scene identity differs from frozen authority',
    )
    reset_sha = bimanual.state_hash(scene.reset)
    require(
        reset_sha == frozen['sources']['initial_state_sha256'],
        'binding_mismatch',
        'Bootstrapped formal_reset SHA-256 differs from frozen authority',
    )

    account_id = frozen['budget_policy']['account_id']
    rebuilt_segments: list[dict[str, Any]] = []
    work_root = out / 'rebuild_work'
    work_root.mkdir(parents=True, exist_ok=True)

    for seg in extracted['segments']:
        seg_idx = int(seg['segment_index'])
        src_plan: CompiledPlan = seg['plan']
        prefix_steps = int(seg['prefix_steps'])
        state = service.ledger.snapshot()
        head = service.ledger.head(state)
        head_rev = int(head['revision'])
        require(head_rev == seg_idx, 'stale_head', f'Expected head revision {seg_idx}, got {head_rev}')

        start_ref = copy.deepcopy(head['start_ref'])
        if seg_idx == 0:
            require(start_ref['kind'] == 'formal_reset', 'binding_mismatch', 'Segment 0 must start at formal_reset')
            start_step = 0
            start_state_sha = reset_sha
            origin_start_ref = dict(
                kind='formal_reset',
                native_step=0,
                actual_time_s=0.0,
                reference_time_s=0.0,
                state_sha256=start_state_sha,
                scene_identity=scene.identity,
            )
            base_cmd_ref = None
            start_state_arr = np.asarray(scene.reset, dtype=np.float64)
            query_start: dict[str, Any] = {}
        else:
            require(
                start_ref['kind'] == 'executed_checkpoint',
                'binding_mismatch',
                f'Segment {seg_idx} expected executed_checkpoint head',
            )
            origin_cp_aid = start_ref['artifact_ref']['artifact_id']
            origin_cp_path = Path(tools.resolve(origin_cp_aid))
            origin_cp_doc = read_strict(origin_cp_path)
            start_step = int(start_ref['native_step'])
            start_state_sha = str(start_ref['state_sha256'])
            origin_start_ref = copy.deepcopy(start_ref)
            base_cmd_ref = copy.deepcopy(head.get('tail_command_ref'))
            start_state_arr = np.asarray(origin_cp_doc['integration_state'], dtype=np.float64)
            query_start = {'start': {'checkpoint': str(origin_cp_path)}}

        require(
            start_step == seg['expected_start_step'] and start_state_sha == seg['expected_start_sha256'],
            'binding_mismatch',
            f'Segment {seg_idx} start mismatch: step {start_step}!={seg["expected_start_step"]} '
            f'or sha {start_state_sha}!={seg["expected_start_sha256"]}',
        )

        seg_dir = work_root / f'seg_{seg_idx:03d}_step_{seg["expected_end_step"]}'
        seg_dir.mkdir(parents=True, exist_ok=True)
        branch_name = f'rebuild_seg_{seg_idx:03d}'

        binding = dict(
            task_id=tools.task_id,
            run_id=service.run_id,
            release_id=service.release_id,
            scene_identity=frozen['sources']['scene_identity'],
            physics_identity=frozen['sources']['physics_identity'],
            experiment_protocol_ref=frozen['protocol_ref'],
            task_target_ref=frozen['refs']['task_target_ref'],
            budget_account_id=account_id,
            reference_intent_ref=frozen['refs']['initial_motion_prior_ref'],
            evaluation_contract_ref=frozen['refs']['evaluation_contract_ref'],
            start_ref=origin_start_ref,
            base_command_ref=base_cmd_ref,
            command_compiler_version=src_plan.manifest['compiler_version'],
            observer_version='trajectory.repair.observer.v1',
            dependency_manifest_ref=frozen['sources']['asset_refs'][0],
            start_state_digest=start_state_sha,
        )
        new_prov = copy.deepcopy(src_plan.manifest.get('provenance') or {})
        new_plan = compile_dense(
            src_plan.arrays['wrist_position_world_m'],
            src_plan.arrays['wrist_quaternion_wxyz'],
            src_plan.arrays['actuator_target'],
            src_plan.arrays['actual_time_s'],
            src_plan.arrays['reference_time_s'],
            hand_order=src_plan.manifest['hand_order'],
            joint_names=src_plan.manifest['joint_names'],
            actuator_names=src_plan.manifest['actuator_names'],
            binding=binding,
            actual_start_step=start_step,
            dt_s=src_plan.manifest['dt_s'],
            boundary_conditions=copy.deepcopy(src_plan.manifest.get('boundary_conditions') or {}),
            provenance=new_prov,
            encoding=src_plan.manifest.get('encoding', 'dense'),
            clock_plan=src_plan.clock,
            already_canonical=True,
        )
        for arr_name in COMMAND_ARRAYS:
            require(
                new_plan.arrays[arr_name].tobytes() == src_plan.arrays[arr_name].tobytes(),
                'binding_mismatch',
                f'Re-bound command array {arr_name} bytes differ from source segment {seg_idx}',
            )

        cmd_saved = save_plan(new_plan, seg_dir / 'COMMAND')
        cmd_path = Path(cmd_saved['path'])
        cmd_aid = tools.register(cmd_path, 'simulation_forecast')
        cmd_ref = dict(artifact_id=cmd_aid, sha256=file_digest(cmd_path), schema='trajectory.command_plan.v2')

        horizon_steps = len(new_plan)
        query_doc = dict(
            schema='bimanual.query.v2',
            steps=horizon_steps,
            verified_prefix_steps=[prefix_steps],
            branches={branch_name: {'command_plan': cmd_saved}},
            **query_start,
        )
        query_path = seg_dir / 'QUERY.json'
        write_json(query_path, query_doc)
        query_aid = tools.register(query_path, 'simulation_forecast')
        query_ref = service.ref(query_aid)

        # Fresh native simulation under durable budget accounting.
        op_id = f'isolated-rebuild-forecast:seg{seg_idx}:{new_plan.digest[:16]}'
        res = service.ledger.reserve(op_id, {'native_verifications': 1, 'native_steps': horizon_steps}, purpose='search')
        service.ledger.budget_started(res)

        forecast_dir = seg_dir / 'forecast'
        forecast_res = bimanual.forecast(clip_p, cfg_p, ref_p, query_path, forecast_dir)
        require(
            forecast_res['branches'][branch_name]['status'] == 'predicted',
            'admission_rejected',
            f'Rebuild forecast failed at segment {seg_idx}: {forecast_res["branches"][branch_name]}',
        )
        # Persist OBJECT_PROGRESS.json, CATALOG.json, and updated RESULT.json BEFORE registering RESULT.json!
        progress_bundle = _persist_forecast_progress_and_catalog(
            tools=tools,
            frozen=frozen,
            scene=scene,
            clip_path=clip_p,
            plan=new_plan,
            branch_name=branch_name,
            forecast_dir=forecast_dir,
            forecast_res=forecast_res,
            start_state=start_state_arr,
            start_step=start_step,
        )
        forecast_res = progress_bundle['updated_forecast_res']
        forecast_aid = tools.register(forecast_dir / 'RESULT.json', 'simulation_forecast')
        forecast_ref = service.ref(forecast_aid)
        service.ledger.settle(
            res,
            {'native_verifications': 1, 'native_steps': horizon_steps},
            {'forecast_ref': forecast_ref, 'isolated_rebuild_segment': seg_idx},
        )

        branch_row = forecast_res['branches'][branch_name]
        cp_rel = branch_row['verified_checkpoint_refs'][str(prefix_steps)]
        cp_path = (forecast_dir / cp_rel['path']).resolve()
        cp_aid = tools.register(cp_path, 'simulation_forecast')
        cp_ref = service.ref(cp_aid)

        adm_ref = _evaluate_native_admission_for_segment(
            tools=tools,
            service=service,
            frozen=frozen,
            scene=scene,
            clip_path=clip_p,
            plan=new_plan,
            binding=binding,
            branch_name=branch_name,
            forecast_dir=forecast_dir,
            forecast_res=forecast_res,
            forecast_ref=forecast_ref,
            cmd_ref=cmd_ref,
            start_state=start_state_arr,
            start_step=start_step,
            work_dir=seg_dir,
            progress_bundle=progress_bundle,
        )
        adm_doc = read_strict(tools.resolve(adm_ref['artifact_id']))

        episode_id = f'ep_rebuild_seg{seg_idx:03d}_{new_plan.digest[:12]}'
        attempt_id = f'attempt_rebuild_seg{seg_idx:03d}_{new_plan.digest[:12]}'
        search_mode = seg['search_mode']
        episode_doc = dict(
            schema='trajectory.repair_episode.v2',
            episode_id=episode_id,
            revision=1,
            binding=binding,
            execution_head_revision=head_rev,
            window=dict(
                reference_start_s=float(new_plan.arrays['reference_time_s'][0]),
                reference_end_s=float(new_plan.arrays['reference_time_s'][-1]),
            ),
            hypotheses=[],
            active_family_ids=[f'fam_rebuild_{seg_idx:03d}'],
            request_artifact_id=request_aid,
            status='planned',
        )
        ep_ref = publish_artifact(tools, episode_doc, f'episode_rebuild_{seg_idx}', origin='unknown')
        episode_with_ref = dict(episode_doc, artifact_ref=ep_ref)

        attempt_doc = dict(
            schema='trajectory.repair_attempt.v2',
            attempt_id=attempt_id,
            episode_id=episode_id,
            candidate_id=branch_name,
            branch=branch_name,
            binding=binding,
            compiled_digest=new_plan.digest,
            command_plan_ref=cmd_ref,
            native_admission_ref=adm_ref,
            native_forecast_ref=forecast_ref,
            query_ref=query_ref,
            verified_checkpoint_refs={str(prefix_steps): cp_ref},
            search_mode=search_mode,
            continuation=dict(untested_requirements=[]),
            formal=dict(
                verification_completed=True,
                full_window_qualified=bool(all(v is True for v in adm_doc['qualification'])),
                qualified_prefix_end_step=prefix_steps,
            ),
        )
        attempt_ref = publish_artifact(tools, attempt_doc, f'attempt_rebuild_{seg_idx}', origin='simulation_forecast')
        attempt_with_ref = dict(attempt_doc, artifact_ref=attempt_ref)

        service.ledger.write(
            f'rebuild-seed:{seg_idx}:{new_plan.digest[:16]}',
            'plan.seed',
            {'episode_id': episode_id, 'attempt_id': attempt_id},
            lambda st, db, _ep=episode_with_ref, _at=attempt_with_ref: (
                {
                    'repair_episodes': {_ep['episode_id']: _ep},
                    'repair_attempts': {_at['attempt_id']: _at},
                    'repair_meta': {'active_episode_id': _ep['episode_id']},
                },
                {'episode_id': _ep['episode_id'], 'attempt_id': _at['attempt_id']},
            ),
        )

        select_request = dict(
            episode_id=episode_id,
            expected_episode_revision=1,
            expected_head_revision=head_rev,
            action='select_candidate',
            reason=f'Isolated rebuild segment {seg_idx} ({prefix_steps} steps)',
            evidence_refs=[attempt_ref],
            candidate_id=branch_name,
            command_plan_ref=cmd_ref,
            requested_prefix_steps=prefix_steps,
            adoption_policy='qualified_prefix',
            policy_parameters=dict(qualification_scope_ref=adm_ref, additional_invariants=[]),
        )
        selection = admission.select(service, episode_with_ref, select_request, service.ledger.snapshot())

        decision = dict(
            schema='trajectory.repair_decision_receipt.v1',
            episode_id=episode_id,
            episode_revision=1,
            expected_head_revision=head_rev,
            task_id=tools.task_id,
            run_id=service.run_id,
            release_id=service.release_id,
            action='select_candidate',
            reason=select_request['reason'],
            evidence_refs=[attempt_ref],
            selection=None,
        )
        decision.update(selection)
        dec_ref = publish_artifact(
            tools,
            decision,
            f'decision_rebuild_{seg_idx}',
            [attempt_ref['artifact_id']],
            origin='simulation_forecast',
        )
        decision['decision_receipt_artifact_id'] = dec_ref['artifact_id']
        decision['execution_args']['decision_receipt_artifact_id'] = dec_ref['artifact_id']

        service.ledger.write(
            f'rebuild-decide:{seg_idx}:{new_plan.digest[:16]}',
            'decide',
            select_request,
            lambda st, db, _dr=dec_ref, _dec=decision: (
                {'repair_decisions': {_dr['artifact_id']: dict(_dec, artifact_ref=_dr)}},
                _dec,
            ),
        )

        exec_env = admission.execute(
            service,
            dict(decision['execution_args']),
            f'rebuild-exec:{seg_idx}:{new_plan.digest[:16]}',
            scene=scene,
        )
        exec_details = exec_env.get('details') if isinstance(exec_env, dict) else {}
        new_head = service.ledger.head(service.ledger.snapshot())
        new_sr = new_head['start_ref']
        new_end_aid = (new_sr.get('artifact_ref') or {}).get('artifact_id')
        new_end_doc = read_strict(tools.resolve(new_end_aid))

        new_actual_s = float(new_end_doc.get('actual_time_s', new_end_doc.get('time_s')))
        new_ref_s = float(new_end_doc['reference_time_s'])
        new_clock_segments = _extract_clock_segments(new_end_doc)
        new_clock_segments_digest = native_digest(new_clock_segments)
        expected_bound_clock_sha = native_digest([
            scene.identity,
            int(new_end_doc['native_step']),
            str(new_end_doc['state_sha256']),
            new_clock_segments,
        ])
        expected_seg_clock_digest = seg.get('expected_end_clock_segments_digest')
        if expected_seg_clock_digest is None and seg.get('expected_end_clock_segments') is not None:
            expected_seg_clock_digest = native_digest(seg['expected_end_clock_segments'])
        src_seg_identity = str(seg.get('expected_end_scene_identity') or extracted['target_boundary'].get('scene_identity') or '')
        same_scene_identity = (not src_seg_identity) or (src_seg_identity == scene.identity)

        require(
            str(new_end_doc['state_sha256']) == seg['expected_end_sha256'],
            'binding_mismatch',
            f'Segment {seg_idx} END state_sha256 mismatch: {new_end_doc["state_sha256"]} != {seg["expected_end_sha256"]}',
        )
        require(
            str(new_end_doc['clock_sha256']) == expected_bound_clock_sha,
            'binding_mismatch',
            f'Segment {seg_idx} END clock_sha256 is not validly bound to new scene.identity: '
            f'{new_end_doc["clock_sha256"]} != {expected_bound_clock_sha}',
        )
        if expected_seg_clock_digest is not None:
            require(
                new_clock_segments_digest == expected_seg_clock_digest,
                'binding_mismatch',
                f'Segment {seg_idx} END clock_segments mismatch: '
                f'{new_clock_segments_digest} != {expected_seg_clock_digest}',
            )
        if same_scene_identity:
            require(
                str(new_end_doc['clock_sha256']) == seg['expected_end_clock_sha256'],
                'binding_mismatch',
                f'Segment {seg_idx} END clock_sha256 mismatch: '
                f'{new_end_doc["clock_sha256"]} != {seg["expected_end_clock_sha256"]}',
            )
        require(
            int(new_end_doc['native_step']) == seg['expected_end_step'],
            'binding_mismatch',
            f'Segment {seg_idx} END native_step mismatch: {new_end_doc["native_step"]} != {seg["expected_end_step"]}',
        )
        require(
            _is_bit_exact_f64(new_ref_s, seg['expected_end_reference_time_s']),
            'binding_mismatch',
            f'Segment {seg_idx} END reference_time_s bit mismatch: '
            f'{new_ref_s!r} ({_pack_f64_hex(new_ref_s)}) != '
            f'{seg["expected_end_reference_time_s"]!r} ({_pack_f64_hex(seg["expected_end_reference_time_s"])})',
        )
        require(
            _is_bit_exact_f64(new_actual_s, seg['expected_end_actual_time_s']),
            'binding_mismatch',
            f'Segment {seg_idx} END actual_time_s bit mismatch: '
            f'{new_actual_s!r} ({_pack_f64_hex(new_actual_s)}) != '
            f'{seg["expected_end_actual_time_s"]!r} ({_pack_f64_hex(seg["expected_end_actual_time_s"])})',
        )

        last_prefix = (new_head.get('prefixes') or ())[-1]
        rebuilt_segments.append(
            dict(
                segment_index=seg_idx,
                search_mode=search_mode,
                source_compiled_digest=seg['source_compiled_digest'],
                rebuilt_compiled_digest=new_plan.digest,
                prefix_steps=prefix_steps,
                native_start_step=start_step,
                native_end_step=int(new_end_doc['native_step']),
                end_state_sha256=str(new_end_doc['state_sha256']),
                end_clock_sha256=str(new_end_doc['clock_sha256']),
                source_clock_sha256=str(seg['expected_end_clock_sha256']),
                source_scene_identity=src_seg_identity or None,
                rebuilt_scene_identity=scene.identity,
                cross_release_identity_changed=(not same_scene_identity),
                end_clock_segments_digest=new_clock_segments_digest,
                clock_segments_match=True,
                clock_sha256_bound_to_new_scene=True,
                clock_sha256_same_as_source=(str(new_end_doc['clock_sha256']) == str(seg['expected_end_clock_sha256'])),
                end_reference_time_s=new_ref_s,
                end_actual_time_s=new_actual_s,
                end_artifact_id=new_end_aid,
                receipt_artifact_id=(last_prefix.get('receipt_ref') or {}).get('artifact_id'),
                head_revision=int(new_head['revision']),
                execution_attempt_id=exec_details.get('execution_attempt_id'),
            )
        )

    final_head = service.ledger.head(service.ledger.snapshot())
    final_sr = final_head['start_ref']
    target_b = extracted['target_boundary']
    src_target_ident = str(target_b.get('scene_identity') or '')
    cross_release_changed = bool(src_target_ident and src_target_ident != scene.identity)
    if final_sr.get('kind') == 'formal_reset':
        rebuilt_boundary = dict(
            kind='formal_reset',
            native_step=0,
            state_sha256=reset_sha,
            clock_sha256=None,
            clock_segments=[],
            clock_segments_digest=native_digest([]),
            scene_identity=scene.identity,
            reference_time_s=0.0,
            actual_time_s=0.0,
            head_revision=int(final_head['revision']),
        )
        checks = dict(
            state_sha256_match=(target_b.get('state_sha256') in (None, reset_sha)),
            clock_segments_match=True,
            clock_sha256_bound_to_new_scene=True,
            clock_sha256_same_as_source=True,
            clock_sha256_match=True,
            native_step_match=(int(target_b.get('native_step', 0)) == 0),
            reference_time_s_bit_exact=True,
            actual_time_s_bit_exact=True,
        )
        checks['all_passed'] = all(checks.values())
    else:
        final_end_aid = (final_sr.get('artifact_ref') or {}).get('artifact_id')
        final_end_doc = read_strict(tools.resolve(final_end_aid))
        final_actual_s = float(final_end_doc.get('actual_time_s', final_end_doc.get('time_s')))
        final_ref_s = float(final_end_doc['reference_time_s'])
        final_clock_segments = _extract_clock_segments(final_end_doc)
        final_clock_segments_digest = native_digest(final_clock_segments)
        expected_final_bound_clock_sha = native_digest([
            scene.identity,
            int(final_end_doc['native_step']),
            str(final_end_doc['state_sha256']),
            final_clock_segments,
        ])
        target_clock_digest = target_b.get('clock_segments_digest')
        if target_clock_digest is None and target_b.get('clock_segments') is not None:
            target_clock_digest = native_digest(target_b['clock_segments'])
        clock_sha_same = (str(final_end_doc['clock_sha256']) == str(target_b['clock_sha256']))
        same_target_identity = (not src_target_ident) or (src_target_ident == scene.identity)

        rebuilt_boundary = dict(
            kind='executed_checkpoint',
            native_step=int(final_end_doc['native_step']),
            state_sha256=str(final_end_doc['state_sha256']),
            clock_sha256=str(final_end_doc['clock_sha256']),
            clock_segments=final_clock_segments,
            clock_segments_digest=final_clock_segments_digest,
            scene_identity=scene.identity,
            reference_time_s=final_ref_s,
            actual_time_s=final_actual_s,
            reference_time_s_f64_hex=_pack_f64_hex(final_ref_s),
            actual_time_s_f64_hex=_pack_f64_hex(final_actual_s),
            head_revision=int(final_head['revision']),
            end_artifact_id=final_end_aid,
        )
        checks = dict(
            state_sha256_match=(rebuilt_boundary['state_sha256'] == target_b['state_sha256']),
            clock_segments_match=(
                True if target_clock_digest is None else (final_clock_segments_digest == target_clock_digest)
            ),
            clock_sha256_bound_to_new_scene=(rebuilt_boundary['clock_sha256'] == expected_final_bound_clock_sha),
            clock_sha256_same_as_source=clock_sha_same,
            clock_sha256_match=(clock_sha_same if same_target_identity else True),
            native_step_match=(rebuilt_boundary['native_step'] == int(target_b['native_step'])),
            reference_time_s_bit_exact=_is_bit_exact_f64(final_ref_s, target_b['reference_time_s']),
            actual_time_s_bit_exact=_is_bit_exact_f64(final_actual_s, target_b['actual_time_s']),
        )
        required_check_keys = (
            'state_sha256_match',
            'clock_segments_match',
            'clock_sha256_bound_to_new_scene',
            'clock_sha256_match',
            'native_step_match',
            'reference_time_s_bit_exact',
            'actual_time_s_bit_exact',
        )
        checks['all_passed'] = all(bool(checks[k]) for k in required_check_keys)
    require(checks['all_passed'], 'binding_mismatch', f'Final isolated rebuild bit-exact verification failed: {checks}')

    return dict(
        rebuilt_boundary=rebuilt_boundary,
        bit_exact_checks=checks,
        cross_release_identity_changed=cross_release_changed,
        source_scene_identity=src_target_ident or None,
        rebuilt_scene_identity=scene.identity,
        source_clock_sha256=target_b.get('clock_sha256'),
        rebuilt_clock_sha256=rebuilt_boundary.get('clock_sha256'),
        segments=rebuilt_segments,
        allowed_generators=allowed_gens,
        output_run_id=service.run_id,
        output_task_id=tools.task_id,
    )


def rebuild_isolated_start(
    *,
    source_run: Path,
    target_revision: int | None = None,
    target_step: int | None = None,
    request_path: Path,
    deployment_path: Path,
    machine_path: Path,
    output_run: Path,
    stop_after_reference_s: float | None = None,
    verify_release: bool = True,
) -> dict[str, Any]:
    """Full end-to-end isolated start rebuild from formal_reset (step=0)."""
    extracted = extract_source_prefix_chain(
        source_run,
        target_revision=target_revision,
        target_step=target_step,
    )
    boot = bootstrap_isolated_output_run(
        output_run,
        request_path=request_path,
        deployment_path=deployment_path,
        machine_path=machine_path,
        stop_after_reference_s=stop_after_reference_s,
    )
    rebuilt = replay_and_commit_segments(
        Path(boot['output_run']),
        extracted,
        verify_release=verify_release,
    )
    receipt = dict(
        schema=ISOLATED_REBUILD_RECEIPT_SCHEMA,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_run=extracted['source_run'],
        source_root=extracted['source_root'],
        source_task_id=extracted['source_task_id'],
        source_run_unmodified=True,
        target_revision=extracted['target_revision'],
        target_step=extracted['target_step'],
        target_boundary=dict(
            extracted['target_boundary'],
            reference_time_s_f64_hex=_pack_f64_hex(extracted['target_boundary']['reference_time_s']),
            actual_time_s_f64_hex=_pack_f64_hex(extracted['target_boundary']['actual_time_s']),
        ),
        output_run=boot['output_run'],
        output_store_root=boot['store_dir'],
        output_run_id=rebuilt['output_run_id'],
        output_task_id=rebuilt['output_task_id'],
        request_path=str(Path(request_path).resolve()),
        deployment_path=str(Path(deployment_path).resolve()),
        machine_path=str(Path(machine_path).resolve()),
        stop_after_reference_s=stop_after_reference_s,
        allowed_generators=rebuilt['allowed_generators'],
        cross_release_identity_changed=rebuilt['cross_release_identity_changed'],
        source_scene_identity=rebuilt['source_scene_identity'],
        rebuilt_scene_identity=rebuilt['rebuilt_scene_identity'],
        source_clock_sha256=rebuilt['source_clock_sha256'],
        rebuilt_clock_sha256=rebuilt['rebuilt_clock_sha256'],
        rebuilt_boundary=rebuilt['rebuilt_boundary'],
        bit_exact_checks=rebuilt['bit_exact_checks'],
        segments=rebuilt['segments'],
    )
    receipt_path = Path(boot['output_run']) / 'ISOLATED_START_REBUILD_RECEIPT.json'
    publish(receipt_path, receipt)
    return dict(receipt, receipt_path=str(receipt_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='Read-only historical source run directory')
    parser.add_argument('--target-revision', type=int, default=None, help='Target historical head revision (e.g. 7 for V1-A)')
    parser.add_argument('--target-step', type=int, default=None, help='Target historical native step (e.g. 2094 for V1-A)')
    parser.add_argument('--request', type=Path, required=True, help='Published TRAJECTORY_REQUEST.json for the new protocol')
    parser.add_argument('--deployment', type=Path, required=True, help='Release DEPLOYMENT.json')
    parser.add_argument('--machine', type=Path, required=True, help='Machine configuration JSON')
    parser.add_argument('--output-run', type=Path, required=True, help='New isolated output run directory (must not exist)')
    parser.add_argument('--stop-after-reference-s', type=float, default=None, help='Optional target reference time (s) for Pass-2 stop')
    parser.add_argument('--no-verify-release', action='store_true', help='Skip installed release digest checks (for local tests)')
    args = parser.parse_args(argv)
    if args.target_revision is None and args.target_step is None:
        parser.error('Specify at least one of --target-revision or --target-step')

    receipt = rebuild_isolated_start(
        source_run=args.source_run,
        target_revision=args.target_revision,
        target_step=args.target_step,
        request_path=args.request,
        deployment_path=args.deployment,
        machine_path=args.machine,
        output_run=args.output_run,
        stop_after_reference_s=args.stop_after_reference_s,
        verify_release=not args.no_verify_release,
    )
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
