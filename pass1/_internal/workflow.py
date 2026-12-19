from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .common import GateError, digest, identifier, load_clip, new_dir, read_json, sha256, write_json
from .prepare import source_quality
from . import work_part_review


def code_identity():
    root = Path(__file__).parent
    return digest({str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*.py'))})


def prerequisites(meta, config):
    missing = []
    scope = config.get('validation_scope', 'hardware_transfer')
    if scope not in ('hardware_transfer', 'model_simulation'):
        raise GateError('unknown_validation_scope', pending=True)
    for field in ('units_verified', 'coordinate_frame_verified', 'hand_sides_verified'):
        if meta.get('source_checks', {}).get(field) is not True:
            missing.append(field)
    for field in ('id', 'url'):
        if not meta.get('license', {}).get(field):
            missing.append('license_'+field)
    if meta.get('license', {}).get('usage_reviewed') is not True:
        missing.append('license_usage_review')
    if meta.get('source_checks', {}).get('hand_object_geometry_reviewed') is not True:
        missing.append('source_hand_object_geometry_review')
    for field in ('thresholds_reviewed', 'task_reviewed', 'scene_physics_reviewed'):
        if config.get(field) is not True:
            missing.append(field)
    model = config.get('model', {})
    if not model.get('expected_compiled_scene_sha256'):
        missing.append('compiled_scene_version_lock')
    target = config.get('target_model') if scope == 'model_simulation' else config.get('target_hardware')
    if not target or model.get('hardware_model') != target or not model.get('version'):
        missing.append('exact_target_model_version')
    if scope == 'hardware_transfer' and model.get('hardware_identity_verified') is not True:
        missing.append('hardware_identity_verification')
    if scope == 'hardware_transfer' and (not model.get('hands') or any(h.get('limits', {}).get('measured') is not True or
                                  not h.get('limits', {}).get('provenance') for h in model.get('hands', []))):
        missing.append('measured_hardware_limits')
    if scope == 'model_simulation' and (not model.get('hands') or any(
        not h.get('limits', {}).get('provenance') for h in model.get('hands', []))):
        missing.append('model_limit_provenance')
    if meta.get('initial_state_scope') not in ('full_operation', 'conditional_mid_operation'):
        missing.append('initial_state_scope')
    if not meta.get('objects'):
        missing.append('source_object_pose_and_assets')
    return missing


def run(folder, config_path, out):
    out = new_dir(out)
    start = time.monotonic()
    stage = 'intake'
    report = dict(schema_version=2, status='pending', drop_stage=None, drop_reason=None,
                  started=datetime.now(timezone.utc).isoformat(), code_identity=code_identity(),
                  python=platform.python_version(), source_clip=str(Path(folder).resolve()),
                  validation_level='not_validated', stage_results=[], reviewer=None)
    try:
        meta, a = load_clip(folder)
        report.update(clip_id=meta['clip_id'], source=meta['source'], license=meta['license'],
                      op_type=meta['op_type'], initial_state_scope=meta.get('initial_state_scope'),
                      source_clip_sha256=sha256(Path(folder)/'clip.json'),
                      input_trajectory_sha256=meta['trajectory_sha256'])
        config_path = Path(config_path).resolve()
        config = read_json(config_path)
        report['validation_scope'] = config.get('validation_scope', 'hardware_transfer')
        report['target_hardware'] = config.get('target_hardware')
        report['hardware_transfer_verified'] = False
        if report['validation_scope'] == 'model_simulation':
            report['hardware_transfer_pending'] = ['device_identity',
                                                   'measured_limits_and_controller', 'hardware_trial']
        report['work_part_contract'] = work_part_review.from_clip(meta, config)
        report['resolved_config'] = config
        report['config_path'] = str(config_path)
        report['config_sha256'] = sha256(config_path)
        report['pending_requirements'] = prerequisites(meta, config)
        stage = 'human_quality'
        metrics, reasons = source_quality(meta, a, config['source_quality'])
        report['source_metrics'] = metrics
        report['stage_results'].append(dict(stage=stage, reasons=reasons))
        if reasons:
            raise GateError(';'.join(reasons))
        if not a['valid'].all():
            raise GateError('retarget_requires_contiguous_valid_clip')
        stage = 'asset_intake'
        if not config.get('model') or not config['model'].get('scene'):
            raise GateError('model_scene_missing', pending=True)
        from .model import Binding
        binding = Binding(config['model'], config_path.parent, meta)
        report['hand_model'] = dict(name=config['model'].get('hardware_model'),
                                   version=config['model'].get('version'),
                                   compiled_scene_sha256=binding.model_hash, binding_identity=binding.identity)
        stage = 'retarget'
        from .retarget import retarget
        reference, metrics, reasons = retarget(binding, a, config['retarget'], out)
        report['retarget_metrics'] = metrics
        report['stage_results'].append(dict(stage=stage, reasons=reasons))
        if reasons:
            raise GateError(';'.join(reasons))
        report['validation_level'] = 'geometry_pass'
        stage = 'simulation'
        from .simulation import replay
        metrics, reasons = replay(binding, a, reference, config['simulation'], config['task'], meta['op_type'], out)
        report['sim_metrics'] = metrics
        report['stage_results'].append(dict(stage=stage, reasons=reasons))
        if reasons:
            raise GateError(';'.join(reasons))
        report['validation_level'] = ('rigid_replay_pass_conditional_wrist'
            if config['task'].get('scope') == 'rigid_motion_replay' else 'dynamics_pass_conditional_wrist')
        report['operation_semantics_verified'] = False
        report['automatic_pass'] = True
        report['pending_requirements'].append('human_review')
        report['stage_results'].append(dict(stage='review', reasons=['human_review_pending']))
    except GateError as exc:
        pending = exc.pending or stage == 'asset_intake'
        report.update(status='pending' if pending else 'drop', drop_stage=None if pending else stage,
                      drop_reason=None if pending else str(exc), stopped_stage=stage, reason=str(exc))
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        report.update(status='pending', stopped_stage=stage, reason=f'missing_dependency_or_asset:{exc}')
    except Exception as exc:
        # Configuration/runtime defects are NOT evidence that source data is bad.
        report.update(status='pending', stopped_stage=stage, reason=f'pipeline_error:{type(exc).__name__}:{exc}')
    report['elapsed_s'] = time.monotonic()-start
    report['artifacts'] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out/'report.json', report)
    return report


def verify_artifacts(run_dir):
    run_dir = Path(run_dir)
    r = read_json(run_dir/'report.json')
    for name, expected in r.get('artifacts', {}).items():
        if sha256(run_dir/name) != expected:
            raise GateError('run_artifact_changed:'+name)
    folder = Path(r['source_clip'])
    if sha256(folder/'clip.json') != r['source_clip_sha256'] or sha256(folder/'trajectory.npz') != r['input_trajectory_sha256']:
        raise GateError('source_changed_since_run')
    if r.get('schema_version') == 2 and r.get('work_part_contract') != work_part_review.from_clip(read_json(folder/'clip.json'),r.get('resolved_config', {})):
        raise GateError('work_part_contract_differs_from_source')
    return r
