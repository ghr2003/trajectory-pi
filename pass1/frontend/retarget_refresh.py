"""Refresh calibrated hand references and their banks on an immutable RGB fit."""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pass1._namespace import build_pass1_pythonpath
from .components import artifact, checked, read
from .contracts import frontend_deployment, reference_banks, sha, write

_REFRESH_SCHEMA = 'video_only.frontend_retarget_refresh.v1'


def replaced_keys(front):
    keys = {'sharpa_reference','sharpa_binding'}
    keys.update('hand_reference_'+side for side in front['hand_sides'])
    for mapping in front['reference_summary']['banks_by_hand_and_object'].values():
        for pair in mapping.values():
            keys.update(pair.values())
    # The legacy primary-hand alias refers to the same two bank files.
    for key in front['artifacts']:
        if key.startswith(('reference_bank','bank_binding')):
            keys.add(key)
    return keys


def verified_origin(frontend_path, front):
    """Approve one hash-bound original root for unchanged cached observations."""
    record = front.get('retarget_refresh')
    if record is None:
        return None
    frontend_path = Path(frontend_path).resolve()
    if (record.get('schema') != _REFRESH_SCHEMA or record.get('recomputed_stages') !=
            ['sharpa_retarget', 'reference_banks']):
        raise ValueError('Invalid incremental retarget provenance')
    origin = checked(record['source_frontend']).resolve()
    if origin == frontend_path or origin.parent == frontend_path.parent:
        raise ValueError('Refreshed frontend must have an independent run directory')
    previous = read(origin)
    if (previous.get('retarget_refresh') is not None or
            previous.get('schema') != 'video_only_frontend_manifest_v1' or
            previous.get('status') != 'conversion_complete' or previous.get('uses_egodex_labels') is not False):
        raise ValueError('Incremental retarget needs an original complete RGB frontend')
    for key in ('source','hints_sha256','hand_sides','objects'):
        if previous[key] != front[key]:
            raise ValueError('Refreshed retarget changed cached RGB observation: '+key)
    if set(previous['artifacts']) != set(front['artifacts']):
        raise ValueError('Incremental retarget changed the set of frontend artifacts')
    updated = replaced_keys(previous)
    for name, record in front['artifacts'].items():
        source = previous['artifacts'][name]
        path = Path(record['path']).resolve()
        if name in updated:
            if not path.is_relative_to(frontend_path.parent) or path.is_relative_to(origin.parent):
                raise ValueError('Refreshed robot reference is not in the new run: '+name)
        elif source != record or not path.is_relative_to(origin.parent):
            raise ValueError('Incremental retarget changed cached artifact: '+name)
    return origin


def refreshed_frontend(parent_binding, deployment_path, output):
    """Recompute only the robot-space products and bind all source artifacts."""
    parent_path = checked(parent_binding).resolve()
    parent = read(parent_path)
    if (parent.get('schema') != 'video_only_frontend_manifest_v1' or
            parent.get('status') != 'conversion_complete' or parent.get('uses_egodex_labels') is not False):
        raise ValueError('A complete same-source RGB frontend is required')
    origin = verified_origin(parent_path, parent) or parent_path
    original = read(origin)
    original_root = origin.parent
    output = Path(output).resolve()
    if output == original_root or output.is_relative_to(original_root):
        raise ValueError('Refresh into a fresh directory outside the original RGB cache')
    artifacts = original['artifacts']
    for record in artifacts.values():
        if not checked(record).resolve().is_relative_to(original_root):
            raise ValueError('Cached frontend artifact leaves the verified source directory')
    prepared_manifest = checked(artifacts['prepared_manifest'])
    prepared_npz = checked(artifacts['prepared_arrays'])
    fit_manifest = checked(artifacts['joint_result'])
    fit_npz = checked(artifacts['joint_scene'])
    if (prepared_npz != prepared_manifest.with_name('INPUT.npz') or prepared_manifest.name != 'INPUT.json' or
            fit_npz != fit_manifest.with_name('JOINT_SCENE.npz') or fit_manifest.name != 'RESULT.json'):
        raise ValueError('Cached registration artifacts have inconsistent siblings')
    hints = read(checked(artifacts.get('normalized_hints', artifacts['hints'])))
    deploy_path = Path(deployment_path).resolve()
    deployment = frontend_deployment(read(deploy_path))
    output.mkdir(parents=True, exist_ok=False)
    runtime_config = output/'RETARGET_DEPLOYMENT.json'
    write(runtime_config, deployment)
    retarget = output/'joint'/'retarget'
    command = [
        deployment['hand_python'], '-B', '-m', 'pass1.retarget.sharpa',
        '--input', str(prepared_manifest.parent), '--run', str(fit_manifest.parent),
        '--hand-root', deployment['hand_root'], '--deployment', str(runtime_config),
        '--output', str(retarget),
    ]
    started = time.monotonic()
    pass1_root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        PYTHONPATH=build_pass1_pythonpath(pass1_root, os.environ.get("PYTHONPATH")),
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(command, cwd=pass1_root, env=env, check=True)
    binding = read(retarget/'BINDING.json')
    if (binding['hand_sides'] != original['hand_sides'] or binding['joint_result_sha256'] != artifacts['joint_result']['sha256']
            or binding['source_video_sha256'] != original['source']['video_sha256']):
        raise ValueError('Refreshed retarget disagrees with the original fitted RGB source')
    front = copy.deepcopy(original)
    files = front['artifacts']
    files.update(sharpa_binding=artifact(retarget/'BINDING.json'), sharpa_reference=artifact(retarget/'SHARPA_REFERENCE.npz'))
    primary = binding['hand_sides'][0]
    for side in binding['hand_sides']:
        hand = binding['hands'][side]
        per_hand = artifact(retarget/hand['reference'])
        if per_hand['sha256'] != binding['files'][hand['reference']]:
            raise ValueError(f'Refreshed joint array differs from binding: {side}')
        files['hand_reference_'+side] = per_hand
        front['reference_summary']['hands'][side]['solved_frames'] = hand['solved_frames']
    if files['sharpa_reference']['sha256'] != files['hand_reference_'+primary]['sha256']:
        raise ValueError('Refreshed primary alias differs from its declared hand')
    front['reference_summary']['solved_hand_frames'] = binding['hands'][primary]['solved_frames']
    from pass1.retarget.bank import build_bank, write_bank
    for side, name, suffix in reference_banks(hints):
        hand_name = 'SHARPA_REFERENCE.npz' if side == primary else binding['hands'][side]['reference']
        folder = output/'joint'/('bank'+suffix)
        write_bank(build_bank(fit_manifest.parent, retarget/hand_name, name), folder)
        files['reference_bank'+suffix] = artifact(folder/'REFERENCE_BANK.npz')
        files['bank_binding'+suffix] = artifact(folder/'BINDING.json')
        keys = front['reference_summary']['banks_by_hand_and_object'][side][name]
        files[keys['arrays']] = files['reference_bank'+suffix]
        files[keys['binding']] = files['bank_binding'+suffix]
        if side == primary and 'reference_bank_'+side in files and keys['arrays'] == 'reference_bank':
            files['reference_bank_'+side] = files['reference_bank']
            files['bank_binding_'+side] = files['bank_binding']
    prior_keys = replaced_keys(original)
    if any(files[name] == artifacts[name] for name in prior_keys):
        raise ValueError('Refreshed frontend includes obsolete robot-space references')
    front['retarget_refresh'] = dict(schema=_REFRESH_SCHEMA, source_frontend=artifact(origin),
        input_frontend=parent_binding, runtime_deployment=artifact(deploy_path),
        recomputed_stages=['sharpa_retarget','reference_banks'],
        wall_seconds=time.monotonic()-started)
    front['assembly_notes']['wrist_pose'] = 'T_world_camera @ calibrated work-center-aligned SHARPA_REFERENCE.root_camera'
    result_path = output/'FRONTEND_MANIFEST.json'
    verified_origin(result_path, front)
    write(result_path, front)
    return result_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend', required=True, type=Path)
    parser.add_argument('--frontend-sha256', required=True)
    parser.add_argument('--deployment', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    refreshed_frontend(dict(path=str(args.frontend.resolve()), sha256=args.frontend_sha256),
                       args.deployment,args.output)


if __name__ == '__main__':
    main()
