"""Refresh missing mesh appearance from bound RGB caches and start joint refitting."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

RELEASE = Path(__file__).resolve().parents[1]
CODE = RELEASE / 'code' if (RELEASE / 'code').is_dir() else RELEASE
sys.path.insert(0, str(CODE / 'pipeline'))

from frontend.components import artifact, checked, from_frontend, read, sha
from frontend.run import require_mesh_anchor_coverage, write
from joint_rgb.geometry import sample_colored_obj


def cached_sources(plan_path):
    inputs = read(plan_path)['inputs']
    video = checked(inputs['video'])
    hints = checked(inputs['agent_hints'])
    front = (checked(inputs['reused_frontend_manifest']) if 'reused_frontend_manifest' in inputs
             else plan_path.parent / 'frontend' / 'FRONTEND_MANIFEST.json')
    if (read(hints)['schema'] != 'video_only_agent_hints_v1'
            or read(front).get('uses_egodex_labels') is not False):
        raise ValueError('Cached refitting requires bound label-free RGB inputs')
    return dict(video=artifact(video),hints=artifact(hints),frontend=artifact(front))


def main(plan_path, workspace, anchor_receipt=None):
    sources = cached_sources(plan_path)
    video,hints,front=(checked(sources[name]) for name in ('video','hints','frontend'))
    contents=read(hints)
    if anchor_receipt is not None:
        receipt=checked(anchor_receipt)
        if receipt.resolve() != workspace.resolve()/'HINTS_ANCHOR_RECEIPT.json':
            raise ValueError('Mesh anchor review must come from this RGB refit workspace')
        review=read(receipt)
        if review['sources']!=sources or review['uses_egodex_labels'] is not False:
            raise ValueError('Mesh anchor review belongs to a different RGB cache')
        hints=checked(review['hints'])
        updated=read(hints)
        if updated['registration']['mesh_anchors']!=review['anchors']:
            raise ValueError('Mesh anchor review does not describe its bound RGB hints')
        for name, anchor in review['anchors'].items():
            motion_nodes=review['bound_motion_nodes'][name]
            if motion_nodes is not None and anchor['frame'] not in motion_nodes:
                raise ValueError(f'{name}: cached alignment lacks a measured pose at the selected anchor')
        original=copy.deepcopy(contents)
        for document in (updated,original):
            document['registration'].pop('mesh_anchors',None)
        if updated!=original:
            raise ValueError('Cached mesh anchor review changed the camera, masks, hands, or source bindings')
        contents=read(hints)
    cached=from_frontend(front,sources['video']['sha256'])
    deployment = CODE / 'DEPLOYMENT.json'
    python = read(deployment)['joint_python']
    reconstruct = [python, '-B', str(CODE / 'pipeline' / 'reconstruct.py')]
    objects = {}
    for name, row in cached['objects'].items():
        if contents['scene_entities'][name]['kind'] == 'static':
            continue
        mesh = checked(row['mesh']['mesh'])
        reviewed=contents['registration'].get('mesh_anchors', {}).get(name)
        prompt = dict(frame=row['mask']['prompt_frame'], visible_extent=row['mask']['visible_extent'])
        selected = row['mesh'] if reviewed is None else reviewed
        require_mesh_anchor_coverage(name, prompt, selected, cached_mesh=row['mesh'])
        frame = selected['frame']
        if frame==row['mesh']['frame'] and sample_colored_obj(mesh, 256)[-1].any():
            continue
        write(workspace/'REFIT_STATUS.json', dict(active_stage='mesh_appearance', entity=name))
        output = workspace / ('mesh_' + name)
        request = workspace / ('mesh_' + name + '.json')
        write(request, dict(tool='mesh', entity=name, frame=frame,
                            mask_receipt=dict(path=str(front), sha256=sha(front))))
        subprocess.run([*reconstruct, 'extract', '--video', str(video), '--deployment', str(deployment),
                       '--request', str(request), '--output', str(output)], check=True, cwd=RELEASE)
        receipt = output / 'RESULT.json'
        colored = checked(read(receipt)['artifacts']['mesh'])
        if not sample_colored_obj(colored, 256)[-1].any():
            raise ValueError(f'SAM3D export still has no usable appearance for {name}: {receipt}')
        objects[name] = dict(mesh=str(receipt))

    selection = workspace / 'COMPONENTS.json'
    write(selection, dict(base_frontend=str(front), objects=objects))
    assembly = workspace / 'assembly'
    subprocess.run([*reconstruct, 'compose', '--video', str(video), '--selection', str(selection),
                    '--output', str(assembly)], check=True, cwd=RELEASE)
    argv = [python, '-B', str(CODE / 'pipeline' / 'run.py'), '--video', str(video),
            '--hints', str(hints), '--deployment', str(deployment), '--components',
            str(assembly/'SCENE.json'), '--output', str(workspace/'run'), '--agent-trajectory']
    os.execv(python, argv)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),json.loads(sys.argv[3]) if len(sys.argv)>3 else None)
