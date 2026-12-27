"""Verify a saved frontend against its video run and hand order."""
from pathlib import Path

from frontend.components import artifact, checked, read
from pass1.frontend.contracts import participating_hands


def run_inputs(run_dir):
    plan_path = run_dir / 'PLAN.json'
    plan = read(plan_path)
    report = read(run_dir/'RESULT.json')
    if plan.get('schema') != 'video_only_pipeline_plan_v1' or plan['inputs'] != report.get('inputs'):
        raise ValueError('The run report and original video plan must have the same inputs')
    inputs = plan['inputs']
    for name in ('video', 'agent_hints', 'deployment'):
        checked(inputs[name])
    completed = [s for s in report['stages'] if s['name'] == 'frontend' and s['status'] == 'complete']
    if len(completed) != 1 or plan['steps'][0]['name'] != 'frontend':
        raise ValueError('This run needs a completed RGB frontend before reference authoring')
    entry = completed[0]['result']
    front_path = checked(entry)
    if front_path != Path(plan['steps'][0]['result_file']).resolve():
        raise ValueError('Completed RGB frontend differs from the original plan')
    front = read(front_path)
    if (front.get('status') != 'conversion_complete' or front.get('uses_egodex_labels') is not False
            or front['source']['video_sha256'] != inputs['video']['sha256']
            or front['hints_sha256'] != inputs['agent_hints']['sha256']):
        raise ValueError('The completed frontend must bind this run’s original video and hints')
    hints=read(inputs['agent_hints']['path'])
    hands=participating_hands(hints)
    if plan['participating_hands']!=hands or front['hand_sides']!=hands:
        raise ValueError('Run, hints and fitted frontend disagree about the participating hands')
    return dict(run_plan=artifact(plan_path), source_video=inputs['video'], hints=inputs['agent_hints'],
                deployment=inputs['deployment'], frontend_manifest=artifact(front_path),
                participating_hands=hands)
