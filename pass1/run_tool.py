"""Resolve a video run's recorded hand selection and invoke its existing stage tools."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from frontend.components import checked, read, sha


ROOT = Path(__file__).resolve().parent


def invoke(python, tool, *args, capture=False):
    env = dict(os.environ)
    env.setdefault('MUJOCO_GL', 'cgl' if sys.platform=='darwin' else 'egl')
    return subprocess.run([str(python), '-B', str(ROOT/tool), *map(str,args)], env=env, check=True,
                          stdout=subprocess.PIPE if capture else None,text=capture).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Run directory or published TRAJECTORY_REQUEST.json')
    actions = parser.add_subparsers(dest='action', required=True)
    repair=actions.add_parser('repair-run',help='Run a frozen hypothesis episode in its owning persistent worker')
    repair.add_argument('--frozen',type=Path,required=True)
    repair.add_argument('--out',type=Path,required=True)
    guidance = actions.add_parser('guidance', help='Read this tool version\'s Agent instructions')
    guidance.add_argument('--recorded', action='store_true', help='Read the historical instructions saved in a request')
    from trace_summary import add_arguments as summary_arguments
    from trace_compare import add_arguments as comparison_arguments
    from contact_wrench import add_arguments as wrench_arguments
    from digit_contacts import add_arguments as digit_contact_arguments
    from source_contacts import add_arguments as source_contact_arguments
    from compare_observations import add_arguments as external_comparison_arguments
    summary_arguments(actions.add_parser('summarize', help='Inspect saved traces without simulation'))
    external_comparison_arguments(actions.add_parser('compare-observations',
        help='Compare a saved RGB fit to optional external anatomical or material landmarks'))
    comparison_arguments(actions.add_parser('compare', help='Compare two branches of one saved forecast'))
    from candidate_catalog import add_arguments as catalog_arguments
    catalog_arguments(actions.add_parser('candidates', help='List, filter and inspect all saved GPU candidates'))
    digit_contact_arguments(actions.add_parser('digit-contacts', help='Read each digit’s geometric contact and normal loading in a saved simulation'))
    wrench_arguments(actions.add_parser('wrench', help='Inspect recorded contact forces and torques on an object'))
    source_contact_arguments(actions.add_parser('source-contacts', help='Inspect released per-link contact annotations'))
    probe = actions.add_parser('perturb', add_help=False, help='Test temporary external loads on a recorded command sequence')
    release = actions.add_parser('reference-release', help='Predict a two-hand reference window after releasing an object')
    release.add_argument('--query', type=Path, required=True,
                         help='JSON with start_frame, release_frame, end_frame, entity, hand and optional wrist_translation_world_m')
    release.add_argument('--out', type=Path, required=True, help='New directory for the diagnostic trace')
    for action, help_text in (
            ('hand-surface', 'Read source EgoHand finger surfaces at selected frames'),
            ('dexpilot', 'Make a short-window Sharpa finger candidate from a paired RGB reference')):
        p = actions.add_parser(action, help=help_text)
        p.add_argument('--query', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True, help='New result directory')
    hand_guidance = actions.add_parser('hand-guidance',
        help='Inspect source geometry for all five digits, optionally against an explicit saved forecast')
    hand_guidance.add_argument('--out', type=Path, required=True, help='New hand-evidence directory')
    hand_guidance.add_argument('--forecast', type=Path, help='Read an existing forecast to compare it with source evidence')
    hand_guidance.add_argument('--query', type=Path, help='Original candidate query that produced this forecast')
    for action in ('describe','forecast','execute-prefix','replay','render','inspect-replay','review'):
        p = actions.add_parser(action)
        if action != 'describe':
            p.add_argument('--out', type=Path, required=True)
        if action in ('forecast','execute-prefix'):
            p.add_argument('--query', type=Path, required=True)
        if action == 'forecast':
            from sim_forecast.coupled_forecast import add_options
            add_options(p)
        if action == 'execute-prefix':
            p.add_argument('--forecast', type=Path, required=True)
            p.add_argument('--branch', required=True)
            p.add_argument('--steps', type=int, required=True)
            p.add_argument('--decision-receipt',type=Path)
        if action == 'replay':
            p.add_argument('--prefixes', type=Path, nargs='+', required=True)
            p.add_argument('--end-step', type=int, help='Retain the executed chain through this native step')
        if action in ('render','inspect-replay','review'):
            p.add_argument('--episode', type=Path, required=True)
        if action == 'review':
            p.add_argument('--assessment', type=Path, required=True)
            p.add_argument('--render-receipt', type=Path, required=True)
            p.add_argument('--geometry-audit', type=Path, help='Optional inspect-replay receipt for this exact replay')
    a, remaining = parser.parse_known_args()
    if a.action == 'perturb':
        from object_perturbation import add_arguments as perturbation_arguments
        from perturb_call import expand, bind_published
        published_run = a.run
        probe.description = 'Use explicit arguments, --query REQUEST.json --out NEW_DIR, or --schema.'
        probe.add_argument('-h', '--help', action='help')
        perturbation_arguments(probe, published=True)
        try:
            published_path = published_run/'TRAJECTORY_REQUEST.json' if published_run.is_dir() else published_run
            probe_args = expand(remaining, probe.prog, published=published_path.is_file())
        except (ValueError, OverflowError, OSError) as exc:
            probe.error(str(exc))
        if probe_args is None:
            return
        a = probe.parse_args(probe_args)
        bind_published(published_run, a)
        if not all((a.clip, a.config, a.reference)):
            parser.error('Shared-scene perturbation requires --clip, --config and --reference')
        from object_perturbation import run as probe_perturbation
        print(json.dumps(probe_perturbation(a), ensure_ascii=False, allow_nan=False))
        return
    if a.action=='repair-run':
        if remaining:parser.error('unrecognized arguments: '+' '.join(remaining))
        from repair.scheduler import run as run_repair
        frozen=read(a.frozen)
        if Path(frozen['request_path']).resolve() != a.run.resolve():parser.error('Frozen request does not match run argument')
        print(json.dumps(run_repair(frozen,a.out),ensure_ascii=False,allow_nan=False));return
    if remaining:
        parser.error('unrecognized arguments: ' + ' '.join(remaining))
    if a.action == 'source-contacts':
        from source_contacts import run as inspect_source_contacts
        print(json.dumps(inspect_source_contacts(a), ensure_ascii=False, allow_nan=False))
        return
    if a.action == 'digit-contacts':
        from digit_contacts import run as inspect_digits
        inspect_digits(a)
        return
    if a.action == 'wrench':
        from contact_wrench import run as report_wrench
        report_wrench(a)
        return
    run = a.run.resolve()
    if a.action == 'compare-observations':
        from compare_observations import run as compare_observations
        compare_observations(a)
        return
    if a.action == 'guidance':
        request_path = run if run.is_file() else run / 'TRAJECTORY_REQUEST.json'
        if a.recorded and request_path.is_file():
            instructions = read(request_path).get('decision_instructions')
            if isinstance(instructions, str) and instructions.strip():
                print(instructions)
                return
            print('No decision instructions in this request. Showing guidance from this tool version.', file=sys.stderr)
        print((ROOT / 'TRAJECTORY_DECISIONS.md').read_text(encoding='utf-8').strip())
        return
    if a.action == 'summarize':
        from trace_summary import run as summarize_trace
        summarize_trace(a)
        return
    if a.action == 'candidates':
        from candidate_catalog import run as inspect_candidates
        inspect_candidates(a)
        return
    if a.action == 'compare':
        from trace_compare import run as compare_traces
        compare_traces(a)
        return
    path = run/'TRAJECTORY_REQUEST.json' if run.is_dir() else run
    req = read(path)
    authoring = req.get('stage') == 'authoring_only'
    if authoring and a.action not in ('describe','reference-release','hand-surface','hand-guidance'):
        parser.error('Publish the reviewed reference before physical trajectory execution')
    bundle = checked(req['bundle'])
    prep = checked(req['preparation'])
    prepared = read(prep)
    deployment = read(checked(prepared['deployment']))
    py = deployment['backend']['physics_python']
    if a.action == 'hand-guidance':
        parser.error('hand-guidance moved to Pass 2 workbench/harness (not available in standalone Pass 1 CLI)')
        return
    if a.action == 'forecast':
        if a.backend == 'gpu':
            if not bundle:
                parser.error('GPU screening requires a published two-hand reference bundle')
            py = deployment['backend']['physics_python']
        elif any(v is not None for v in (a.sample_steps, a.world_batch_size, a.gpu_memory_fraction, a.gpu_result_storage)):
            parser.error('GPU sampling, batching and storage options require --backend gpu')
        if a.branches and not bundle:
            parser.error('--branches requires a two-hand reference bundle')
        if a.object_progress and not bundle:
            parser.error('--object-progress requires a published two-hand reference bundle')
        if a.object_progress and read(a.object_progress).get('schema')=='bimanual.reference_tracking.v1':
            py=deployment['backend']['physics_python']
    if a.action == 'hand-surface':
        invoke(deployment['hand_python'], 'egohand_surface.py', '--run', path,
               '--query', a.query.resolve(), '--out', a.out.resolve())
        return
    if a.action == 'dexpilot':
        if not bundle:
            parser.error('The DexPilot candidate requires a published two-hand RGB reference')
        invoke(deployment['hand_python'], 'dexpilot_candidate.py', '--request', path,
               '--query', a.query.resolve(), '--out', a.out.resolve())
        return
    if a.action == 'describe' and authoring:
        source = req['bundle']
        config = read(checked(read(bundle)['artifacts']['config']))
        hands = {h['side']:h['joint_names'] for h in config['model']['hands']}
        print(json.dumps(dict(stage=req['stage'], participating_hands=req['participating_hands'],
                              hands=hands, source=source, source_sha256=source['sha256']), indent=2))
        return
    if a.action == 'execute-prefix':
        result = read(a.forecast/'RESULT.json')
        observer=a.forecast/'OBJECT_PROGRESS.json'
        if observer.is_file() and read(observer).get('schema')=='bimanual.reference_tracking_spec.v1':
            py=deployment['backend']['physics_python']
        if result.get('schema') == 'bimanual.gpu_screen.v1':
            parser.error('Recheck the selected GPU candidate with forecast --backend native --branches NAME before execution')
        if result.get('execution_query') == 'QUERY.json' and result.get('forecast_directory') == 'forecast':
            if sha(a.query) != result['source_query_sha256']:
                parser.error('The selected forecast belongs to another query')
            a.query = a.forecast/'QUERY.json'
            a.forecast = a.forecast/'forecast'
    if a.action in ('render','inspect-replay','review'):
        extra = ['--assessment',a.assessment,'--render-receipt',a.render_receipt] if a.action == 'review' else []
        if a.action == 'review' and a.geometry_audit:
            extra += ['--geometry-audit',a.geometry_audit]
        invoke(py,'trajectory_review.py',a.action,'--request',path,'--episode',a.episode,'--output',a.out,*extra)
    else:
        args = ['--bundle',bundle]
        if a.action in ('inspect-scene','forecast','execute-prefix','reference-release'):
            args += ['--query',a.query]
        if a.action == 'forecast':
            args += ['--backend', a.backend]
            if a.branches:
                args += ['--branches', *a.branches]
            if a.sample_steps is not None:
                args += ['--sample-steps', *a.sample_steps]
            if a.world_batch_size is not None:
                args += ['--world-batch-size', a.world_batch_size]
            if a.gpu_memory_fraction is not None:
                args += ['--gpu-memory-fraction', a.gpu_memory_fraction]
            if a.gpu_result_storage is not None:
                args += ['--gpu-result-storage', a.gpu_result_storage]
            if a.object_progress is not None:
                args += ['--object-progress', a.object_progress]
        if a.action == 'execute-prefix':
            args += ['--forecast',a.forecast,'--branch',a.branch,'--steps',a.steps]
            if a.decision_receipt:args += ['--decision-receipt',a.decision_receipt]
        if a.action == 'replay':
            args += ['--prefixes',*a.prefixes]
            if a.end_step is not None:
                args += ['--end-step',a.end_step]
        if a.action != 'describe':
            args += ['--out',a.out]
        invoke(py, 'bimanual.py', a.action, *args)


if __name__ == '__main__':
    main()
