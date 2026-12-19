"""Hand off a published reference, render a finalized native trajectory and record an Agent's review."""
import argparse
import gzip
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from functools import lru_cache

from frontend.components import artifact as binding, checked, read
from bimanual_preview import check_movie


def require(condition, message):
    if not condition:
        raise ValueError(message)


def publish_record(path, value):
    """Atomically publish once. A repeated identical handoff is safe."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.close()
            try:
                os.link(temporary, path)
            except FileExistsError:
                if read(path) != value:
                    raise
        finally:
            temporary.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def work_parts():
    # Prefer the repository's clean core.sim.work_part_review module; fall back to a sibling copy if packaged standalone.
    try:
        from core.sim import work_part_review as _mod
        return _mod
    except ImportError:
        pass
    path = Path(__file__).with_name('work_part_review.py')
    if not path.is_file():
        core_path = Path(__file__).resolve().parents[1] / 'core' / 'sim' / 'work_part_review.py'
        if core_path.is_file():
            path = core_path
        else:
            from bimanual import installed_library
            path = installed_library(None) / 'library/work_part_review.py'
    spec = importlib.util.spec_from_file_location('work_part_review', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NEW_REQUESTS = {'rgb_bimanual_trajectory_request_v1': 'rgb_bimanual_trajectory_request_v2'}


def work_part_contract(request):
    bundle = read(checked(request['bundle']))
    clip = read(checked(bundle['artifacts']['clip']))
    entities = set(clip['objects'])
    require(entities.isdisjoint(clip.get('static_entities', [])), 'Clip dynamic and static objects overlap')
    declarations = {name: parts for name, parts in clip.get('expected_working_parts', {}).items()
                    if name in entities}
    return work_parts().contract(entities, declarations)


def publish_trajectory_request(path, request):
    instructions = Path(__file__).with_name('TRAJECTORY_DECISIONS.md').read_text(encoding='utf-8').strip()
    if request.get('schema') in NEW_REQUESTS:
        request = dict(request, schema=NEW_REQUESTS[request['schema']], work_part_contract=work_part_contract(request))
    publish_record(path, dict(request, decision_instructions=instructions))


def make_request(preparation, preview_path, video):
    """Publish participating-hand evidence from the unified scene and preview."""
    preview = read(preview_path)
    bundle_path = checked(preview['bundle'])
    bundle = read(bundle_path)
    source_video, prep = binding(video), binding(preparation)
    prepared = read(preparation)
    checked(preview['original'])  # Verify reused source bytes even at another path.
    require(prepared['frontend_manifest'] == bundle['sources']['frontend_manifest']
            and prepared['deployment'] == bundle['sources']['deployment']
            and prepared['compiled_model_sha256'] == bundle['compiled_model_sha256']
            and bundle['source_video_sha256'] == source_video['sha256']
            and checked(preview['bundle']) == Path(bundle_path).resolve()
            and preview['original']['sha256'] == source_video['sha256'],
            'Reference result uses a different preparation or video')
    request = dict(schema='rgb_bimanual_trajectory_request_v1', status='awaiting_agent_trajectory',
                   source_video=source_video, participating_hands=bundle['hands'], bundle=binding(bundle_path),
                   preparation=prep, reference_video=binding(checked(preview['video'])),
                   reference_preview=binding(preview_path), tool=str(Path(__file__).resolve().with_name('bimanual.py')),
                   commands=['preview','describe','inspect-reset','reference-release',
                             'forecast','execute-prefix','replay'], physics_validated=False, training_accepted=False)
    if 'contact_evidence_by_hand' in bundle:
        request['contact_evidence_by_hand'] = bundle['contact_evidence_by_hand']
    if 'privileged_rehearsal' in preview:
        rehearsal = preview['privileged_rehearsal']
        require(rehearsal['assistance'] == 'privileged_pd' and rehearsal['independent_unaided_replay'] is False
                and rehearsal['coupling_contract'] == bundle['artifacts']['coupling_contract'],
                'Privileged video differs from the bound rehearsal')
        request['privileged_rehearsal_video'] = binding(checked(rehearsal['video']))
    fm_rec = prepared.get('frontend_manifest')
    if isinstance(fm_rec, dict) and isinstance(fm_rec.get('path'), str) and isinstance(fm_rec.get('sha256'), str):
        try:
            front_doc = read(checked(fm_rec))
        except (FileNotFoundError, OSError, ValueError):
            front_doc = None
        if isinstance(front_doc, dict):
            cp = front_doc.get('channel_provenance')
            if isinstance(cp, dict) and cp.get('schema'):
                request['channel_provenance'] = cp
                from frontend.evidence_provenance import summarize_evidence_preflight
                request['evidence_preflight'] = summarize_evidence_preflight(
                    front_doc, request_doc=request
                )
            elif isinstance(front_doc.get('evidence_preflight'), dict):
                request['evidence_preflight'] = front_doc['evidence_preflight']
    return request











def validate_retained_range(result, steps, end_reference_s, reference_duration_s):
    span = result.get('retained_range')
    if span is None:
        require(result['reference_timeline_complete'], 'Partial replay must declare its retained range')
        return
    def close(key, expected):
        value = span.get(key)
        return type(value) in (int,float) and math.isfinite(value) and abs(value-expected)<1e-9
    require(span.get('native_start_step') == 0 and span.get('native_end_step') == steps
            and close('reference_start_s',0) and close('reference_end_s',end_reference_s)
            and close('reference_duration_s',reference_duration_s),
            'Declared retained range differs from the independently replayed endpoint')
    selected = span.get('requested_end_step')
    require(selected is None or type(selected) is int and selected==steps, 'Retained end step differs from selection')


def display_steps(steps, dt, fps):
    frames = [min(steps, round(i/(dt*fps))) for i in range(math.ceil(steps*dt*fps)+1)]
    frames[-1] = steps
    return frames


def assessment_template(request, movie_record, files):
    form = dict(reviewer='', disposition='diagnostic', task_goal='', task_outcome='unknown', task_observation='',
            retained_segment_review=dict(endpoint_native_step=None,necessary_actions_complete=False,
                                         completion_evidence='',tail_reason=''),
            viewed_media={k:dict(sha256=v['sha256'], viewed=False, observation='') for k,v in (
                ('source_video', request['source_video']), ('reference_video', request['reference_video']),
                ('actual_video', movie_record))},
            physical_checks=[], unknowns=[], evidence_available={k:v for k,v in files.items() if k in ('actual_trace','transitions')})
    if 'work_part_contract' in request:
        form['work_part_review'] = work_parts().template(request['work_part_contract'])
    return form


def paired_evidence(request, episode):
    if request.get('schema') == NEW_REQUESTS['rgb_bimanual_trajectory_request_v1']:
        require(request.get('work_part_contract') == work_part_contract(request), 'Changed working-part scope')
    bundle = read(checked(request['bundle']))
    prepared = read(checked(request['preparation']))
    checked(request['source_video'])
    preview = read(checked(request['reference_preview']))
    checked(preview['original'])  # A verified copy may live under another run.
    require(bundle['source_video_sha256'] == request['source_video']['sha256']
            and request['participating_hands'] == bundle['hands']
            and len(bundle['hands']) in (1,2) and len(set(bundle['hands'])) == len(bundle['hands'])
            and set(bundle['hands']) <= {'left','right'}
            and prepared['frontend_manifest'] == bundle['sources']['frontend_manifest']
            and prepared['deployment'] == bundle['sources']['deployment']
            and prepared['compiled_model_sha256'] == bundle['compiled_model_sha256']
            and request['reference_video'] == preview['video']
            and preview['bundle'] == request['bundle']
            and preview['original']['sha256'] == request['source_video']['sha256'],
            'Reference preview belongs to another bundle or video')
    checked(preview['video'])
    media = dict(source_video=request['source_video'], reference_video=preview['video'])
    final = binding(episode/'RESULT.json')
    result = read(checked(final))
    require(result['schema'] == 'bimanual.replay.v1' and result['all_states_identical']
            and type(result['reference_timeline_complete']) is bool and result['training_accepted'] is False,
            'Review requires an independently reproduced paired trajectory')
    for key in ('clip', 'config', 'reference'):
        record = bundle['artifacts'][key]
        checked(record)
        require(result['inputs'][key] == record['sha256'], 'Replay input changed: '+key)
    require(result['inputs']['model'] == bundle['model_identity'], 'Replay model changed')
    files = dict(finalizer_receipt=final, transitions=binding(episode/'TRANSITIONS.npz'),
                 actual_trace=binding(episode/'states.jsonl.gz'))
    require(files['transitions']['sha256'] == result['transitions_sha256'] and
            files['actual_trace']['sha256'] == result['trace_sha256'], 'Two-hand replay evidence changed')
    from bimanual_preview import replay_reference_clock
    import numpy as np
    duration = float(preview['timeline'][-1]['reference_time_s'])
    with np.load(checked(files['transitions']), allow_pickle=False) as states:
        native_times = states['time_s']
        progress = replay_reference_clock(states,duration)
    # A slow grasp may already have used the clip's duration while still partway through it.
    with gzip.open(files['actual_trace']['path'],'rt') as stream:
        count = 0
        for line in stream:
            row = json.loads(line)
            require(row['native_step']==count < len(progress),'Noncontiguous paired replay')
            require(math.isclose(row['observation']['time_s'],native_times[count],rel_tol=0.,abs_tol=1e-8)
                    and 'reference_time_s' in row
                    and abs(float(row['reference_time_s']) - float(progress[count])) <= 1e-12,
                    'Paired replay clocks differ between saved states and transitions')
            count += 1
    require(count==len(progress) and count>1,'Paired replay contains missing states or no retained actions')
    end = float(progress[-1])
    require(count==result['replayed_steps']+1 and result['replayed_steps']>0
            and result['reference_timeline_complete']==(end>=duration-1e-9),
            'Paired replay endpoint differs from coverage flag')
    validate_retained_range(result,result['replayed_steps'],min(end,duration),duration)
    return bundle, files, media


def render(request_path, episode, output):
    """Render saved native states from the unified one/two-hand replay."""
    raw = read(request_path)
    if raw.get('schema') == 'trajectory.public_request.v1':
        from bimanual_preview import render_public_replay
        return render_public_replay(request_path, episode, output)
    from bimanual import installed_library
    from bimanual_preview import render_reference
    _, files, media = paired_evidence(raw, episode)
    return render_reference(checked(raw['bundle']), output, installed_library(None), fps=None,
                            replay=dict(request=binding(request_path), files=files, media={**raw, **media}))






def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def assess(assessment, media, files, *, retained_range=None, reference_complete=True,
           work_part_contract=None, matches_model=None, contact_geometry=None):
    disposition = assessment['disposition']
    require(disposition in ('diagnostic', 'training_candidate'), 'Choose diagnostic or training_candidate')
    require(nonempty(assessment['reviewer']), 'Identify the Agent recording its review')
    outcome = assessment['task_outcome']
    require(outcome in ('met', 'unmet', 'unknown'), 'Declare task_outcome as met, unmet or unknown')
    gaps = list(contact_geometry['unresolved']) if contact_geometry is not None else []
    retained = retained_range and (not reference_complete or retained_range.get('requested_end_step') is not None)
    if retained:
        review = assessment.get('retained_segment_review', {})
        require(isinstance(review,dict),'retained_segment_review must be an object')
        if review.get('endpoint_native_step') is not None:
            require(review['endpoint_native_step']==retained_range['native_end_step'],
                    'Trim review names a different retained endpoint')
        if (review.get('endpoint_native_step') != retained_range['native_end_step'] or
                review.get('necessary_actions_complete') is not True or
                not nonempty(review.get('completion_evidence')) or not nonempty(review.get('tail_reason'))):
            gaps.append('Retained prefix needs endpoint-bound evidence that necessary task actions are complete')
    if outcome != 'met' or not all(nonempty(assessment.get(k)) for k in ('task_goal', 'task_observation')):
        gaps.append('Task goal or evidence of completion is unresolved')
    viewed = assessment['viewed_media']
    require(isinstance(viewed, dict) and set(viewed) <= {'source_video','reference_video','actual_video'},
            'Unknown media review key')
    for key in ('source_video','reference_video','actual_video'):
        row = viewed.get(key, {})
        if row.get('viewed') is True:
            require(key in media and row.get('sha256') == media[key]['sha256'], 'Reviewed media identity differs: ' + key)
        if row.get('viewed') is not True or not nonempty(row.get('observation')):
            gaps.append('Missing viewing observation: ' + key)
    checks = assessment['physical_checks']
    require(isinstance(checks, list), 'physical_checks must be a list')
    unknowns = assessment['unknowns']
    require(isinstance(unknowns, list), 'List unresolved questions in unknowns')
    for item in unknowns:
        if nonempty(item):
            gaps.append('Unresolved: ' + item)
        else:
            require(isinstance(item, dict) and nonempty(item.get('question')) and type(item.get('affects_decision')) is bool
                    and nonempty(item.get('reason')), 'Explain the relevance of each structured unknown')
            if item['affects_decision']:
                gaps.append('Unresolved: ' + item['question'])
    if not checks:
        gaps.append('No Agent-selected physical test supplied')
    for check in checks:
        require(nonempty(check['criterion']) and check['outcome'] in ('met', 'unmet', 'unknown'),
                'Each applicable check needs a criterion and an outcome')
        # The Agent chooses its checks, native ranges and interpretation. A claim of a
        # measured result must name the actual state/transition file used for it.
        evidence = check.get('evidence', {})
        require(isinstance(evidence, dict) and set(evidence) <= {'actual_trace', 'transitions'}, 'Invalid physical evidence')
        for key, checksum in evidence.items():
            require(files[key]['sha256'] == checksum, 'Physical evidence belongs to another episode: ' + key)
        if check['outcome'] != 'met' or not evidence or not nonempty(check.get('observation')):
            gaps.append('Unresolved physical check: ' + check['criterion'])
    if work_part_contract is not None:
        actual = {k: files[k]['sha256'] for k in ('actual_trace','transitions') if k in files}
        gaps.extend(work_parts().gaps(work_part_contract, assessment.get('work_part_review'), actual, matches_model))
    return ('training_candidate' if disposition == 'training_candidate' and not gaps else 'diagnostic'), gaps


def inspect_replay(request_path, episode):
    """Explicitly measure geometry on a verified replay; never decide acceptance."""
    from replay_penetration import replay_audit
    request_file = binding(request_path)
    request = read(checked(request_file))
    _, files, _ = paired_evidence(request, episode)
    geometry = replay_audit(request, files, episode)
    checked(request_file)
    for record in files.values():
        checked(record)
    return dict(schema='agent_trajectory.geometry_inspection.v1', status='inspection_recorded', request=request_file,
                evidence=files, contact_geometry=geometry, physics_steps_added=0,
                training_accepted=False)


def inspected_geometry(path, request_path, files):
    """Accept only an explicit inspection bound to this exact request and replay."""
    record = binding(path)
    receipt = read(checked(record))
    require(receipt.get('schema') == 'agent_trajectory.geometry_inspection.v1'
            and receipt.get('request') == binding(request_path) and receipt.get('evidence') == files
            and receipt.get('physics_steps_added') == 0 and receipt.get('training_accepted') is False,
            'Geometry inspection belongs to a different finalized replay or request')
    geometry = receipt['contact_geometry']
    require(geometry.get('schema') == 'actual_contact_geometry.v1'
            and geometry.get('evidence') == {k:files[k]['sha256'] for k in
                ('actual_trace','transitions','finalizer_receipt')}
            and isinstance(geometry.get('unresolved'), list),
            'Geometry inspection measurement evidence differs from the replay')
    return record, geometry


def review(request_path, episode, assessment_path, render_receipt=None, *, geometry_audit=None):
    request = read(request_path)
    bundle, files, media = paired_evidence(request, episode)
    result = read(files['finalizer_receipt']['path'])
    if render_receipt:
        rendered = read(render_receipt)
        require(rendered['schema'] == 'rgb_bimanual_actual_video_v1' and rendered['request'] == binding(request_path)
                and rendered['bundle'] == request['bundle'] and rendered['evidence'] == files
                and rendered['saved_native_states_only'] is True, 'Actual video does not match the unified replay')
        media['actual_video'] = binding(checked(rendered['video']))
    assessment_file = binding(assessment_path)
    assessment = read(checked(assessment_file))
    def matches_model(geometry):
        return geometry.get('model_identity') == bundle['model_identity'] and geometry.get('input_hashes') == result['inputs']

    geometry_file, geometry = (inspected_geometry(geometry_audit, request_path, files)
                               if geometry_audit else (None, None))
    disposition, gaps = assess(assessment, media, files, retained_range=result.get('retained_range'),
                               reference_complete=result['reference_timeline_complete'],
                               work_part_contract=request.get('work_part_contract'), matches_model=matches_model, contact_geometry=geometry)
    receipt = dict(schema='agent_trajectory.review.v2' if 'work_part_contract' in request else 'agent_trajectory.review.v1',
                status='awaiting_user_review', disposition=disposition,
                request=binding(request_path), preparation=request['preparation'], finalized=files, media=media,
                retained_range=result.get('retained_range'),reference_timeline_complete=result['reference_timeline_complete'],
                render_receipt=binding(render_receipt) if render_receipt else None, assessment_file=assessment_file,
                agent_assessment=assessment, geometry_audit_file=geometry_file,
                contact_geometry=geometry if geometry is not None else dict(status='not_run'),
                unresolved=gaps, training_accepted=False)
    if 'work_part_contract' in request:
        proposed = assessment['task_outcome']
        receipt['task_outcome'] = 'unknown' if proposed == 'met' and gaps else proposed
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    handoff = sub.add_parser('request', help='Publish a trajectory request from already completed preparation')
    for key in ('preparation', 'reference-preview', 'video', 'output'):
        handoff.add_argument('--'+key, type=Path, required=True)
    render_cli = sub.add_parser('render', help='Render actual states and emit a blank assessment template')
    review_cli = sub.add_parser('review', help='Record Agent assessment for user inspection')
    inspect_cli = sub.add_parser('inspect-replay', help='Explicitly measure geometry on a bound actual replay')
    for p in (render_cli, review_cli, inspect_cli):
        for key in ('request', 'episode', 'output'):
            p.add_argument('--'+key, type=Path, required=True)
    review_cli.add_argument('--assessment', type=Path, required=True,
        help='Filled ASSESSMENT_TEMPLATE.json. physical_checks rows have criterion, outcome, observation and evidence '
             '(actual_trace or transitions mapped to file SHA-256).')
    review_cli.add_argument('--render-receipt', type=Path, help='Published actual video receipt')
    review_cli.add_argument('--geometry-audit', type=Path, help='Optional matching inspect-replay receipt')
    args = cli.parse_args()
    if args.mode == 'render':
        result = render(args.request, args.episode, args.output)
    elif args.mode == 'inspect-replay':
        result = inspect_replay(args.request, args.episode)
        publish_record(args.output, result)
    elif args.mode == 'request':
        result = make_request(args.preparation, args.reference_preview, args.video)
        publish_trajectory_request(args.output, result)
    else:
        result = review(args.request, args.episode, args.assessment, args.render_receipt, geometry_audit=args.geometry_audit)
        publish_record(args.output, result)
    print(json.dumps(dict(output=str(args.output.resolve()), status=result.get('status', 'rendered'))))


if __name__ == '__main__':
    main()
