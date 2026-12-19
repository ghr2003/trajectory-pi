"""Independent replay measurements determine objective outcome, never model prose."""
from pathlib import Path
from trajectory_protocol.bindings import file_digest
from trajectory_protocol.errors import require
from .service import RepairService
from .protocol import authority
from .files import read,publish

def phase_review(conditions, contract, clock, grace):
    import numpy as np
    from library.phase_interactions import (AIRBORNE_ROLES, REPLAY_CONTACT_COVERAGE, REPLAY_GRASP_GROUP_COVERAGE,
                                            REPLAY_GRASP_OPPOSITION_COVERAGE, REPLAY_REGRASP_UNION_COVERAGE,
                                            REPLAY_SUPPORT_COVERAGE, VALID_ROLES, _bimanual_overlap_segments,
                                            hand_load_conditions, interaction_spans, span_core)

    results = []
    grasps = {}
    bimanual_spans_by_entity = {}
    bimanual_conds = {}
    clock = np.asarray(clock)
    expected = {}
    for entity, phases in contract['entities'].items():
        bm_spans = []
        for span in interaction_spans(phases):
            role = span['interaction']['role']
            bm_idx = None
            if role == 'bimanual_grasp':
                bm_idx = len(bm_spans)
                bm_spans.append(span)
            core = span_core(span, clock, grace)
            for condition, _ in hand_load_conditions(entity, span):
                expected[condition] = (role, core, entity, bm_idx)
        if bm_spans:
            bimanual_spans_by_entity[entity] = (phases, bm_spans)
    role_tokens = tuple(f':{r}:' for r in VALID_ROLES)
    actual = [row['condition_id'] for row in conditions if row['condition_id'].startswith('phase:')
              and any(role in row['condition_id'] for role in role_tokens)]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError('Native hand-load conditions do not match the continuous interaction spans')

    def emit(name, values, known, active, comparison, threshold, unit='N', condition_passed=None):
        complete = bool(active.any() and known[active].all())
        result = dict(metric=name, status='known' if complete else 'unknown',
            value=float(values) if values is not None else None, unit=unit,
            coverage_fraction=float(known[active].mean()) if active.any() else 0.,
            comparison=comparison, threshold=float(threshold), passed=condition_passed if complete else None,
            sampling='dense_native_phase_core', backend='native')
        results.append(result)

    for row in conditions:
        name = row['condition_id']
        if not name.startswith('phase:') or (name not in expected and not name.endswith(':ballistic')):
            continue
        active = np.asarray(row['active'], dtype=bool)
        known = np.asarray(row['known'], dtype=bool)
        values = np.asarray(row['values'], dtype=float)
        threshold = next((x for x in row['thresholds'] if x is not None), None)
        if threshold is None:
            raise ValueError(f'Missing phase load threshold for {name}')
        satisfied = values >= threshold
        trustworthy = active & known
        role, core, ent_name, bm_idx = expected.get(name, (None, active, None, None))
        if role:
            if not np.array_equal(active, core):
                raise ValueError(f'Native hand-load window differs from its continuous interaction span: {name}')
            if role == 'contact':
                cutoff = REPLAY_CONTACT_COVERAGE
            elif role == 'support':
                cutoff = REPLAY_SUPPORT_COVERAGE
            elif role == 'regrasp':
                cutoff = REPLAY_REGRASP_UNION_COVERAGE
            else:
                cutoff = REPLAY_GRASP_GROUP_COVERAGE
            fraction = float(satisfied[active].mean()) if active.any() else 0.
            emit(name+':coverage', fraction, known, active, 'ge', cutoff, '1', fraction >= cutoff)
            if role == 'contact':
                continue
            if role == 'grasp':
                grasps.setdefault(name.rsplit(':', 1)[0], []).append((active, known, satisfied))
            elif role == 'bimanual_grasp':
                bimanual_conds.setdefault((ent_name, bm_idx), []).append((active, known, satisfied))
        comparison = 'ge' if role in AIRBORNE_ROLES else 'le'
        reduce = np.min if comparison == 'ge' else np.max
        minimum_or_maximum = reduce(values[trustworthy]) if trustworthy.any() else None
        emit(name, minimum_or_maximum, known, active, comparison, threshold,
             condition_passed=bool(np.asarray(row['ok'])[active].all()))
    for name, group in grasps.items():
        active = group[0][0]
        known = np.logical_and.reduce([row[1] for row in group])
        simultaneous = np.logical_and.reduce([row[2] for row in group])
        fraction = float(simultaneous[active].mean()) if active.any() else 0.
        emit(name+':simultaneous_coverage', fraction, known, active, 'ge', REPLAY_GRASP_OPPOSITION_COVERAGE, '1',
             fraction >= REPLAY_GRASP_OPPOSITION_COVERAGE)
    for entity, (ent_phases, bm_spans) in bimanual_spans_by_entity.items():
        for lo, hi, active_indices in _bimanual_overlap_segments(bm_spans):
            seg_core = span_core(dict(reference_times_s=[lo, hi]), clock, grace)
            seg_ordinals = sorted({
                p for idx in active_indices for p in bm_spans[idx]['phase_indices']
                if float(ent_phases[p]['reference_times_s'][1]) > lo + 1e-12
                and float(ent_phases[p]['reference_times_s'][0]) < hi - 1e-12
            })
            seg_ordinal = seg_ordinals[0] if seg_ordinals else bm_spans[active_indices[0]]['phase_indices'][0]
            hand_knowns = []
            hand_sats = []
            for idx in active_indices:
                c_list = bimanual_conds.get((entity, idx), ())
                if not c_list:
                    continue
                hand_knowns.append(np.logical_and.reduce([r[1] for r in c_list]))
                hand_sats.append(np.logical_and.reduce([r[2] for r in c_list]))
            if len(hand_sats) >= 2:
                known = np.logical_and.reduce(hand_knowns)
                simultaneous = np.sum(np.stack(hand_sats, axis=0), axis=0) >= 2
            else:
                known = hand_knowns[0] if hand_knowns else np.ones(len(clock), dtype=bool)
                simultaneous = np.zeros(len(clock), dtype=bool)
            fraction = float(simultaneous[seg_core].mean()) if seg_core.any() else 0.
            emit(f'phase:{entity}:{seg_ordinal}:bimanual_grasp:opposition', fraction, known, seg_core,
                 'ge', REPLAY_GRASP_OPPOSITION_COVERAGE, '1',
                 fraction >= REPLAY_GRASP_OPPOSITION_COVERAGE)
    by_id = {row['condition_id']: row for row in conditions}
    for entity, phases in contract['entities'].items():
        stat_mask = np.zeros(len(clock), dtype=bool)
        for index, phase in enumerate(phases):
            if not phase.get('stationary'):
                continue
            lo, hi = phase['reference_times_s']
            stat_mask |= (clock >= lo) & ((clock <= hi) if index == len(phases) - 1 else (clock < hi))
        if not stat_mask.any():
            continue
        for metric, unit in (('position_error', 'm'), ('rotation_error', 'rad')):
            row = by_id.get(f'object:{entity}:{metric}')
            if row is None:
                continue
            known = np.asarray(row['known'], dtype=bool)
            values = np.asarray(row['values'], dtype=float)
            thresholds = np.asarray([np.nan if v is None else float(v) for v in row['thresholds']], dtype=float)
            trustworthy = stat_mask & known
            finite_th = thresholds[stat_mask & np.isfinite(thresholds)]
            if not len(finite_th):
                continue
            limit = float(finite_th.min())
            peak = float(values[trustworthy].max()) if trustworthy.any() else None
            emit(f'phase:{entity}:stationary:{metric}', peak, known, stat_mask, 'le', limit, unit,
                 condition_passed=bool(np.asarray(row['ok'])[stat_mask].all()))
    return results


def evaluate_replay(tools,params,replay):
    service=RepairService(tools);frozen=authority(service);evaluation=frozen['evaluation'];result_path=tools.resolve(replay['receipts']['RESULT.json']);root=result_path.parent;receipt=read(result_path)
    require(receipt.get('all_states_identical') is True,'binding_mismatch','Independent replay does not match committed controls and states')
    from repair.scheduler import source_inputs
    from library.bimanual import Scene
    from library.reference_tracking import prepare,annotate_execution
    from repair import events
    sources=source_inputs(dict(request_path=str(tools.resolve(params['request_artifact_id']))));scene=Scene(*sources)
    require(receipt['identity']==scene.identity,'binding_mismatch','Replay scene differs')
    target_request=service.resolve_ref(frozen['target']['published_request_ref']);target_clip=source_inputs(dict(request_path=str(tools.resolve(target_request['artifact_id']))))[0]
    observer=dict(frozen['native'],semantic_observers=evaluation['semantic_observers'],target_clip_ref=dict(path=str(target_clip),sha256=file_digest(Path(target_clip)/'clip.json')))
    from compute_resources import scope,environment
    import os
    with scope(tools.resource_config,'physics',root/'FINAL_REVIEW_LEASE.json',output=root) as lease:
        for key,value in environment(lease).items():os.environ[key]=value
        spec=prepare(sources[0],observer,evaluation['task_end']['reference_start_s'],scene=scene)
        measured=annotate_execution(root,spec,trace_name='states.jsonl.gz')
        trace_sha=file_digest(root/'states.jsonl.gz')
        if 'trace_sha256' in receipt:
            require(trace_sha==receipt['trace_sha256'],'binding_mismatch','Replay trace differs from RESULT.json trace_sha256')
        row=dict(object_progress=measured,native_start_step=0,native_trace_ref=dict(path=str(root/'states.jsonl.gz'),sha256=trace_sha))
        formal_pairs=[]
        for scope in evaluation.get('distance_scopes',[]):
            catalog=read(tools.resolve(service.resolve_ref(scope['pair_scope_ref'])['artifact_id']))
            formal_pairs.extend(p for p in catalog['pairs'] if p['pair_id'] in scope['pair_ids'])
        data=events.extract(root,row,'final_replay',scene,dict(observer,_measurement_pairs=formal_pairs,semantic_observers=evaluation['semantic_observers'],distance_scopes=evaluation.get('distance_scopes',[])),backend='native')
        import torch as t
        physics=read(tools.resolve(frozen['refs']['physics_profile_ref']['artifact_id']))
        from trajectory_protocol.scene_identity import resolve_request_identity
        identity=resolve_request_identity(tools.resolve(params['request_artifact_id']),tools.pipeline.parent/'operation_library_v1')
        require(physics['physics_identity']==identity['physics_identity'],'binding_mismatch','Frozen physics profile differs from replay scene')
        wrench={}
        for metric,values in data['metrics'].items():
            if not metric.startswith('wrist:'):continue
            mask=data['known'][metric];observed=[v for v,k in zip(values,mask) if k and v is not None]
            if not observed:wrench[metric]=dict(status='unknown',samples=0);continue
            tensor=t.tensor(observed,device='cuda',dtype=t.float64);quantiles=t.tensor(physics['wrench_quantiles'],device='cuda',dtype=t.float64)
            limits=[p for p in evaluation['physical_limits'] if p['metric']==metric]
            from trajectory_protocol.intervals import native_intervals
            durations=[]
            for limit in limits:
                if limit['comparison'] not in ('le','lt') or limit['reducer'] not in ('max','first','last','mean'):continue
                interval=dict(window=limit['window'],time_basis='actual',condition=dict(comparison='gt' if limit['comparison']=='le' else 'ge',value=limit['value']))
                durations.append(dict(threshold=limit['value'],unit=data['units'][metric],**native_intervals(interval,data['actual_time_s'],data['reference_time_s'],values,mask)))
            wrench[metric]=dict(status='known' if all(mask) else 'partial',samples=len(observed),unit=data['units'][metric],peak=float(tensor.max()),quantiles=dict(zip(map(str,physics['wrench_quantiles']),t.quantile(tensor,quantiles).cpu().tolist())),exceedance_intervals=durations,frame='world',torque_reference='wrist_body_origin')
        review_policy=read(tools.resolve(frozen['refs']['final_review_policy_ref']['artifact_id']))
        results=[events.predicate_result(p,data,{}) for p in [*evaluation['task_conditions'],*evaluation['physical_limits']]]
    results.extend(phase_review(data['conditions'], spec['config']['phase_interaction_contract'],
                                data['reference_time_s'], spec['phase_evaluation']['contact_transition_grace_s']))
    times=data['actual_time_s'];refs=data['reference_time_s'];target=evaluation['task_end'];timing=evaluation['timing_policy']
    coverage=bool(refs and refs[0]<=target['reference_start_s']+1e-9 and refs[-1]>=target['reference_end_s']-1e-9)
    duration=bool(times and timing['duration_min_s']<=times[-1]<=timing['duration_max_s'])
    qualified=bool(data['qualification']) and all(v is True for v in data['qualification'])
    failed=any(p['passed'] is False for p in results) or any(v is False for v in data['qualification']) or bool(times and not duration)
    complete=coverage and duration and qualified and all(p['passed'] is True for p in results)
    outcome='failed' if failed else 'passed' if complete else 'unknown'
    report=dict(schema='trajectory.final_review.v1',experiment_protocol_ref=frozen['protocol_ref'],task_target_ref=frozen['refs']['task_target_ref'],evaluation_contract_ref=frozen['refs']['evaluation_contract_ref'],
        replay_ref=service.ref(replay['receipts']['RESULT.json']),objective_outcome=outcome,full_reference_coverage=coverage,duration_within_bounds=duration,tracking_qualified=qualified,conditions=results,
        physics_profile_ref=frozen['refs']['physics_profile_ref'],physical_scope=physics['scope_statement'],wrist_wrench=wrench,auxiliary_forces=False,human_review_status='pending' if review_policy['human_review_required'] else 'not_required',model_assessment=None,observation_scope=dict(stage='final_replay',backend='native',trace_ref=row['native_trace_ref']))
    from trajectory_protocol.validation import validate
    validate(report,'trajectory.final_review.v1')
    path=root/'FINAL_REVIEW.json';publish(path,report)
    return dict(report,artifact_ref=service.ref(tools.register(path,'actual_execution')))


def blind_review_bundle(tools,objective,render,directory):
    """Export media under anonymous names; keep identity mapping in private receipt."""
    import shutil,uuid
    service=RepairService(tools);frozen=authority(service)
    policy=read(tools.resolve(frozen['refs']['final_review_policy_ref']['artifact_id']))
    if not policy['human_review_required']:return dict(status='not_required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    anonymous_id=uuid.uuid4().hex;media=[];mapping=[]
    for name,aid in render.get('artifacts',{}).items():
        source=tools.resolve(aid)
        if source.suffix.lower() not in ('.mp4','.webm','.png','.jpg','.jpeg'):continue
        target=directory/(str(len(media))+source.suffix.lower());shutil.copyfile(source,target)
        media.append(dict(file=target.name,sha256=file_digest(target)))
        mapping.append(dict(file=target.name,source_artifact_id=aid))
    require(media,'insufficient_observation','Human review requires actual replay media')
    packet=dict(schema='trajectory.blind_review_packet.v1',anonymous_id=anonymous_id,task_description=frozen['target']['task_description'],media=media,status='pending',objective_result_disclosed=False,method_identity_disclosed=False)
    from trajectory_protocol.validation import validate
    validate(packet,packet['schema'])
    publish(directory/'REVIEW.json',packet)
    private=dict(schema='trajectory.blind_review_mapping.v1',anonymous_id=anonymous_id,experiment_protocol_ref=frozen['protocol_ref'],objective_report_ref=objective['artifact_ref'],media=mapping)
    validate(private,private['schema'])
    publish(directory.parent/'HUMAN_REVIEW_MAPPING.json',private)
    return dict(status='pending',anonymous_id=anonymous_id,packet_ref=service.ref(tools.register(directory/'REVIEW.json','actual_execution')),blind=policy['blind_review'])
