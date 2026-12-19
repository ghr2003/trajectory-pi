"""Reproduce a sequence of coupled, executed prefixes from the clip's original reset."""
import gzip
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np

from .bimanual import Scene, require, stage, state_hash, observations_equal
from .common import digest, finite_array, read_json, se3, sha256, write_json
from . import work_part_review
from .command_plan import load_plan


def replay(clip, config, reference, prefixes, output, *, end_step=None):
    require(bool(prefixes), 'expected_executed_prefixes')
    require(end_step is None or type(end_step) is int and end_step > 0, 'invalid_retained_end_step')
    scene = Scene(clip, config, reference)
    scene.restore(scene.reset)
    step = 0
    clock = scene.start_clock
    endpoint = state_hash(scene.reset)
    receipts, commands, wrists = [], [], []
    tracking_prefixes=[]
    rollout = {k: [] for k in ('time_s', 'reference_time_s', 'q_actual', 'hand_pose', 'object_pose')}
    for name in scene.b.monitored:
        rollout['joint:'+name] = []
    qpos, qvel = [scene.d.qpos.copy()], [scene.d.qvel.copy()]
    out, temporary = stage(output)
    with temporary as work:
        dst = Path(work) / 'episode'
        dst.mkdir()
        scene.b.snapshot(dst)
        shutil.copyfile(reference, dst/'retarget.npz')
        with gzip.open(dst/'states.jsonl.gz', 'wt') as observations:
            def record():
                observation = scene.observe()
                rollout['time_s'].append(scene.d.time)
                progress = clock.at(scene.d.time)
                rollout['reference_time_s'].append(progress)
                rollout['q_actual'].append(scene.d.qpos[scene.b.qadr].copy())
                rollout['hand_pose'].append([observation['hands'][h['side']]['root_pose'] for h in scene.b.hands])
                rollout['object_pose'].append([observation['objects'][o['id']] for o in scene.b.objects])
                for name, joint in scene.b.monitored.items():
                    rollout['joint:'+name].append(float(scene.d.qpos[scene.m.jnt_qposadr[joint]]))
                observations.write(json.dumps(dict(native_step=step, reference_time_s=progress, observation=observation),
                                              separators=(',', ':'), allow_nan=False) + '\n')
                return observation

            record()
            for prefix in map(Path, prefixes):
                receipt_path = prefix/'RECEIPT.json'
                receipt = read_json(receipt_path)
                trace = prefix/'trace.jsonl.gz'
                end = read_json(prefix/'END.json')
                require(receipt['schema'] in ('bimanual.prefix.v1','bimanual.prefix.v2') and receipt['status'] == ('committed_simulation' if receipt.get('execution_kind')=='sim_commit_verified' else 'executed')
                        and receipt['identity'] == scene.identity and receipt['native_start_step'] == step
                        and receipt['start_clock_sha256'] == digest(clock.segments)
                        and receipt['start_sha256'] == endpoint and sha256(trace) == receipt['trace_sha256'],
                        'changed_or_noncontiguous_prefix')
                source_last = receipt['native_end_step']
                end_state = finite_array(end['integration_state'], scene.reset.shape, 'checkpoint_state')
                selected = scene.checkpoint_clock(end, end_state)
                if receipt['schema']=='bimanual.prefix.v2':
                    require(abs(clock.at(step*scene.dt)-selected.at(step*scene.dt))<1e-8,'prefix_clock_discontinuity')
                    plan=load_plan(receipt['command_plan'],prefix,scene=scene,expected_start=step)
                    scene.measurement_pairs=plan.manifest['provenance'].get('measurement_pairs',[])
                    require(plan.digest==receipt['command_compiled_digest'] and plan.manifest['binding']['start_state_digest']==endpoint,
                            'replay_command_binding_changed')
                else:
                    plan=None
                    scene.measurement_pairs=[]
                    require(clock.branch(selected.segments, step*scene.dt).segments == selected.segments,'prefix_clock_discontinuity')
                clock = selected
                require(step < source_last <= scene.clock_limit(clock) and receipt['verified_rows' if receipt.get('execution_kind')=='sim_commit_verified' else 'matched_rows'] == source_last-step+1,
                        'invalid_prefix_length')
                last = min(source_last,end_step) if end_step is not None else source_last
                with gzip.open(trace, 'rt') as rows:
                    first = json.loads(next(rows))
                    # This boundary row was recorded with the selected clock.
                    # A new future slowdown can change its last floating bit;
                    # clock.branch above already preserves executed history.
                    require(first['native_step'] == step and first['state_sha256'] == endpoint
                            and abs(float(first['reference_time_s']) - float(clock.at(scene.d.time))) <= 1e-12
                            and first['applied_command'] is None, 'prefix_start_state_mismatch')
                    for line in rows:
                        if step == last and last < source_last:
                            break
                        row = json.loads(line)
                        step += 1
                        require(row['native_step'] == step <= last, 'nonconsecutive_execution_trace')
                        command = row['applied_command']
                        require(abs(float(command['reference_time_s']) - float(clock.at(scene.d.time))) <= 1e-12,
                                'command_clock_mismatch')
                        roots = se3(command['root_pose'])
                        require(roots.shape == (len(scene.b.hands), 4, 4), 'participating_wrist_commands_required')
                        q = finite_array(command['q_command'], scene.lower.shape, 'q_command')
                        require(np.all(q >= scene.lower) and np.all(q <= scene.upper), 'invalid_joint_command')
                        if plan is not None:
                            index=step-receipt['native_start_step']-1
                            applied=scene.apply_compiled(plan,index)
                            # Aligned with command_plan.py clock_payload_mismatch (< 1e-9):
                            # IEEE-754 binary64 sequential mj_step (d.time += dt) vs t0 + k*dt
                            # accumulates up to N*ulp(T) ~ 15000 * 7.11e-15 ~ 1.07e-10 s over T=60 s.
                            same_clock = abs(float(plan.arrays['reference_time_s'][index]) - float(command['reference_time_s'])) <= 1e-9
                            require(same_clock and all(value == command[key] for key,value in applied.items()),
                                    'trace_differs_from_canonical_payload')
                        else:scene.b.command(roots, q)
                        mujoco.mj_step(scene.m, scene.d)
                        mujoco.mj_forward(scene.m, scene.d)
                        endpoint = state_hash(scene.snapshot())
                        require(endpoint == row['state_sha256']
                                and abs(float(row['reference_time_s']) - float(clock.at(scene.d.time))) <= 1e-12
                                and observations_equal(record(),row['observation']),
                                f'continuous_replay_differs_at_step_{step}')
                        commands.append(q)
                        wrists.append(roots)
                        qpos.append(scene.d.qpos.copy())
                        qvel.append(scene.d.qvel.copy())
                require(source_last == end['native_step'] and end['identity'] == scene.identity
                        and end['schema'] in ('bimanual.executed_checkpoint.v1','bimanual.executed_checkpoint.v2')
                        and receipt['end_state_sha256'] == end['state_sha256'] == state_hash(end_state),
                        'prefix_endpoint_mismatch')
                require(step == last and (last < source_last or endpoint == end['state_sha256']),
                        'retained_prefix_endpoint_mismatch')
                tracked=receipt.get('reference_tracking',{})
                bad=tracked.get('metrics',{}).get('first_deviation_local_step')
                tracking_prefixes.append(dict(native_start_step=receipt['native_start_step'],native_end_step=last,
                    status=tracked.get('status','unavailable'),config_sha256=tracked.get('config_sha256'),
                    fully_qualified=(bad is None or bad>last-receipt['native_start_step']) if tracked.get('status')=='available' else None))
                receipts.append(dict(path=str(receipt_path.resolve()), sha256=sha256(receipt_path),
                                     retained_native_end_step=last, source_native_end_step=source_last,
                                     source_trace_sha256=sha256(trace)))
                if end_step is not None and step == end_step:
                    break
        require(end_step is None or step == end_step, 'retained_end_exceeds_executed_chain')
        transitions = dst/'TRANSITIONS.npz'
        np.savez_compressed(transitions, time_s=np.arange(step+1)*scene.dt, qpos=qpos, qvel=qvel,
                            reference_time_s=rollout['reference_time_s'],
                            wrist_command_world=wrists, joint_command_rad=commands,
                            hand_order=[h['side'] for h in scene.b.hands],
                            joint_names=[scene.m.joint(int(j)).name for j in scene.b.jids])
        np.savez_compressed(dst/'rollout.npz', **rollout)
        progress = rollout['reference_time_s'][-1]
        complete = progress >= scene.t[-1]-1e-9
        meta = read_json(Path(clip)/'clip.json')
        config_data = read_json(config)
        work_contract = work_part_review.from_clip(meta, config_data)
        result = dict(schema='bimanual.replay.v1', identity=scene.identity, inputs=scene.inputs,
                      work_part_contract=work_contract,
                      prefixes=receipts, replayed_steps=step, all_states_identical=True,
                      reference_tracking_prefixes=tracking_prefixes,
                      reference_tracking_chain_qualified=all(p['fully_qualified'] is True for p in tracking_prefixes),
                      reference_timeline_complete=bool(complete), status='awaiting_review' if complete else 'partial_replay',
                      retained_range=dict(native_start_step=0,native_end_step=step,
                          reference_start_s=0.,reference_end_s=progress,
                          reference_duration_s=float(scene.t[-1]),requested_end_step=end_step),
                      training_accepted=False, task_success=None, final_state_sha256=endpoint,
                      trace_sha256=sha256(dst/'states.jsonl.gz'), transitions_sha256=sha256(transitions))
        write_json(dst/'RESULT.json', result)
        # The operation library can render these actual states with its normal review tool.
        report = dict(schema_version=2, work_part_contract=work_contract, clip_id=meta['clip_id'], op_type=meta['op_type'],
                      source=meta['source'], license=meta.get('license'), source_clip=str(Path(clip).resolve()),
                      source_clip_sha256=scene.inputs['clip'], input_trajectory_sha256=scene.inputs['trajectory'],
                      config_path=str(Path(config).resolve()), resolved_config=config_data,
                      validation_level=result['status'], status='pending', automatic_pass=False,
                      pending_requirements=['operation_library_validation'],
                      artifacts={p.name:sha256(p) for p in dst.iterdir() if p.is_file()})
        write_json(dst/'report.json', report)
        dst.rename(out)
    return result
