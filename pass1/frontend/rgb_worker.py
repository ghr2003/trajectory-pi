"""Run the installed RGB models with this package's shared hand normalization and persistent batching."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

try:
    from .hand_tracks import export_hand
except ImportError:
    from hand_tracks import export_hand

HERE = Path(__file__).resolve().parent


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def _str2bool(value):
    if isinstance(value, bool):
        return value
    low = str(value).strip().lower()
    if low in ('yes', 'true', 't', 'y', '1'):
        return True
    if low in ('no', 'false', 'f', 'n', '0'):
        return False
    raise ValueError(f'Expected boolean value, got {value!r}')


def _script_index(argv):
    idx = 1
    while idx < len(argv) and argv[idx].startswith('-'):
        if argv[idx] in ('-m', '-c', '-W', '-X'):
            return None
        idx += 1
    return idx if idx < len(argv) else None


def _parse_flag_map(tokens, bool_flags=()):
    values = {}
    flags = set()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in bool_flags:
            flags.add(tok)
            i += 1
        elif tok.startswith('--') and i + 1 < len(tokens):
            values[tok] = tokens[i + 1]
            i += 2
        else:
            return None, None
    return values, flags


def _parse_sam3_job(job):
    argv = job.get('argv') or []
    sidx = _script_index(argv)
    if sidx is None or Path(argv[sidx]).name != 'run_sam3_video.py':
        return None
    values, flags = _parse_flag_map(argv[sidx + 1:], bool_flags={'--click'})
    if values is None or '--click' in flags:
        return None
    if not ({'--video', '--obj_id', '--output_dir'} <= set(values)):
        return None
    if '--points' not in values and '--text' not in values:
        return None
    if '--points' in values and '--point_labels' not in values:
        return None
    key = (
        str(argv[0]),
        str(values.get('--checkpoint', '')),
        str(job.get('cwd') or ''),
        tuple(sorted((job.get('env') or {}).items())),
        str(job.get('path_prepend') or ''),
        str(job.get('library_path_prepend') or ''),
    )
    item = dict(
        name=job['name'],
        video=values['--video'],
        obj_id=values['--obj_id'],
        frame_idx=int(values.get('--frame_idx', 0)),
        output_dir=values['--output_dir'],
        points=values.get('--points'),
        point_labels=values.get('--point_labels'),
        text=values.get('--text'),
    )
    return dict(
        key=key,
        python=str(argv[0]),
        original_script=Path(argv[sidx]),
        checkpoint=values.get('--checkpoint'),
        item=item,
    )


def _parse_sam3d_job(job):
    argv = job.get('argv') or []
    sidx = _script_index(argv)
    if sidx is None or Path(argv[sidx]).name != 'sam3d_texture.py':
        return None
    if sidx + 1 >= len(argv) or argv[sidx + 1] == '--batch-manifest':
        return None
    exporter = argv[sidx + 1]
    values, flags = _parse_flag_map(
        argv[sidx + 2:],
        bool_flags={'--with_hand_mesh', '--force_layout_post_optimization', '--disable_shape_icp',
                    '--skip_missing_masks', '--skip_existing', '--dry_run'},
    )
    if values is None or '--with_hand_mesh' in flags:
        return None
    if not ({'--image_path', '--masks_dir', '--config'} <= set(values)):
        return None
    if any(k in values for k in ('--images_dir', '--json_path', '--masks_root')):
        return None
    key = (
        str(argv[0]),
        str(exporter),
        str(values['--config']),
        str(job.get('cwd') or ''),
        tuple(sorted((job.get('env') or {}).items())),
        str(job.get('path_prepend') or ''),
        str(job.get('library_path_prepend') or ''),
    )
    item = dict(
        name=job['name'],
        image_path=values['--image_path'],
        masks_dir=values['--masks_dir'],
        seed=int(values.get('--seed', 42)),
        with_mesh_postprocess=_str2bool(values.get('--with_mesh_postprocess', True)),
        with_texture_baking=_str2bool(values.get('--with_texture_baking', True)),
        use_vertex_color=_str2bool(values.get('--use_vertex_color', False)),
        force_layout_post_optimization='--force_layout_post_optimization' in flags,
        disable_shape_icp='--disable_shape_icp' in flags,
    )
    return dict(
        key=key,
        python=str(argv[0]),
        original_script=Path(argv[sidx]),
        exporter=str(exporter),
        config=str(values['--config']),
        item=item,
    )


def _group_jobs(names, jobs_by_name):
    """Group consecutive compatible SAM3 or SAM3D jobs while preserving exact stage order."""
    groups = []
    for name in names:
        job = jobs_by_name[name]
        sam3 = _parse_sam3_job(job)
        if sam3 is not None:
            if groups and groups[-1]['kind'] == 'sam3' and groups[-1]['key'] == sam3['key']:
                groups[-1]['members'].append((name, job, sam3))
            else:
                groups.append(dict(kind='sam3', key=sam3['key'], members=[(name, job, sam3)]))
            continue
        sam3d = _parse_sam3d_job(job)
        if sam3d is not None:
            if groups and groups[-1]['kind'] == 'sam3d' and groups[-1]['key'] == sam3d['key']:
                groups[-1]['members'].append((name, job, sam3d))
            else:
                groups.append(dict(kind='sam3d', key=sam3d['key'], members=[(name, job, sam3d)]))
            continue
        groups.append(dict(kind='single', key=None, members=[(name, job, None)]))
    return groups


def _job_env(job):
    env = dict(
        os.environ,
        PYTHONPATH=job['cwd'],
        PYOPENGL_PLATFORM='egl',
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
    )
    env.update(job.get('env', {}))
    if job.get('path_prepend'):
        env['PATH'] = job['path_prepend'] + os.pathsep + env.get('PATH', '')
    if job.get('library_path_prepend'):
        env['LD_LIBRARY_PATH'] = job['library_path_prepend'] + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    return env


def _split_batch_log(log_text, names, start_tag, end_tag):
    """Split a combined batch log into per-item sections and identify any failing item."""
    lines = log_text.splitlines(keepends=True)
    start_prefix = f'=== [{start_tag}] '
    end_prefix = f'=== [{end_tag}] '
    first_start = None
    starts = {}
    ends = {}
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(start_prefix) and stripped.endswith(' ==='):
            item_name = stripped[len(start_prefix):-4]
            if first_start is None:
                first_start = i
            starts[item_name] = i
        elif stripped.startswith(end_prefix) and stripped.endswith(' ==='):
            item_name = stripped[len(end_prefix):-4]
            ends[item_name] = i
    header = ''.join(lines[:first_start]) if first_start is not None else ''
    sections = {}
    statuses = {}
    for idx, name in enumerate(names):
        if name not in starts:
            statuses[name] = 'not_started'
            continue
        s = starts[name]
        if name in ends and ends[name] >= s:
            e = ends[name] + 1
            statuses[name] = 'complete'
        else:
            next_starts = [starts[other] for other in names[idx + 1:] if other in starts]
            e = min(next_starts) if next_starts else len(lines)
            statuses[name] = 'failed'
        sections[name] = header + ''.join(lines[s:e])
    return sections, statuses


def _write_split_logs(root, batch_log_path, names, start_tag, end_tag, returncode):
    log_text = batch_log_path.read_text(errors='replace') if batch_log_path.is_file() else ''
    sections, statuses = _split_batch_log(log_text, names, start_tag, end_tag)
    failed_name = next((n for n in names if statuses.get(n) == 'failed'), None)
    if returncode != 0 and failed_name is None and names:
        failed_name = next((n for n in names if statuses.get(n) == 'not_started'), names[0])
        sections[failed_name] = log_text
        statuses[failed_name] = 'failed'
    for name in names:
        if name in sections:
            target = root / (name + '.log')
            if not target.exists():
                target.write_text(sections[name])
    return statuses, failed_name


def _write_prompt_evidence(root, name, role, req, worker, entry):
    import cv2
    import numpy as np

    mask_path = root / name / 'masks' / f"frame_{req['frame']:06d}_masks" / (role + '.png')
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    qa = worker.mask_evidence(mask > 0, req)
    qa = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in qa.items()}
    qa.update(
        mask_sha256=_sha(mask_path),
        frame=req['frame'],
        request=req,
        visible_pixels_only=True,
        metric_scale_verified=False,
    )
    _write(root / name / 'PROMPT_EVIDENCE.json', qa)
    entry['prompt_evidence'] = qa


def _write_geometry_review(folder, req, receipt, worker, entry):
    review = worker.assess_semantics(req, dict(opening='unknown', dimension_basis='learned_metric_prior'))
    review.update(
        layout_sha256=_sha(folder / 'layout.json'),
        request=req,
        ratio_priors_consumed_by='pending geometry fit; not SAM3D conditioning',
        task_relations=receipt['relations'],
        optimizer_input_ready=False,
    )
    _write(folder / 'GEOMETRY_REVIEW.json', review)
    entry['geometry_review'] = review


def _wanted_frames(requests, names, jobs_by_name):
    frames = {r['frame'] for r in requests}
    for name in names:
        parsed = _parse_sam3d_job(jobs_by_name[name])
        if parsed is not None:
            match = re.fullmatch(r'(\d+)\.png', Path(parsed['item']['image_path']).name)
            if match:
                frames.add(int(match.group(1)))
    return frames


def _execute_batched(plan_path, names, worker, selected_export_hand):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    root = plan_path.parent
    compiled = Path(plan['compiled'])
    receipt = json.loads((compiled / 'COMPILE_RECEIPT.json').read_text())
    if _sha(plan['video']) != receipt['video_sha256'] or _sha(compiled / 'HINTS.json') != receipt['annotation_sha256']:
        raise ValueError('prepared evidence changed')
    jobs = {j['name']: j for j in plan['jobs']}
    if not names or len(set(names)) != len(names) or not set(names) <= set(jobs):
        raise ValueError('explicit unique planned stages required')
    report_path = root / ('RUN_' + str(time.time_ns()) + '.json')
    report = dict(
        plan_sha256=_sha(plan_path),
        selected_jobs=names,
        started=time.time(),
        status='RUNNING',
        jobs=[],
        uses_egodex_labels=False,
        metric_scale_verified=False,
        optimizer_input_ready=False,
    )
    requests = json.loads((compiled / 'OBJECT_REQUESTS.json').read_text())
    by_role = {r['role']: r for r in requests}
    wanted = _wanted_frames(requests, names, jobs)
    report['decoded_video'] = worker.timeline_and_frames(plan['video'], root / 'source_frames', wanted)
    _write(report_path, report)

    sam3_batch_idx = 0
    sam3d_batch_idx = 0
    try:
        for group in _group_jobs(names, jobs):
            kind = group['kind']
            members = group['members']

            if kind == 'single':
                name, job, _ = members[0]
                entry = dict(name=name, started=time.time(), argv=job['argv'])
                report['jobs'].append(entry)
                sidx = _script_index(job['argv'])
                script = Path(job['argv'][sidx if sidx is not None else 1])
                entry['script_sha256'] = _sha(script)
                if job.get('expected_commit'):
                    checkout = Path(plan['runtime']['egohand_root']) / 'vendor/IsaacCapture'
                    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
                    if commit != job['expected_commit']:
                        raise ValueError('EgoHand source revision changed')
                    entry['upstream_commit'] = commit
                if name.startswith('mesh_'):
                    role = name.removeprefix('mesh_')
                    qa = json.loads((root / ('segment_' + role) / 'PROMPT_EVIDENCE.json').read_text())
                    if not qa['all_prompts_agree'][0]:
                        raise ValueError('segmentation does not match reviewed object points')
                env = _job_env(job)
                _write(report_path, report)
                with (root / (name + '.log')).open('x') as log:
                    completed = subprocess.run(job['argv'], cwd=job['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT)
                entry.update(returncode=completed.returncode, finished=time.time())
                _write(report_path, report)
                if completed.returncode:
                    raise RuntimeError(name + ' failed; inspect ' + name + '.log')
                if name == 'hand':
                    result_root = root / 'hand' / Path(plan['video']).stem
                    entry['hands'] = {}
                    for side in ('left', 'right'):
                        entry['hands'][side] = selected_export_hand(
                            result_root / (side + '_results.npz'),
                            root / 'source_frames/timeline.npz',
                            root / (side + '_CAMERA_REFERENCE.npz'),
                        )
                elif name.startswith('segment_'):
                    role = name.removeprefix('segment_')
                    _write_prompt_evidence(root, name, role, by_role[role], worker, entry)
                elif name.startswith('mesh_'):
                    role = name.removeprefix('mesh_')
                    req = by_role[role]
                    folder = root / ('segment_' + role) / 'masks' / f"frame_{req['frame']:06d}_masks"
                    _write_geometry_review(folder, req, receipt, worker, entry)

            elif kind == 'sam3':
                suffix = '' if sam3_batch_idx == 0 else f'_{sam3_batch_idx}'
                sam3_batch_idx += 1
                manifest_path = root / f'SAM3_BATCH{suffix}.json'
                batch_log_path = root / f'sam3_batch{suffix}.log'
                batch_script = HERE / 'sam3_batch.py'
                first_job, first_meta = members[0][1], members[0][2]
                batch_argv = [first_meta['python'], '-B', str(batch_script), '--batch-manifest', str(manifest_path)]
                save_overlays = os.environ.get('RGB_FRONTEND_DEBUG_OVERLAYS') == '1'
                if save_overlays:
                    batch_argv.append('--save-overlays')
                sam3_pkg_dir = str(Path(first_job['cwd']) / 'modules/sam3') if first_job.get('cwd') else None
                _write(manifest_path, dict(
                    checkpoint=first_meta['checkpoint'],
                    sam3_pkg_dir=sam3_pkg_dir,
                    save_overlays=save_overlays,
                    items=[meta['item'] for _, _, meta in members],
                ))
                started = time.time()
                entries = {}
                script_hash = _sha(batch_script)
                for name, job, meta in members:
                    entry = dict(
                        name=name,
                        started=started,
                        argv=job['argv'],
                        batch_argv=batch_argv,
                        batch_manifest=str(manifest_path),
                        script_sha256=script_hash,
                    )
                    if meta['original_script'].is_file():
                        entry['original_script_sha256'] = _sha(meta['original_script'])
                    report['jobs'].append(entry)
                    entries[name] = entry
                _write(report_path, report)
                env = _job_env(first_job)
                member_names = [name for name, _, _ in members]
                with batch_log_path.open('x') as log:
                    completed = subprocess.run(batch_argv, cwd=first_job['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT)
                finished = time.time()
                statuses, failed_name = _write_split_logs(
                    root, batch_log_path, member_names, 'SAM3_BATCH_ITEM_START', 'SAM3_BATCH_ITEM_END', completed.returncode
                )
                for name in member_names:
                    st = statuses.get(name)
                    rc = 0 if (completed.returncode == 0 or st == 'complete') else (completed.returncode if name == failed_name else None)
                    entries[name].update(returncode=rc, finished=finished, batch_log=str(batch_log_path))
                _write(report_path, report)
                if completed.returncode:
                    target_name = failed_name or member_names[0]
                    raise RuntimeError(target_name + ' failed; inspect ' + target_name + '.log')
                for name, _, _ in members:
                    if name.startswith('segment_'):
                        role = name.removeprefix('segment_')
                        _write_prompt_evidence(root, name, role, by_role[role], worker, entries[name])

            elif kind == 'sam3d':
                suffix = '' if sam3d_batch_idx == 0 else f'_{sam3d_batch_idx}'
                sam3d_batch_idx += 1
                manifest_path = root / f'SAM3D_BATCH{suffix}.json'
                batch_log_path = root / f'sam3d_batch{suffix}.log'
                batch_script = HERE / 'sam3d_texture.py'
                first_job, first_meta = members[0][1], members[0][2]
                batch_argv = [first_meta['python'], '-B', str(batch_script), '--batch-manifest', str(manifest_path)]
                started = time.time()
                entries = {}
                script_hash = _sha(batch_script)
                for name, job, _ in members:
                    entry = dict(
                        name=name,
                        started=started,
                        argv=job['argv'],
                        batch_argv=batch_argv,
                        batch_manifest=str(manifest_path),
                        script_sha256=script_hash,
                    )
                    report['jobs'].append(entry)
                    entries[name] = entry
                    if name.startswith('mesh_'):
                        role = name.removeprefix('mesh_')
                        qa = json.loads((root / ('segment_' + role) / 'PROMPT_EVIDENCE.json').read_text())
                        if not qa['all_prompts_agree'][0]:
                            raise ValueError('segmentation does not match reviewed object points')
                _write(manifest_path, dict(
                    exporter=first_meta['exporter'],
                    config=first_meta['config'],
                    items=[meta['item'] for _, _, meta in members],
                ))
                _write(report_path, report)
                env = _job_env(first_job)
                member_names = [name for name, _, _ in members]
                with batch_log_path.open('x') as log:
                    completed = subprocess.run(batch_argv, cwd=first_job['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT)
                finished = time.time()
                statuses, failed_name = _write_split_logs(
                    root, batch_log_path, member_names, 'SAM3D_BATCH_ITEM_START', 'SAM3D_BATCH_ITEM_END', completed.returncode
                )
                for name in member_names:
                    st = statuses.get(name)
                    rc = 0 if (completed.returncode == 0 or st == 'complete') else (completed.returncode if name == failed_name else None)
                    entries[name].update(returncode=rc, finished=finished, batch_log=str(batch_log_path))
                _write(report_path, report)
                if completed.returncode:
                    target_name = failed_name or member_names[0]
                    raise RuntimeError(target_name + ' failed; inspect ' + target_name + '.log')
                for name, _, meta in members:
                    if name.startswith('mesh_'):
                        role = name.removeprefix('mesh_')
                        req = by_role[role]
                        folder = Path(meta['item']['masks_dir'])
                        _write_geometry_review(folder, req, receipt, worker, entries[name])

        report['status'] = 'SELECTED_STAGES_COMPLETE'
    except BaseException as exc:
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        report['finished'] = time.time()
        _write(report_path, report)
    print(json.dumps(dict(report=str(report_path), status=report['status'])))


def _should_batch(plan_data, names, worker):
    if not isinstance(plan_data, dict) or not isinstance(plan_data.get('jobs'), list):
        return False
    if not hasattr(worker, 'timeline_and_frames'):
        return False
    jobs = {j['name']: j for j in plan_data['jobs'] if isinstance(j, dict) and 'name' in j}
    for name in names:
        job = jobs.get(name)
        if job is not None and (_parse_sam3_job(job) is not None or _parse_sam3d_job(job) is not None):
            return True
    return False


def execute(plan, jobs, worker):
    plan_data = json.loads(Path(plan).read_text())
    sides = plan_data['participating_hands']
    if not isinstance(sides, list) or len(sides) not in (1, 2) or len(set(sides)) != len(sides) or not set(sides) <= {'left', 'right'}:
        raise ValueError('Plan must bind the selected participating hands')

    def selected(result, timeline, output):
        side = Path(result).name.removesuffix('_results.npz')
        if side not in ('left', 'right'):
            raise ValueError('Unknown hand result side')
        if side not in sides:
            return dict(status='not_participating', prediction_required=False)
        return export_hand(result, timeline, output)

    original = worker.export_hand
    worker.export_hand = selected
    try:
        if _should_batch(plan_data, jobs, worker):
            _execute_batched(plan, jobs, worker, selected)
        else:
            worker.execute(plan, jobs)
    finally:
        worker.export_hand = original


if __name__ == '__main__':
    from rgb_frontend import worker
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--jobs', required=True)
    args = parser.parse_args()
    execute(args.plan, args.jobs.split(','), worker)
