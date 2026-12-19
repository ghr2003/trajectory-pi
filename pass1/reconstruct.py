"""Inspect RGB, call existing perception tools, and compose selected measurements into a scene."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from frontend import run as frontend
from frontend.components import artifact, compose, read, sha, stage_joint_inputs

ROOT = Path(__file__).resolve().parent


def inspect(video, output, *, frames=None, samples=8):
    video = video.resolve()
    info = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_streams',
        '-show_entries','stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time',
        '-of','json',str(video)]))
    stream = info['streams'][0]
    pts = [float(f['best_effort_timestamp_time']) for f in info['frames']]
    if not pts or samples < 1:
        raise ValueError('Video and sample count must contain at least one frame')
    try:
        fps = float(Fraction(stream['avg_frame_rate']))
    except (KeyError, ZeroDivisionError, ValueError):
        fps = None
    if not fps or fps <= 0:
        fps = (len(pts)-1)/(pts[-1]-pts[0]) if len(pts)>1 and pts[-1]>pts[0] else None
    indices = sorted(set(frames)) if frames is not None else sorted({
        round(i*(len(pts)-1)/max(1, min(samples,len(pts))-1)) for i in range(min(samples,len(pts)))})
    if not indices or min(indices) < 0 or max(indices) >= len(pts):
        raise ValueError('Requested frame outside original RGB stream')
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)/'review'
        folder.mkdir()
        select = '+'.join(f'eq(n\\,{i})' for i in indices)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-noautorotate','-i',str(video),
                        '-map','0:v:0','-vf','select='+select,'-vsync','0','-q:v','2',
                        str(folder/'%06d.jpg')], check=True)
        images = []
        for j,i in enumerate(indices,1):
            name = f'frame_{i:06d}.jpg'
            path = folder/name
            (folder/f'{j:06d}.jpg').rename(path)
            images.append(dict(frame=i,pts_s=pts[i],path=str(output/name),sha256=sha(path)))
        source = dict(video_sha256=sha(video),frame_count=len(pts),
                      image_size_wh=[stream['width'],stream['height']],fps=fps)
        result = dict(status='ready_for_rgb_review', video=str(video), source=source, frames=images,
                      available_tools=['inspect','camera','hand','mask','mesh','motion','motion-prepare','compose','register','scene','probe'],
                      handoff=dict(
                          action='Review source frames; choose observations and keep occluded relations unknown.',
                          selections='reconstruct.py compose --video VIDEO --selection SELECTION --output ASSEMBLY',
                          continue_run='run.py --video VIDEO --hints HINTS --deployment DEPLOYMENT '
                                       '--components ASSEMBLY/SCENE.json --agent-trajectory --output RUN'))
        frontend.write(folder/'RESULT.json',result)
        os.rename(folder,output)
    return result


def frontend_deployment(path):
    return frontend.frontend_deployment(read(path))


def register(args):
    """Use the production fitter on an explicit assembly, or run the existing complete frontend."""
    video, output = args.video.resolve(), args.output.resolve()
    dep = frontend_deployment(args.deployment)
    with tempfile.TemporaryDirectory() as temp:
        config = Path(temp)/'DEPLOYMENT.json'
        frontend.write(config,dep)
        argv = ['--video',str(video),'--output',str(output),'--deployment',str(config),'--hints',str(args.hints)]
        if args.components is None:
            if args.prepare_only:
                raise ValueError('--prepare-only requires selected components')
            return frontend.main(argv+(['--plan-only'] if args.plan_only else []))
        scene = read(args.components)
        if scene['schema'] != 'rgb_scene_components_v1' or scene['source']['sha256'] != sha(video):
            raise ValueError('Component assembly belongs to a different video')
        if frontend.main(argv+['--plan-only']):
            return 1
    manifest_path = output/'FRONTEND_MANIFEST.json'
    manifest = read(manifest_path)
    try:
        hints = read(output/'inputs/HINTS.json')
        manifest['component_assembly'] = artifact(args.components)
        full = read(output/'COMMAND_PLAN.json')
        start = next(i for i,s in enumerate(full['stages']) if s['name']=='bind_joint_inputs')
        tail = full['stages'][start:]
        stages = [s for s in tail if s['name'] in ('bind_joint_inputs','joint_prepare')] if args.prepare_only else [full['stages'][0],*tail]
        plan = dict(full,stages=stages, component_assembly=manifest['component_assembly'])
        frontend.write(output/'COMMAND_PLAN.json',plan)
        manifest['plan_sha256'] = sha(output/'COMMAND_PLAN.json')
        frontend.write(manifest_path,manifest)
        if args.plan_only:
            return 0
        stage_joint_inputs(scene,output,hints)
        if not args.prepare_only:
            return frontend.execute(plan,output,manifest)
        # Preparation consumes recorded RGB and geometry on CPU. No model inference or physics.
        for stage in stages:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            if stage.get('pythonpath'):
                env['PYTHONPATH'] = stage['pythonpath']
            else:
                env.pop('PYTHONPATH', None)
            logs = output/'logs';logs.mkdir(exist_ok=True)
            with (logs/(stage['name']+'.log')).open('x') as log:
                subprocess.run(stage['argv'],cwd=stage['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        manifest.update(status='joint_inputs_prepared',joint_input=artifact(output/'joint/prepared/INPUT.json'))
        from motion.frontend import configuration,summary
        manifest['motion_summary']=summary(output)
        configured=configuration(dep,hints)
        if configured and configured['mode']=='constraints' and not (output/'inputs/MOTION_SELECTION.json').exists():
            manifest['motion_summary'].update(status='deferred_prepare_only',mode='constraints',
                reason='prepare_only does not run inference; full registration will create the motion prior')
        frontend.write(manifest_path,manifest)
        print(json.dumps({'status':manifest['status'],'input':manifest['joint_input']}))
        return 0
    except Exception as exc:
        manifest.update(status='failed',conversion_complete=False,error=str(exc))
        frontend.write(manifest_path,manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd',required=True)
    commands.add_parser('describe',help='List independently callable tools and data dependencies')
    review = commands.add_parser('inspect',help='Read original pixels, frame IDs and timestamps')
    review.add_argument('--video',required=True,type=Path)
    review.add_argument('--output',required=True,type=Path)
    selection = review.add_mutually_exclusive_group()
    selection.add_argument('--samples',type=int,default=8)
    selection.add_argument('--frames',type=int,nargs='+')
    single = commands.add_parser('extract',help='Run a camera, hand, mask, mesh or motion tool')
    for key in ('video','deployment','request','output'):
        single.add_argument('--'+key,required=True,type=Path)
    single.add_argument('--plan-only',action='store_true')
    motion_cmd=commands.add_parser('motion-prepare',help='Align same-video MoSE3 evidence and aggregate rigid instance motion')
    for key in ('video','request','output'):
        motion_cmd.add_argument('--'+key,required=True,type=Path)
    assembly = commands.add_parser('compose',help='Combine or replace selected same-video components')
    for key in ('video','selection','output'):
        assembly.add_argument('--'+key,required=True,type=Path)
    fit = commands.add_parser('register',help='Prepare or execute joint reconstruction')
    for key in ('video','deployment','hints','output'):
        fit.add_argument('--'+key,required=True,type=Path)
    fit.add_argument('--components',type=Path)
    fit.add_argument('--plan-only',action='store_true')
    fit.add_argument('--prepare-only',action='store_true')
    scene = commands.add_parser('scene',help='Compile and qualify a canonical RGB semantic reference')
    for key in ('frontend','deployment','hints','semantic','output'):
        scene.add_argument('--'+key,required=True,type=Path)
    probe_cmd = commands.add_parser('probe',help='Query poses and signed gaps at original source frames')
    for key in ('compiled','query','output'):
        probe_cmd.add_argument('--'+key,required=True,type=Path)
    args = parser.parse_args(argv)
    if args.cmd == 'describe':
        print(json.dumps(dict(inspect='RGB video -> original source frames and timestamps',
              camera='RGB video -> Pi3 camera and estimated intrinsics',
              hand='RGB video, camera receipt, selected sides -> EgoHand hand tracks',
              mask='RGB video, entity ID and point prompts -> SAM masks',
              mesh='one mask receipt -> SAM3D geometry hypothesis',
              motion='RGB frames -> pinned offline MoSE3 tracks, embeddings, visibility and camera, no automatic adoption',
              motion_prepare='raw motion plus selected camera/masks -> aligned SE(3) and material-point constraints with dense confidence-aware initialization',
              compose='selected receipts, optional prior scene -> revised component assembly',
              register='shared joint fitter: camera, all participating hands, masks and rigid meshes -> one fitted scene',
              scene='source-bound video semantics and fitted RGB scene -> calibrated native scene and qualified reference',
              probe='compiled scene and chosen source frames/geometry pairs -> zero-step poses and gaps'),
              indent=2))
    elif args.cmd == 'inspect':
        result = inspect(args.video,args.output,frames=args.frames,samples=args.samples)
        print(json.dumps(dict(status=result['status'],request=str(args.output.resolve()/'RESULT.json'))))
    elif args.cmd == 'extract':
        # Use a subprocess to isolate the installed model environment from the orchestration frontend.
        runtime = read(args.deployment).get('frontend_python', sys.executable)
        cmd = [runtime,str(ROOT/'frontend/extract.py'),'--video',str(args.video),'--deployment',str(args.deployment),
               '--request',str(args.request),'--output',str(args.output)]
        return subprocess.run(cmd+(['--plan-only'] if args.plan_only else [])).returncode
    elif args.cmd == 'motion-prepare':
        from motion.aggregate import prepare
        result=prepare(args.video,args.request,args.output)
        print(json.dumps(dict(status=result['status'],result=str(args.output.resolve()/'RESULT.json'))))
    elif args.cmd == 'compose':
        scene = compose(args.video,args.selection)
        args.output.mkdir(parents=True,exist_ok=False)
        frontend.write(args.output/'SCENE.json',scene)
        print(json.dumps(dict(scene=str(args.output.resolve()/'SCENE.json'),invalidated=scene['invalidated'])))
    elif args.cmd == 'scene':
        deployment = read(args.deployment)
        runtime = deployment['backend']['physics_python']
        return subprocess.run([runtime,str(ROOT/'scene_adapter/run.py'),'--frontend',str(args.frontend),
                               '--hints',str(args.hints),'--deployment',str(args.deployment),'--semantic',str(args.semantic),
                               '--output',str(args.output)]).returncode
    elif args.cmd == 'probe':
        from scene_adapter.probe import probe
        result = probe(args.compiled,read(args.query))
        args.output.mkdir(parents=True,exist_ok=False)
        frontend.write(args.output/'GEOMETRY.json',result)
        print(json.dumps(dict(report=str(args.output.resolve()/'GEOMETRY.json'))))
    else:
        return register(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
