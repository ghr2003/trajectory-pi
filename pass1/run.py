"""Run video-derived preparation and configured physical stages without retries.

Agent hints are an internal artifact made by inspecting the input video. Model
and robot locations live in deployment configuration, not in the hints. This
entry point never searches for dataset labels or historical episode assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

_PASS1_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _PASS1_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from pass1._namespace import build_pass1_pythonpath


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def expand(value, context):
    # Only the explicit tokens below are substituted; shell syntax is never run.
    if isinstance(value, str):
        for key, replacement in context.items():
            value = value.replace("{" + key + "}", replacement)
        return value
    if isinstance(value, list):
        return [expand(item, context) for item in value]
    if isinstance(value, dict):
        return {key: expand(item, context) for key, item in value.items()}
    return value


def make_plan(video, output, deployment_path, hints_path, *, existing_frontend=None,
              components=None, agent_trajectory=False, bimanual=False, known_meshes=None):
    deployment = read(deployment_path)
    agent_trajectory = agent_trajectory or bimanual or deployment.get('trajectory_mode') == 'agent'
    root = Path(__file__).resolve().parent
    frontend_manifest = existing_frontend or output / "frontend/FRONTEND_MANIFEST.json"
    context = {"video": str(video), "output": str(output),
               "deployment": str(deployment_path), "hints": str(hints_path),
               "pipeline_root": str(root), "frontend": str(frontend_manifest.parent),
               "frontend_manifest": str(frontend_manifest),
               "authoring_dir": str(output / "authoring")}
    runtime_source = deployment.get("backend", {}).get("runtime_source")
    if runtime_source:
        context["backend_source_root"] = str(Path(runtime_source).resolve().parent)
    if known_meshes is not None:
        frontend = dict(name="frontend", argv=[
            deployment["frontend_python"], "-B", str(root / "frontend/known_meshes.py"), "register",
            "--video", str(video), "--output", str(output / "frontend"),
            "--deployment", str(output / "FRONTEND_DEPLOYMENT.json"), "--hints", str(hints_path),
            "--known-meshes", str(known_meshes)],
            result_file=context["frontend_manifest"],
            accepted_statuses=["conversion_complete"])
    else:
        frontend = dict(name="frontend", argv=[
            deployment["frontend_python"], str(root / "reconstruct.py"), "register",
            "--video", str(video), "--output", str(output / "frontend"),
            "--deployment", str(output / "FRONTEND_DEPLOYMENT.json"), "--hints", str(hints_path)],
            result_file=context["frontend_manifest"],
            accepted_statuses=["conversion_complete"])
    if components is not None:
        frontend['argv'] += ['--components', str(components)]
    steps = [frontend] + expand(deployment.get("pipeline_steps", []), context)
    if agent_trajectory:
        required = ["frontend", "agent_authoring", "backend_preparation", "reference_preview"]
        if [step["name"] for step in steps[:4]] != required:
            raise ValueError("Agent trajectory requires frontend, agent_authoring, backend_preparation and reference_preview in order")
        steps = steps[:4]
        if not all(step.get("result_file") for step in steps):
            raise ValueError("Agent trajectory requires result files for all four stages")
    if agent_trajectory and steps[1]['argv'] and any(
            'authoring_adapter' in item for item in steps[1]['argv']):
        steps[1]['argv'] = [deployment['joint_python'], '-B', str(root / 'semantic_pass1.py'),
                            'pause', '--frontend', str(frontend_manifest), '--deployment', str(deployment_path),
                            '--hints', str(hints_path), '--output', context['authoring_dir']]
    names = []
    for step in steps:
        name = step["name"]
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in name):
            raise ValueError("Stage names must be simple lowercase identifiers")
        if name in names:
            raise ValueError("Duplicate stage name: " + name)
        names.append(name)
        argv = step["argv"]
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise ValueError("Every stage requires an argv string list")
        if step.get("accepted_statuses") and not step.get("result_file"):
            raise ValueError("A status check requires a result_file")
    if "agent_authoring" in names and names.index("agent_authoring") != 1:
        raise ValueError("Agent authoring must immediately follow the frontend")
    if existing_frontend is not None:
        if names[:2] != ["frontend", "agent_authoring"]:
            raise ValueError("Reusing an RGB frontend requires the agent_authoring stage")
        reuse_flag = 'reused_from_run'
        steps[0] = dict(name="frontend", result_file=str(frontend_manifest), **{reuse_flag: True})
    return steps, None if agent_trajectory else expand(deployment.get("final_report"), context)


def run(args):
    video, output, deployment, hints = [Path(p).resolve() for p in (
        args.video, args.output, args.deployment, args.hints)]
    for path in (video, deployment, hints):
        if not path.is_file():
            raise FileNotFoundError(path)
    from frontend.run import require_authoring_support
    inputs = {key: dict(path=str(path), sha256=sha(path)) for key, path in (
        ("video", video), ("deployment", deployment), ("agent_hints", hints))}
    parent_run = getattr(args, "reuse_frontend_run", None)
    refresh_retarget = getattr(args, "refresh_retarget", False)
    if refresh_retarget and parent_run is None:
        raise ValueError('--refresh-retarget requires --reuse-frontend-run')
    interaction = read(hints).get('interaction', {})
    selected = None
    if 'hands' in interaction:
        from frontend.run import participating_hands
        selected = participating_hands({'interaction': interaction})
    bimanual = getattr(args, 'bimanual', False)
    if selected is not None:
        if bimanual and len(selected) != 2:
            raise ValueError('Legacy --bimanual switch conflicts with the hand selection for this video')
        bimanual = len(selected) == 2
    agent_trajectory = (selected is not None or bimanual or getattr(args, "agent_trajectory", False)
                        or read(deployment).get('trajectory_mode') == 'agent')
    components = getattr(args, 'components', None)
    if components is not None:
        components = Path(components).resolve()
        inputs['components'] = dict(path=str(components), sha256=sha(components))
    known_meshes = getattr(args, 'known_meshes', None)
    known_meshes_info = None
    if known_meshes is not None:
        if parent_run is not None:
            raise ValueError('--known-meshes cannot be combined with --reuse-frontend-run')
        from frontend.known_meshes import extract_hint_entities, validate_known_meshes
        known_meshes = Path(known_meshes).resolve()
        known_meshes_info = validate_known_meshes(known_meshes, expected_entities=extract_hint_entities(read(hints)))
        inputs['known_meshes'] = dict(
            path=str(known_meshes),
            sha256=known_meshes_info['manifest_sha256'],
            mesh_source=known_meshes_info['mesh_source'],
            overridden_entities=known_meshes_info['overridden_entities'],
        )
    existing_frontend = None
    if parent_run is not None:
        if components is not None:
            raise ValueError('Choose one source: a completed frontend run or components')
        from authoring_adapter.run_binding import run_inputs
        parent = run_inputs(Path(parent_run).resolve())
        if (parent['source_video']['sha256'] != inputs['video']['sha256']
                or parent['hints']['sha256'] != inputs['agent_hints']['sha256']):
            raise ValueError('Reusing a completed frontend requires the same source video and RGB hints')
        if bimanual and len(parent['participating_hands']) != 2:
            raise ValueError('Requested hand selection differs from the completed frontend')
        bimanual = len(parent['participating_hands']) == 2
        agent_trajectory = agent_trajectory or bimanual
        inputs['reuse_frontend_run'] = parent['run_plan']
        inputs['reused_frontend_manifest'] = parent['frontend_manifest']
        existing_frontend = Path(parent['frontend_manifest']['path'])
        if refresh_retarget:
            inputs['refresh_retarget'] = True
            existing_frontend = output / 'frontend/FRONTEND_MANIFEST.json'
    steps, final_report = make_plan(video, output, deployment, hints, existing_frontend=existing_frontend,
                                    components=components,
                                    agent_trajectory=agent_trajectory, bimanual=bimanual,
                                    known_meshes=known_meshes)
    if refresh_retarget:
        steps[0] = dict(name='frontend', cwd=str(_PASS1_ROOT),
            env={
                'PYTHONPATH': build_pass1_pythonpath(_PASS1_ROOT, os.environ.get('PYTHONPATH')),
                'PYTHONDONTWRITEBYTECODE': '1',
            },
            argv=[read(deployment)['hand_python'], '-B', '-m', 'frontend.retarget_refresh',
                  '--frontend', parent['frontend_manifest']['path'],
                  '--frontend-sha256', parent['frontend_manifest']['sha256'],
                  '--deployment', str(deployment), '--output', str(existing_frontend.parent)],
            result_file=str(existing_frontend), accepted_statuses=['conversion_complete'],
            retarget_only=True)
    dep_doc, hints_doc = read(deployment), read(hints)
    if (existing_frontend is None
            and ('world_gauge' in dep_doc or 'reconstruction' in hints_doc)
            and steps and any('reconstruct.py' in x or 'known_meshes.py' in x for x in steps[0].get('argv', []))):
        require_authoring_support(dep_doc, hints_doc)
    plan = dict(schema="video_only_pipeline_plan_v1", inputs=inputs,
                steps=steps, final_report=final_report,
                failure_policy="record_and_stop_without_retry")
    if known_meshes_info is not None:
        plan["known_meshes"] = known_meshes_info
    if agent_trajectory:
        plan["agent_trajectory"] = True
    if bimanual:
        plan['bimanual'] = True
    if selected is not None:
        plan['participating_hands'] = selected
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    from frontend.run import frontend_deployment
    write(output / "FRONTEND_DEPLOYMENT.json", frontend_deployment(read(deployment)))
    write(output / "PLAN.json", plan)
    report = dict(schema="video_only_pipeline_result_v1", status="running",
                  inputs=inputs, stages=[], task_success=None,
                  physics_validated=False, estimated_scale_accepted=True,
                  started_unix_s=time.time())
    if existing_frontend is not None and not refresh_retarget:
        report["stages"].append(dict(name="frontend", status="complete",
            reused_from_run=True,
            result=dict(path=str(existing_frontend), sha256=sha(existing_frontend), status="conversion_complete")))
        steps = steps[1:]

    def save():
        report["wall_seconds"] = time.time() - report["started_unix_s"]
        write(output / "RESULT.json", report)

    from compute_resources import configure,phase,environment
    configure(read(deployment),output)
    save()
    stage = None
    try:
        for spec in steps:
            stage = dict(name=spec["name"], status="running", argv=spec["argv"],
                         started_unix_s=time.time())
            report["stages"].append(stage)
            report["active_stage"] = spec["name"]
            save()
            attempt = sum(s["name"] == spec["name"] for s in report["stages"])
            log_name = spec["name"] + ("" if attempt == 1 else f".{attempt:03d}") + ".log"
            log_path = output / "logs" / log_name
            print("Starting " + spec["name"], flush=True)
            gpu_kind={'backend_preparation':'physics','reference_preview':'render'}.get(spec['name'],'cpu')
            env = os.environ.copy()
            env.update(spec.get("env", {}))
            with phase(gpu_kind,output/'logs'/(log_name+'.gpu.json')) as lease, log_path.open("x") as log:
                env.update(environment(lease))
                options={} if lease is None else dict(pass_fds=(lease['fd'],))
                result = subprocess.run(spec["argv"], cwd=spec.get("cwd"),
                                        env=env, stdout=log, stderr=subprocess.STDOUT,
                                        check=False,**options)
            stage.update(returncode=result.returncode, log=str(log_path),
                         wall_seconds=time.time() - stage["started_unix_s"])
            if spec["name"] == "agent_authoring" and result.returncode == 3:
                artifact = Path(spec.get("result_file", output / "authoring/RESULT.json"))
                payload = read(artifact)
                if payload.get("status") != "awaiting_agent_authoring":
                    raise RuntimeError("Authoring exit 3 requires an awaiting_agent_authoring result")
                frontend = Path(plan["steps"][0]["result_file"])
                completed = [s for s in report["stages"] if s["name"] == "frontend" and s["status"] == "complete"]
                if len(completed) != 1 or completed[0].get("result", {}).get("sha256") != sha(frontend):
                    raise RuntimeError("Authoring handoff requires the unchanged completed frontend manifest")
                stage.update(status="awaiting_agent_authoring", result=dict(
                    path=str(artifact), sha256=sha(artifact), status=payload["status"]))
                report.update(status="awaiting_agent_authoring", authoring_pause=dict(
                    frontend_manifest=dict(path=str(frontend), sha256=sha(frontend)),
                    authoring_result=stage["result"]))
                if selected:
                    report['authoring_pause'].update(participating_hands=selected,
                        run_tool=str(Path(__file__).with_name('run_tool.py').resolve()))
                if payload.get("rejected_plan_reason"):
                    report["authoring_pause"]["rejected_plan_reason"] = payload["rejected_plan_reason"]
                save()
                return 3
            if result.returncode:
                raise RuntimeError(f"Stage {spec['name']} exited {result.returncode}")
            if spec.get("result_file"):
                artifact = Path(spec["result_file"])
                payload = read(artifact)
                stage["result"] = dict(path=str(artifact), sha256=sha(artifact),
                                       status=payload.get("status"))
                accepted = spec.get("accepted_statuses")
                if accepted and payload.get("status") not in accepted:
                    raise RuntimeError(f"Stage {spec['name']} returned {payload.get('status')!r}")
                if spec["name"] == "reference_preview":
                    video_file = Path(payload["video"]["path"]).resolve()
                    if sha(video_file) != payload["video"]["sha256"]:
                        raise ValueError("Reference video changed before delivery")
                    report["reference_preview"] = dict(path=str(artifact.resolve()), sha256=stage["result"]["sha256"])
                    report["reference_video"] = payload["video"]
                    print(f"Complete authored reference video: {video_file}", flush=True)
            stage["status"] = "complete"
            save()
        if agent_trajectory:
            raise ValueError("The semantic authoring stage must pause for a reviewed RGB document")
        report["active_stage"] = None
        report["status"] = "stages_complete_validation_pending"
        if final_report:
            payload = read(final_report)
            report["final_report"] = dict(path=final_report, sha256=sha(final_report))
            report["task_success"] = payload.get("task_success")
            report["physics_validated"] = payload.get("physics_validated") is True
            # Never manufacture task success from command completion.
            if report["physics_validated"] and report["task_success"] is True:
                report["status"] = "validated_success"
            elif report["task_success"] is False:
                report["status"] = "quality_failed"
        save()
        return 0
    except Exception as exc:
        if stage is not None and stage["status"] == "running":
            stage["status"] = "failed"
            stage["wall_seconds"] = time.time() - stage["started_unix_s"]
        report.update(status="failed", failed_stage=report.get("active_stage"),
                      error=f"{type(exc).__name__}: {exc}")
        save()
        print(report["error"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "output", "deployment", "hints"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--components", help="Reconstruct from the agent's selected same-video SCENE.json")
    parser.add_argument("--agent-trajectory", action="store_true",
                        help="Stop after publishing this reference and hand its original reset to the Agent")
    parser.add_argument('--bimanual', action='store_true',
                        help='Prepare both participating hands in a shared world for agent-directed execution')
    parser.add_argument("--reuse-frontend-run", help="Start a fresh authoring run from a previous run's verified RGB frontend")
    parser.add_argument("--refresh-retarget", action="store_true",
                        help="On a reused RGB run, regenerate only the calibrated SDK hand tracks and dependent banks")
    parser.add_argument("--known-meshes", type=Path, default=None,
                        help="Optional JSON mapping entity IDs to known .obj mesh paths (skips SAM-3D for overridden entities)")
    raise SystemExit(run(parser.parse_args()))
