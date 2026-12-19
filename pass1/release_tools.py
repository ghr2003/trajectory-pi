"""Offline release assembly; deployment is a separate, explicit CLI operation."""
import hashlib,json,os,shlex,subprocess,sys,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def canonical(value):
    source=ROOT/('code/harness/src' if (ROOT/'code/harness/src').is_dir() else 'harness/src')
    if str(source) not in sys.path:sys.path.insert(0,str(source))
    from trajectory_protocol.bindings import canonical as protocol_canonical
    return protocol_canonical(value)
def sha(value):return hashlib.sha256(value).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp');temp.write_bytes(canonical(value)+b'\n');os.replace(temp,path)
def ssh(profile,argv,payload=None,timeout=120):
    target=profile['compute']['host']
    if not target or target.startswith('-'):raise ValueError('Unsafe SSH target')
    result=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15','--',target,shlex.join(argv)],input=payload,capture_output=True,timeout=timeout)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace')[-8000:])
    return json.loads(result.stdout)

def source_files():
    files={}
    for local,remote in [('code/harness/src','harness/src'),('code/pipeline','pipeline'),('code/operation_library_v1','operation_library_v1'),('pi','pi'),('tools','tools'),('third_party','third_party'),('dependencies','dependencies'),('examples','examples'),('docs/repair_plan_20261124','docs/repair_plan_20261124'),('code/harness/tests/repair','harness/tests/repair')]:
        for p in sorted((ROOT/local).rglob('*')):
            if p.is_symlink() or not p.is_file() or set(p.parts)&{'node_modules','__pycache__','.git','validation','.pytest_cache'} or p.suffix=='.pyc':continue
            files[str(Path(remote)/p.relative_to(ROOT/local))]=p
    for n in ['release_tools.py','pipeline.py','deploy.py','prepare_run.py','start_experiment.py','resume_experiment.py','machine.example.json']:
        if (ROOT/n).is_file():files[n]=ROOT/n
    for n in ['docs/DEXAGENT_ADAPTATION.md','docs/GPU_REPAIR_REVISION.md']:
        if (ROOT/n).is_file():files[n]=ROOT/n
    required=['pi/run.mjs','pi/rule.mjs','pi/package-lock.json','machine.example.json','dependencies/groups.json','dependencies/Dockerfile','examples/minimal_repair/generate.py','examples/minimal_repair/prepare.py','examples/minimal_repair/policies.template.json','tools/prepare_protocol_store.py','tools/freeze_protocol.py','docs/repair_plan_20261124/README.md']
    required.extend(['examples/minimal_repair/through_pipeline.py','examples/minimal_repair/THROUGH_PIPELINE.md','harness/tests/repair/fixture_backend.py','harness/tests/repair/through_pipeline_fixture.py','tools/capture_installed_runtime.py','dependencies/LOCK_MANIFEST.json','dependencies/requirements.lock'])
    missing=[name for name in required if name not in files]
    if missing:raise ValueError('Required release material is missing: '+', '.join(missing))
    return files

def build(machine_path=None):
    profile=read(Path(machine_path).resolve() if machine_path else ROOT/'machine.json');deployment_path=Path(profile.get('release_inputs',{}).get('deployment',ROOT/'code/DEPLOYMENT.json'))
    if not deployment_path.is_file():raise ValueError('Freeze the actually bound remote deployment before building; stale local DEPLOYMENT is not a substitute')
    dep=read(deployment_path);files=source_files();hashes={name:sha(path.read_bytes()) for name,path in files.items()}
    # Catalog is metadata-only by contract; no DomainTools, model or physics is constructed.
    env={**os.environ,'PYTHONPATH':str(ROOT/'code/harness/src'),'PYTHONDONTWRITEBYTECODE':'1'}
    catalog=json.loads(subprocess.check_output([sys.executable,'-B','-m','trajectory_harness.pi_tools','--catalog'],env=env,cwd=ROOT))
    protocol_files={k.removeprefix('harness/src/trajectory_protocol/'):v for k,v in hashes.items() if k.startswith('harness/src/trajectory_protocol/') and Path(k).suffix in {'.py','.json'}}
    if not protocol_files:raise ValueError('Protocol package is not implemented')
    deps={key:read(Path(profile.get('release_inputs',{}).get(key,ROOT/relative))) for key,relative in [('default_interpreters','baseline/REMOTE_DEPENDENCIES.json'),('numerical_interpreter','baseline/REMOTE_NUMERICAL_DEPENDENCIES.json'),('actual_physics_environment','baseline/REMOTE_RUNTIME_DEPENDENCIES.json')]}
    boot=ROOT/'baseline/REMOTE_DEPENDENCY_BOOTSTRAP.json'
    if boot.is_file():deps['bootstrap']=read(boot)
    identities={'schema':'trajectory.release_manifest.v2','source_files':hashes,'catalog_digest':sha(canonical(catalog)),
        'protocol_digest':sha(canonical(protocol_files)),'deployment_template_sha256':sha(canonical(dep)),
        'budget_policy':profile['repair']['budget'],
        'python_environments':deps,'controller_runtime':read(ROOT/'pi/RUNTIME_LOCK.json'),
        'runtime_dependencies':['numpy','torch','mujoco','mujoco-warp','warp-lang','scipy','trimesh'],
        'source_root':str(ROOT),'source_baseline':read(ROOT/'baseline/SOURCE_MANIFEST.json')['source_root']}
    release_id=sha(canonical(identities))[:20];remote=profile['compute']['release_base'].rstrip('/')+'/'+release_id
    dep['joint_code']=remote+'/pipeline';dep['hypothesis_repair_release']={'release_id':release_id,'protocol_digest':identities['protocol_digest'],'catalog_digest':identities['catalog_digest']}
    folder=ROOT/'dist'/release_id;folder.mkdir(parents=True,exist_ok=True)
    deployment=canonical(dep)+b'\n';hashes={**hashes,'DEPLOYMENT.json':sha(deployment)}
    manifest={**identities,'release_id':release_id,'remote_root':remote,'files':hashes,
        'asset_and_weight_references':dep,'runtime_validation':'not_run','experiment_started':False}
    save(folder/'RELEASE_MANIFEST.json',manifest);(folder/'DEPLOYMENT.json').write_bytes(deployment);save(folder/'CATALOG.json',catalog)
    bound=json.loads(json.dumps(profile));bound['compute'].update(source_root=remote+'/harness/src',pipeline_root=remote+'/pipeline',deployment=remote+'/DEPLOYMENT.json')
    bound['release']={'release_id':release_id,'catalog_digest':manifest['catalog_digest'],'protocol_digest':manifest['protocol_digest'],
        'manifest_path':str(folder/'RELEASE_MANIFEST.json'),'remote_root':remote}
    save(folder/'MACHINE.json',bound)
    archive=folder/'release.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,path in sorted(files.items()):tar.add(path,arcname=name,recursive=False)
        tar.add(folder/'DEPLOYMENT.json',arcname='DEPLOYMENT.json',recursive=False)
        tar.add(folder/'RELEASE_MANIFEST.json',arcname='RELEASE_MANIFEST.json',recursive=False)
    result={'schema':'trajectory.local_release.v1','release_id':release_id,'manifest':str(folder/'RELEASE_MANIFEST.json'),
        'machine':str(folder/'MACHINE.json'),'archive':str(archive),'archive_sha256':sha(archive.read_bytes()),'remote_root':remote,
        'deployed':False,'runtime_validation':'not_run','experiment_started':False}
    save(ROOT/'RELEASE.json',result);return result

def current():
    result=read(ROOT/'RELEASE.json');manifest=read(result['manifest'])
    files=source_files()
    changed=[name for name,path in files.items() if manifest['source_files'].get(name)!=sha(path.read_bytes())]
    changed += [name for name in manifest['source_files'] if name not in files]
    if changed:raise ValueError('Source changed since release build: '+', '.join(changed[:12]))
    if sha(Path(result['archive']).read_bytes())!=result['archive_sha256']:raise ValueError('Release archive changed')
    return result,manifest,read(result['machine'])

INSTALL_SCRIPT=r'''
import hashlib,io,json,os,sys,tarfile,tempfile,shutil
from pathlib import Path
base=Path(sys.argv[1]);release_id=sys.argv[2];expected=sys.argv[3]
raw=sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest()!=expected:raise RuntimeError('Archive hash mismatch')
base.mkdir(parents=True,exist_ok=True);dest=base/release_id
stage=Path(tempfile.mkdtemp(prefix='.install-',dir=base))
try:
 with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
  for member in tar.getmembers():
   rel=Path(member.name)
   if rel.is_absolute() or '..' in rel.parts or not member.isfile():raise RuntimeError('Unsafe archive entry '+member.name)
   target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True)
   with tar.extractfile(member) as src,target.open('xb') as out:shutil.copyfileobj(src,out);out.flush();os.fsync(out.fileno())
 manifest=json.loads((stage/'RELEASE_MANIFEST.json').read_text())
 if manifest['release_id']!=release_id or manifest['remote_root']!=str(dest):raise RuntimeError('Release binding mismatch')
 for name,expected_file in manifest['files'].items():
  if hashlib.sha256((stage/name).read_bytes()).hexdigest()!=expected_file:raise RuntimeError('File hash mismatch '+name)
 if dest.exists():
  if (dest/'RELEASE_MANIFEST.json').read_bytes()!=(stage/'RELEASE_MANIFEST.json').read_bytes():raise RuntimeError('Existing immutable release differs')
  for name,expected_file in manifest['files'].items():
   if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=expected_file:raise RuntimeError('Existing release damaged '+name)
  shutil.rmtree(stage)
 else:os.rename(stage,dest)
 print(json.dumps({'release_id':release_id,'remote_root':str(dest),'archive_sha256':expected,'deployed':True,'experiment_started':False}))
finally:
 if stage.exists():shutil.rmtree(stage)
'''

def deploy():
    result,manifest,profile=current();receipt=ssh(profile,[profile['compute']['python'],'-B','-c',INSTALL_SCRIPT,
        profile['compute']['release_base'],result['release_id'],result['archive_sha256']],Path(result['archive']).read_bytes(),timeout=300)
    save(Path(result['manifest']).parent/'DEPLOYED.json',receipt);result['deployed']=True;save(ROOT/'RELEASE.json',result)
    return receipt
