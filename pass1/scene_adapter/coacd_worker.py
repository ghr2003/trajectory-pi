"""Call the existing official CPU CoACD function and export immutable OBJ parts."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

SCHEMA = 'video_only_coacd_decomposition_v2'
DEFAULT_MAX_OMP_THREADS = 32
DEFAULT_OMP_WAIT_POLICY = 'PASSIVE'
COACD_OMP_THREADS_ENV = 'TRAJECTORY_COACD_OMP_THREADS'
COACD_OMP_THREADS_ENV_ALIASES = ('TRAJECTORY_COACD_OMP_THREADS', 'SPLINE_COACD_OMP_THREADS')


def _require_positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f'{label} must be a positive integer, got {value!r}')
    return value


def _read_optional_positive_int_env(name, environ=None):
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        parsed = int(str(raw).strip())
    except ValueError:
        return None
    return parsed if parsed >= 1 else None


def resolve_omp_num_threads(
    active_workers=1,
    *,
    cpu_count=None,
    max_threads_per_worker=DEFAULT_MAX_OMP_THREADS,
    environ=None,
):
    """Partition host CPU threads across concurrent CoACD workers without oversubscribing.

    Parent authoring/physics processes often pin `OMP_NUM_THREADS=1` for BLAS/MuJoCo;
    CoACD's C++ MCTS loop parallelizes over the waiting pool with GNU OpenMP (`libgomp`),
    so child CoACD workers must explicitly override `OMP_NUM_THREADS` instead of
    inheriting `1` or spawning `nproc` threads per worker.
    """
    env = os.environ if environ is None else environ
    for key in COACD_OMP_THREADS_ENV_ALIASES:
        raw = env.get(key)
        if raw is not None and str(raw).strip():
            try:
                override = int(str(raw).strip())
            except ValueError as exc:
                raise ValueError(f'{key} must be a positive integer, got {raw!r}') from exc
            return _require_positive_int(override, key)
    workers = _require_positive_int(active_workers, 'active_workers')
    cpus = (os.cpu_count() or 1) if cpu_count is None else _require_positive_int(cpu_count, 'cpu_count')
    cap = _require_positive_int(max_threads_per_worker, 'max_threads_per_worker')
    return max(1, min(cap, cpus // workers))


def worker_subprocess_env(
    base_env=None,
    *,
    active_workers=1,
    omp_num_threads=None,
    cpu_count=None,
    max_threads_per_worker=DEFAULT_MAX_OMP_THREADS,
):
    """Build deterministic child environment for a CoACD subprocess and return `(env, omp_threads)`."""
    source_env = os.environ if base_env is None else base_env
    if omp_num_threads is None:
        threads = resolve_omp_num_threads(
            active_workers,
            cpu_count=cpu_count,
            max_threads_per_worker=max_threads_per_worker,
            environ=source_env,
        )
    else:
        threads = _require_positive_int(omp_num_threads, 'omp_num_threads')
    env = dict(source_env)
    env.update(
        CUDA_VISIBLE_DEVICES='',
        PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS=str(threads),
        OMP_WAIT_POLICY=DEFAULT_OMP_WAIT_POLICY,
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
    )
    return env, threads


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def write(path, data):
    target = Path(path)
    payload = json.dumps(data, indent=2, allow_nan=False) + '\n'
    fd, tmp_name = tempfile.mkstemp(prefix='.receipt-', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise



def triangulate_convex_part(vertices):
    """Triangulate one CoACD point set's convex boundary without moving vertices."""
    import numpy as np
    from scipy.spatial import ConvexHull

    local = vertices - vertices.mean(axis=0)
    hull = ConvexHull(local)
    faces = hull.simplices.copy()
    a, b, c = local[faces].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    reverse = np.einsum('ij,ij->i', normals, hull.equations[:, :3]) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    used = np.unique(faces)
    remap = np.empty(len(vertices), dtype=int)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces]


def decompose(mesh_path, expected_sha256, module_root, parameters, output, *, omp_num_threads=None):
    """No simulator, coordinate transform, scale change, fallback or retry."""
    mesh_path, module_root, output = map(lambda p: Path(p).resolve(), (mesh_path, module_root, output))
    if sha(mesh_path) != expected_sha256:
        raise ValueError('Final collision input mesh changed')
    if omp_num_threads is not None:
        resolved_omp = _require_positive_int(omp_num_threads, 'omp_num_threads')
    else:
        resolved_omp = _read_optional_positive_int_env('OMP_NUM_THREADS')
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    receipt = dict(schema=SCHEMA, status='running', input_mesh=ref(mesh_path),
                   module_root=str(module_root), parameters=parameters, parts=[],
                   omp_num_threads=resolved_omp,
                   physics_steps=0, gpu_jobs=0, source_mesh_changed=False,
                   part_geometry='convex_boundary_of_each_coacd_part_vertex_set')
    try:
        sys.path.insert(0, str(module_root))
        from retargeting.pipeline.decompose_mesh import coacd_convex_decomp
        import numpy as np
        import trimesh
        official = inspect.getsourcefile(coacd_convex_decomp)
        receipt['official_source'] = ref(official) if official else None
        receipt['environment'] = dict(
            python=sys.executable,
            python_version=platform.python_version(),
            trimesh_version=trimesh.__version__,
            omp_num_threads=resolved_omp,
            omp_wait_policy=os.environ.get('OMP_WAIT_POLICY'),
            openblas_num_threads=_read_optional_positive_int_env('OPENBLAS_NUM_THREADS'),
            mkl_num_threads=_read_optional_positive_int_env('MKL_NUM_THREADS'),
        )
        try:
            receipt['environment']['coacd_version'] = importlib.metadata.version('coacd')
        except importlib.metadata.PackageNotFoundError:
            receipt['environment']['coacd_version'] = None
        defaults = {k: p.default for k, p in inspect.signature(coacd_convex_decomp).parameters.items()
                    if p.default is not inspect.Parameter.empty}
        receipt['effective_parameters'] = dict(defaults, **parameters)
        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        receipt['input_bbox'] = np.asarray(mesh.bounds).tolist()
        raw = coacd_convex_decomp(mesh, **parameters)
        if not raw:
            raise ValueError('Empty official CoACD decomposition')
        bounds = []
        for i, (vertices, faces) in enumerate(raw):
            vertices, faces = np.asarray(vertices), np.asarray(faces)
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or
                    faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or not np.isfinite(vertices).all()):
                raise ValueError('Malformed official CoACD mesh part')
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError('CoACD returned an out-of-range part face')
            raw_vertices, raw_faces = len(vertices), len(faces)
            vertices, faces = triangulate_convex_part(vertices.astype(float))
            path = output/f'part_{i:03d}.obj'
            v_lines = [f'v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}' for v in vertices]
            f_lines = [f'f {f[0]+1} {f[1]+1} {f[2]+1}' for f in faces]
            path.write_text('\n'.join(v_lines + f_lines) + '\n')
            box = np.stack([vertices.min(0), vertices.max(0)])
            bounds.append(box)
            receipt['parts'].append(dict(**ref(path), vertices=len(vertices), faces=len(faces), bbox=box.tolist(),
                                         coacd_vertices=raw_vertices, coacd_faces=raw_faces))
        if sha(mesh_path) != expected_sha256:
            raise ValueError('Final input mesh changed during CoACD')
        boxes = np.asarray(bounds)
        receipt.update(status='complete', part_count=len(raw),
                       output_bbox=np.stack([boxes[:, 0].min(0), boxes[:, 1].max(0)]).tolist())
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            receipt['source_mesh_changed'] = sha(mesh_path) != expected_sha256
        except OSError:
            receipt['source_mesh_changed'] = True
        receipt['elapsed_s'] = time.monotonic() - started
        write(output/'RECEIPT.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('mesh', 'mesh-sha256', 'module-root', 'parameters-json', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--omp-num-threads', type=int, default=None)
    args = parser.parse_args()
    parameters = json.loads(args.parameters_json)
    if not isinstance(parameters, dict):
        raise ValueError('CoACD parameters must be an object')
    if args.omp_num_threads is not None:
        _require_positive_int(args.omp_num_threads, '--omp-num-threads')
        os.environ['OMP_NUM_THREADS'] = str(args.omp_num_threads)
        os.environ.setdefault('OMP_WAIT_POLICY', DEFAULT_OMP_WAIT_POLICY)
    result = decompose(
        args.mesh,
        args.mesh_sha256,
        args.module_root,
        parameters,
        args.output,
        omp_num_threads=args.omp_num_threads,
    )
    print(json.dumps(dict(status=result['status'], parts=result['part_count'], receipt=str(Path(args.output)/'RECEIPT.json'))))


if __name__ == '__main__':
    main()
