"""Clean git-ls-files deployment archive builder & optional SSH installer."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

EXCLUDED_PREFIXES = (
    ".runs/",
    "dist/",
    "build/",
    "node_modules/",
    "pi/node_modules/",
)
EXCLUDED_FILENAMES = frozenset({
    "machine.json",
    ".env",
    "auth.json",
    "credentials.json",
    ".DS_Store",
})

INSTALL_SCRIPT = r"""
import hashlib, io, json, os, shutil, sys, tarfile, tempfile
from pathlib import Path

base = Path(sys.argv[1])
release_id = sys.argv[2]
expected = sys.argv[3]
raw = sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest() != expected:
    raise RuntimeError("Archive hash mismatch")
base.mkdir(parents=True, exist_ok=True)
dest = base / release_id
stage = Path(tempfile.mkdtemp(prefix=".install-", dir=base))
try:
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts or not member.isfile():
                raise RuntimeError("Unsafe archive entry " + member.name)
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
                out.flush()
                os.fsync(out.fileno())
    manifest = json.loads((stage / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["release_id"] != release_id:
        raise RuntimeError("Release binding mismatch")
    for name, expected_file in manifest["files"].items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected_file:
            raise RuntimeError("File hash mismatch " + name)
    if dest.exists():
        if (dest / "RELEASE_MANIFEST.json").read_bytes() != (stage / "RELEASE_MANIFEST.json").read_bytes():
            raise RuntimeError("Existing immutable release differs")
        shutil.rmtree(stage)
    else:
        os.rename(stage, dest)
    print(json.dumps({"release_id": release_id, "remote_root": str(dest), "archive_sha256": expected, "deployed": True}))
finally:
    if stage.exists():
        shutil.rmtree(stage)
"""


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_excluded(rel_posix: str, *, include_tests: bool = False) -> bool:
    if any(rel_posix.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return True
    parts = rel_posix.split("/")
    if any(p in {"__pycache__", ".pytest_cache", ".git", "node_modules"} for p in parts):
        return True
    if parts[-1] in EXCLUDED_FILENAMES or rel_posix.endswith((".pyc", ".pyo", ".local.json")):
        return True
    if not include_tests and (rel_posix.startswith("tests/") or rel_posix.startswith("pi/tests/")):
        return True
    return False


def collect_tracked_files(repo_root: str | Path, *, include_tests: bool = False) -> dict[str, Path]:
    """Collect clean tracked files using `git ls-files` (falling back to tree scan outside git)."""
    root = Path(repo_root).resolve()
    files: dict[str, Path] = {}
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached"],
            capture_output=True,
            check=True,
        )
        raw_items = [p for p in proc.stdout.decode("utf-8").split("\0") if p]
        for rel in sorted(raw_items):
            if _is_excluded(rel, include_tests=include_tests):
                continue
            full = root / rel
            if full.is_file() and not full.is_symlink():
                files[rel] = full
        return files

    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if _is_excluded(rel, include_tests=include_tests):
            continue
        files[rel] = path
    return files


def load_machine_config(machine_path: str | Path | None, repo_root: Path) -> dict[str, Any]:
    if machine_path:
        p = Path(machine_path).expanduser().resolve()
        return json.loads(p.read_text(encoding="utf-8"))
    default_machine = repo_root / "machine.json"
    if default_machine.is_file():
        return json.loads(default_machine.read_text(encoding="utf-8"))
    return {}


def _compute_catalog_digest(root: Path, fallback_manifest_digest: str) -> str:
    """Compute tool-schema catalog digest via trajectory_protocol.bindings.digest(catalog)."""
    if not (root / "harness" / "service.py").is_file():
        return fallback_manifest_digest
    if root.resolve() == Path(__file__).resolve().parents[1]:
        import importlib

        root_str = str(root)
        added_path = False
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            added_path = True
        try:
            importlib.import_module("core")
            bindings = importlib.import_module("trajectory_protocol.bindings")
            mod = importlib.import_module("harness.service")
            catalog_fn = getattr(mod, "catalog", None)
            if not callable(catalog_fn):
                return fallback_manifest_digest
            return str(bindings.digest(catalog_fn({})))
        finally:
            if added_path and sys.path and sys.path[0] == root_str:
                sys.path.pop(0)
    env = {**os.environ, "PYTHONPATH": f"{root}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(root)}
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import core, harness.service as s; from trajectory_protocol.bindings import digest; print(digest(s.catalog({})))",
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return fallback_manifest_digest
    return proc.stdout.strip()


def resolve_deploy_settings(
    *,
    machine_cfg: dict[str, Any] | None = None,
    host: str | None = None,
    workspace: str | None = None,
    release_base: str | None = None,
    python_bin: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, str | None]:
    env = os.environ if env is None else env
    compute = (machine_cfg or {}).get("compute") or {}
    resolved_workspace = workspace or env.get("SPLINE_RPC_WORKSPACE") or compute.get("workspace_root")
    resolved_release_base = (
        release_base
        or env.get("SPLINE_RPC_RELEASE_BASE")
        or compute.get("release_base")
        or (f"{resolved_workspace.rstrip('/')}/releases" if resolved_workspace else None)
    )
    return {
        "host": host or env.get("SPLINE_RPC_HOST") or compute.get("host"),
        "workspace": resolved_workspace,
        "release_base": resolved_release_base,
        "python": python_bin or env.get("SPLINE_RPC_PYTHON") or compute.get("python") or "python3",
    }


_PRIVATE_PATH_RE = re.compile(r"^/(?:Users|root|home|mnt|Applications|opt/homebrew)/")


def _sanitize_portable_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _sanitize_portable_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_portable_value(v) for v in value]
    if isinstance(value, str):
        if _PRIVATE_PATH_RE.search(value):
            return ""
        return value
    return value


def _load_deployment_template(root: Path, deployment_template: str | Path | None = None) -> dict[str, Any]:
    if deployment_template is not None:
        if isinstance(deployment_template, str) and not deployment_template.strip():
            raise ValueError("Deployment template path must not be empty")
        explicit = Path(deployment_template).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Deployment template not found: {explicit}")
        data = json.loads(explicit.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Deployment template must decode to a JSON object: {explicit}")
        return copy.deepcopy(data)
    candidates = [
        root / "DEPLOYMENT.json",
        root / "pass1" / "DEPLOYMENT.full.example.json",
    ]
    for cand in candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return copy.deepcopy(data)
    return {
        "schema": "video_only_deployment_v1",
        "backend": {
            "scene_adapter": {
                "physics": {},
                "optimizer_policy": {"max_log_speedup": 0.3},
                "reference_config": {"coupling_policy": {"evaluation": {"contact_transition_grace_s": 0.012}}},
            }
        },
        "repair": {
            "daemon": {"native_workers": 4},
            "loop_policy": {
                "auto_advance": True,
                "window_span_s": 2.0,
                "rolling_buffer_s": 0.25,
                "commit_fraction": 0.5,
                "beam_width": 3,
                "branch_retry_limit": 2,
            },
        },
    }


def _build_portable_deployment(
    root: Path,
    *,
    release_id: str,
    remote_root: str,
    catalog_digest: str,
    protocol_digest: str,
    deployment_template: str | Path | None = None,
    preserve_template_paths: bool = False,
) -> dict[str, Any]:
    if preserve_template_paths and deployment_template is None:
        raise ValueError("preserve_template_paths=True requires an explicit deployment_template")
    raw_dep = _load_deployment_template(root, deployment_template)
    dep = copy.deepcopy(raw_dep) if preserve_template_paths else _sanitize_portable_value(raw_dep)
    pipeline_sub = "pass1" if (root / "pass1").is_dir() else "pipeline"
    dep["joint_code"] = f"{remote_root.rstrip('/')}/{pipeline_sub}"
    if (root / pipeline_sub / "frontend").is_dir():
        dep["frontend_code"] = f"{remote_root.rstrip('/')}/{pipeline_sub}/frontend"
    else:
        dep.pop("frontend_code", None)
    dep["hypothesis_repair_release"] = {
        "release_id": release_id,
        "catalog_digest": catalog_digest,
        "protocol_digest": protocol_digest,
    }
    return dep


def assert_clean_git_snapshot(repo_root: Path) -> None:
    """Reject dirty tracked files, renamed tracked files into excluded dirs, or untracked source files before formal deployment."""
    if not (repo_root / ".git").exists():
        return
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "-z", "--untracked-files=normal"],
        capture_output=True,
        check=True,
    )
    tokens = proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    dirty_items: list[str] = []
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if not entry or len(entry) < 4:
            continue
        xy = entry[:2]
        path_a = entry[3:]
        paths_to_check = [path_a]
        # In porcelain -z, R/C records are followed by an extra NUL-terminated original source path!
        if "R" in xy or "C" in xy:
            if i < len(tokens) and tokens[i]:
                paths_to_check.append(tokens[i])
                i += 1
        if any(not _is_excluded(p, include_tests=True) for p in paths_to_check):
            dirty_items.append(f"{xy} {' -> '.join(paths_to_check)}")
    if dirty_items:
        raise RuntimeError(
            f"Refusing formal release from dirty git working tree ({len(dirty_items)} dirty path(s)): {dirty_items[:8]}"
        )


def build_release_archive(
    repo_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    release_base: str | None = None,
    workspace_root: str | None = None,
    include_tests: bool = False,
    deployment_template: str | Path | None = None,
    preserve_template_paths: bool = False,
    require_clean_git: bool = False,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    if require_clean_git:
        assert_clean_git_snapshot(root)
    files = collect_tracked_files(root, include_tests=include_tests)
    if not files:
        raise ValueError(f"No tracked files found under {root}")

    file_hashes = {rel: _sha256_bytes(path.read_bytes()) for rel, path in sorted(files.items())}
    protocol_files = {
        rel: digest_val
        for rel, digest_val in file_hashes.items()
        if rel.startswith(("core/shims/protocol/", "harness/")) and rel.endswith((".py", ".json"))
    }
    files_manifest_digest = _sha256_bytes(_canonical_json_bytes(sorted(files.keys())))
    catalog_digest = _compute_catalog_digest(root, files_manifest_digest)
    protocol_digest = _sha256_bytes(_canonical_json_bytes(protocol_files))
    release_seed = {
        "schema": "trajectory.release_manifest.v2",
        "source_files": file_hashes,
        "files_manifest_digest": files_manifest_digest,
        "catalog_digest": catalog_digest,
        "protocol_digest": protocol_digest,
    }
    if deployment_template is not None:
        raw_tpl_for_seed = _load_deployment_template(root, deployment_template)
        tpl_body = copy.deepcopy(raw_tpl_for_seed) if preserve_template_paths else _sanitize_portable_value(raw_tpl_for_seed)
        if isinstance(tpl_body, dict):
            for _k in ("joint_code", "frontend_code", "hypothesis_repair_release", "release_id"):
                tpl_body.pop(_k, None)
        release_seed["deployment_template_digest"] = _sha256_bytes(_canonical_json_bytes(tpl_body))
        release_seed["preserve_template_paths"] = bool(preserve_template_paths)
    release_id = _sha256_bytes(_canonical_json_bytes(release_seed))[:20]
    effective_base = release_base or (f"{workspace_root.rstrip('/')}/releases" if workspace_root else None)
    remote_root = f"{effective_base.rstrip('/')}/{release_id}" if effective_base else f"releases/{release_id}"

    dist_dir = Path(output_dir).resolve() if output_dir else (root / "dist" / release_id)
    dist_dir.mkdir(parents=True, exist_ok=True)

    deployment_doc = _build_portable_deployment(
        root,
        release_id=release_id,
        remote_root=remote_root,
        catalog_digest=catalog_digest,
        protocol_digest=protocol_digest,
        deployment_template=deployment_template,
        preserve_template_paths=preserve_template_paths,
    )
    deployment_bytes = _canonical_json_bytes(deployment_doc)
    deployment_path = dist_dir / "DEPLOYMENT.json"
    deployment_path.write_bytes(deployment_bytes)
    deployment_sha256 = _sha256_bytes(deployment_bytes)

    manifest_files = {**file_hashes, "DEPLOYMENT.json": deployment_sha256}
    manifest = {
        **release_seed,
        "release_id": release_id,
        "remote_root": remote_root,
        **({"workspace_root": workspace_root} if workspace_root else {}),
        "files": manifest_files,
    }
    manifest_path = dist_dir / "RELEASE_MANIFEST.json"
    manifest_path.write_bytes(_canonical_json_bytes(manifest))

    archive_path = dist_dir / "release.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for rel, src in sorted(files.items()):
            if rel == "DEPLOYMENT.json":
                continue
            tar.add(src, arcname=rel, recursive=False)
        tar.add(deployment_path, arcname="DEPLOYMENT.json", recursive=False)
        tar.add(manifest_path, arcname="RELEASE_MANIFEST.json", recursive=False)

    archive_sha256 = _sha256_bytes(archive_path.read_bytes())
    return {
        "schema": "trajectory.local_release.v1",
        "release_id": release_id,
        "file_count": len(manifest_files),
        "remote_root": remote_root,
        **({"workspace_root": workspace_root} if workspace_root else {}),
        "manifest": str(manifest_path),
        "deployment": str(deployment_path),
        "deployment_sha256": deployment_sha256,
        "archive": str(archive_path),
        "archive_sha256": archive_sha256,
        "files_manifest_digest": files_manifest_digest,
        "catalog_digest": catalog_digest,
        "protocol_digest": protocol_digest,
    }


def deploy_archive(
    archive_path: str | Path,
    *,
    release_id: str,
    archive_sha256: str,
    host: str,
    release_base: str,
    python_bin: str = "python3",
    timeout: int = 300,
) -> dict[str, Any]:
    if not host or host.startswith("-"):
        raise ValueError(f"Unsafe or missing SSH host: {host!r}")
    if not release_base:
        raise ValueError("Remote release_base is required for deployment")
    payload = Path(archive_path).read_bytes()
    remote_argv = [python_bin, "-B", "-c", INSTALL_SCRIPT, release_base, release_id, archive_sha256]
    proc = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=15",
            "--",
            host,
            shlex.join(remote_argv),
        ],
        input=payload,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-4000:])
    return json.loads(proc.stdout.decode("utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build clean git-ls-files release archive and optionally deploy via SSH.")
    parser.add_argument("--repo-root", default=None, help="Repository root (defaults to package parent)")
    parser.add_argument("--machine", default=None, help="Path to machine profile JSON (optional)")
    parser.add_argument("--host", default=None, help="Remote SSH host (or set SPLINE_RPC_HOST)")
    parser.add_argument("--workspace", default=None, help="Remote workspace path (or set SPLINE_RPC_WORKSPACE)")
    parser.add_argument("--release-base", default=None, help="Remote release base directory (or set SPLINE_RPC_RELEASE_BASE)")
    parser.add_argument("--python", default=None, help="Remote Python executable (or set SPLINE_RPC_PYTHON)")
    parser.add_argument("--output", default=None, help="Output directory for RELEASE_MANIFEST.json & release.tar.gz")
    parser.add_argument(
        "--deployment-template",
        default=None,
        help="Explicit DEPLOYMENT.json template to bind release_id/joint_code/frontend_code into",
    )
    parser.add_argument(
        "--preserve-template-paths",
        action="store_true",
        help="Preserve compute-host machine paths from --deployment-template instead of sanitizing to portable empty strings",
    )
    parser.add_argument("--include-tests", action="store_true", help="Include tests/ and pi/tests/ in archive")
    parser.add_argument("--build", action="store_true", help="Build release archive (default action)")
    parser.add_argument("--deploy", action="store_true", help="Deploy built archive to configured SSH host")
    parser.add_argument("--require-clean-git", action="store_true", help="Fail if git working tree has uncommitted/untracked source files")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow deploying from a dirty working tree (testing only)")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    machine_cfg = load_machine_config(args.machine, repo_root)
    settings = resolve_deploy_settings(
        machine_cfg=machine_cfg,
        host=args.host,
        workspace=args.workspace,
        release_base=args.release_base,
        python_bin=args.python,
    )
    built = build_release_archive(
        repo_root,
        output_dir=args.output,
        release_base=settings["release_base"],
        workspace_root=settings["workspace"],
        include_tests=args.include_tests,
        deployment_template=args.deployment_template,
        preserve_template_paths=bool(args.preserve_template_paths),
        require_clean_git=bool(args.require_clean_git or (args.deploy and not args.allow_dirty)),
    )
    if args.deploy:
        if not settings["host"] or not settings["release_base"]:
            raise SystemExit("Deploying requires --host/--release-base (or SPLINE_RPC_HOST/SPLINE_RPC_RELEASE_BASE or machine.json).")
        receipt = deploy_archive(
            built["archive"],
            release_id=built["release_id"],
            archive_sha256=built["archive_sha256"],
            host=settings["host"],
            release_base=settings["release_base"],
            python_bin=settings["python"] or "python3",
        )
        built["deploy_receipt"] = receipt
    print(json.dumps(built, indent=2))


if __name__ == "__main__":
    main()
