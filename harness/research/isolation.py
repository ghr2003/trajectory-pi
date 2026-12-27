"""Linux Landlock filesystem sandbox, rlimit guards, env scrubbing, and path containment.

On Linux (e.g. B200 containers without user namespaces), enforces kernel Landlock ABI >= 1
so untrusted research / candidate-workbench subprocesses can ONLY read explicitly mounted
read-only roots and write ONLY to their private desk/worktree/scratch roots — sealed test
cases, credentials, production runs, and judge state are inaccessible at the kernel level.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import resource
import sys
from typing import Any, Mapping, Sequence

# Linux Landlock syscall numbers (identical on x86_64 and aarch64 in mainline >= 5.13).
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_PR_SET_NO_NEW_PRIVS = 38
_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_CREATE_RULESET_VERSION = 1

_ACCESS_EXECUTE = 1 << 0
_ACCESS_WRITE_FILE = 1 << 1
_ACCESS_READ_FILE = 1 << 2
_ACCESS_READ_DIR = 1 << 3
_ACCESS_REFER = 1 << 13
_ACCESS_TRUNCATE = 1 << 14
_ACCESS_IOCTL_DEV = 1 << 15

_FILE_ONLY_MASK = (
    _ACCESS_EXECUTE
    | _ACCESS_WRITE_FILE
    | _ACCESS_READ_FILE
    | _ACCESS_TRUNCATE
    | _ACCESS_IOCTL_DEV
)
_RO_ACCESS_MASK = _ACCESS_EXECUTE | _ACCESS_READ_FILE | _ACCESS_READ_DIR

SYSTEM_RO_ROOTS: tuple[str, ...] = (
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/etc",
    "/proc/self",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/stat",
    "/proc/sys/vm",
    "/sys",
    "/run",
    "/opt",
)
SYSTEM_RW_ROOTS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/urandom",
    "/dev/random",
    "/dev/shm",
    "/dev/dri",
)

_SCRUB_ENV_PREFIXES: tuple[str, ...] = (
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "AZURE_",
    "AWS_",
    "HF_",
    "HUGGING_FACE",
    "SSH_",
    "GITHUB_",
    "GITLAB_",
    "NPM_",
    "PI_",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "TAVILY_",
)


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _linux_libc() -> Any | None:
    if sys.platform != "linux":
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def landlock_abi_version() -> int:
    """Return Linux Landlock ABI version (>= 1) or 0 when unavailable."""
    libc = _linux_libc()
    if libc is None:
        return 0
    ver = int(
        libc.syscall(
            _SYS_LANDLOCK_CREATE_RULESET,
            None,
            ctypes.c_size_t(0),
            ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
        )
    )
    return ver if ver > 0 else 0


def _handled_fs_mask(abi: int) -> int:
    bits = (1 << 13) - 1
    if abi >= 2:
        bits |= _ACCESS_REFER
    if abi >= 3:
        bits |= _ACCESS_TRUNCATE
    if abi >= 5:
        bits |= _ACCESS_IOCTL_DEV
    return bits


def apply_linux_landlock(
    ro_roots: Sequence[str | Path],
    rw_roots: Sequence[str | Path],
    *,
    include_system: bool = True,
) -> int:
    """Lock the current process (and all descendants irreversibly) to ``ro_roots`` and ``rw_roots``."""
    libc = _linux_libc()
    abi = landlock_abi_version()
    if libc is None or abi < 1:
        raise OSError(f"Linux Landlock unavailable on platform={sys.platform!r} (abi={abi})")

    handled = _handled_fs_mask(abi)
    attr = _RulesetAttr(handled)
    ruleset_fd = int(
        libc.syscall(
            _SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(attr),
            ctypes.c_size_t(ctypes.sizeof(attr)),
            ctypes.c_uint32(0),
        )
    )
    if ruleset_fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"landlock_create_ruleset failed: {os.strerror(err)}")

    ro_all = [str(Path(p).resolve()) for p in ro_roots] + (list(SYSTEM_RO_ROOTS) if include_system else [])
    rw_extra: list[str] = []
    if include_system:
        rw_extra.extend(SYSTEM_RW_ROOTS)
        dev_p = Path("/dev")
        if dev_p.is_dir():
            for nv in sorted(dev_p.glob("nvidia*")):
                rw_extra.append(str(nv))
    rw_all = [str(Path(p).resolve()) for p in rw_roots] + rw_extra

    try:
        for paths, access in ((ro_all, _RO_ACCESS_MASK), (rw_all, handled)):
            seen: set[str] = set()
            for raw in paths:
                if not raw or raw in seen or not os.path.exists(raw):
                    continue
                seen.add(raw)
                allowed = access & (_FILE_ONLY_MASK if not os.path.isdir(raw) else handled)
                pfd = os.open(raw, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = _PathBeneathAttr(allowed, pfd)
                    rc = int(
                        libc.syscall(
                            _SYS_LANDLOCK_ADD_RULE,
                            ctypes.c_int(ruleset_fd),
                            ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
                            ctypes.byref(rule),
                            ctypes.c_uint32(0),
                        )
                    )
                    if rc < 0:
                        err = ctypes.get_errno()
                        raise OSError(err, f"landlock_add_rule failed for {raw!r}: {os.strerror(err)}")
                finally:
                    os.close(pfd)

        if int(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")

        if int(libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset_fd), ctypes.c_uint32(0))) < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"landlock_restrict_self failed: {os.strerror(err)}")
    finally:
        os.close(ruleset_fd)
    return abi


def apply_resource_limits(
    *,
    cpu_seconds: int | None = None,
    fsize_bytes: int | None = None,
    mem_bytes: int | None = None,
) -> None:
    """Apply POSIX rlimits inside an isolated worker subprocess."""
    if cpu_seconds is not None and int(cpu_seconds) > 0:
        lim = int(cpu_seconds)
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        new_hard = lim if hard == resource.RLIM_INFINITY else min(hard, lim)
        resource.setrlimit(resource.RLIMIT_CPU, (min(lim, new_hard), new_hard))
    if fsize_bytes is not None and int(fsize_bytes) > 0:
        lim = int(fsize_bytes)
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        new_hard = lim if hard == resource.RLIM_INFINITY else min(hard, lim)
        resource.setrlimit(resource.RLIMIT_FSIZE, (min(lim, new_hard), new_hard))
    if mem_bytes is not None and int(mem_bytes) > 0 and sys.platform == "linux":
        lim = int(mem_bytes)
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        new_hard = lim if hard == resource.RLIM_INFINITY else min(hard, lim)
        resource.setrlimit(resource.RLIMIT_AS, (min(lim, new_hard), new_hard))


def scrub_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a clean subprocess environment with credentials, SSH, and network proxies stripped."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if any(k.startswith(pref) for pref in _SCRUB_ENV_PREFIXES):
            continue
        if any(tok in k.upper() for tok in ("TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDENTIAL", "COOKIE")):
            continue
        env[k] = v
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    return env


def scrub_current_process_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Scrub ``os.environ`` IN PLACE so child code cannot read host credentials or API keys."""
    clean = scrub_environment(extra=extra)
    os.environ.clear()
    os.environ.update(clean)
    return clean


def assert_path_within(root: str | Path, target: str | Path) -> Path:
    """Resolve ``target`` inside ``root``, rejecting symlinks inside ``root``, parent traversal, and escapes."""
    root_abs = Path(root).absolute()
    root_p = Path(root).resolve()
    raw = Path(target)
    if any(part == ".." for part in raw.parts):
        raise PermissionError(f"Path traversal forbidden: {target!r}")
    if raw.is_absolute():
        rel_parts: tuple[str, ...] | None = None
        for base in (root_p, root_abs):
            try:
                rel_parts = raw.relative_to(base).parts
                break
            except ValueError:
                continue
        if rel_parts is None:
            # Handle OS-level parent prefix symlinks strictly ABOVE root (e.g. macOS /var -> /private/var)
            # by searching TOP-DOWN and forbidding symlinked ancestors at root, so any symlink INSIDE root
            # (even one looping back to root!) remains in rel_parts and is caught below.
            for anc in (*reversed(raw.parents), raw):
                if anc.is_symlink():
                    continue
                try:
                    if anc.resolve() == root_p:
                        rel_parts = raw.relative_to(anc).parts
                        break
                except OSError:
                    continue
        if rel_parts is None:
            raise PermissionError(f"Path {raw} escapes allowed root {root_p}")
        cand = root_p.joinpath(*rel_parts) if rel_parts else root_p
    else:
        rel_parts = raw.parts
        cand = root_p.joinpath(*rel_parts) if rel_parts else root_p

    # Reject symlinks ONLY along the relative suffix inside root_p (never on OS parent prefixes like /var -> /private/var)
    cur = root_p
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise PermissionError(f"Symlink access forbidden inside sandbox: {cur}")
    resolved = cand.resolve()
    try:
        resolved.relative_to(root_p)
    except ValueError as exc:
        raise PermissionError(f"Path {resolved} escapes allowed root {root_p}") from exc
    return resolved


def preflight_isolation() -> dict[str, Any]:
    """Probe host OS isolation capability without mutating the current process."""
    abi = landlock_abi_version()
    return {
        "platform": sys.platform,
        "machine": platform.machine(),
        "landlock_available": bool(abi >= 1),
        "landlock_abi_version": int(abi),
        "enforced_for_pilot": bool(sys.platform == "linux" and abi >= 1),
    }


__all__ = [
    "SYSTEM_RO_ROOTS",
    "SYSTEM_RW_ROOTS",
    "apply_linux_landlock",
    "apply_resource_limits",
    "assert_path_within",
    "landlock_abi_version",
    "preflight_isolation",
    "scrub_current_process_env",
    "scrub_environment",
]
