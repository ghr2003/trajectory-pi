"""Thin remote SSH & release-pointer helper replacing legacy monorepo `pass1/release_tools.py`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def canonical(value: Any) -> bytes:
    from core.shims.protocol.bindings import canonical as protocol_canonical

    return protocol_canonical(value)


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ssh(profile: dict[str, Any], argv: list[str], payload: bytes | None = None, timeout: int = 120) -> Any:
    target = profile["compute"]["host"]
    if not target or str(target).startswith("-"):
        raise ValueError("Unsafe SSH target")
    result = subprocess.run(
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
            str(target),
            shlex.join(argv),
        ],
        input=payload,
        capture_output=True,
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-8000:])
    return json.loads(result.stdout)


def current(root: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    base = REPO_ROOT if root is None else Path(root).resolve()
    result = read(base / "RELEASE.json")
    manifest = read(result["manifest"])
    archive_path = Path(result["archive"])
    if archive_path.is_file() and result.get("archive_sha256"):
        if sha(archive_path.read_bytes()) != result["archive_sha256"]:
            raise ValueError("Release archive changed")
    return result, manifest, read(result["machine"])
