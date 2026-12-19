"""Crash-safe immutable artifact publication."""
import hashlib
import os
from pathlib import Path
import tempfile
from trajectory_protocol.bindings import canonical, file_digest
from trajectory_protocol.errors import require
from trajectory_protocol.validation import strict_loads


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else canonical(value)
    if path.exists():
        require(path.read_bytes() == raw, "binding_mismatch", "Immutable output already differs: " + str(path))
        return path
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            require(path.read_bytes() == raw, "binding_mismatch", "Concurrent immutable output differs")
        d = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return path


def read(path):
    return strict_loads(Path(path).read_text())


def artifact(tools, value, kind, dependencies=(), origin="unknown"):
    payload = canonical(value)
    sha256 = hashlib.sha256(payload).hexdigest()
    path = tools.root / "repair" / "artifacts" / kind / (sha256 + ".json")
    publish(path, payload)
    aid = tools.register(path, origin, dependencies=list(dependencies), metadata={"schema": value.get("schema"), "repair": True})
    require(file_digest(path) == sha256, "binding_mismatch", "Immutable artifact changed while registering")
    return dict(artifact_id=aid, sha256=sha256, schema=value.get("schema", kind))
