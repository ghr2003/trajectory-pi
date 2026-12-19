"""Minimal wire/error/digest primitives without service/workbench imports."""
import hashlib
import json
from pathlib import Path

from trajectory_protocol.bindings import digest, file_digest
from trajectory_protocol.errors import ProtocolError, require as _proto_require


class HarnessError(Exception):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details


RepairError = ProtocolError


def require(condition, code="invalid_request", message="Invalid request", **details):
    if not condition:
        _proto_require(False, code, message, **details)


def sha(path):
    return file_digest(path)


def read(path):
    from trajectory_protocol.validation import strict_loads
    return strict_loads(Path(path).read_text())


def checked(record, base=Path(".")):
    path = Path(record["path"])
    path = (path if path.is_absolute() else Path(base) / path).resolve()
    require(path.is_file() and sha(path) == record["sha256"], "binding_mismatch", "Artifact changed: " + str(path))
    return path
