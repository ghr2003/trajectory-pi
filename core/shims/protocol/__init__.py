"""Minimal protocol shims for Core and frozen modules."""
from .bindings import digest, file_digest
from .errors import ProtocolError, require
from .validation import validate

VERSION = "trajectory.repair.protocol.v1"
__all__ = ["ProtocolError", "VERSION", "digest", "file_digest", "require", "validate"]
