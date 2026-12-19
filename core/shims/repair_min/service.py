"""Minimal RepairService shim for frozen final_review.py (zero workbench/harness imports)."""
from trajectory_protocol.bindings import file_digest
from trajectory_protocol.errors import require
from .files import read


class RepairService:
    def __init__(self, tools, verify=True):
        self.tools = tools
        release = getattr(tools, "release_info", None) or {}
        self.release_id = release.get("release_id")
        self.run_id = tools.config.get("run_id", tools.root.name)

    def ref(self, aid):
        inputs = getattr(self.tools, "inputs", {}) or {}
        aid = inputs.get(aid, inputs.get("source_artifact:" + aid, aid))
        path = self.tools.resolve(aid)
        schema = read(path).get("schema", "unversioned") if path.suffix == ".json" else "binary"
        return dict(artifact_id=aid, sha256=file_digest(path), schema=schema)

    def resolve_ref(self, ref):
        actual = self.ref(ref["artifact_id"])
        require(not ref.get("sha256") or actual["sha256"] == ref["sha256"], "binding_mismatch", "Artifact hash differs")
        return actual
