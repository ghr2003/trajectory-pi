"""Single Source of Truth (SSOT) for release-independent DEPLOYMENT.json policy equivalence.

When reusing verified Pass 1 outputs across two immutable releases, release-bound code
pointers (``joint_code``, ``frontend_code``) and release metadata
(``hypothesis_repair_release.{release_id,catalog_digest,protocol_digest}``) may differ
while the physical / solver / loop policy body MUST remain byte-for-byte identical.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping


def strip_release_deployment_fields(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a DEPLOYMENT.json mapping with release-bound fields stripped."""
    body = copy.deepcopy(dict(doc))
    body.pop("joint_code", None)
    body.pop("frontend_code", None)
    rel = body.get("hypothesis_repair_release")
    if isinstance(rel, dict):
        rel.pop("release_id", None)
        rel.pop("catalog_digest", None)
        rel.pop("protocol_digest", None)
        if not rel:
            body.pop("hypothesis_repair_release", None)
    return body


def deployment_policy_body(path: str | Path) -> dict[str, Any]:
    """Read a DEPLOYMENT.json file and return its release-independent policy body."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"DEPLOYMENT.json must decode to a JSON object: {path}")
    return strip_release_deployment_fields(raw)
