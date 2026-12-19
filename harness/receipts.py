"""Authoritative Pi-compatible receipt builders, release manifest resolution, and stdout deduplication."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import core  # noqa: F401
from trajectory_protocol.bindings import canonical, digest

from .ledger import publish_immutable

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_FOOTER_TAG_RE = re.compile(r"^\[([a-zA-Z0-9_:-]+)\]\s*(.*)$")


def ensure_64hex_digest(raw: Any, *, fallback_seed: str) -> str:
    """Return a valid 64-char lowercase hex SHA-256 string (never empty/malformed)."""
    tok = str(raw or "").strip().lower()
    if _HEX64_RE.match(tok):
        return tok
    return hashlib.sha256(str(fallback_seed).encode("utf-8")).hexdigest()


def _compute_local_protocol_digest() -> str:
    """Compute protocol digest over ``core/shims/protocol`` and ``harness`` matching ``cli/deploy.py``."""
    repo_root = Path(__file__).resolve().parent.parent
    protocol_files: dict[str, str] = {}
    for rel_dir in ("core/shims/protocol", "harness"):
        d = repo_root / rel_dir
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix not in (".py", ".json"):
                continue
            rel = p.relative_to(repo_root).as_posix()
            protocol_files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    if protocol_files:
        raw = (
            json.dumps(protocol_files, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            + "\n"
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
    return digest({"schema": "trajectory.protocol.v2"})


def resolve_release_metadata(
    config: Mapping[str, Any] | None,
    catalog_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Unify ``config['release']`` / ``config['release_info']`` with tool-catalog & protocol digests."""
    cfg = dict(config or {})
    rel_cfg = cfg.get("release") if isinstance(cfg.get("release"), Mapping) else {}
    info_cfg = cfg.get("release_info") if isinstance(cfg.get("release_info"), Mapping) else {}
    merged = {**info_cfg, **rel_cfg}

    release_id = str(merged.get("release_id") or cfg.get("release_id") or "clean_v1").strip() or "clean_v1"
    cat_list = [dict(x) for x in catalog_items]
    computed_cat_digest = digest(cat_list)
    catalog_digest = str(merged.get("catalog_digest") or computed_cat_digest).strip() or computed_cat_digest
    protocol_digest = str(merged.get("protocol_digest") or _compute_local_protocol_digest()).strip()

    out = {
        "release_id": release_id,
        "catalog_digest": catalog_digest,
        "protocol_digest": protocol_digest,
    }
    if merged.get("manifest_path"):
        out["manifest_path"] = str(merged["manifest_path"])
    return out


def build_cache_partitions(
    *,
    head: Mapping[str, Any],
    goal_state_summary: Mapping[str, Any] | None,
    budget: Mapping[str, Any] | None = None,
    ledger_revision: int = 0,
    episode_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build Pi-compliant projection partitions (strictly ``facts`` & ``active_index``)."""
    facts: dict[str, Any] = {
        "execution_head": {
            "revision": int(head.get("revision") or 0),
            "pending_execution": copy.deepcopy(head.get("pending_execution")),
            "start_ref": copy.deepcopy(head.get("start_ref")),
            "branch_id": head.get("branch_id"),
        },
    }
    if goal_state_summary is not None:
        facts["goal_state"] = copy.deepcopy(dict(goal_state_summary))
    if budget is not None:
        facts["budget"] = copy.deepcopy(dict(budget))
    active_index: dict[str, Any] = {
        "head_revision": int(head.get("revision") or 0),
        "ledger_revision": int(ledger_revision),
        "episode_id": str(episode_id or "global"),
    }
    return {
        "facts": facts,
        "active_index": active_index,
    }


def build_execution_event_envelope(
    tools: Any,
    *,
    release_id: str,
    head_revision: int,
    actual_end: Mapping[str, Any],
    end_artifact_id: str,
    receipt_artifact_id: str,
    command_ref: Mapping[str, Any] | None = None,
    continuation_artifact_id: str | None = None,
) -> dict[str, Any]:
    """Create & persist ``trajectory.execution_receipt_event.v1`` matching ``pi/context.mjs``."""
    event: dict[str, Any] = {
        "schema": "trajectory.execution_receipt_event.v1",
        "task_id": str(tools.task_id),
        "run_id": str(tools.run_id),
        "release_id": str(release_id),
        "head_revision": int(head_revision),
        "end_artifact_id": str(end_artifact_id),
        "receipt_artifact_id": str(receipt_artifact_id),
        "actual_end": copy.deepcopy(dict(actual_end)),
    }
    if command_ref is not None:
        event["command_ref"] = copy.deepcopy(dict(command_ref))
    if continuation_artifact_id is not None:
        event["continuation_artifact_id"] = str(continuation_artifact_id)
    event_json = canonical(event).decode("utf-8")
    ev_sha = hashlib.sha256(event_json.encode("utf-8")).hexdigest()
    ev_path = publish_immutable(
        tools.root / "repair" / "execution_events" / f"rev_{int(head_revision)}_{receipt_artifact_id}.json",
        event,
    )
    return {
        "execution_event": event,
        "execution_event_json": event_json,
        "execution_event_ref": {
            "path": str(ev_path),
            "sha256": ev_sha,
        },
    }


def build_tool_receipt(
    *,
    event_id: str,
    task_id: str,
    run_id: str,
    release_id: str,
    ledger_revision: int,
    expected_previous_revision: int,
    head_revision: int,
    cache_delta: Mapping[str, Any] | None = None,
    cache_snapshot: Mapping[str, Any] | None = None,
    episode_id: str | None = None,
    execution_envelope: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict ``trajectory.tool_receipt.v2`` matching ``pi/context.mjs::validateReceipt``."""
    eid = str(event_id or "").strip()
    if not eid:
        raise ValueError("ToolReceipt event_id must be a non-empty string")
    tid = str(task_id or "").strip() or "task_default"
    rid = str(run_id or "").strip() or "run_default"
    rel_id = str(release_id or "").strip() or "clean_v1"

    receipt: dict[str, Any] = {
        "schema": "trajectory.tool_receipt.v2",
        "event_id": eid,
        "task_id": tid,
        "run_id": rid,
        "release_id": rel_id,
        "ledger_revision": int(ledger_revision),
        "expected_previous_revision": int(expected_previous_revision),
        "head_revision": int(head_revision),
    }
    if episode_id:
        receipt["episode_id"] = str(episode_id)
    if cache_snapshot is not None:
        receipt["cache_snapshot"] = copy.deepcopy(dict(cache_snapshot))
    elif cache_delta is not None:
        receipt["cache_delta"] = copy.deepcopy(dict(cache_delta))
    if isinstance(execution_envelope, Mapping):
        for k in ("execution_event", "execution_event_json", "execution_event_ref"):
            if k in execution_envelope and execution_envelope[k] is not None:
                receipt[k] = copy.deepcopy(execution_envelope[k])
    if isinstance(extra, Mapping):
        for k, v in extra.items():
            if k not in receipt and v is not None:
                receipt[k] = copy.deepcopy(v)
    return receipt


def build_validation_receipt(
    tools: Any,
    *,
    release_id: str,
    call_id: str,
    tool_name: str,
    request_payload: Mapping[str, Any],
    error_doc: Mapping[str, Any],
    episode_id: str | None = None,
) -> dict[str, Any]:
    """Build strict ``trajectory.validation_receipt.v1`` matching ``pi/context.mjs::validateValidationReceipt``."""
    req_sha = digest(dict(request_payload))
    err_clean = {k: v for k, v in error_doc.items() if k != "traceback"}
    rid = "validation_" + digest([tools.task_id, req_sha, err_clean])[:24]
    receipt: dict[str, Any] = {
        "schema": "trajectory.validation_receipt.v1",
        "receipt_id": rid,
        "task_id": str(tools.task_id),
        "run_id": str(tools.run_id),
        "release_id": str(release_id),
        "call_id": str(call_id),
        "tool_name": str(tool_name),
        "request_sha256": req_sha,
        "status": "completed_rejected",
        "execution_evidence": False,
        "business_state": "not_asserted",
        "error": err_clean,
    }
    if episode_id:
        receipt["episode_id"] = str(episode_id)
    receipt_json = canonical(receipt).decode("utf-8")
    receipt_sha = hashlib.sha256(receipt_json.encode("utf-8")).hexdigest()
    vpath = publish_immutable(tools.root / "validation_failures" / f"{rid}.json", receipt)
    return {
        "receipt": receipt,
        "receipt_json": receipt_json,
        "receipt_ref": {
            "path": str(vpath),
            "sha256": receipt_sha,
        },
        "path": str(vpath),
    }


def deduplicate_stdout_footers(
    stdout_text: str,
    *,
    budget_line: str | None = None,
) -> str:
    """Phase 0A stdout deduplication: keep repeated ``[base]`` once and collapse status footers."""
    if not stdout_text and not budget_line:
        return ""
    lines = str(stdout_text or "").splitlines()
    seen_base_lines: set[str] = set()
    kept_body: list[str] = []
    last_status_by_tag: dict[str, str] = {}
    status_order: list[str] = []

    for raw in lines:
        s = raw.rstrip()
        m = _FOOTER_TAG_RE.match(s.strip())
        if not m:
            kept_body.append(s)
            continue
        tag, rest = m.group(1), m.group(2).strip()
        if tag == "base":
            if rest not in seen_base_lines:
                seen_base_lines.add(rest)
                kept_body.append(f"[base] {rest}")
        elif tag == "budget":
            last_status_by_tag["budget"] = rest
        else:
            last_status_by_tag[tag] = rest
            if tag not in status_order:
                status_order.append(tag)

    status_parts = [f"[{tag}] {last_status_by_tag[tag]}" for tag in status_order]
    if budget_line:
        status_parts.append(budget_line.strip())
    elif "budget" in last_status_by_tag:
        status_parts.append(f"[budget] {last_status_by_tag['budget']}")

    if status_parts:
        kept_body.append(" | ".join(status_parts))
    return "\n".join(kept_body) + ("\n" if kept_body else "")
