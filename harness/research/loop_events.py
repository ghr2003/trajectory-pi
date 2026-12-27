"""Trusted append-only research loop event store, snapshot registry, Pass 2 observation collector, and handoff feedback.

Design invariants:
- Single-writer trusted host under ``<lab_root>/loop/`` (`events.jsonl` append-only + rebuildable `cursor.json`)
  protected by ``fcntl.flock`` and atomic replace.
- Complete-line recovery & pre-append tail truncation: partial interrupted lines at EOF are cleanly dropped
  before appending new events so new records can NEVER be corrupted or lost (P0-6).
- Strict idempotency: duplicate ``idempotency_key`` never duplicates events or bills twice.
- Cryptographic snapshot verification: ``register_frozen_snapshot`` & ``resolve_frozen_snapshot`` enforce
  path confinement inside ``lab_root``, non-empty 64-hex SHA-256 checks, cross-verification against immutable
  ``events.jsonl`` offers, anti-revival of withdrawn snapshots, and ZERO hash-bypass flags (P1-4).
- Observable Solver usage telemetry: extracts added W1 symbols from ``WORKBENCH.patch``, reads either local
  ``TRANSCRIPT.jsonl`` or remote/local ``TRIALS.jsonl`` ``usage_trace``, uses exact delivered path matching,
  and preserves ``"unknown"`` when unobservable (P1-5).
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Mapping, Sequence

from .adoption_metrics import summarize_extension_adoption
from .eval_contract import canonical_cell_id, resolve_session_cost_for_cell
from .isolation import assert_path_within
from .snapshot import _scan_tree_manifest

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

_VALID_EVENT_KINDS = frozenset({"observation", "offer", "offer_withdrawn", "feedback"})
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_HELP_REQUEST_PREFIX = "help_request/"
_ALLOWED_HELP_FIELDS = frozenset({"summary", "window_s", "checkpoint_id", "reason", "evidence_refs", "requested_capability"})
_LOCK_GUARD = threading.Lock()
_LOOP_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_HEX_RE.match(val.strip().lower()))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json_atomic(path: Path, doc: Any) -> None:
    _write_text_atomic(path, json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def _loop_lock(loop_dir: Path):
    loop_dir.mkdir(parents=True, exist_ok=True)
    key = str(loop_dir.resolve())
    with _LOCK_GUARD:
        tlock = _LOOP_THREAD_LOCKS.setdefault(key, threading.Lock())
    with tlock:
        if fcntl is None:
            yield
            return
        with open(loop_dir / ".loop.lock", "a+b") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _tree_manifest_sha256(root: Path) -> str:
    return hashlib.sha256(
        json.dumps(_scan_tree_manifest(root.resolve()), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _assert_dir_confined(lab_root: Path, candidate: str | Path, label: str) -> Path:
    raw_p = Path(candidate)
    if raw_p.is_symlink():
        raise PermissionError(f"{label} cannot be a symlink: {candidate}")
    checked = assert_path_within(lab_root, raw_p)
    if checked.is_symlink():
        raise PermissionError(f"{label} resolved to a symlink: {checked}")
    return checked


def read_loop_events(lab_root: str | Path) -> list[dict[str, Any]]:
    """Read complete JSONL lines from ``<lab_root>/loop/events.jsonl`` safely."""
    ev_path = Path(lab_root).resolve() / "loop" / "events.jsonl"
    if not ev_path.is_file():
        return []
    raw = ev_path.read_text(encoding="utf-8", errors="replace")
    complete = raw if raw.endswith("\n") else raw.rpartition("\n")[0]
    out: list[dict[str, Any]] = []
    for line in complete.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            doc = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(doc, dict) and doc.get("event_id") and doc.get("kind"):
            out.append(doc)
    return out


def _rebuild_loop_cursor_unlocked(root: Path) -> dict[str, Any]:
    events = read_loop_events(root)
    seen_ids: list[str] = []
    seen_idem: dict[str, str] = {}
    snapshots: dict[str, dict[str, Any]] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []
    feedbacks: list[dict[str, Any]] = []

    for ev in events:
        eid = str(ev["event_id"])
        seen_ids.append(eid)
        ikey = str(ev.get("idempotency_key") or "")
        if ikey:
            seen_idem[ikey] = eid
        kind = str(ev.get("kind") or "")
        payload = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else {}

        if kind == "observation":
            observations.append({
                "event_id": eid,
                "created_at": ev.get("created_at"),
                "source_ref": ev.get("source_ref"),
                "payload_digest": ev.get("payload_digest"),
                "summary": payload.get("summary"),
                "run_id": payload.get("run_id"),
                "release_id": payload.get("release_id"),
                "head_reference_time_s": payload.get("head_reference_time_s"),
                "max_committed_progress_s": payload.get("max_committed_progress_s", payload.get("max_historical_reference_time_s")),
                "max_historical_reference_time_s": payload.get("max_historical_reference_time_s"),
                "had_rewind": bool(payload.get("had_rewind")),
                "rewind_count": payload.get("rewind_count", 0),
                "has_blocking_review": bool(payload.get("has_blocking_review")),
                "joint_pass": payload.get("joint_pass"),
                "blocking_windows_s": list(payload.get("blocking_windows_s") or ()),
                "help_requests_count": len(payload.get("help_requests") or ()),
                "sandbox_observation_md": payload.get("sandbox_observation_md"),
                "sandbox_observation_json": payload.get("sandbox_observation_json"),
            })
        elif kind == "offer":
            sid = str(payload.get("snapshot_id") or "")
            if sid:
                prev_withdrawn = bool((snapshots.get(sid) or {}).get("withdrawn"))
                snapshots[sid] = {
                    "snapshot_id": sid,
                    "event_id": eid,
                    "created_at": ev.get("created_at"),
                    "freeze_dir": payload.get("freeze_dir"),
                    "parent_w0_tree_sha256": payload.get("parent_w0_tree_sha256"),
                    "w0_tree_sha256": payload.get("w0_tree_sha256"),
                    "w1_tree_sha256": payload.get("w1_tree_sha256"),
                    "a1_tree_sha256": payload.get("a1_tree_sha256"),
                    "gate_passed": bool(payload.get("gate_passed")),
                    "has_method_deliverable": bool(payload.get("has_method_deliverable")),
                    "has_substantive_deliverable": bool(payload.get("has_substantive_deliverable")),
                    "has_w1_diff": bool(payload.get("has_w1_diff")),
                    "a1_files": list(payload.get("a1_files") or ()),
                    "delivered_workbench_files": list(payload.get("delivered_workbench_files") or ()),
                    "withdrawn": prev_withdrawn,
                    "trial_requested": bool(payload.get("trial_requested", True)),
                    "summary": str(payload.get("summary") or ""),
                }
        elif kind == "offer_withdrawn":
            sid = str(payload.get("snapshot_id") or "")
            if sid and sid in snapshots:
                snapshots[sid]["withdrawn"] = True
                snapshots[sid]["withdrawn_at"] = ev.get("created_at")
                snapshots[sid]["withdraw_reason"] = str(payload.get("reason") or "")
        elif kind == "feedback":
            eval_id = str(payload.get("eval_id") or "")
            sid = str(payload.get("snapshot_id") or "")
            pair_key = str(payload.get("pair_key") or "")
            rec = {
                "event_id": eid,
                "created_at": ev.get("created_at"),
                "eval_id": eval_id,
                "snapshot_id": sid,
                "scope": payload.get("scope"),
                "pair_key": pair_key,
                "case_ids": list(payload.get("case_ids") or ()),
                "verdict": payload.get("verdict"),
                "capability_gain_proven": False if payload.get("scope") != "sealed_formal" else bool(payload.get("capability_gain_proven")),
                "feedback_md_path": payload.get("feedback_md_path"),
                "feedback_json_path": payload.get("feedback_json_path"),
                "sandbox_feedback_md": payload.get("sandbox_feedback_md"),
                "sandbox_feedback_json": payload.get("sandbox_feedback_json"),
                "per_case_briefs": list(payload.get("per_case_briefs") or ()),
                "blind_aggregate_summary": payload.get("blind_aggregate_summary"),
                "n_regressions": payload.get("n_regressions"),
                "usage_summary": payload.get("usage_summary"),
                "offline": bool(payload.get("offline")),
            }
            feedbacks.append(rec)
            if pair_key:
                evaluations[pair_key] = rec

    cursor = {
        "schema": "trajectory.research_loop_cursor.v1",
        "rebuilt_at": _utc_now(),
        "event_count": len(events),
        "last_event_id": seen_ids[-1] if seen_ids else None,
        "idempotency_index": seen_idem,
        "snapshot_registry": snapshots,
        "evaluated_pairs": evaluations,
        "observations": observations,
        "feedbacks": feedbacks,
    }
    _write_json_atomic(root / "loop" / "cursor.json", cursor)
    return cursor


def rebuild_loop_cursor(lab_root: str | Path) -> dict[str, Any]:
    """Deterministically rebuild ``<lab_root>/loop/cursor.json`` solely from append-only ``events.jsonl``."""
    root = Path(lab_root).resolve()
    with _loop_lock(root / "loop"):
        return _rebuild_loop_cursor_unlocked(root)


def _truncate_incomplete_tail(ev_path: Path) -> None:
    """Drop any unterminated trailing partial line left by a crashed write before appending (P0-6)."""
    if not ev_path.is_file():
        return
    size = ev_path.stat().st_size
    if size <= 0:
        return
    with ev_path.open("r+b") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
        raw = ev_path.read_bytes()
        last_nl = raw.rfind(b"\n")
        new_len = (last_nl + 1) if last_nl >= 0 else 0
        fh.truncate(new_len)
        fh.flush()
        os.fsync(fh.fileno())


def _emit_loop_event_unlocked(
    root: Path,
    *,
    kind: str,
    source_ref: str,
    payload: Mapping[str, Any],
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    loop_dir = root / "loop"
    ev_path = loop_dir / "events.jsonl"
    clean_payload = dict(payload)
    payload_digest = _canonical_sha256(clean_payload)
    eff_idem = str(idempotency_key or _canonical_sha256({"kind": kind, "source_ref": str(source_ref), "payload_digest": payload_digest}))

    _truncate_incomplete_tail(ev_path)
    existing = read_loop_events(root)
    for row in existing:
        if str(row.get("idempotency_key") or "") == eff_idem:
            _rebuild_loop_cursor_unlocked(root)
            return {"deduplicated": True, "event": row}

    ev_id = f"ev_{len(existing) + 1:05d}_{payload_digest[:12]}"
    event_doc = {
        "schema": "trajectory.research_loop_event.v1",
        "event_id": ev_id,
        "kind": kind,
        "created_at": _utc_now(),
        "source_ref": str(source_ref),
        "payload_digest": payload_digest,
        "idempotency_key": eff_idem,
        "payload": clean_payload,
    }
    line = json.dumps(event_doc, ensure_ascii=False, allow_nan=False) + "\n"
    with ev_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    _rebuild_loop_cursor_unlocked(root)
    return {"deduplicated": False, "event": event_doc}


def emit_loop_event(
    lab_root: str | Path,
    *,
    kind: str,
    source_ref: str,
    payload: Mapping[str, Any],
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Append a single idempotent event to ``<lab_root>/loop/events.jsonl`` under file lock and rebuild ``cursor.json``."""
    if kind not in _VALID_EVENT_KINDS:
        raise ValueError(f"Unsupported loop event kind {kind!r}; expected one of {sorted(_VALID_EVENT_KINDS)}")
    root = Path(lab_root).resolve()
    with _loop_lock(root / "loop"):
        return _emit_loop_event_unlocked(
            root,
            kind=kind,
            source_ref=source_ref,
            payload=payload,
            idempotency_key=idempotency_key,
        )


def register_frozen_snapshot(
    lab_root: str | Path,
    *,
    snapshot_id: str,
    freeze_dir: str | Path,
    trial_requested: bool = True,
    summary: str = "",
) -> dict[str, Any]:
    """Validate an immutable freeze snapshot inside ``lab_root`` and register it in ``<lab_root>/loop/`` as an ``offer``."""
    sid = str(snapshot_id or "").strip()
    if not _SAFE_TOKEN_RE.match(sid) or ".." in sid:
        raise ValueError(f"Invalid snapshot_id: {snapshot_id!r}")
    root = Path(lab_root).resolve()
    fdir = _assert_dir_confined(root, freeze_dir, "freeze_dir")
    snap_p = assert_path_within(fdir, "RESEARCH_SNAPSHOT.json")
    if not snap_p.is_file() or snap_p.is_symlink():
        raise FileNotFoundError(f"Missing RESEARCH_SNAPSHOT.json in freeze_dir: {fdir}")
    snap = json.loads(snap_p.read_text(encoding="utf-8"))

    w0_sha = str(snap.get("w0_tree_sha256") or "").strip().lower()
    w1_sha = str(snap.get("w1_tree_sha256") or "").strip().lower()
    a1_sha = str(snap.get("a1_tree_sha256") or "").strip().lower()
    for lbl, dig in (("w0_tree_sha256", w0_sha), ("w1_tree_sha256", w1_sha), ("a1_tree_sha256", a1_sha)):
        if not _is_sha256_hex(dig):
            raise ValueError(f"Snapshot {sid!r} missing valid 64-hex {lbl}: {dig!r}")

    w1_dir = assert_path_within(fdir, "frozen_W1")
    a1_dir = assert_path_within(fdir, "frozen_A1")
    gate_passed = bool(snap.get("gate_passed"))
    if gate_passed:
        if not w1_dir.is_dir() or not a1_dir.is_dir() or w1_dir.is_symlink() or a1_dir.is_symlink():
            raise FileNotFoundError(f"Passed snapshot missing frozen_W1 or frozen_A1 under {fdir}")
        live_w1_sha = _tree_manifest_sha256(w1_dir)
        live_a1_sha = _tree_manifest_sha256(a1_dir)
        if live_w1_sha != w1_sha:
            raise ValueError(f"Snapshot {sid!r} frozen_W1 digest mismatch: disk={live_w1_sha} != manifest={w1_sha}")
        if live_a1_sha != a1_sha:
            raise ValueError(f"Snapshot {sid!r} frozen_A1 digest mismatch: disk={live_a1_sha} != manifest={a1_sha}")

    a1_files = sorted((snap.get("a1_files") or {}).keys()) if isinstance(snap.get("a1_files"), Mapping) else []
    empty_assets = set(snap.get("empty_delivered_assets") or ())
    has_w1_diff = bool(snap.get("has_w1_diff"))
    has_method = bool(snap.get("has_method_deliverable") or snap.get("has_explicit_deliverable"))
    if "has_substantive_deliverable" in snap:
        has_sub = bool(snap["has_substantive_deliverable"])
    else:
        has_sub = bool(gate_passed and has_method and (has_w1_diff or any(f not in empty_assets for f in a1_files)))

    payload = {
        "snapshot_id": sid,
        "freeze_dir": str(fdir),
        "parent_w0_tree_sha256": str(snap.get("parent_w0_tree_sha256") or w0_sha),
        "w0_tree_sha256": w0_sha,
        "w1_tree_sha256": w1_sha,
        "a1_tree_sha256": a1_sha,
        "gate_passed": gate_passed,
        "has_method_deliverable": has_method,
        "has_substantive_deliverable": has_sub,
        "has_w1_diff": has_w1_diff,
        "a1_files": a1_files,
        "delivered_workbench_files": list(snap.get("delivered_workbench_files") or ()) if has_w1_diff else [],
        "empty_delivered_assets": sorted(empty_assets),
        "hardcode_advisories": list(snap.get("hardcode_advisories") or ()),
        "trial_requested": bool(trial_requested and has_sub),
        "summary": str(summary or ((snap.get("submission_note") or {}).get("summary") if isinstance(snap.get("submission_note"), Mapping) else "") or ""),
    }
    idem = _canonical_sha256({
        "kind": "offer",
        "snapshot_id": sid,
        "w0": w0_sha,
        "w1": w1_sha,
        "a1": a1_sha,
    })
    # Hold single _loop_lock across conflict/withdrawn check AND append (zero TOCTOU window, P2-5)!
    with _loop_lock(root / "loop"):
        cur = _rebuild_loop_cursor_unlocked(root)
        existing_reg = (cur.get("snapshot_registry") or {}).get(sid)
        if existing_reg is not None:
            if existing_reg.get("withdrawn"):
                raise ValueError(f"Snapshot {sid!r} was previously withdrawn and cannot be revived; register under a new snapshot_id")
            if (
                existing_reg.get("w0_tree_sha256") != w0_sha
                or existing_reg.get("w1_tree_sha256") != w1_sha
                or existing_reg.get("a1_tree_sha256") != a1_sha
            ):
                raise ValueError(f"Snapshot ID conflict for {sid!r}: already registered with different W0/W1/A1 digests")
        return _emit_loop_event_unlocked(root, kind="offer", source_ref=str(snap_p), payload=payload, idempotency_key=idem)


def withdraw_frozen_snapshot(lab_root: str | Path, *, snapshot_id: str, reason: str = "") -> dict[str, Any]:
    """Mark a registered snapshot as withdrawn so the loop will not dispatch further trials for it."""
    sid = str(snapshot_id or "").strip()
    if not _SAFE_TOKEN_RE.match(sid) or ".." in sid:
        raise ValueError(f"Invalid snapshot_id: {snapshot_id!r}")
    return emit_loop_event(
        lab_root,
        kind="offer_withdrawn",
        source_ref=f"snapshot:{sid}",
        payload={"snapshot_id": sid, "reason": str(reason or "withdrawn")},
        idempotency_key=_canonical_sha256({"kind": "offer_withdrawn", "snapshot_id": sid, "reason": str(reason or "")}),
    )


def resolve_frozen_snapshot(
    lab_root: str | Path,
    *,
    snapshot_id: str | None = None,
    freeze_dir: str | Path | None = None,
    expected_w0_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve and cryptographically verify a frozen snapshot against live W0/W1/A1 trees & immutable registry (ZERO hash bypasses)."""
    root = Path(lab_root).resolve()
    cursor = rebuild_loop_cursor(root)
    reg = cursor.get("snapshot_registry") or {}

    resolved_sid = str(snapshot_id or "").strip() or None
    reg_entry: Mapping[str, Any] | None = None
    resolved_dir: Path | None = None
    if resolved_sid is not None:
        if not _SAFE_TOKEN_RE.match(resolved_sid) or ".." in resolved_sid:
            raise ValueError(f"Invalid snapshot_id: {snapshot_id!r}")
        if resolved_sid not in reg:
            raise KeyError(f"Snapshot {resolved_sid!r} is not registered in {root / 'loop' / 'cursor.json'}")
        reg_entry = reg[resolved_sid]
        if reg_entry.get("withdrawn"):
            raise ValueError(f"Snapshot {resolved_sid!r} has been withdrawn and cannot be evaluated")
        resolved_dir = _assert_dir_confined(root, str(reg_entry["freeze_dir"]), "freeze_dir")
    elif freeze_dir is not None:
        resolved_dir = _assert_dir_confined(root, freeze_dir, "freeze_dir")
        resolved_sid = resolved_dir.name
        # Cross-check withdrawn status even when invoked directly via --freeze-dir (P1-4)
        for cand_sid, cand_ent in reg.items():
            try:
                if Path(str(cand_ent.get("freeze_dir") or "")).resolve() == resolved_dir:
                    if cand_ent.get("withdrawn"):
                        raise ValueError(f"Snapshot {cand_sid!r} at {resolved_dir} has been withdrawn and cannot be evaluated")
                    reg_entry = cand_ent
                    resolved_sid = cand_sid
                    break
            except OSError:
                continue
    else:
        raise ValueError("resolve_frozen_snapshot requires snapshot_id or freeze_dir")

    snap_p = assert_path_within(resolved_dir, "RESEARCH_SNAPSHOT.json")
    if not snap_p.is_file() or snap_p.is_symlink():
        raise FileNotFoundError(f"Missing RESEARCH_SNAPSHOT.json: {snap_p}")
    snap = json.loads(snap_p.read_text(encoding="utf-8"))
    if not snap.get("gate_passed"):
        raise ValueError(f"Refusing evaluation of failed-gate snapshot {resolved_sid!r}: {snap.get('gate_violations')}")

    snap_w0_sha = str(snap.get("w0_tree_sha256") or "").strip().lower()
    snap_w1_sha = str(snap.get("w1_tree_sha256") or "").strip().lower()
    snap_a1_sha = str(snap.get("a1_tree_sha256") or "").strip().lower()
    for lbl, dig in (("w0_tree_sha256", snap_w0_sha), ("w1_tree_sha256", snap_w1_sha), ("a1_tree_sha256", snap_a1_sha)):
        if not _is_sha256_hex(dig):
            raise ValueError(f"Snapshot {resolved_sid!r} missing valid 64-hex {lbl} in RESEARCH_SNAPSHOT.json")

    if reg_entry is not None:
        for lbl, dig in (("w0_tree_sha256", snap_w0_sha), ("w1_tree_sha256", snap_w1_sha), ("a1_tree_sha256", snap_a1_sha)):
            if str(reg_entry.get(lbl) or "").strip().lower() != dig:
                raise ValueError(
                    f"Snapshot {resolved_sid!r} tampered since registration: manifest {lbl}={dig} != offer {reg_entry.get(lbl)}"
                )

    w1_dir = assert_path_within(resolved_dir, "frozen_W1")
    a1_dir = assert_path_within(resolved_dir, "frozen_A1")
    if not w1_dir.is_dir() or not a1_dir.is_dir() or w1_dir.is_symlink() or a1_dir.is_symlink():
        raise FileNotFoundError(f"Snapshot {resolved_sid!r} missing frozen_W1 or frozen_A1 under {resolved_dir}")

    live_w1_sha = _tree_manifest_sha256(w1_dir)
    live_a1_sha = _tree_manifest_sha256(a1_dir)
    if snap_w1_sha != live_w1_sha:
        raise ValueError(f"Snapshot {resolved_sid!r} frozen_W1 hash mismatch: live={live_w1_sha} != expected={snap_w1_sha}")
    if snap_a1_sha != live_a1_sha:
        raise ValueError(f"Snapshot {resolved_sid!r} frozen_A1 hash mismatch: live={live_a1_sha} != expected={snap_a1_sha}")

    w0_dir = Path(expected_w0_dir).resolve() if expected_w0_dir is not None else (root / "w0_base").resolve()
    if not w0_dir.is_dir() or w0_dir.is_symlink():
        raise FileNotFoundError(f"Missing paired W0 base directory: {w0_dir}")
    live_w0_sha = _tree_manifest_sha256(w0_dir)
    if live_w0_sha != snap_w0_sha:
        raise ValueError(
            f"Baseline W0 mismatch for snapshot {resolved_sid!r}: live w0_base={live_w0_sha} != snapshot w0_tree_sha256={snap_w0_sha}. "
            f"Port and re-freeze onto the current W0 before evaluating (no hash-bypass allowed)."
        )

    a1_files = sorted((snap.get("a1_files") or {}).keys()) if isinstance(snap.get("a1_files"), Mapping) else []
    empty_assets = set(snap.get("empty_delivered_assets") or ())
    has_w1_diff = bool(snap.get("has_w1_diff"))
    has_sub = bool(snap.get("has_substantive_deliverable")) if "has_substantive_deliverable" in snap else bool(
        (snap.get("has_method_deliverable") or snap.get("has_explicit_deliverable"))
        and (has_w1_diff or any(f not in empty_assets for f in a1_files))
    )
    if not has_sub:
        raise ValueError(f"Snapshot {resolved_sid!r} has no substantive method deliverable (empty A1 / no W1 diff); refusing A/B spend.")

    return {
        "snapshot_id": resolved_sid,
        "freeze_dir": str(resolved_dir),
        "snapshot_json": str(snap_p),
        "patch_path": str(resolved_dir / "WORKBENCH.patch"),
        "frozen_w1_dir": str(w1_dir),
        "frozen_a1_dir": str(a1_dir),
        "w0_base_dir": str(w0_dir),
        "w0_tree_sha256": live_w0_sha,
        "w1_tree_sha256": live_w1_sha,
        "a1_tree_sha256": live_a1_sha,
        "has_w1_diff": has_w1_diff,
        "a1_files": a1_files,
        "delivered_workbench_files": list(snap.get("delivered_workbench_files") or snap.get("changed_files") or ()),
        "hardcode_advisories": list(snap.get("hardcode_advisories") or ()),
        "snapshot": snap,
    }


def _extract_workspace_help_requests(run_p: Path) -> list[dict[str, Any]]:
    """Extract optional Solver-authored short help requests from workspace INDEX.json (whitelisted fields only)."""
    idx_p = run_p / "INDEX.json"
    if not idx_p.is_file():
        return []
    try:
        doc = json.loads(idx_p.read_text(encoding="utf-8"))
    except Exception:
        return []
    entries = doc.get("entries") if isinstance(doc, Mapping) else None
    if not isinstance(entries, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for k, e in sorted(entries.items()):
        if not str(k).startswith(_HELP_REQUEST_PREFIX) or not isinstance(e, Mapping):
            continue
        val = e.get("value")
        if not isinstance(val, Mapping):
            continue
        clean = {fk: val[fk] for fk in sorted(_ALLOWED_HELP_FIELDS) if fk in val}
        if clean:
            out.append({"key": str(k), "saved_at": e.get("saved_at"), **clean})
    return out


def collect_pass2_observations(
    run_dir: str | Path,
    *,
    lab_root: str | Path | None = None,
    emit: bool = False,
) -> dict[str, Any]:
    """Collect deduplicated factual Pass 2 observations across root pi/, controllers/relay_*/pi, reviews & workspace."""
    from cli.observe_pass2 import snapshot as observe_snapshot
    from .history_export import _discover_pi_hops, _parse_session_hops

    run_p = Path(run_dir).resolve()
    snap = observe_snapshot(run_p)
    hops = _discover_pi_hops(run_p)
    parsed = _parse_session_hops(run_p, hops)

    run_id = run_p.name
    release_id = "unknown"
    ctrl_p = run_p / "CONTROLLER.json"
    if ctrl_p.is_file() and not ctrl_p.is_symlink():
        try:
            release_id = str(json.loads(ctrl_p.read_text(encoding="utf-8")).get("release_id") or "unknown")
        except Exception:
            release_id = "unknown"

    seen_calls: set[tuple[str, str, str]] = set()
    rewinds: list[dict[str, Any]] = []
    commits: list[dict[str, Any]] = []
    completed_calls = 0
    unobserved_calls = 0
    failed_python_calls = 0
    total_python_calls = 0
    res_hop = parsed["tool_results_by_hop_cid"]
    res_all = parsed["tool_results_by_cid"]

    for tc in parsed["call_records"]:
        key = (run_id, str(tc.get("session_file") or ""), str(tc.get("tool_call_id") or ""))
        if key in seen_calls:
            continue
        seen_calls.add(key)
        tname = str(tc.get("tool_name") or "")
        tr = res_hop.get((tc["hop"], tc["tool_call_id"])) or res_all.get(tc["tool_call_id"])
        if tr is not None:
            completed_calls += 1
        else:
            unobserved_calls += 1
        if tname == "python":
            total_python_calls += 1
            if tr is not None and tr.get("is_error"):
                failed_python_calls += 1
        elif tname == "rewind":
            args = tc.get("arguments_redacted") or {}
            rewinds.append({
                "hop": tc["hop"],
                "call_id": tc["tool_call_id"],
                "before_reference_time_s": args.get("before_reference_time_s"),
                "reason": str(args.get("reason") or "")[:300],
            })
        elif tname == "commit":
            args = tc.get("arguments_redacted") or {}
            commits.append({
                "hop": tc["hop"],
                "call_id": tc["tool_call_id"],
                "batch_ref": args.get("batch_ref"),
                "candidate_id": args.get("candidate_id"),
                "commit": args.get("commit", True),
            })

    review_findings: list[dict[str, Any]] = []
    has_blocking = False
    for v_item in snap.get("independent_verdicts") or ():
        rep = v_item.get("report") or {}
        st = str(rep.get("overall_status") or rep.get("verdict") or "UNKNOWN").upper()
        if st in ("NEEDS_REVISION", "BLOCK", "FAIL"):
            has_blocking = True
        review_findings.append({
            "rel_path": Path(str(v_item["path"])).relative_to(run_p).as_posix(),
            "status": st,
            "n_findings": len(rep.get("findings") or ()),
        })

    wm = snap.get("working_memory") or {}
    tl = snap.get("receipt_timeline") if isinstance(snap.get("receipt_timeline"), Mapping) else {}
    oc = snap.get("outcome_summary") if isinstance(snap.get("outcome_summary"), Mapping) else {}
    head_s = tl.get("current_head_progress_s") if tl.get("current_head_progress_s") is not None else wm.get("physics_qualified_progress_s")
    max_committed_s = (
        tl.get("max_committed_progress_s")
        if tl.get("max_committed_progress_s") is not None
        else wm.get("max_committed_progress_s", wm.get("max_historical_progress_s"))
    )
    had_rewind = bool(tl.get("had_rewind") or wm.get("had_rewind") or len(rewinds) > 0)
    commit_events = list(tl.get("commit_events") or ())
    rewind_events = list(tl.get("rewind_events") or ())
    blocking_windows_s = list(oc.get("blocking_windows_s") or ())
    blocking_findings = list(oc.get("blocking_findings") or ())
    finish_replay_status = oc.get("finish_replay_status") or "not_run"
    verifier_status = oc.get("independent_verifier_status") or ("NEEDS_REVISION" if has_blocking else "NOT_RUN")
    joint_pass = oc.get("joint_pass")
    solver_hypotheses = list(snap.get("solver_hypotheses") or ())
    gs_doc = snap.get("goal_state") if isinstance(snap.get("goal_state"), Mapping) else {}
    start_state_digest = wm.get("start_state_digest") or gs_doc.get("head_state_sha256") or gs_doc.get("start_state_digest")
    active_branch_id = wm.get("active_branch_id") or gs_doc.get("active_branch_id") or gs_doc.get("head_checkpoint_id")

    # Compact factual usage totals across root and relays (symlink-safe & deduplicated)
    def _as_finite_int(val: Any) -> int | None:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return int(val)
        return None

    usage_paths: list[Path] = []
    seen_usage_real: set[Path] = set()
    root_usage = run_p / "usage.jsonl"
    if root_usage.is_file() and not root_usage.is_symlink():
        rp_u = root_usage.resolve()
        seen_usage_real.add(rp_u)
        usage_paths.append(root_usage)
    ctrl_root = run_p / "controllers"
    if ctrl_root.is_dir() and not ctrl_root.is_symlink():
        for sub in sorted(ctrl_root.iterdir()):
            if sub.is_symlink() or not sub.is_dir():
                continue
            cand_u = sub / "usage.jsonl"
            if cand_u.is_file() and not cand_u.is_symlink():
                rp_u = cand_u.resolve()
                if rp_u not in seen_usage_real:
                    seen_usage_real.add(rp_u)
                    usage_paths.append(cand_u)

    total_usage_tokens = 0
    usage_rows_n = 0
    for up in usage_paths:
        for ln in up.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                ud = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(ud, Mapping):
                continue
            usage_rows_n += 1
            u_inner = ud.get("usage") if isinstance(ud.get("usage"), Mapping) else {}
            tok = (
                _as_finite_int(ud.get("totalTokens"))
                if _as_finite_int(ud.get("totalTokens")) is not None
                else _as_finite_int(ud.get("total_tokens"))
            )
            if tok is None:
                tok = (
                    _as_finite_int(u_inner.get("totalTokens"))
                    if _as_finite_int(u_inner.get("totalTokens")) is not None
                    else _as_finite_int(u_inner.get("total_tokens"))
                )
            if tok is None and u_inner:
                parts = [
                    v_int
                    for k in ("input", "output", "cacheRead", "cacheWrite")
                    if (v_int := _as_finite_int(u_inner.get(k))) is not None
                ]
                if parts:
                    tok = sum(parts)
            if tok is not None:
                total_usage_tokens += tok

    help_reqs = _extract_workspace_help_requests(run_p)

    obs_payload: dict[str, Any] = {
        "schema": "trajectory.research_observation.v1",
        "run_id": run_id,
        "release_id": release_id,
        "active_branch_id": active_branch_id,
        "start_state_digest": start_state_digest,
        "hops_count": len(hops),
        "unique_tool_calls": len(seen_calls),
        "completed_tool_calls": completed_calls,
        "unobserved_tool_calls": unobserved_calls,
        "python_calls": total_python_calls,
        "failed_python_calls": failed_python_calls,
        "commit_calls": len(commits),
        "accepted_commit_count": len(commit_events),
        "commit_events": commit_events[-12:],
        "rewind_count": max(len(rewinds), len(rewind_events)),
        "had_rewind": had_rewind,
        "rewind_events": rewind_events[-6:],
        "recent_rewinds": rewinds[-6:],
        "head_revision": wm.get("head_revision"),
        "head_reference_time_s": head_s,
        "current_head_progress_s": head_s,
        "max_committed_progress_s": max_committed_s,
        "max_historical_reference_time_s": max_committed_s,
        "delivery_status": wm.get("delivery_status"),
        "finish_replay_status": finish_replay_status,
        "independent_verifier_status": verifier_status,
        "joint_pass": joint_pass,
        "blocking_windows_s": blocking_windows_s,
        "blocking_findings": blocking_findings[:8],
        "solver_hypotheses": solver_hypotheses[-8:],
        "usage_summary": {"rows": usage_rows_n, "total_tokens": total_usage_tokens},
        "review_verdicts": review_findings,
        "has_blocking_review": has_blocking,
        "help_requests": help_reqs,
        "summary": (
            f"Run {run_id} (release={release_id}): current_head={head_s}s "
            f"(max_committed={max_committed_s}s, had_rewind={had_rewind}), "
            f"replay={finish_replay_status}, verifier={verifier_status}, joint_pass={joint_pass}, "
            f"python_calls={total_python_calls} (errors={failed_python_calls}), "
            f"blocking_windows={blocking_windows_s}, help_requests={len(help_reqs)}."
        ),
    }

    out: dict[str, Any] = {"observation": obs_payload, "emitted": None}
    if emit and lab_root is not None:
        root_l = Path(lab_root).resolve()
        # Fail-closed sealed guard: NEVER stage observations from lab private/ or eval/ or any sealed_cases clip (P1-3)!
        obs_allowed = True
        for forbidden_sub in (root_l / "private", root_l / "eval"):
            try:
                run_p.relative_to(forbidden_sub.resolve())
                obs_allowed = False
            except ValueError:
                pass
        bind_p = root_l / "private" / "PREFLIGHT_BINDING.json"
        if obs_allowed:
            if bind_p.is_symlink():
                obs_allowed = False
            elif bind_p.is_file():
                try:
                    bdoc = json.loads(bind_p.read_text(encoding="utf-8"))
                    if not isinstance(bdoc, Mapping):
                        obs_allowed = False
                    else:
                        sealed_map_raw = bdoc.get("sealed_cases") if isinstance(bdoc.get("sealed_cases"), Mapping) else {}
                        blind_val_map_raw = bdoc.get("blind_val_cases") if isinstance(bdoc.get("blind_val_cases"), Mapping) else {}
                        sealed_map = {**sealed_map_raw, **blind_val_map_raw}
                        dev_map = bdoc.get("dev_cases") if isinstance(bdoc.get("dev_cases"), Mapping) else {}
                        sealed_clips: set[str] = set()
                        sealed_seqs: set[str] = set()
                        sealed_anns: set[str] = set()
                        sealed_fams: set[str] = set()
                        sealed_src_paths: set[str] = set()
                        sealed_start_shas: set[str] = set()
                        sealed_cfg_paths: set[str] = set()
                        dev_start_shas: set[str] = set()
                        dev_cfg_paths: set[str] = set()
                        from pass1.clip_preflight import extract_clip_source_provenance

                        def _norm_cfg(val: Any) -> str:
                            s = str(val or "").strip()
                            if not s:
                                return ""
                            p_cfg = Path(s)
                            return str(p_cfg.resolve()) if p_cfg.exists() else os.path.normpath(s)

                        def _read_case_start_sha(handle: Mapping[str, Any]) -> str:
                            raw_s = str(handle.get("start_state_sha256") or "").strip().lower()
                            if raw_s:
                                return raw_s
                            pub_j = handle.get("public_case_json")
                            if pub_j:
                                pub_p = Path(str(pub_j))
                                if pub_p.is_file() and not pub_p.is_symlink():
                                    try:
                                        pub_d = json.loads(pub_p.read_text(encoding="utf-8"))
                                        if isinstance(pub_d, Mapping):
                                            return str(pub_d.get("start_state_sha256") or "").strip().lower()
                                    except Exception:
                                        return ""
                            return ""

                        for h in dev_map.values():
                            if not isinstance(h, Mapping):
                                continue
                            d_sha = _read_case_start_sha(h)
                            if d_sha:
                                dev_start_shas.add(d_sha)
                            d_cfg = _norm_cfg(h.get("config_path"))
                            if d_cfg:
                                dev_cfg_paths.add(d_cfg)

                        for h in sealed_map.values():
                            if not isinstance(h, Mapping):
                                continue
                            if h.get("clip_path"):
                                cp_res = str(Path(str(h["clip_path"])).resolve())
                                sealed_clips.add(cp_res)
                                sprov = extract_clip_source_provenance(cp_res)
                                if sprov.get("source_sequence_key"):
                                    sealed_seqs.add(str(sprov["source_sequence_key"]))
                                if sprov.get("source_annotation_sha256"):
                                    sealed_anns.add(str(sprov["source_annotation_sha256"]).lower())
                                if sprov.get("source_path_norm"):
                                    sealed_src_paths.add(str(sprov["source_path_norm"]))
                            if h.get("source_sequence_key"):
                                sealed_seqs.add(str(h["source_sequence_key"]))
                            if h.get("source_annotation_sha256"):
                                sealed_anns.add(str(h["source_annotation_sha256"]).lower())
                            if h.get("source_video_family_id"):
                                sealed_fams.add(str(h["source_video_family_id"]))
                            s_sha = _read_case_start_sha(h)
                            if s_sha:
                                sealed_start_shas.add(s_sha)
                            s_cfg = _norm_cfg(h.get("config_path"))
                            if s_cfg:
                                sealed_cfg_paths.add(s_cfg)

                        has_sealed = bool(sealed_map)
                        run_start_sha = str(obs_payload.get("start_state_digest") or "").strip().lower()
                        if run_start_sha and run_start_sha in sealed_start_shas:
                            obs_allowed = False

                        prof_p = run_p / "PROFILE.json"
                        if not obs_allowed:
                            pass
                        elif prof_p.is_symlink():
                            obs_allowed = False
                        elif prof_p.is_file():
                            pdoc = json.loads(prof_p.read_text(encoding="utf-8"))
                            if not isinstance(pdoc, Mapping):
                                obs_allowed = False
                            else:
                                rep_doc = pdoc.get("repair") if isinstance(pdoc.get("repair"), Mapping) else {}
                                rc = (
                                    rep_doc.get("clip_path")
                                    or rep_doc.get("clip_dir")
                                    or pdoc.get("clip_path")
                                    or pdoc.get("clip_dir")
                                )
                                r_cfg = _norm_cfg(rep_doc.get("source_config") or pdoc.get("config_path"))
                                rfam = str(
                                    rep_doc.get("source_video_family_id")
                                    or pdoc.get("source_video_family_id")
                                    or ""
                                ).strip()
                                if rfam and rfam in sealed_fams:
                                    obs_allowed = False
                                elif r_cfg and r_cfg in sealed_cfg_paths:
                                    obs_allowed = False
                                elif rc:
                                    rc_res = str(Path(str(rc)).resolve())
                                    if rc_res in sealed_clips:
                                        obs_allowed = False
                                    else:
                                        rprov = extract_clip_source_provenance(rc_res)
                                        if rprov.get("clip_json_is_symlink") or rprov.get("clip_json_error"):
                                            obs_allowed = False
                                        elif rprov.get("source_sequence_key") and str(rprov["source_sequence_key"]) in sealed_seqs:
                                            obs_allowed = False
                                        elif (
                                            rprov.get("source_annotation_sha256")
                                            and str(rprov["source_annotation_sha256"]).lower() in sealed_anns
                                        ):
                                            obs_allowed = False
                                        elif rprov.get("source_path_norm") and str(rprov["source_path_norm"]) in sealed_src_paths:
                                            obs_allowed = False
                                elif has_sealed:
                                    # Real Pass-2 PROFILE.json without clip_path/clip_dir: allow ONLY on verified authorized dev binding!
                                    matched_dev = bool(
                                        (run_start_sha and run_start_sha in dev_start_shas)
                                        or (r_cfg and r_cfg in dev_cfg_paths)
                                    )
                                    if not matched_dev:
                                        obs_allowed = False
                        elif has_sealed:
                            # Sealed holdout exists -> fail-closed when PROFILE.json is missing!
                            obs_allowed = False
                except Exception:
                    obs_allowed = False
        if not obs_allowed:
            raise PermissionError(f"Refusing to emit/stage observation from protected or sealed run_dir: {run_p}")

        obs_core_digest = _canonical_sha256(obs_payload)
        safe_rid = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("._-")[:48] or "run"
        obs_slug = f"obs_{safe_rid}_{obs_core_digest[:10]}"
        # Stage strictly inside researcher-only public/research_feedback/ (NEVER mounted into solve / pilot Arm A!)
        obs_hist_dir = assert_path_within(root_l, Path("public") / "research_feedback" / "observations" / obs_slug)
        obs_hist_dir.mkdir(parents=True, exist_ok=True)
        obs_json_p = obs_hist_dir / "OBSERVATION.json"
        obs_md_p = obs_hist_dir / "OBSERVATION.md"
        obs_rel_md = f"feedback/observations/{obs_slug}/OBSERVATION.md"
        obs_rel_json = f"feedback/observations/{obs_slug}/OBSERVATION.json"

        from ._turn_traces import write_pass2_turn_traces

        turn_trace_meta = write_pass2_turn_traces(
            run_p,
            obs_hist_dir,
            run_id=run_id,
        )
        obs_rel_turn_log_md = f"feedback/observations/{obs_slug}/{turn_trace_meta['turn_log_md']}"
        obs_rel_turn_trace_jsonl = f"feedback/observations/{obs_slug}/{turn_trace_meta['turn_trace_jsonl']}"

        md_obs = [
            f"# Pass 2 Production Observation (`{run_id}`)",
            "",
            f"- **Release**: `{release_id}` | **Hops**: `{len(hops)}` | **Tokens**: `{total_usage_tokens}`",
            f"- **Progress**: `current_head={head_s}s`, `max_committed={max_committed_s}s`, `had_rewind={had_rewind}`",
            f"- **Outcome**: `finish_replay={finish_replay_status}`, `verifier={verifier_status}`, `joint_pass={joint_pass}`",
            f"- **Blocking Windows (s)**: `{blocking_windows_s}`",
            f"- **Python Calls**: `{total_python_calls}` (errors=`{failed_python_calls}`, completed=`{completed_calls}`)",
            f"- **Turn-by-Turn Workbench Trace**: `extracted_turns={turn_trace_meta['n_turns']}` (`python={turn_trace_meta['python_turns']}`, `errors={turn_trace_meta['error_turn_count']}`, `first_eval_turn={turn_trace_meta['first_eval_turn']}`, `first_commit_turn={turn_trace_meta['first_commit_turn']}`)",
            f"  - Read full turn log on demand: `{obs_rel_turn_log_md}` (`files.read_lines` / `files.search`) or structured JSONL `{obs_rel_turn_trace_jsonl}`",
            "",
        ]
        if commit_events:
            md_obs.append("## Accepted Commit Timeline")
            for ce in commit_events[-12:]:
                md_obs.append(
                    f"- rev `{ce.get('head_revision')}` -> `{ce.get('reference_time_s')}s` "
                    f"(range=`{ce.get('reference_time_range')}`, cand=`{ce.get('candidate_id')}`, batch=`{ce.get('batch_ref')}`)"
                )
            md_obs.append("")
        if rewind_events:
            md_obs.append("## Accepted Rewinds")
            for rw in rewind_events[-6:]:
                md_obs.append(
                    f"- rev `{rw.get('from_head_revision')} -> {rw.get('to_head_revision')}` "
                    f"(new_head=`{rw.get('new_head_reference_time_s')}s`, before=`{rw.get('before_reference_time_s')}s`): {rw.get('reason')}"
                )
            md_obs.append("")
        if blocking_findings:
            md_obs.append("## Blocking Verifier Findings")
            for bf in blocking_findings[:8]:
                md_obs.append(f"- `{bf.get('time_range_s')}` [{bf.get('rel_path')}]: {bf.get('objective_discrepancy')}")
            md_obs.append("")
        if solver_hypotheses:
            md_obs.append("## Recorded Solver Hypotheses")
            for h in solver_hypotheses[-8:]:
                md_obs.append(
                    f"- [{h.get('status')}] `{h.get('hypothesis_id')}` ({h.get('goal_id')}): {h.get('claim')} "
                    + (f"| falsified: {h.get('falsification_reason')}" if h.get("falsification_reason") else "")
                )
            md_obs.append("")
        if help_reqs:
            md_obs.append("## Help Requests")
            for hr in help_reqs:
                md_obs.append(f"- `{hr.get('key')}`: {hr.get('summary') or hr.get('reason')}")
            md_obs.append("")

        obs_payload["sandbox_observation_md"] = obs_rel_md
        obs_payload["sandbox_observation_json"] = obs_rel_json
        obs_payload["sandbox_turn_log_md"] = obs_rel_turn_log_md
        obs_payload["sandbox_turn_trace_jsonl"] = obs_rel_turn_trace_jsonl
        obs_payload["turn_trace_summary"] = turn_trace_meta
        _write_json_atomic(obs_json_p, obs_payload)
        _write_text_atomic(obs_md_p, "\n".join(md_obs) + "\n")
        _write_json_atomic(
            obs_hist_dir / "HISTORY_INDEX.json",
            {
                "schema": "trajectory.research_history_index.v1",
                "kind": "pass2_observation",
                "run_id": run_id,
                "source_family_id": f"obs:{run_id}",
                "observation_md": "OBSERVATION.md",
                "observation_json": "OBSERVATION.json",
                "turn_log_md": turn_trace_meta["turn_log_md"],
                "turn_trace_jsonl": turn_trace_meta["turn_trace_jsonl"],
            },
        )
        out["sandbox_observation_md"] = obs_rel_md
        out["sandbox_observation_json"] = obs_rel_json
        out["sandbox_turn_log_md"] = obs_rel_turn_log_md
        out["sandbox_turn_trace_jsonl"] = obs_rel_turn_trace_jsonl

        idem = _canonical_sha256({"kind": "observation", "run_id": run_id, "payload_digest": obs_core_digest})
        out["emitted"] = emit_loop_event(
            root_l,
            kind="observation",
            source_ref=f"run:{run_id}",
            payload=obs_payload,
            idempotency_key=idem,
        )
    return out


def _ast_public_def_digests(py_file: Path) -> dict[str, str]:
    """Map public function/method names to canonical AST body hashes so body-only W1 edits are detected (P2-2)."""
    if not py_file.is_file() or py_file.is_symlink():
        return {}
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return {}
    out: dict[str, str] = {}

    def _visit_block(nodes: Sequence[ast.stmt]) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    out[node.name] = hashlib.sha256(ast.dump(node, include_attributes=False).encode("utf-8")).hexdigest()
            elif isinstance(node, ast.ClassDef):
                _visit_block(node.body)

    _visit_block(tree.body)
    return out


def _extract_wb_symbols_from_trees_or_patch(
    *,
    w0_dir: str | Path | None = None,
    w1_dir: str | Path | None = None,
    patch_path: str | Path | None = None,
) -> list[str]:
    syms: set[str] = set()
    if w0_dir and w1_dir:
        p0 = Path(w0_dir) / "workbench"
        p1 = Path(w1_dir) / "workbench"
        if p0.is_dir() and p1.is_dir():
            for py1 in sorted(p1.rglob("*.py")):
                if "__pycache__" in py1.parts or py1.is_symlink() or not py1.is_file():
                    continue
                rel = py1.relative_to(p1)
                d1 = _ast_public_def_digests(py1)
                d0 = _ast_public_def_digests(p0 / rel)
                for name, h1 in d1.items():
                    if d0.get(name) != h1:
                        syms.add(name)
    if patch_path:
        pp = Path(patch_path)
        if pp.is_file() and not pp.is_symlink():
            try:
                for ln in pp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ln.startswith("+") and not ln.startswith("+++"):
                        m = re.match(r"^\+\s*(?:async\s+)?def\s+([A-Za-z][A-Za-z0-9_]*)\s*\(", ln)
                        if m and not m.group(1).startswith("_"):
                            syms.add(m.group(1))
                    elif ln.startswith("@@"):
                        mh = re.search(r"@@\s+(?:async\s+)?def\s+([A-Za-z][A-Za-z0-9_]*)\b", ln)
                        if mh and not mh.group(1).startswith("_"):
                            syms.add(mh.group(1))
            except OSError:
                pass
    return sorted(syms)


def _extract_wb_symbols_from_patch(patch_path: str | Path | None) -> list[str]:
    return _extract_wb_symbols_from_trees_or_patch(patch_path=patch_path)


def _norm_desk_rel(path_str: str) -> str:
    s = str(path_str or "").strip().lstrip("/")
    if s.startswith("desk/"):
        return s[len("desk/"):]
    return s


def _aggregate_session_usage_trace(
    transcript_path: str | Path | None,
    *,
    trials_jsonl_path: str | Path | None = None,
    session_id_filter: str | None = None,
    delivered_a1_files: Sequence[str] = (),
    delivered_wb_files: Sequence[str] = (),
    delivered_wb_symbols: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract observable Solver usage stages from TRANSCRIPT.jsonl or TRIALS.jsonl (reporting 'unknown' when absent)."""
    has_visible = bool(delivered_a1_files or delivered_wb_files or delivered_wb_symbols)
    desk_listed = False
    desk_read: set[str] = set()
    desk_imported: set[str] = set()
    wb_imported: set[str] = set()
    kin_called: set[str] = set()
    ext_called: set[str] = set()
    ext_listed = False
    skills_listed = False
    skills_read: set[str] = set()
    skills_read_counts: dict[str, int] = {}
    cands_eval = 0
    submitted = False
    saw_trace = False
    turn_idx = 0
    first_eval_turn: int | None = None
    help_queries: list[str] = []
    help_query_count = 0
    string_clues: set[str] = set()

    a1_norm_set = {_norm_desk_rel(f) for f in delivered_a1_files if str(f).strip()}
    a1_stems = {Path(f).stem for f in a1_norm_set if f.endswith(".py")}
    a1_skill_ids = {
        Path(f).stem
        for f in a1_norm_set
        if f.startswith("skills/") and f.count("/") == 1 and f.endswith(".md")
    }
    a1_names = {Path(f).name for f in a1_norm_set}
    wb_syms_set = set(str(s) for s in delivered_wb_symbols if str(s).strip())
    clue_tokens = (*a1_names, *a1_stems, *a1_skill_ids, *wb_syms_set)

    def _consume_usage_trace(ut: Mapping[str, Any], code_txt: str | None = None) -> None:
        nonlocal desk_listed, ext_listed, skills_listed, cands_eval, submitted, saw_trace, turn_idx, first_eval_turn, help_query_count
        saw_trace = True
        turn_idx += 1
        if ut.get("desk_files_listed"):
            desk_listed = True
        if ut.get("ext_listed"):
            ext_listed = True
        if ut.get("skills_listed"):
            skills_listed = True
        for x in (ut.get("skills_read") or ()):
            skills_read.add(str(x))
        raw_sk_c = ut.get("skills_read_counts")
        if isinstance(raw_sk_c, Mapping):
            for sk_k, sk_v in raw_sk_c.items():
                sk_s = str(sk_k)
                skills_read_counts[sk_s] = skills_read_counts.get(sk_s, 0) + int(sk_v or 0)
                if int(sk_v or 0) > 0:
                    skills_read.add(sk_s)
        for x in (ut.get("desk_files_read") or ()):
            desk_read.add(str(x))
        for x in (ut.get("desk_modules_imported") or ()):
            desk_imported.add(str(x))
        for x in (ut.get("workbench_submodules_imported") or ()):
            wb_imported.add(str(x))
        for x in (ut.get("kin_methods_called") or ()):
            kin_called.add(str(x))
        for x in (ut.get("ext_methods_called") or ()):
            ext_called.add(str(x))
        raw_hq = list(ut.get("help_queries") or ())
        for q in raw_hq:
            help_queries.append(str(q)[:64])
        raw_hqc = ut.get("help_query_count")
        turn_hqc = int(raw_hqc) if isinstance(raw_hqc, int) and not isinstance(raw_hqc, bool) and raw_hqc >= 0 else len(raw_hq)
        help_query_count += max(turn_hqc, len(raw_hq))
        turn_cands = int(ut.get("candidates_evaluated") or 0)
        if turn_cands > 0 and first_eval_turn is None:
            first_eval_turn = turn_idx
        cands_eval += turn_cands
        if ut.get("candidate_submitted"):
            submitted = True
        if isinstance(code_txt, str) and code_txt:
            for tok in clue_tokens:
                if tok and tok in code_txt:
                    string_clues.add(tok)

    if transcript_path and Path(transcript_path).is_file():
        for ln in Path(transcript_path).read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            ut = row.get("usage_trace")
            code_txt = row.get("code") if isinstance(row.get("code"), str) else None
            if isinstance(ut, Mapping):
                _consume_usage_trace(ut, code_txt=code_txt)
            else:
                if row.get("role") == "python_result":
                    turn_idx += 1
                if code_txt and row.get("role") in ("assistant", "python_result"):
                    for tok in clue_tokens:
                        if tok and tok in code_txt:
                            string_clues.add(tok)

    # Remote SSH / missing transcript fallback: read authoritative TRIALS.jsonl directly!
    if not saw_trace and trials_jsonl_path and Path(trials_jsonl_path).is_file() and session_id_filter:
        turn_idx = 0
        for ln in Path(trials_jsonl_path).read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if str(row.get("session_id") or "") != str(session_id_filter):
                continue
            res_obj = row.get("result") if isinstance(row.get("result"), Mapping) else {}
            ut = res_obj.get("usage_trace")
            code_txt = None
            art_dir = row.get("artifacts_dir")
            if isinstance(art_dir, str) and Path(art_dir).is_dir():
                cf = Path(art_dir) / "CODE.py"
                if cf.is_file() and not cf.is_symlink():
                    try:
                        code_txt = cf.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        code_txt = None
            if isinstance(ut, Mapping):
                _consume_usage_trace(ut, code_txt=code_txt)
            else:
                turn_idx += 1

    if not saw_trace:
        return {
            "observable": False,
            "visible": has_visible,
            "read": "unknown",
            "imported_or_called": "unknown",
            "candidate_generated": "unknown",
            "candidate_submitted": "unknown",
            "desk_files_read": [],
            "desk_modules_imported": [],
            "workbench_submodules_imported": [],
            "kin_methods_called": [],
            "first_eval_turn": None,
            "help_query_count": 0,
            "help_queries_called": [],
            "code_string_clues": sorted(string_clues),
        }

    # Strict exact path match on delivered A1 files (never match self-written desk files or suffix collisions!)
    ext_called_mods = {s.split(".", 1)[0] for s in ext_called if "." in s}
    read_delivered = bool(
        (any(_norm_desk_rel(r) in a1_norm_set for r in desk_read) if a1_norm_set else False)
        or (ext_listed and bool(a1_stems))
        or bool(a1_stems & ext_called_mods)
        or (skills_listed and bool(a1_skill_ids))
        or bool(a1_skill_ids & skills_read)
    )
    called_delivered = bool(
        (a1_stems & desk_imported)
        or (a1_stems & ext_called_mods)
        or (a1_skill_ids & skills_read)
        or (wb_syms_set & kin_called)
        or any(m.startswith("workbench._research_") for m in wb_imported)
    )
    return {
        "observable": True,
        "visible": has_visible,
        "desk_files_listed": bool(desk_listed),
        "ext_listed": bool(ext_listed),
        "ext_methods_called": sorted(ext_called),
        "skills_listed": bool(skills_listed),
        "skills_read": sorted(skills_read),
        "skills_read_counts": dict(sorted(skills_read_counts.items())),
        "read": bool(read_delivered),
        "imported_or_called": bool(called_delivered),
        "candidate_generated": bool(cands_eval > 0),
        "candidate_submitted": bool(submitted),
        "desk_files_read": sorted(desk_read),
        "desk_modules_imported": sorted(desk_imported),
        "workbench_submodules_imported": sorted(wb_imported),
        "kin_methods_called": sorted(kin_called),
        "candidates_evaluated": int(cands_eval),
        "first_eval_turn": first_eval_turn,
        "help_query_count": int(help_query_count),
        "help_queries_called": sorted(set(help_queries)),
        "code_string_clues": sorted(string_clues),
    }


def _collect_trial_session_errors(
    trials_jsonl_path: Path,
    session_id_filter: str,
) -> dict[str, Any]:
    """Collect factual per-session Python error count & sanitized error samples from ``TRIALS.jsonl``."""
    if not trials_jsonl_path.is_file() or trials_jsonl_path.is_symlink() or not session_id_filter:
        return {"turn_count": 0, "error_count": 0, "error_samples": []}
    turn_count = 0
    error_count = 0
    samples: list[str] = []
    for ln in trials_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if str(row.get("session_id") or "") != str(session_id_filter):
            continue
        turn_count += 1
        res_obj = row.get("result") if isinstance(row.get("result"), Mapping) else {}
        st = str(res_obj.get("status") or "")
        if st != "ok":
            error_count += 1
            err_txt = str(res_obj.get("error") or st or "error").strip()
            last_line = err_txt.splitlines()[-1] if err_txt else st
            if len(samples) < 4:
                samples.append(last_line[:240])
    return {"turn_count": turn_count, "error_count": error_count, "error_samples": samples}


_ALLOWED_DEV_FEEDBACK_SCOPES: frozenset[str] = frozenset({
    "same_clip_handoff_check",
    "dev_handoff",
})


def _is_dev_only_feedback_allowed(
    root: Path,
    scope: str,
    case_ids: Sequence[str],
    pair_report: Mapping[str, Any],
) -> bool:
    """Fail-closed check: return True STRICTLY when every case is an authorized dev case under a dev scope (NEVER sealed)."""
    norm_scope = str(scope or "").strip().lower()
    if norm_scope not in _ALLOWED_DEV_FEEDBACK_SCOPES:
        return False
    if pair_report.get("is_dev_eval") is False:
        return False
    if not case_ids:
        return False
    bind_p = root / "private" / "PREFLIGHT_BINDING.json"
    if not bind_p.is_file() or bind_p.is_symlink():
        return False
    try:
        bind_doc = json.loads(bind_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(bind_doc, Mapping):
        return False
    dev_set = set((bind_doc.get("dev_cases") or {}).keys())
    sealed_set = set((bind_doc.get("sealed_cases") or {}).keys())
    if not dev_set:
        return False
    for cid in case_ids:
        if not cid or cid in sealed_set or cid not in dev_set:
            return False
    return True


def _infer_factual_unused_reason(
    b_use: Mapping[str, Any],
    b_errs: Mapping[str, Any],
    *,
    a1_files: Sequence[str],
    wb_symbols: Sequence[str],
    b_physics: Any,
) -> str:
    """Return a strictly evidence-backed reason when Arm B did not invoke deliverables, or ``'unknown'``."""
    if b_use.get("observable") is not True:
        return "unobservable_usage_trace"
    if b_use.get("imported_or_called") is True:
        return "called"
    if b_use.get("read") is False:
        return "delivered_material_not_read"
    tokens = [Path(str(f)).stem for f in a1_files] + [str(s) for s in wb_symbols]
    for samp in b_errs.get("error_samples") or ():
        if any(tok and tok in samp for tok in tokens):
            return f"error_referencing_deliverable: {samp[:160]}"
    if b_use.get("read") is True and b_physics is False:
        return "read_but_not_called_before_physics_failure(reason_unknown)"
    return "unknown"


def build_handoff_feedback(
    *,
    lab_root: str | Path,
    eval_dir: str | Path,
    eval_id: str,
    snapshot_id: str,
    scope: str,
    pair_report: Mapping[str, Any],
    snapshot_meta: Mapping[str, Any],
    session_transcripts: Mapping[str, str | Path] | None = None,
    pair_key: str | None = None,
    offline: bool = False,
    emit: bool = True,
) -> dict[str, Any]:
    """Compile anonymized, observable Solver handoff feedback from an isolated ``eval-snapshot`` run."""
    root = Path(lab_root).resolve()
    eval_p = _assert_dir_confined(root, eval_dir, "eval_dir")
    eval_p.mkdir(parents=True, exist_ok=True)

    a1_files = list(snapshot_meta.get("a1_files") or ())
    has_w1_diff = bool(snapshot_meta.get("has_w1_diff"))
    wb_files = list(snapshot_meta.get("delivered_workbench_files") or ()) if has_w1_diff else []
    # P1-5: NEVER parse unselected WORKBENCH.patch when has_w1_diff is False!
    wb_symbols: list[str] = []
    if has_w1_diff:
        fdir_raw = snapshot_meta.get("freeze_dir")
        patch_p = snapshot_meta.get("patch_path") or (Path(str(fdir_raw)) / "WORKBENCH.patch" if fdir_raw else None)
        w1_dir = Path(str(fdir_raw)) / "frozen_W1" if fdir_raw else None
        w0_dir = root / "w0_base"
        wb_symbols = _extract_wb_symbols_from_trees_or_patch(w0_dir=w0_dir, w1_dir=w1_dir, patch_path=patch_p)
    trials_p = eval_p / "TRIALS.jsonl"
    eval_summary_p = eval_p / "EVAL_SNAPSHOT_SUMMARY.json"
    session_costs: Mapping[str, Any] = {}
    summary_pair_key: str | None = None
    if eval_summary_p.is_file() and not eval_summary_p.is_symlink():
        try:
            es_doc = json.loads(eval_summary_p.read_text(encoding="utf-8"))
            if isinstance(es_doc, Mapping):
                if isinstance(es_doc.get("session_costs"), Mapping):
                    session_costs = es_doc["session_costs"]
                if isinstance(es_doc.get("pair_key"), str) and es_doc.get("pair_key").strip():
                    summary_pair_key = es_doc["pair_key"].strip()
        except Exception:
            session_costs = {}

    per_case_by_cell: dict[str, Mapping[str, Any]] = {}
    per_case_by_seed: dict[tuple[str, str, int | None], Mapping[str, Any]] = {}
    per_case_raw: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in pair_report.get("per_case") or ():
        if isinstance(row, Mapping):
            grp_u = str(row.get("group") or "").upper()
            cid_u = str(row.get("case_id") or "")
            seed_u = int(row["seed"]) if row.get("seed") is not None else None
            cell_u = str(row.get("cell_id") or "")
            if cell_u:
                per_case_by_cell[cell_u] = row
            per_case_by_seed[(grp_u, cid_u, seed_u)] = row
            per_case_raw[(grp_u, cid_u)] = row

    cases = list(pair_report.get("paired_cases") or pair_report.get("cases") or ())
    case_ids = sorted({str(c.get("case_id") or "") for c in cases if c.get("case_id")})
    case_id_counts: dict[str, int] = {}
    for c in cases:
        cid_k = str(c.get("case_id") or "")
        case_id_counts[cid_k] = case_id_counts.get(cid_k, 0) + 1

    transcripts = session_transcripts or {}
    per_case_usage: list[dict[str, Any]] = []
    per_case_briefs: list[dict[str, Any]] = []
    obs_b_reads: list[bool] = []
    obs_b_calls: list[bool] = []
    any_benefited = False

    for c in cases:
        cid = str(c.get("case_id") or "")
        seed_val = int(c["seed"]) if c.get("seed") is not None else None
        outcome = str(c.get("outcome") or "unknown")
        if outcome == "skipped_early_stop":
            # Keep skipped case_ids inside `case_ids` leak blacklist, while omitting skipped cells
            # from evaluated usage/cost/error denominators (strict blind_val_loop early-stop invariant).
            per_case_usage.append({
                "case_id": cid,
                "seed": seed_val,
                "A_cell_id": None,
                "B_cell_id": None,
                "A_session_id": None,
                "B_session_id": None,
                "outcome": "skipped_early_stop",
                "reference_window_s": None,
                "A_physics": None,
                "B_physics": None,
                "A_visual": "SKIPPED",
                "B_visual": "SKIPPED",
                "A_visual_reason": None,
                "B_visual_reason": None,
                "A_first_failure": None,
                "B_first_failure": None,
                "A_max_valid_time_s": None,
                "B_max_valid_time_s": None,
                "max_valid_delta_s": None,
                "A_errors": {"error_count": 0, "samples": []},
                "B_errors": {"error_count": 0, "samples": []},
                "A_cost": {},
                "B_cost": {},
                "B_unused_or_call_reason": "skipped_early_stop",
                "B_usage": {"observable": False, "read": None, "imported_or_called": None, "benefited": False},
                "B_ext_adoption": {"observable": False},
                "A_usage": {"observable": False},
            })
            continue
        a_attempt = int(c.get("A_attempt") or 1)
        b_attempt = int(c.get("B_attempt") or 1)
        a_cell_id = str(c.get("A_cell_id") or canonical_cell_id("A", cid, seed=seed_val, attempt=a_attempt))
        b_cell_id = str(c.get("B_cell_id") or canonical_cell_id("B", cid, seed=seed_val, attempt=b_attempt))
        unique_cid = case_id_counts.get(cid, 0) == 1
        ra = (
            per_case_by_cell.get(a_cell_id)
            or per_case_by_seed.get(("A", cid, seed_val))
            or (per_case_raw.get(("A", cid), {}) if unique_cid else {})
        )
        rb = (
            per_case_by_cell.get(b_cell_id)
            or per_case_by_seed.get(("B", cid, seed_val))
            or (per_case_raw.get(("B", cid), {}) if unique_cid else {})
        )
        a_cost, err_a = resolve_session_cost_for_cell(
            session_costs,
            group="A",
            case_id=cid,
            seed=seed_val,
            attempt=a_attempt,
            cell_id=a_cell_id,
            allow_legacy_unseeded=unique_cid,
        )
        b_cost, err_b = resolve_session_cost_for_cell(
            session_costs,
            group="B",
            case_id=cid,
            seed=seed_val,
            attempt=b_attempt,
            cell_id=b_cell_id,
            allow_legacy_unseeded=unique_cid,
        )
        if err_a:
            raise ValueError(f"build_handoff_feedback session_costs integrity error: {err_a}")
        if err_b:
            raise ValueError(f"build_handoff_feedback session_costs integrity error: {err_b}")
        a_sid = str(ra.get("session_id") or a_cost.get("session_id") or f"eval_{eval_id}_A_{cid}")
        b_sid = str(rb.get("session_id") or b_cost.get("session_id") or f"eval_{eval_id}_B_{cid}")
        b_tx = transcripts.get(b_cell_id) or (transcripts.get(f"B:{cid}") if unique_cid else None)
        a_tx = transcripts.get(a_cell_id) or (transcripts.get(f"A:{cid}") if unique_cid else None)
        b_use = _aggregate_session_usage_trace(
            b_tx,
            trials_jsonl_path=trials_p,
            session_id_filter=b_sid,
            delivered_a1_files=a1_files,
            delivered_wb_files=wb_files,
            delivered_wb_symbols=wb_symbols,
        )
        a_use = _aggregate_session_usage_trace(
            a_tx,
            trials_jsonl_path=trials_p,
            session_id_filter=a_sid,
            delivered_a1_files=(),
            delivered_wb_files=(),
            delivered_wb_symbols=(),
        )
        a_errs = _collect_trial_session_errors(trials_p, a_sid)
        b_errs = _collect_trial_session_errors(trials_p, b_sid)
        b_ext_adopt = summarize_extension_adoption(
            trials_p,
            session_id_filter=b_sid,
            delivered_a1_files=a1_files,
        )

        outcome = str(c.get("outcome") or "unknown")
        benefited = bool(outcome == "only_B_passed")
        if b_use.get("observable") is True:
            obs_b_reads.append(bool(b_use.get("read") is True))
            obs_b_calls.append(bool(b_use.get("imported_or_called") is True))
        if benefited:
            any_benefited = True
        unused_reason = _infer_factual_unused_reason(
            b_use,
            b_errs,
            a1_files=a1_files,
            wb_symbols=wb_symbols,
            b_physics=c.get("B_physics"),
        )
        entry = {
            "case_id": cid,
            "seed": seed_val,
            "A_cell_id": a_cell_id,
            "B_cell_id": b_cell_id,
            "A_session_id": a_sid,
            "B_session_id": b_sid,
            "outcome": outcome,
            "reference_window_s": ra.get("reference_window_s") or rb.get("reference_window_s"),
            "A_physics": c.get("A_physics"),
            "B_physics": c.get("B_physics"),
            "A_visual": c.get("A_visual"),
            "B_visual": c.get("B_visual"),
            "A_visual_reason": ra.get("visual_reason"),
            "B_visual_reason": rb.get("visual_reason"),
            "A_first_failure": ra.get("first_failure"),
            "B_first_failure": rb.get("first_failure"),
            "A_max_valid_time_s": c.get("A_max_valid_time_s"),
            "B_max_valid_time_s": c.get("B_max_valid_time_s"),
            "max_valid_delta_s": c.get("max_valid_delta_s"),
            "A_errors": a_errs,
            "B_errors": b_errs,
            "A_cost": a_cost,
            "B_cost": b_cost,
            "B_unused_or_call_reason": unused_reason,
            "B_usage": {**b_use, "benefited": benefited},
            "B_ext_adoption": b_ext_adopt,
            "A_usage": a_use,
        }
        per_case_usage.append(entry)
        per_case_briefs.append({
            "case_id": cid,
            "seed": seed_val,
            "A_cell_id": a_cell_id,
            "B_cell_id": b_cell_id,
            "outcome": outcome,
            "A_max_valid_time_s": c.get("A_max_valid_time_s"),
            "B_max_valid_time_s": c.get("B_max_valid_time_s"),
            "B_read": b_use.get("read"),
            "B_called": b_use.get("imported_or_called"),
            "B_errors": b_errs["error_count"],
            "B_unused_or_call_reason": unused_reason,
        })

    from .blind_feedback import (
        build_blind_val_aggregate_feedback,
        is_blind_val_feedback_allowed,
        summarize_blind_feedback_for_event,
    )

    is_dev_scope = _is_dev_only_feedback_allowed(root, scope, case_ids, pair_report)
    is_blind_val_scope = is_blind_val_feedback_allowed(root, scope, case_ids, pair_report)
    pair_key = (
        str(pair_key).strip()
        if isinstance(pair_key, str) and pair_key.strip()
        else (
            summary_pair_key
            or _canonical_sha256({
                "snapshot_id": str(snapshot_id),
                "case_specs": sorted(
                    (str(c.get("case_id") or ""), int(c["seed"]) if c.get("seed") is not None else 0)
                    for c in cases
                    if c.get("case_id")
                ),
                "scope": str(scope),
                "w1_tree_sha256": str(snapshot_meta.get("w1_tree_sha256") or ""),
                "a1_tree_sha256": str(snapshot_meta.get("a1_tree_sha256") or ""),
            })
        )
    )
    transitions = pair_report.get("transitions") if isinstance(pair_report.get("transitions"), Mapping) else {}
    counts = {
        k: len(v) if isinstance(v, Sequence) else int(v or 0)
        for k, v in transitions.items()
    }
    raw_regs = pair_report.get("regressions")
    regressions_list = list(raw_regs) if isinstance(raw_regs, (list, tuple)) else []
    groups_doc = pair_report.get("groups") if isinstance(pair_report.get("groups"), Mapping) else {}

    # Preserve "unknown" when NO observable trace was collected (P1-5)
    any_b_read: bool | str = any(obs_b_reads) if obs_b_reads else "unknown"
    any_b_called: bool | str = any(obs_b_calls) if obs_b_calls else "unknown"
    obs_ext_cases = [cu["B_ext_adoption"] for cu in per_case_usage if isinstance(cu.get("B_ext_adoption"), Mapping) and cu["B_ext_adoption"].get("observable")]
    delivered_skills = sorted({
        Path(str(f)).stem
        for f in a1_files
        if str(f).startswith("skills/") and str(f).count("/") == 1 and str(f).endswith(".md")
    })
    skills_read_counts_agg: dict[str, int] = {}
    skills_read_set_agg: set[str] = set()
    skills_read_err_total = 0
    for x in obs_ext_cases:
        for sk in x.get("skills_read") or ():
            skills_read_set_agg.add(str(sk))
        for sk_k, sk_v in (x.get("skills_read_counts") or {}).items():
            sk_s = str(sk_k)
            cnt_i = int(sk_v or 0)
            skills_read_counts_agg[sk_s] = skills_read_counts_agg.get(sk_s, 0) + cnt_i
            if cnt_i > 0:
                skills_read_set_agg.add(sk_s)
        skills_read_err_total += int(x.get("skills_read_error_count") or 0)
    unused_delivered_skills = [s for s in delivered_skills if skills_read_counts_agg.get(s, 0) == 0 and s not in skills_read_set_agg]

    # Compute skill_retirement_candidates: (a) 0 reads across >= 2 consecutive waves, OR (b) read with zero pass/turn gain.
    prior_skill_waves: list[dict[str, Any]] = []
    for ev in read_loop_events(root):
        if str(ev.get("kind") or "") != "feedback":
            continue
        pl = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else {}
        if str(pl.get("eval_id") or "") == str(eval_id):
            continue
        ev_us = pl.get("usage_summary") if isinstance(pl.get("usage_summary"), Mapping) else {}
        ev_ea = ev_us.get("ext_adoption") if isinstance(ev_us.get("ext_adoption"), Mapping) else {}
        ev_deliv = ev_ea.get("delivered_skills")
        if isinstance(ev_deliv, list) and ev_deliv:
            prior_skill_waves.append({
                "delivered_skills": set(str(s) for s in ev_deliv),
                "skills_read_counts": dict(ev_ea.get("skills_read_counts") or {}),
            })

    def _cost_turns(c_doc: Any) -> float | None:
        if not isinstance(c_doc, Mapping):
            return None
        v = c_doc.get("turns_completed")
        if v is None:
            v = c_doc.get("model_calls")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
        return None

    skill_retirement_candidates: list[dict[str, Any]] = []
    for sid in delivered_skills:
        cur_reads = int(skills_read_counts_agg.get(sid, 0))
        if cur_reads == 0 and sid not in skills_read_set_agg:
            consec_zero = 1
            for pw in reversed(prior_skill_waves):
                if sid not in pw["delivered_skills"]:
                    break
                if int(pw["skills_read_counts"].get(sid, 0) or 0) == 0:
                    consec_zero += 1
                else:
                    break
            if consec_zero >= 2:
                skill_retirement_candidates.append({
                    "skill_id": sid,
                    "reason": "zero_reads_consecutive_waves",
                    "consecutive_zero_read_waves": consec_zero,
                })
        else:
            read_entries = [
                cu for cu in per_case_usage
                if str(cu.get("outcome") or "") != "skipped_early_stop"
                and sid in (
                    set((cu.get("B_ext_adoption") or {}).get("skills_read") or ())
                    | set((cu.get("B_usage") or {}).get("skills_read") or ())
                )
            ]
            if read_entries:
                any_gain = False
                for cu in read_entries:
                    if str(cu.get("outcome") or "") == "only_B_passed":
                        any_gain = True
                        break
                    ta = _cost_turns(cu.get("A_cost"))
                    tb = _cost_turns(cu.get("B_cost"))
                    if ta is not None and tb is not None and tb < ta:
                        any_gain = True
                        break
                if not any_gain:
                    skill_retirement_candidates.append({
                        "skill_id": sid,
                        "reason": "read_with_zero_pass_or_turn_gain",
                        "cases_read": len(read_entries),
                    })

    ext_adoption_summary = {
        "observable_cases": len(obs_ext_cases),
        "adoption_weight_in_promotion": 0.0,
        "any_ext_discovered": any(bool(x.get("ext_discovered")) for x in obs_ext_cases) if obs_ext_cases else "unknown",
        "total_ext_calls": sum(int(x.get("ext_total_calls") or 0) for x in obs_ext_cases),
        "total_ext_errors": sum(int(x.get("ext_call_error_count") or 0) for x in obs_ext_cases),
        "total_ext_candidates_produced": sum(int(x.get("ext_candidates_produced") or 0) for x in obs_ext_cases),
        "total_ext_candidates_evaluated": sum(int(x.get("ext_candidates_evaluated") or 0) for x in obs_ext_cases),
        "total_ext_candidates_submitted": sum(int(x.get("ext_candidates_submitted") or 0) for x in obs_ext_cases),
        "methods_called": sorted({m for x in obs_ext_cases for m in (x.get("ext_methods_called") or ())}),
        "delivered_skills": delivered_skills,
        "skills_read": sorted(skills_read_set_agg),
        "skills_read_counts": dict(sorted(skills_read_counts_agg.items())),
        "skills_total_reads": sum(skills_read_counts_agg.values()),
        "skills_read_error_count": skills_read_err_total,
        "unused_delivered_skills": unused_delivered_skills,
        "skill_retirement_candidates": skill_retirement_candidates,
    }

    fb_doc: dict[str, Any] = {
        "schema": "trajectory.research_handoff_feedback.v2",
        "eval_id": str(eval_id),
        "snapshot_id": str(snapshot_id),
        "scope": str(scope),
        "offline": bool(offline),
        "mechanism_only": bool(offline or pair_report.get("mechanism_only") or pair_report.get("is_mechanism_only")),
        "capability_gain_proven": False if is_dev_scope else bool(pair_report.get("capability_gain_proven")),
        "pair_key": pair_key,
        "verdict": str(pair_report.get("verdict") or "UNKNOWN"),
        "pairing_valid": bool(pair_report.get("pairing_valid")),
        "case_ids": case_ids,
        "delivered_a1_files": a1_files,
        "delivered_workbench_files": wb_files,
        "delivered_workbench_symbols": wb_symbols,
        "counts": counts,
        "regressions": regressions_list,
        "efficiency_comparison": pair_report.get("efficiency_comparison"),
        "usage_summary": {
            "observable_cases": len(obs_b_reads),
            "any_B_read": any_b_read,
            "any_B_imported_or_called": any_b_called,
            "any_B_benefited": any_benefited,
            "ext_adoption": ext_adoption_summary,
        },
        "cases": per_case_usage,
        "costs": {
            "groups": dict(groups_doc),
            "research_cost": dict(pair_report.get("research_cost") or {}),
        },
        "sandbox_feedback_md": None,
        "sandbox_feedback_json": None,
    }

    fb_json_p = eval_p / "SOLVER_HANDOFF_FEEDBACK.json"
    fb_md_p = eval_p / "SOLVER_HANDOFF_FEEDBACK.md"

    md_lines = [
        f"# Solver Handoff Feedback (`{eval_id}`)",
        "",
        f"- **Snapshot**: `{snapshot_id}` (`a1={a1_files}`, `wb={wb_files}`, `symbols={wb_symbols}`)",
        f"- **Scope**: `{scope}` (`offline={offline}`, `capability_gain_proven={fb_doc['capability_gain_proven']}`)",
        f"- **Verdict**: `{fb_doc['verdict']}` | **Counts**: `{json.dumps(fb_doc['counts'])}`",
        f"- **Observable B Usage**: `read={any_b_read}`, `imported_or_called={any_b_called}`, `benefited={any_benefited}`",
        f"- **Runtime `ctx.ext` Adoption (diagnostic only, promotion_weight=0.0)**: `discovered={ext_adoption_summary['any_ext_discovered']}`, `calls={ext_adoption_summary['total_ext_calls']}`, `errors={ext_adoption_summary['total_ext_errors']}`, `cands_produced/eval/sub={ext_adoption_summary['total_ext_candidates_produced']}/{ext_adoption_summary['total_ext_candidates_evaluated']}/{ext_adoption_summary['total_ext_candidates_submitted']}`, `methods={ext_adoption_summary['methods_called']}`",
        *(
            [
                f"- **Physical-Fingerprint Skills Adoption (diagnostic only, promotion_weight=0.0)**: `delivered={ext_adoption_summary['delivered_skills']}`, `read_counts={ext_adoption_summary['skills_read_counts']}`, `unused={ext_adoption_summary['unused_delivered_skills']}`, `retirement_candidates={ext_adoption_summary['skill_retirement_candidates']}`"
            ]
            if ext_adoption_summary.get("delivered_skills")
            else []
        ),
        "",
        "## Per-Case Observable Outcomes",
        "",
        "| Case | Outcome | A phys/vis | B phys/vis | A/B max_valid (s) | B read | B called | B errs | Reason |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cu in per_case_usage:
        bu = cu["B_usage"]
        md_lines.append(
            f"| `{cu['case_id']}` | `{cu['outcome']}` | `{cu['A_physics']}/{cu['A_visual']}` | "
            f"`{cu['B_physics']}/{cu['B_visual']}` | `{cu['A_max_valid_time_s']}` / `{cu['B_max_valid_time_s']}` | "
            f"`{bu.get('read')}` | `{bu.get('imported_or_called')}` | `{cu['B_errors']['error_count']}` | "
            f"`{cu['B_unused_or_call_reason']}` |"
        )
    md_lines.append("")
    md_lines.append("## Per-Case Diagnostics & Failure Details")
    for cu in per_case_usage:
        md_lines.extend([
            f"### Case `{cu['case_id']}` (`{cu['outcome']}`)",
            f"- Window (s): `{cu.get('reference_window_s')}`",
            f"- Arm A: `first_failure={cu.get('A_first_failure')}`, `visual={cu.get('A_visual')}` ({cu.get('A_visual_reason')}), `errors={cu['A_errors']}`, `cost={cu.get('A_cost')}`",
            f"- Arm B: `first_failure={cu.get('B_first_failure')}`, `visual={cu.get('B_visual')}` ({cu.get('B_visual_reason')}), `errors={cu['B_errors']}`, `cost={cu.get('B_cost')}`",
            f"- Arm A usage: `first_eval_turn={cu['A_usage'].get('first_eval_turn')}`, `help_queries={cu['A_usage'].get('help_query_count', 0)} ({cu['A_usage'].get('help_queries_called', [])})`, `kin_called={cu['A_usage'].get('kin_methods_called')}`, `cands={cu['A_usage'].get('candidates_evaluated')}`",
            f"- Arm B usage: `first_eval_turn={cu['B_usage'].get('first_eval_turn')}`, `help_queries={cu['B_usage'].get('help_query_count', 0)} ({cu['B_usage'].get('help_queries_called', [])})`, `desk_read={cu['B_usage'].get('desk_files_read')}`, `desk_imported={cu['B_usage'].get('desk_modules_imported')}`, `kin_called={cu['B_usage'].get('kin_methods_called')}`, `cands={cu['B_usage'].get('candidates_evaluated')}`, `submitted={cu['B_usage'].get('candidate_submitted')}`",
            f"- Arm B `ctx.ext` telemetry: `methods={cu['B_ext_adoption'].get('ext_methods_called')}`, `calls={cu['B_ext_adoption'].get('ext_total_calls')}`, `errors={cu['B_ext_adoption'].get('ext_call_error_count')}`, `cands={cu['B_ext_adoption'].get('ext_candidates_produced')}/{cu['B_ext_adoption'].get('ext_candidates_evaluated')}/{cu['B_ext_adoption'].get('ext_candidates_submitted')}`, `unused={cu['B_ext_adoption'].get('unused_delivered_modules')}`",
            f"- Observed unused/call reason: `{cu['B_unused_or_call_reason']}`",
            "",
        ])
    md_text = "\n".join(md_lines) + "\n"

    # Researcher sandbox staging under public/research_feedback/loop_feedback/<eval_slug>/:
    # - dev_handoff / same_clip_handoff_check: full per-case diagnostics + timelines
    # - blind_val_loop: STRICTLY aggregate, case-blind BLIND_FEEDBACK.{json,md} (ZERO case IDs, ZERO timelines!)
    # - unseen_video_transfer / sealed_formal: NEVER staged and NEVER emitted (P0-D isolation lock!)
    sandbox_fb_md: str | None = None
    sandbox_fb_json: str | None = None
    blind_agg_doc: dict[str, Any] | None = None
    if is_dev_scope:
        from ._turn_traces import write_dev_solver_turn_timelines

        eval_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", str(eval_id)).strip("._-")[:56] or "eval"
        eval_slug = f"{eval_prefix}_{_canonical_sha256(str(eval_id))[:8]}"
        pub_fb_dir = assert_path_within(root, Path("public") / "research_feedback" / "loop_feedback" / eval_slug)
        pub_fb_dir.mkdir(parents=True, exist_ok=True)
        sandbox_fb_md = f"feedback/loop_feedback/{eval_slug}/FEEDBACK.md"
        sandbox_fb_json = f"feedback/loop_feedback/{eval_slug}/FEEDBACK.json"
        fb_doc["sandbox_feedback_md"] = sandbox_fb_md
        fb_doc["sandbox_feedback_json"] = sandbox_fb_json

        timeline_res = write_dev_solver_turn_timelines(
            pub_fb_dir=pub_fb_dir,
            eval_slug=eval_slug,
            scope=str(scope),
            is_dev_scope=is_dev_scope,
            per_case_entries=per_case_usage,
            trials_jsonl_path=trials_p,
            transcripts_map=transcripts,
        )
        if timeline_res.get("exported"):
            fb_doc["advisory_phase_efficiency"] = timeline_res["advisory_phase_efficiency"]
            fb_doc["solver_turn_timelines"] = timeline_res["timeline_files"]
            adv_lines = [
                "## Advisory Phase-Efficiency & Cold-Start Turn Timelines (`promotion_weight=0.0`, dev-only)",
                "",
                "| Cell | Phys/Vis | Total T | Prep T | 1st Eval T | 1st PhysPass T | 1st Sub T | Err T | Show T | VChk | Timeline (read on demand) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            for pe in timeline_res["advisory_phase_efficiency"]:
                adv_lines.append(
                    f"| `{pe['cell_id']}` | `{pe.get('physics_qualified')}/{pe.get('visual_verdict')}` | "
                    f"`{pe['total_turns']}` | `{pe['prep_turns_before_first_eval']}` | `{pe['first_eval_turn']}` | "
                    f"`{pe['first_physics_pass_turn']}` | `{pe['first_submit_turn']}` | `{pe['error_turn_count']}` | "
                    f"`{len(pe['visual_show_turns'])}` | `{pe['solve_visual_checks_run']}` | "
                    f"`{pe.get('sandbox_timeline_md')}` |"
                )
            adv_lines.append("")
            md_text = md_text + "\n".join(adv_lines) + "\n"

        _write_json_atomic(pub_fb_dir / "FEEDBACK.json", fb_doc)
        _write_text_atomic(pub_fb_dir / "FEEDBACK.md", md_text)
        _write_json_atomic(
            pub_fb_dir / "HISTORY_INDEX.json",
            {
                "schema": "trajectory.research_history_index.v1",
                "kind": "dev_handoff_feedback",
                "eval_id": str(eval_id),
                "snapshot_id": str(snapshot_id),
                "source_family_id": f"feedback:{eval_id}",
                "feedback_md": "FEEDBACK.md",
                "feedback_json": "FEEDBACK.json",
                "has_turn_timelines": bool(timeline_res.get("exported")),
            },
        )
    elif is_blind_val_scope:
        eval_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", str(eval_id)).strip("._-")[:56] or "eval"
        eval_slug = f"{eval_prefix}_{_canonical_sha256(str(eval_id))[:8]}"
        pub_fb_dir = assert_path_within(root, Path("public") / "research_feedback" / "loop_feedback" / eval_slug)
        pub_fb_dir.mkdir(parents=True, exist_ok=True)
        blind_agg_doc, blind_md = build_blind_val_aggregate_feedback(
            lab_root=root,
            eval_id=str(eval_id),
            snapshot_id=str(snapshot_id),
            pair_key=pair_key,
            verdict=fb_doc["verdict"],
            pairing_valid=fb_doc["pairing_valid"],
            offline=bool(offline),
            mechanism_only=bool(fb_doc["mechanism_only"]),
            case_ids=case_ids,
            per_case_entries=per_case_usage,
            counts=counts,
            n_regressions=len(regressions_list),
            a1_files=a1_files,
            wb_files=wb_files,
            wb_symbols=wb_symbols,
            usage_summary=fb_doc["usage_summary"],
        )
        sandbox_fb_md = f"feedback/loop_feedback/{eval_slug}/BLIND_FEEDBACK.md"
        sandbox_fb_json = f"feedback/loop_feedback/{eval_slug}/BLIND_FEEDBACK.json"
        fb_doc["sandbox_feedback_md"] = sandbox_fb_md
        fb_doc["sandbox_feedback_json"] = sandbox_fb_json
        _write_json_atomic(pub_fb_dir / "BLIND_FEEDBACK.json", blind_agg_doc)
        _write_text_atomic(pub_fb_dir / "BLIND_FEEDBACK.md", blind_md)

    _write_json_atomic(fb_json_p, fb_doc)
    _write_text_atomic(fb_md_p, md_text)

    emitted = None
    # P0-D isolation invariant: NEVER emit unseen_video_transfer or sealed_formal outcomes into loop events.jsonl!
    if emit and (is_dev_scope or is_blind_val_scope):
        event_payload = {
            "eval_id": str(eval_id),
            "snapshot_id": str(snapshot_id),
            "scope": str(scope),
            "pair_key": pair_key,
            "case_ids": case_ids if is_dev_scope else [],
            "verdict": fb_doc["verdict"],
            "capability_gain_proven": False,
            "offline": bool(offline),
            "usage_summary": fb_doc["usage_summary"],
            "counts": fb_doc["counts"],
            "regressions": regressions_list if is_dev_scope else [],
            "n_regressions": len(regressions_list),
            "per_case_briefs": per_case_briefs if is_dev_scope else [],
            "blind_aggregate_summary": summarize_blind_feedback_for_event(blind_agg_doc) if blind_agg_doc is not None else None,
            "feedback_json_path": str(fb_json_p),
            "feedback_md_path": str(fb_md_p),
            "sandbox_feedback_md": sandbox_fb_md,
            "sandbox_feedback_json": sandbox_fb_json,
        }
        emitted = emit_loop_event(
            root,
            kind="feedback",
            source_ref=f"eval:{eval_id}",
            payload=event_payload,
            idempotency_key=_canonical_sha256({"kind": "feedback", "eval_id": str(eval_id), "pair_key": pair_key}),
        )

    return {
        "feedback": fb_doc,
        "blind_feedback": blind_agg_doc,
        "feedback_json_path": str(fb_json_p),
        "feedback_md_path": str(fb_md_p),
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
        "emitted": emitted,
    }


def emit_gate_rejection_feedback(
    lab_root: str | Path,
    *,
    snapshot_id: str,
    freeze_dir: str | Path,
    emit: bool = True,
) -> dict[str, Any]:
    """Stage factual machine-generated gate violations for a failed-gate research wave and emit a dev feedback event.

    Reads ``RESEARCH_SNAPSHOT.json`` directly from ``freeze_dir`` (confined within ``lab_root``, rejecting symlinks)
    so violations are always sourced from the authoritative snapshot record, never caller-supplied prose.
    """
    raw_root = Path(lab_root)
    root = raw_root.resolve()
    raw_fdir = Path(freeze_dir)
    if raw_fdir.is_symlink():
        raise ValueError(f"Refusing symlinked freeze_dir for gate rejection feedback: {freeze_dir}")
    # Pass unresolved raw_root so OS symlink parent prefixes (e.g. /var -> /private/var) are honored
    # while every relative path segment inside lab_root is strictly checked against symlinks.
    fdir = _assert_dir_confined(raw_root, raw_fdir, "freeze_dir")
    snap_path = assert_path_within(fdir, "RESEARCH_SNAPSHOT.json")
    if snap_path.is_symlink() or not snap_path.is_file():
        raise FileNotFoundError(f"Missing or unsafe RESEARCH_SNAPSHOT.json under {fdir}")
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt RESEARCH_SNAPSHOT.json under {fdir}: {exc}") from exc
    if not isinstance(snap, Mapping):
        raise ValueError(f"Invalid RESEARCH_SNAPSHOT.json payload under {fdir}")
    if snap.get("gate_passed") is not False:
        raise ValueError(f"Refusing gate rejection feedback for snapshot with gate_passed={snap.get('gate_passed')!r}")
    raw_viols = snap.get("gate_violations")
    if not isinstance(raw_viols, list):
        raise ValueError(f"Invalid gate_violations in RESEARCH_SNAPSHOT.json: expected list, got {type(raw_viols).__name__}")
    violations: list[str] = []
    for v in raw_viols:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"Invalid gate_violations entry in RESEARCH_SNAPSHOT.json: {v!r}")
        violations.append(v.strip())
    if not violations:
        raise ValueError(f"Refusing gate rejection feedback with empty gate_violations under {fdir}")

    sid = str(snapshot_id or "").strip()
    if not sid or not _SAFE_TOKEN_RE.match(sid) or ".." in sid:
        raise ValueError(f"Invalid snapshot_id {snapshot_id!r}: must match {_SAFE_TOKEN_RE.pattern} without '..'")
    slug_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", sid).strip("._-")[:48] or "wave"
    idem_key = _canonical_sha256({
        "kind": "gate_rejection_feedback",
        "snapshot_id": sid,
        "freeze_dir": str(fdir),
        "violations": violations,
    })
    fb_slug = f"gate_reject_{slug_prefix}_{idem_key[:8]}"
    pub_fb_dir = assert_path_within(raw_root, Path("public") / "research_feedback" / "loop_feedback" / fb_slug)
    pub_fb_dir.mkdir(parents=True, exist_ok=True)
    sandbox_fb_md = f"feedback/loop_feedback/{fb_slug}/FEEDBACK.md"
    sandbox_fb_json = f"feedback/loop_feedback/{fb_slug}/FEEDBACK.json"

    md_lines = [
        f"# Wave Snapshot Gate Rejection Feedback (`{sid}`)",
        "",
        "This research wave did **not** enter blind A/B evaluation (`eval-snapshot`) because its frozen snapshot failed automated gate checks.",
        "",
        "## Exact Machine-Generated Gate Violations",
        *[f"- `{v}`" for v in violations],
    ]
    if any("A1_CARD.json" in v for v in violations):
        from .machine_card import (
            ALLOWED_CARD_TOP_KEYS,
            ALLOWED_METHOD_KEYS,
            DEFAULT_MAX_INJECTED_CARD_BYTES,
            MACHINE_CARD_SCHEMA,
        )

        md_lines.extend([
            "",
            f"## Authoritative Optional `desk/A1_CARD.json` Schema (`{MACHINE_CARD_SCHEMA}`)",
            f"- Serialized size limit: `<= {int(DEFAULT_MAX_INJECTED_CARD_BYTES)}` bytes (UTF-8 compact JSON).",
            f"- Allowed top-level keys ONLY: `{sorted(ALLOWED_CARD_TOP_KEYS)}` (`schema` must equal `{MACHINE_CARD_SCHEMA!r}`).",
            f"- Allowed `methods[i]` keys ONLY: `{sorted(ALLOWED_METHOD_KEYS)}` (`symbol` format `'ctx.ext.<mod>.<fn>'`).",
            "- Do not include unsupported keys (such as `scope` or `usage`); put concise usage/scope notes inside `summary`, `notes`, `when`, and `returns`, or omit `A1_CARD.json` to use auto-generated signatures.",
        ])
    md_lines.extend([
        "",
        "## Next Step",
        "Fix the reported gate violation(s) in your workspace and re-submit via `lab.submit(...)` so the next wave passes automated checks cleanly.",
    ])
    md_text = "\n".join(md_lines) + "\n"

    fb_doc: dict[str, Any] = {
        "schema": "trajectory.research_handoff_feedback.v2",
        "kind": "wave_gate_rejection_feedback",
        "eval_id": fb_slug,
        "snapshot_id": sid,
        "scope": "dev_handoff",
        "verdict": "GATE_REJECTED",
        "capability_gain_proven": False,
        "gate_violations": violations,
        "usage_summary": {
            "observable_cases": 0,
            "any_B_read": False,
            "any_B_imported_or_called": False,
            "any_B_benefited": False,
        },
        "per_case_briefs": [],
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
    }
    fb_json_p = pub_fb_dir / "FEEDBACK.json"
    fb_md_p = pub_fb_dir / "FEEDBACK.md"
    _write_json_atomic(fb_json_p, fb_doc)
    _write_text_atomic(fb_md_p, md_text)
    _write_json_atomic(
        pub_fb_dir / "HISTORY_INDEX.json",
        {
            "schema": "trajectory.research_history_index.v1",
            "kind": "dev_handoff_feedback",
            "eval_id": fb_slug,
            "snapshot_id": sid,
            "source_family_id": f"gate_feedback:{fb_slug}",
            "feedback_md": "FEEDBACK.md",
            "feedback_json": "FEEDBACK.json",
        },
    )

    emitted = None
    if emit:
        emitted = emit_loop_event(
            root,
            kind="feedback",
            source_ref=f"gate:{sid}",
            payload={
                "eval_id": fb_slug,
                "snapshot_id": sid,
                "scope": "dev_handoff",
                "pair_key": "",
                "case_ids": [],
                "verdict": "GATE_REJECTED",
                "capability_gain_proven": False,
                "offline": False,
                "usage_summary": fb_doc["usage_summary"],
                "gate_violations": violations,
                "per_case_briefs": [],
                "feedback_json_path": str(fb_json_p),
                "feedback_md_path": str(fb_md_p),
                "sandbox_feedback_md": sandbox_fb_md,
                "sandbox_feedback_json": sandbox_fb_json,
            },
            idempotency_key=idem_key,
        )

    return {
        "feedback": fb_doc,
        "feedback_json_path": str(fb_json_p),
        "feedback_md_path": str(fb_md_p),
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
        "emitted": emitted,
    }


def emit_gatekeeper_feedback(
    lab_root: str | Path,
    *,
    snapshot_id: str,
    verdict_path: str | Path,
    emit: bool = True,
) -> dict[str, Any]:
    """Stage factual Gate-1 Red-Team Gatekeeper rejection feedback and emit under existing ``kind="feedback"`` contract.

    Reads ``GATEKEEPER_VERDICT.json`` directly from ``verdict_path`` (confined within ``lab_root``, rejecting symlinks),
    verifies ``verdict == "REJECT"``, stages ``FEEDBACK.{md,json}`` under ``public/research_feedback/loop_feedback/``,
    and emits ``scope="dev_handoff", verdict="GATEKEEPER_REJECTED"`` with zero schema divergence.
    """
    raw_root = Path(lab_root)
    root = raw_root.resolve()
    raw_vp = Path(verdict_path)
    if raw_vp.is_symlink():
        raise ValueError(f"Refusing symlinked verdict_path for gatekeeper feedback: {verdict_path}")
    vp = _assert_dir_confined(raw_root, raw_vp, "verdict_path")
    if vp.is_symlink() or not vp.is_file():
        raise FileNotFoundError(f"Missing or unsafe GATEKEEPER_VERDICT.json at {vp}")
    try:
        vdoc = json.loads(vp.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt GATEKEEPER_VERDICT.json at {vp}: {exc}") from exc
    if not isinstance(vdoc, Mapping):
        raise ValueError(f"Invalid GATEKEEPER_VERDICT.json payload at {vp}")
    if str(vdoc.get("schema") or "") != "trajectory.gatekeeper_verdict.v1":
        raise ValueError(f"Invalid GATEKEEPER_VERDICT.json schema at {vp}: {vdoc.get('schema')!r}")
    verdict = str(vdoc.get("verdict") or "").strip().upper()
    if verdict != "REJECT":
        raise ValueError(f"Refusing gatekeeper rejection feedback for verdict={verdict!r} (expected 'REJECT')")

    vdoc_sid = str(vdoc.get("snapshot_id") or "").strip()
    req_sid = str(snapshot_id or "").strip()
    if req_sid and vdoc_sid and req_sid != vdoc_sid:
        raise ValueError(
            f"GATEKEEPER_VERDICT.json snapshot_id mismatch: arg={req_sid!r} != file={vdoc_sid!r}"
        )
    sid = req_sid or vdoc_sid
    if not sid or not _SAFE_TOKEN_RE.match(sid) or ".." in sid:
        raise ValueError(f"Invalid snapshot_id {snapshot_id!r}")

    blocking_reasons = [
        str(r).strip()
        for r in (vdoc.get("blocking_reasons") or ())
        if isinstance(r, str) and r.strip()
    ]
    checklist = vdoc.get("checklist") if isinstance(vdoc.get("checklist"), Mapping) else {}
    failed_gates: list[str] = []
    for gname, gval in sorted(checklist.items()):
        if isinstance(gval, Mapping) and str(gval.get("status") or "").upper() != "PASS":
            ev = str(gval.get("evidence") or "").strip()
            failed_gates.append(f"{gname}: {ev or 'FAIL'}")
    if not blocking_reasons and failed_gates:
        blocking_reasons = list(failed_gates)
    if not blocking_reasons:
        blocking_reasons = ["gatekeeper_rejected_without_explicit_reason"]

    probe_mode = str(vdoc.get("probe_mode") or "UNKNOWN")
    summary_line = str(vdoc.get("summary") or "").strip()
    deterministic_hard_blocks = [
        str(b).strip()
        for b in (vdoc.get("deterministic_hard_blocks") or ())
        if isinstance(b, str) and b.strip()
    ]
    probe_result = vdoc.get("probe_result") if isinstance(vdoc.get("probe_result"), Mapping) else {}
    failed_probe_details: list[dict[str, Any]] = []
    for row in (probe_result.get("builtin_results") or ()):
        if not isinstance(row, Mapping):
            continue
        sym = str(row.get("symbol") or "unknown_symbol")
        se2 = row.get("se2") if isinstance(row.get("se2"), Mapping) else {}
        het = row.get("hetero_hand") if isinstance(row.get("hetero_hand"), Mapping) else {}
        op = row.get("opening_hinge") if isinstance(row.get("opening_hinge"), Mapping) else {}
        issues: list[str] = []
        if se2.get("equivariant") is False:
            errs = [str(x) for x in (se2.get("mismatches") or ()) if x]
            if se2.get("error"):
                errs.append(str(se2.get("error")))
            issues.append(f"se2_failed({'; '.join(errs)[:240] or 'equivariance_mismatch'})")
        if het.get("passed") is False:
            errs = [str(x) for x in (het.get("errors") or ()) if x]
            issues.append(f"hetero_hand_failed({'; '.join(errs)[:240] or 'ctrl_bounds_or_error'})")
        if op.get("passed") is False:
            errs = [str(x) for x in (op.get("errors") or ()) if x]
            issues.append(f"opening_hinge_failed({'; '.join(errs)[:240] or 'asymmetry_or_error'})")
        if issues:
            failed_probe_details.append({"symbol": sym, "issues": issues})

    custom_probe_raw = vdoc.get("custom_probe_result")
    custom_probe_summary: dict[str, Any] | None = None
    if isinstance(custom_probe_raw, Mapping):
        inner_cp = custom_probe_raw.get("custom_probe") if isinstance(custom_probe_raw.get("custom_probe"), Mapping) else custom_probe_raw
        custom_probe_summary = {
            "ok": bool(inner_cp.get("ok")),
            "error": str(inner_cp.get("error") or "").strip()[:400] or None,
            "stdout": str(inner_cp.get("stdout") or "").strip()[:800] or None,
        }

    slug_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", sid).strip("._-")[:44] or "snap"
    idem_key = _canonical_sha256({
        "kind": "gatekeeper_rejection_feedback",
        "snapshot_id": sid,
        "verdict_sha256": hashlib.sha256(vp.read_bytes()).hexdigest(),
    })
    fb_slug = f"gatekeeper_reject_{slug_prefix}_{idem_key[:8]}"
    pub_fb_dir = assert_path_within(raw_root, Path("public") / "research_feedback" / "loop_feedback" / fb_slug)
    pub_fb_dir.mkdir(parents=True, exist_ok=True)
    sandbox_fb_md = f"feedback/loop_feedback/{fb_slug}/FEEDBACK.md"
    sandbox_fb_json = f"feedback/loop_feedback/{fb_slug}/FEEDBACK.json"

    md_lines = [
        f"# Gate 1 Red-Team Gatekeeper Rejection Feedback (`{sid}`)",
        "",
        f"- **Verdict**: `GATEKEEPER_REJECTED` (`probe_mode={probe_mode}`)",
        *(["- **Summary**: " + summary_line] if summary_line else []),
        "",
        "## Blocking Reasons",
        *[f"- {r}" for r in blocking_reasons],
        "",
        "## Checklist Audit",
    ]
    for gname, gval in sorted(checklist.items()):
        if isinstance(gval, Mapping):
            md_lines.append(f"- `{gname}`: `{gval.get('status')}` — {str(gval.get('evidence') or '').strip()}")
    if deterministic_hard_blocks:
        md_lines.extend(["", "## Deterministic Hard Blocks", *[f"- `{b}`" for b in deterministic_hard_blocks]])
    if failed_probe_details or custom_probe_summary is not None:
        md_lines.extend(["", "## Sandbox Probe Diagnostics"])
        for pd in failed_probe_details:
            md_lines.append(f"- `{pd['symbol']}`: {'; '.join(pd['issues'])}")
        if custom_probe_summary is not None:
            md_lines.append(f"- `custom_probe`: ok=`{custom_probe_summary['ok']}`" + (f", error=`{custom_probe_summary['error']}`" if custom_probe_summary["error"] else ""))
            if custom_probe_summary["stdout"]:
                md_lines.append(f"  - stdout: `{custom_probe_summary['stdout'][:400]}`")
    md_lines.extend([
        "",
        "## Next Step",
        "Eliminate the specialization, ungrounded constants, or invariance failures above rather than patching around them, or withdraw this hypothesis cleanly.",
    ])
    md_text = "\n".join(md_lines) + "\n"

    fb_doc: dict[str, Any] = {
        "schema": "trajectory.research_handoff_feedback.v2",
        "kind": "gatekeeper_rejection_feedback",
        "eval_id": fb_slug,
        "snapshot_id": sid,
        "scope": "dev_handoff",
        "verdict": "GATEKEEPER_REJECTED",
        "probe_mode": probe_mode,
        "capability_gain_proven": False,
        "blocking_reasons": blocking_reasons,
        "deterministic_hard_blocks": deterministic_hard_blocks,
        "failed_probe_details": failed_probe_details,
        "custom_probe_summary": custom_probe_summary,
        "failed_gates": failed_gates,
        "summary": summary_line,
        "usage_summary": {
            "observable_cases": 0,
            "any_B_read": False,
            "any_B_imported_or_called": False,
            "any_B_benefited": False,
        },
        "per_case_briefs": [],
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
    }
    fb_json_p = pub_fb_dir / "FEEDBACK.json"
    fb_md_p = pub_fb_dir / "FEEDBACK.md"
    _write_json_atomic(fb_json_p, fb_doc)
    _write_text_atomic(fb_md_p, md_text)
    _write_json_atomic(
        pub_fb_dir / "HISTORY_INDEX.json",
        {
            "schema": "trajectory.research_history_index.v1",
            "kind": "dev_handoff_feedback",
            "eval_id": fb_slug,
            "snapshot_id": sid,
            "source_family_id": f"gatekeeper_feedback:{fb_slug}",
            "feedback_md": "FEEDBACK.md",
            "feedback_json": "FEEDBACK.json",
        },
    )

    emitted = None
    if emit:
        emitted = emit_loop_event(
            root,
            kind="feedback",
            source_ref=f"gatekeeper:{sid}",
            payload={
                "eval_id": fb_slug,
                "snapshot_id": sid,
                "scope": "dev_handoff",
                "pair_key": "",
                "case_ids": [],
                "verdict": "GATEKEEPER_REJECTED",
                "capability_gain_proven": False,
                "offline": False,
                "usage_summary": fb_doc["usage_summary"],
                "blocking_reasons": blocking_reasons,
                "per_case_briefs": [],
                "feedback_json_path": str(fb_json_p),
                "feedback_md_path": str(fb_md_p),
                "sandbox_feedback_md": sandbox_fb_md,
                "sandbox_feedback_json": sandbox_fb_json,
            },
            idempotency_key=idem_key,
        )

    return {
        "feedback": fb_doc,
        "feedback_json_path": str(fb_json_p),
        "feedback_md_path": str(fb_md_p),
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
        "emitted": emitted,
    }


def reset_research_workspace(
    lab_root: str | Path,
    *,
    session_epoch: int,
    reason: str,
    summary: str = "",
    snapshot_id: str | None = None,
    verdict_path: str | Path | None = None,
    findings: Sequence[str] = (),
    emit: bool = True,
) -> dict[str, Any]:
    """Archive a 1-page negative-evidence summary, wipe ``research_session/{worktree,desk,scratch}``, and emit feedback.

    Re-seeds a clean ``research_session/worktree`` from ``w0_base`` and emits via the existing
    ``kind="feedback", scope="dev_handoff", verdict="HYPOTHESIS_RESET_ARCHIVED"`` contract so the next
    zero-history epoch session receives only concise negative evidence and never deadlocks on empty ``pendingInputs``.
    """
    epoch_i = int(session_epoch)
    if isinstance(session_epoch, bool) or epoch_i < 1:
        raise ValueError(f"session_epoch must be a positive integer, got {session_epoch!r}")
    raw_root = Path(lab_root)
    root = raw_root.resolve()
    w0_base = assert_path_within(raw_root, "w0_base")
    if w0_base.is_symlink() or not w0_base.is_dir():
        raise FileNotFoundError(f"Missing trusted w0_base directory under {root}")

    rs_root = assert_path_within(raw_root, "research_session")
    wt_dir = assert_path_within(raw_root, Path("research_session") / "worktree")
    desk_dir = assert_path_within(raw_root, Path("research_session") / "desk")
    scratch_dir = assert_path_within(raw_root, Path("research_session") / "scratch")
    for label, p_chk in (("research_session", rs_root), ("worktree", wt_dir), ("desk", desk_dir), ("scratch", scratch_dir)):
        if p_chk.is_symlink():
            raise PermissionError(f"Refusing symlinked {label} during workspace reset: {p_chk}")

    reason_s = str(reason or "hypothesis_reset").strip()
    summary_s = str(summary or "").strip()
    sid_s = str(snapshot_id or f"epoch_{epoch_i}").strip()
    extra_findings = [str(x).strip() for x in findings if str(x).strip()]
    if verdict_path is not None:
        vp = _assert_dir_confined(raw_root, verdict_path, "verdict_path")
        if vp.is_file() and not vp.is_symlink():
            try:
                vdoc = json.loads(vp.read_text(encoding="utf-8"))
                if isinstance(vdoc, Mapping):
                    for r in (vdoc.get("blocking_reasons") or ()):
                        rs = str(r or "").strip()
                        if rs and rs not in extra_findings:
                            extra_findings.append(rs)
            except Exception:
                pass

    idem_key = _canonical_sha256({
        "kind": "hypothesis_reset_archived",
        "session_epoch": epoch_i,
        "snapshot_id": sid_s,
        "reason": reason_s,
    })
    fb_slug = f"negative_archive_epoch_{epoch_i}_{idem_key[:8]}"
    archive_dir = assert_path_within(raw_root, Path("archive") / fb_slug)
    archived_desk_files: list[str] = []
    skipped_symlinks: list[str] = []
    if desk_dir.is_dir():
        archive_desk_dst = archive_dir / "desk"
        for cur_root, dirnames, filenames in os.walk(desk_dir, followlinks=False):
            cur_p = Path(cur_root)
            kept_dirs: list[str] = []
            for dn in sorted(dirnames):
                if dn == "__pycache__":
                    continue
                dp = cur_p / dn
                if dp.is_symlink():
                    skipped_symlinks.append(dp.relative_to(desk_dir).as_posix())
                    continue
                kept_dirs.append(dn)
            dirnames[:] = kept_dirs
            for fn in sorted(filenames):
                fp = cur_p / fn
                if fp.suffix in (".pyc", ".pyo"):
                    continue
                rel = fp.relative_to(desk_dir).as_posix()
                if fp.is_symlink():
                    skipped_symlinks.append(rel)
                    continue
                if not fp.is_file():
                    continue
                archived_desk_files.append(rel)
                dst_f = assert_path_within(archive_desk_dst, rel)
                if not dst_f.exists():
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fp, dst_f)

    # Completely wipe worktree, desk, and scratch (zero cross-hypothesis contamination!)
    for target in (wt_dir, desk_dir, scratch_dir):
        if target.exists():
            shutil.rmtree(target)
    rs_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        w0_base,
        wt_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        symlinks=False,
    )
    desk_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    pub_fb_dir = assert_path_within(raw_root, Path("public") / "research_feedback" / "loop_feedback" / fb_slug)
    pub_fb_dir.mkdir(parents=True, exist_ok=True)
    sandbox_fb_md = f"feedback/loop_feedback/{fb_slug}/FEEDBACK.md"
    sandbox_fb_json = f"feedback/loop_feedback/{fb_slug}/FEEDBACK.json"

    md_lines = [
        f"# Hypothesis Reset Negative-Evidence Archive (Epoch {epoch_i})",
        "",
        f"- **Reset Trigger**: `{reason_s}` (`snapshot_id={sid_s}`)",
        *(["- **Summary**: " + summary_s[:400]] if summary_s else []),
        f"- **Workspace Wiped**: `research_session/worktree` re-seeded from `w0_base`; `desk/` ({len(archived_desk_files)} file(s) archived outside workspace) and `scratch/` cleared.",
        "",
        "## Why Prior Hypothesis Was Retired (Do Not Repeat)",
        *([f"- {f[:260]}" for f in extra_findings[:12]] or ["- Retired after failing Gate 1 / Gate 2 verification."]),
        "",
        "## Fresh-Start Directive",
        "Start from a clean `W0` slate. Pursue a genuinely general, embodiment-agnostic, zero-magic-constant mechanism (or concise guidance/pruning improvement) grounded in observed dev failures.",
    ]
    md_text = "\n".join(md_lines) + "\n"

    fb_doc: dict[str, Any] = {
        "schema": "trajectory.research_handoff_feedback.v2",
        "kind": "hypothesis_reset_archive",
        "eval_id": fb_slug,
        "snapshot_id": sid_s,
        "session_epoch": epoch_i,
        "scope": "dev_handoff",
        "verdict": "HYPOTHESIS_RESET_ARCHIVED",
        "reason": reason_s,
        "summary": summary_s[:400],
        "findings": extra_findings[:12],
        "archived_desk_files": archived_desk_files,
        "capability_gain_proven": False,
        "usage_summary": {
            "observable_cases": 0,
            "any_B_read": False,
            "any_B_imported_or_called": False,
            "any_B_benefited": False,
        },
        "per_case_briefs": [],
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
    }
    fb_json_p = pub_fb_dir / "FEEDBACK.json"
    fb_md_p = pub_fb_dir / "FEEDBACK.md"
    _write_json_atomic(fb_json_p, fb_doc)
    _write_text_atomic(fb_md_p, md_text)
    _write_json_atomic(
        pub_fb_dir / "HISTORY_INDEX.json",
        {
            "schema": "trajectory.research_history_index.v1",
            "kind": "dev_handoff_feedback",
            "eval_id": fb_slug,
            "snapshot_id": sid_s,
            "source_family_id": f"reset_archive:{fb_slug}",
            "feedback_md": "FEEDBACK.md",
            "feedback_json": "FEEDBACK.json",
        },
    )

    emitted = None
    if emit:
        emitted = emit_loop_event(
            root,
            kind="feedback",
            source_ref=f"reset:epoch_{epoch_i}",
            payload={
                "eval_id": fb_slug,
                "snapshot_id": sid_s,
                "scope": "dev_handoff",
                "pair_key": "",
                "case_ids": [],
                "verdict": "HYPOTHESIS_RESET_ARCHIVED",
                "capability_gain_proven": False,
                "offline": False,
                "usage_summary": fb_doc["usage_summary"],
                "reason": reason_s,
                "findings": extra_findings[:12],
                "per_case_briefs": [],
                "feedback_json_path": str(fb_json_p),
                "feedback_md_path": str(fb_md_p),
                "sandbox_feedback_md": sandbox_fb_md,
                "sandbox_feedback_json": sandbox_fb_json,
            },
            idempotency_key=idem_key,
        )

    return {
        "reset_ok": True,
        "session_epoch": epoch_i,
        "archived_desk_files": archived_desk_files,
        "skipped_symlinks": skipped_symlinks,
        "archive_dir": str(archive_dir) if archived_desk_files else None,
        "feedback": fb_doc,
        "feedback_json_path": str(fb_json_p),
        "feedback_md_path": str(fb_md_p),
        "sandbox_feedback_md": sandbox_fb_md,
        "sandbox_feedback_json": sandbox_fb_json,
        "emitted": emitted,
    }


__all__ = [
    "build_handoff_feedback",
    "collect_pass2_observations",
    "emit_gate_rejection_feedback",
    "emit_gatekeeper_feedback",
    "emit_loop_event",
    "read_loop_events",
    "rebuild_loop_cursor",
    "register_frozen_snapshot",
    "reset_research_workspace",
    "resolve_frozen_snapshot",
    "withdraw_frozen_snapshot",
]
