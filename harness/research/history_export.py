"""Complete dual-source historical run exporter for autonomous research (root + relays + repair ledger).

Exports compact, redacted, strictly-joined read-only artifacts into ``out_dir``:
- ``HISTORY_INDEX.json``: summary counts, hops, conflicts, checkpoint/branch/batch totals (relative paths only).
- ``SOLVER_EVENTS.jsonl``: every tool call across root ``pi/`` and ``controllers/relay_*/pi/``,
  joined strictly on ``call_id`` (with ``request.parameters.code``, ``transport_measurements``,
  thinking excerpts, ``commit``/``rewind``/``finish`` arguments, and honest in-flight handling).
- ``BRANCHES.json``: authoritative commit/rewind DAG from read-only ``repair/`` (active chain,
  all superseded/rewound branches with rewind reasons, verified checkpoints, and key controls).
- ``BATCHES_INDEX.jsonl``: lightweight per-batch / per-candidate native evaluation index without
  bulk ``STEP_SERIES.npz`` bloat.
- ``checkpoints/*.npz`` and ``key_controls/*.npz``: compact verified start states and committed/rewound controls.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Any, Mapping

import numpy as np

from .isolation import assert_path_within

_ABS_HOST_PATH_RE = re.compile(r"/(?:Users|root|home|mnt/pfs)/[^\s\"'`,;)]+")
_CREDENTIAL_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{16,}|Bearer[\s\r\n]+[A-Za-z0-9._-]{16,})\b",
    re.IGNORECASE,
)
_BATCH_REF_RE = re.compile(r"\bbatch_\d+_\d+\b")


def _redact_text(text: str) -> str:
    out = _ABS_HOST_PATH_RE.sub("<redacted_path>", str(text or ""))
    return _CREDENTIAL_RE.sub("<redacted_credential>", out)


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _redact_text(obj)
    if isinstance(obj, list):
        return [_redact_obj(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _redact_obj(v) for k, v in obj.items()}
    return obj


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_child(root: Path, rel: str | Path) -> Path | None:
    """Resolve ``rel`` strictly inside ``root`` rejecting symlinks at any component."""
    try:
        cand = assert_path_within(root, rel)
    except Exception:
        return None
    return cand if not cand.is_symlink() else None


def _discover_pi_hops(run_p: Path) -> list[tuple[str, Path]]:
    """Return ordered ``(hop_id, pi_dir)`` pairs covering root ``pi/`` and all ``controllers/relay_*/pi/``."""
    hops: list[tuple[str, Path]] = []
    root_pi = _safe_child(run_p, "pi")
    if root_pi is not None and root_pi.is_dir():
        hops.append(("hop_00_root", root_pi))
    ctrl_root = _safe_child(run_p, "controllers")
    if ctrl_root is not None and ctrl_root.is_dir():
        for sub in sorted(ctrl_root.iterdir(), key=lambda p: p.name):
            if sub.is_symlink() or not sub.is_dir():
                continue
            sub_pi = _safe_child(run_p, f"controllers/{sub.name}/pi")
            if sub_pi is not None and sub_pi.is_dir():
                hops.append((sub.name, sub_pi))
    return hops


def _parse_requests_dir(run_p: Path, req_dir: Path, hop_id: str) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Parse both request envelopes (``request.call_id`` / ``request.parameters.code``) and ``.response.json`` measurements."""
    reqs_by_id: dict[str, dict[str, Any]] = {}
    meas_by_id: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    safe_req_dir = _safe_child(run_p, req_dir)
    if safe_req_dir is None or not safe_req_dir.is_dir():
        return reqs_by_id, meas_by_id, conflicts

    for rf in sorted(safe_req_dir.glob("*.json")):
        safe_rf = _safe_child(safe_req_dir, rf)
        if safe_rf is None or not safe_rf.is_file():
            continue
        try:
            rdoc = json.loads(safe_rf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rdoc, Mapping):
            continue

        # 1) Transport measurement response sidecar (<hash>.json.response.json)
        if "transport_measurements" in rdoc and "request" not in rdoc:
            cid = str(rdoc.get("call_id") or "").strip()
            if cid:
                tm = rdoc.get("transport_measurements")
                meas_by_id[cid] = {
                    "response_file": f"{hop_id}/{safe_rf.name}",
                    "transport_measurements": _redact_obj(dict(tm)) if isinstance(tm, Mapping) else None,
                }
            continue

        # 2) Nested RPC request envelope ({endpoint, release, request: {call_id, tool/name, parameters: {code, ...}}})
        inner = rdoc.get("request") if isinstance(rdoc.get("request"), Mapping) else rdoc
        cid = str(inner.get("call_id") or rdoc.get("call_id") or "").strip()
        if not cid:
            continue
        params = inner.get("parameters") if isinstance(inner.get("parameters"), Mapping) else None
        args = inner.get("arguments") if isinstance(inner.get("arguments"), Mapping) else None
        tool_name = inner.get("tool") or inner.get("tool_name") or inner.get("name") or rdoc.get("tool") or rdoc.get("name")
        code_val: str | None = None
        if isinstance(params, Mapping) and isinstance(params.get("code"), str):
            code_val = params["code"]
        elif isinstance(inner.get("code"), str):
            code_val = inner["code"]
        elif isinstance(args, Mapping) and isinstance(args.get("code"), str):
            code_val = args["code"]
        elif isinstance(rdoc.get("code"), str):
            code_val = rdoc["code"]

        rec = {
            "request_file": f"{hop_id}/{safe_rf.name}",
            "hop": hop_id,
            "tool": str(tool_name) if tool_name is not None else None,
            "code": code_val,
            "parameters": _redact_obj(params if params is not None else (args or {})),
        }
        prev = reqs_by_id.get(cid)
        if prev is not None and prev.get("code") != rec.get("code"):
            conflicts.append({
                "kind": "duplicate_request_call_id_code_mismatch",
                "hop": hop_id,
                "call_id": cid,
                "files": [prev["request_file"], rec["request_file"]],
            })
        reqs_by_id[cid] = rec
    return reqs_by_id, meas_by_id, conflicts


def _parse_session_hops(run_p: Path, hops: list[tuple[str, Path]]) -> dict[str, Any]:
    """Scan all session JSONLs and request dirs across root and relay hops with strict call_id joining."""
    all_reqs_by_hop_cid: dict[tuple[str, str], dict[str, Any]] = {}
    all_reqs_by_cid: dict[str, dict[str, Any]] = {}
    all_meas_by_hop_cid: dict[tuple[str, str], dict[str, Any]] = {}
    all_meas_by_cid: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    hop_stats: list[dict[str, Any]] = []

    call_records: list[dict[str, Any]] = []
    seen_hop_cid: set[tuple[str, str]] = set()
    tool_results_by_hop_cid: dict[tuple[str, str], dict[str, Any]] = {}
    tool_results_by_cid: dict[str, dict[str, Any]] = {}

    for hop_id, pi_dir in hops:
        reqs_h, meas_h, conf_h = _parse_requests_dir(run_p, pi_dir / "requests", hop_id)
        conflicts.extend(conf_h)
        for cid, r in reqs_h.items():
            all_reqs_by_hop_cid[(hop_id, cid)] = r
            all_reqs_by_cid[cid] = r
        for cid, m in meas_h.items():
            all_meas_by_hop_cid[(hop_id, cid)] = m
            all_meas_by_cid[cid] = m

        hop_calls = 0
        sessions_dir = _safe_child(pi_dir, "sessions")
        if sessions_dir is not None and sessions_dir.is_dir():
            for sf in sorted(sessions_dir.glob("*.jsonl")):
                safe_sf = _safe_child(sessions_dir, sf)
                if safe_sf is None or not safe_sf.is_file():
                    continue
                for ln in safe_sf.read_text(encoding="utf-8", errors="replace").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        ev = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    msg = ev.get("message") if isinstance(ev.get("message"), Mapping) else ev
                    if not isinstance(msg, Mapping):
                        continue
                    role = str(msg.get("role") or "")
                    content = msg.get("content")
                    if role == "assistant" and isinstance(content, list):
                        thinking_parts: list[str] = []
                        text_parts: list[str] = []
                        for blk in content:
                            if not isinstance(blk, Mapping):
                                continue
                            btype = blk.get("type")
                            if btype == "thinking":
                                t_txt = str(blk.get("thinking") or blk.get("text") or "")
                                if t_txt:
                                    thinking_parts.append(t_txt)
                            elif btype == "text":
                                t_txt = str(blk.get("text") or "")
                                if t_txt:
                                    text_parts.append(t_txt)
                        thinking_joined = "\n".join(thinking_parts)
                        assistant_usage = msg.get("usage") if isinstance(msg.get("usage"), Mapping) else None

                        for blk in content:
                            if isinstance(blk, Mapping) and blk.get("type") == "toolCall":
                                tid = str(blk.get("id") or "").strip()
                                if not tid:
                                    continue
                                args = blk.get("arguments") if isinstance(blk.get("arguments"), Mapping) else {}
                                py_code = str(args.get("code")) if isinstance(args.get("code"), str) else None
                                key = (hop_id, tid)
                                if key in seen_hop_cid:
                                    conflicts.append({
                                        "kind": "duplicate_tool_call_id_in_hop",
                                        "hop": hop_id,
                                        "call_id": tid,
                                        "session_file": safe_sf.name,
                                    })
                                    continue
                                seen_hop_cid.add(key)
                                hop_calls += 1
                                call_records.append({
                                    "hop": hop_id,
                                    "session_file": safe_sf.name,
                                    "tool_call_id": tid,
                                    "tool_name": str(blk.get("name") or ""),
                                    "arguments_redacted": _redact_obj({k: v for k, v in args.items() if k != "code"}),
                                    "python_code_raw": py_code,
                                    "thinking_excerpt": _redact_text(thinking_joined)[:1200] if thinking_joined else None,
                                    "thinking_chars": len(thinking_joined),
                                    "assistant_text_excerpt": _redact_text("\n".join(text_parts))[:600] if text_parts else None,
                                    "assistant_usage": _redact_obj(dict(assistant_usage)) if assistant_usage else None,
                                    "timestamp": msg.get("timestamp"),
                                })
                    elif role == "toolResult":
                        tid = str(msg.get("toolCallId") or "").strip()
                        if not tid:
                            continue
                        texts: list[str] = []
                        img_count = 0
                        img_with_data = 0
                        if isinstance(content, list):
                            for blk in content:
                                if not isinstance(blk, Mapping):
                                    continue
                                if blk.get("type") == "text":
                                    texts.append(str(blk.get("text") or ""))
                                elif blk.get("type") == "image":
                                    img_count += 1
                                    if isinstance(blk.get("data"), str) and len(blk["data"]) > 0:
                                        img_with_data += 1
                        elif isinstance(content, str):
                            texts.append(content)
                        joined_txt = "\n".join(texts)
                        res_rec = {
                            "hop": hop_id,
                            "is_error": bool(msg.get("isError", False)),
                            "text_redacted": _redact_text(joined_txt)[:8000],
                            "text_chars": len(joined_txt),
                            "image_blocks_total": img_count,
                            "image_blocks_with_data": img_with_data,
                            "inferred_batch_refs": sorted(set(_BATCH_REF_RE.findall(joined_txt))),
                            "timestamp": msg.get("timestamp"),
                        }
                        tool_results_by_hop_cid[(hop_id, tid)] = res_rec
                        tool_results_by_cid[tid] = res_rec

        hop_stats.append({
            "hop": hop_id,
            "tool_calls": hop_calls,
            "request_envelopes": len(reqs_h),
            "transport_responses": len(meas_h),
        })

    return {
        "call_records": call_records,
        "tool_results_by_hop_cid": tool_results_by_hop_cid,
        "tool_results_by_cid": tool_results_by_cid,
        "reqs_by_hop_cid": all_reqs_by_hop_cid,
        "reqs_by_cid": all_reqs_by_cid,
        "meas_by_hop_cid": all_meas_by_hop_cid,
        "meas_by_cid": all_meas_by_cid,
        "conflicts": conflicts,
        "hop_stats": hop_stats,
    }


def _export_repair_ledger_and_batches(
    repair_dir: Path,
    out_p: Path,
    *,
    source_family_id: str,
) -> dict[str, Any]:
    """Export authoritative branches, rewinds, checkpoints, key controls, and batch index from read-only ``repair/``."""
    ck_out_dir = out_p / "checkpoints"
    ctrl_out_dir = out_p / "key_controls"
    ck_out_dir.mkdir(parents=True, exist_ok=True)
    ctrl_out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints_by_sha: dict[str, dict[str, Any]] = {}
    ledger_conflicts: list[dict[str, Any]] = []

    def _save_checkpoint_from_doc(doc: Mapping[str, Any], *, source_kind: str, source_id: str) -> dict[str, Any] | None:
        raw_state = doc.get("integration_state")
        if raw_state is None:
            return None
        arr = np.ascontiguousarray(np.asarray(raw_state, dtype=np.float64).reshape(-1), dtype="<f8")
        if not np.all(np.isfinite(arr)):
            ledger_conflicts.append({"kind": "non_finite_checkpoint_state", "source_id": _redact_text(source_id)})
            return None
        computed_sha = hashlib.sha256(arr.tobytes()).hexdigest()
        declared_sha = str(doc.get("state_sha256") or "").strip()
        if declared_sha and declared_sha != computed_sha:
            ledger_conflicts.append({
                "kind": "checkpoint_state_sha256_mismatch",
                "source_id": _redact_text(source_id),
                "declared_sha256": declared_sha,
                "computed_sha256": computed_sha,
            })
        state_sha = computed_sha
        step = int(doc.get("native_step", 0))
        act_t = float(doc.get("actual_time_s", doc.get("time_s", 0.0)))
        ref_t = float(doc.get("reference_time_s", act_t))
        if state_sha in checkpoints_by_sha:
            return checkpoints_by_sha[state_sha]
        fname = f"ckpt_step{step:06d}_{state_sha[:12]}.npz"
        rel = f"checkpoints/{fname}"
        dst_npz = assert_path_within(ck_out_dir, fname)
        np.savez(
            dst_npz,
            integration_state=arr,
            native_step=np.int64(step),
            actual_time_s=np.float64(act_t),
            reference_time_s=np.float64(ref_t),
        )
        entry = {
            "checkpoint_id": f"ckpt_step{step:06d}_{state_sha[:12]}",
            "native_step": step,
            "actual_time_s": round(act_t, 6),
            "reference_time_s": round(ref_t, 6),
            "state_sha256": state_sha,
            "rel_path": rel,
            "batch_ref": _redact_text(str(doc.get("batch_ref"))) if doc.get("batch_ref") else None,
            "candidate_id": _redact_text(str(doc.get("candidate_id"))) if doc.get("candidate_id") else None,
            "execution_id": _redact_text(str(doc.get("execution_id") or (source_id if source_kind == "execution_end" else ""))) or None,
            "head_revision": doc.get("head_revision"),
            "source_kind": source_kind,
            "source_family_id": source_family_id,
        }
        checkpoints_by_sha[state_sha] = entry
        return entry

    # 1) Read SQLite ledger strictly read-only without mutating repair/ledger/ AND without dropping WAL transactions (R12B P1-2)!
    sqlite_state: dict[str, Any] = {}
    db_path = _safe_child(repair_dir, "ledger/state.sqlite3")
    if db_path is not None and db_path.is_file():
        wal_path = _safe_child(repair_dir, "ledger/state.sqlite3-wal")
        shm_path = _safe_child(repair_dir, "ledger/state.sqlite3-shm")
        has_active_wal = bool(wal_path is not None and wal_path.is_file() and wal_path.stat().st_size > 0)
        try:
            if has_active_wal:
                with tempfile.TemporaryDirectory(prefix="spline_hist_wal_") as tmp_d:
                    tmp_p = Path(tmp_d)
                    snap_db = tmp_p / "state.sqlite3"
                    shutil.copy2(db_path, snap_db)
                    shutil.copy2(wal_path, tmp_p / "state.sqlite3-wal")
                    if shm_path is not None and shm_path.is_file():
                        shutil.copy2(shm_path, tmp_p / "state.sqlite3-shm")
                    con = sqlite3.connect(f"file:{snap_db}?mode=ro", uri=True)
                    try:
                        row = con.execute("SELECT state_json FROM tasks LIMIT 1").fetchone()
                        if row and row[0]:
                            parsed = json.loads(row[0])
                            if isinstance(parsed, Mapping):
                                sqlite_state = dict(parsed)
                    finally:
                        con.close()
            else:
                con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
                try:
                    row = con.execute("SELECT state_json FROM tasks LIMIT 1").fetchone()
                    if row and row[0]:
                        parsed = json.loads(row[0])
                        if isinstance(parsed, Mapping):
                            sqlite_state = dict(parsed)
                finally:
                    con.close()
        except Exception:
            sqlite_state = {}

    # 2) Parse active chain & rewinds from SQLite state
    active_head = ((sqlite_state.get("repair_heads") or {}).get("active") or {}) if isinstance(sqlite_state.get("repair_heads"), Mapping) else {}
    active_prefixes_raw = active_head.get("prefixes") if isinstance(active_head.get("prefixes"), list) else []
    active_batch_cands: set[tuple[str, str]] = set()
    active_exec_ids: set[str] = set()
    active_chain: list[dict[str, Any]] = []
    for pfx in active_prefixes_raw:
        if not isinstance(pfx, Mapping):
            continue
        bref = str(pfx.get("batch_ref") or "")
        cid = str(pfx.get("candidate_id") or "")
        ex_id = str(pfx.get("execution_id") or "")
        if bref and cid:
            active_batch_cands.add((bref, cid))
        if ex_id:
            active_exec_ids.add(ex_id)
        ae = pfx.get("actual_end") if isinstance(pfx.get("actual_end"), Mapping) else {}
        active_chain.append(_redact_obj({
            "execution_id": ex_id or None,
            "batch_ref": bref or None,
            "candidate_id": cid or None,
            "native_step": ae.get("native_step"),
            "actual_time_s": ae.get("actual_time_s"),
            "reference_time_s": ae.get("reference_time_s"),
            "state_sha256": ae.get("state_sha256"),
        }))

    superseded_by_batch_cand: dict[tuple[str, str], dict[str, Any]] = {}
    rewinds_list: list[dict[str, Any]] = []
    raw_rewinds = sqlite_state.get("repair_rewinds")
    if isinstance(raw_rewinds, Mapping):
        for r_cid, r_doc in sorted(raw_rewinds.items()):
            if not isinstance(r_doc, Mapping):
                continue
            sup_list = r_doc.get("superseded_commits") if isinstance(r_doc.get("superseded_commits"), list) else []
            clean_sup: list[dict[str, Any]] = []
            for sc in sup_list:
                if not isinstance(sc, Mapping):
                    continue
                sb = str(sc.get("batch_ref") or "")
                scid = str(sc.get("candidate_id") or "")
                item = _redact_obj({
                    "batch_ref": sb or None,
                    "candidate_id": scid or None,
                    "compiled_digest": sc.get("compiled_digest"),
                    "revision": sc.get("revision"),
                })
                clean_sup.append(item)
                if sb and scid:
                    superseded_by_batch_cand[(sb, scid)] = {
                        "rewind_call_id": _redact_text(str(r_cid)),
                        "from_head_revision": r_doc.get("from_head_revision"),
                        "before_reference_time_s": r_doc.get("before_reference_time_s"),
                        "reason": _redact_text(str(r_doc.get("reason") or "")),
                    }
            rewinds_list.append({
                "rewind_call_id": _redact_text(str(r_cid)),
                "from_head_revision": r_doc.get("from_head_revision"),
                "before_reference_time_s": r_doc.get("before_reference_time_s"),
                "reason": _redact_text(str(r_doc.get("reason") or "")),
                "superseded_commits": clean_sup,
            })

    # 3) Export all checkpoint JSONs under repair/artifacts/checkpoint/
    ck_src_dir = _safe_child(repair_dir, "artifacts/checkpoint")
    if ck_src_dir is not None and ck_src_dir.is_dir():
        for cf in sorted(ck_src_dir.glob("*.json")):
            safe_cf = _safe_child(ck_src_dir, cf)
            if safe_cf is None or not safe_cf.is_file():
                continue
            try:
                cdoc = json.loads(safe_cf.read_text(encoding="utf-8"))
                if isinstance(cdoc, Mapping):
                    _save_checkpoint_from_doc(cdoc, source_kind="artifact_checkpoint", source_id=safe_cf.stem)
            except Exception:
                continue

    # 4) Export every committed / rewound execution under repair/executions/*/native/
    executions_list: list[dict[str, Any]] = []
    exec_root = _safe_child(repair_dir, "executions")
    if exec_root is not None and exec_root.is_dir():
        for ex_dir in sorted(exec_root.iterdir(), key=lambda p: p.name):
            if ex_dir.is_symlink() or not ex_dir.is_dir():
                continue
            nat_dir = _safe_child(exec_root, f"{ex_dir.name}/native")
            if nat_dir is None or not nat_dir.is_dir():
                continue
            ex_id = ex_dir.name
            rec_p = _safe_child(nat_dir, "RECEIPT.json")
            end_p = _safe_child(nat_dir, "END.json")
            rec_doc: Mapping[str, Any] = {}
            if rec_p is not None and rec_p.is_file():
                try:
                    rec_doc = json.loads(rec_p.read_text(encoding="utf-8"))
                except Exception:
                    rec_doc = {}
            ck_entry = None
            if end_p is not None and end_p.is_file():
                try:
                    end_doc = json.loads(end_p.read_text(encoding="utf-8"))
                    if isinstance(end_doc, Mapping):
                        ck_entry = _save_checkpoint_from_doc(end_doc, source_kind="execution_end", source_id=ex_id)
                except Exception:
                    pass
            ctrl_src = _safe_child(nat_dir, "COMMAND/CONTROLS.npz")
            ctrl_rel: str | None = None
            ctrl_sha: str | None = None
            if ctrl_src is not None and ctrl_src.is_file():
                dst_ctrl = assert_path_within(ctrl_out_dir, f"{ex_id}_CONTROLS.npz")
                shutil.copy2(ctrl_src, dst_ctrl)
                ctrl_rel = f"key_controls/{dst_ctrl.name}"
                ctrl_sha = _sha256_file(dst_ctrl)

            bref = str(rec_doc.get("batch_ref") or "")
            cid = str(rec_doc.get("candidate_id") or "")
            is_active = bool(ex_id in active_exec_ids or (bref, cid) in active_batch_cands)
            sup_info = superseded_by_batch_cand.get((bref, cid))
            executions_list.append(_redact_obj({
                "execution_id": ex_id,
                "branch": rec_doc.get("branch"),
                "batch_ref": bref or None,
                "candidate_id": cid or None,
                "status": rec_doc.get("status"),
                "training_accepted": rec_doc.get("training_accepted"),
                "native_start_step": rec_doc.get("native_start_step"),
                "native_end_step": rec_doc.get("native_end_step"),
                "reference_end_s": rec_doc.get("reference_end_s"),
                "start_state_sha256": rec_doc.get("start_sha256"),
                "end_state_sha256": rec_doc.get("end_state_sha256") or (ck_entry["state_sha256"] if ck_entry else None),
                "compiled_digest": rec_doc.get("compiled_digest"),
                "is_active_head": is_active,
                "superseded_info": sup_info,
                "end_checkpoint_rel_path": ck_entry["rel_path"] if ck_entry else None,
                "controls_rel_path": ctrl_rel,
                "controls_sha256": ctrl_sha,
            }))

    executions_list.sort(
        key=lambda e: (
            int(e["native_start_step"]) if e.get("native_start_step") is not None else -1,
            int(e["native_end_step"]) if e.get("native_end_step") is not None else -1,
            str(e.get("execution_id") or ""),
        )
    )

    # 5) Export lightweight BATCHES_INDEX.jsonl across repair/workbench_batches/ (NO bulk STEP_SERIES copies!)
    batch_rows_out: list[dict[str, Any]] = []
    wb_root = _safe_child(repair_dir, "workbench_batches")
    committed_pairs = {(e.get("batch_ref"), e.get("candidate_id")) for e in executions_list if e.get("batch_ref") and e.get("candidate_id")}
    if wb_root is not None and wb_root.is_dir():
        for bdir in sorted(wb_root.iterdir(), key=lambda p: p.name):
            if bdir.is_symlink() or not bdir.is_dir():
                continue
            bref = bdir.name
            bh_p = _safe_child(bdir, "BATCH_HANDLE.json")
            rows_p = _safe_child(bdir, "ROWS.json")
            bh_doc: Mapping[str, Any] = {}
            if bh_p is not None and bh_p.is_file():
                try:
                    bh_doc = json.loads(bh_p.read_text(encoding="utf-8"))
                except Exception:
                    bh_doc = {}
            rows_raw: list[Mapping[str, Any]] = []
            if rows_p is not None and rows_p.is_file():
                try:
                    parsed_r = json.loads(rows_p.read_text(encoding="utf-8"))
                    if isinstance(parsed_r, list):
                        rows_raw = [x for x in parsed_r if isinstance(x, Mapping)]
                except Exception:
                    rows_raw = []
            if not rows_raw and isinstance(bh_doc.get("scalar_index"), Mapping):
                rows_raw = [v for v in bh_doc["scalar_index"].values() if isinstance(v, Mapping)]

            for r in rows_raw:
                cid = str(r.get("cid") or r.get("candidate_id") or "")
                cdir = _safe_child(bdir, f"candidates/{cid}") if cid else None
                has_ctrl = bool(cdir is not None and (_safe_child(cdir, "CONTROLS.npz") is not None) and (cdir / "CONTROLS.npz").is_file())
                has_ss = bool(cdir is not None and (_safe_child(cdir, "STEP_SERIES.npz") is not None) and (cdir / "STEP_SERIES.npz").is_file())
                ff = r.get("first_failure")
                batch_rows_out.append(_redact_obj({
                    "batch_ref": bref,
                    "candidate_id": cid or None,
                    "label": bh_doc.get("label"),
                    "control_window_s": bh_doc.get("control_window_s"),
                    "tail_mode": bh_doc.get("tail_mode"),
                    "parallel_mode": bh_doc.get("parallel_mode"),
                    "eval_wall_s": bh_doc.get("eval_wall_s"),
                    "qualified": bool(r.get("qualified", False)),
                    "horizon_complete": bool(r.get("horizon_complete", False)),
                    "early_stopped": bool(r.get("early_stopped", False)),
                    "native_steps": r.get("native_steps"),
                    "max_valid_time_s": r.get("max_valid_time_s"),
                    "compiled_digest": r.get("compiled_digest"),
                    "best_checkpoint_id": r.get("best_checkpoint_id"),
                    "first_failure": ff if isinstance(ff, Mapping) else None,
                    "max_self_pen_mm": r.get("max_self_pen_mm"),
                    "max_obj_table_pen_mm": r.get("max_obj_table_pen_mm"),
                    "is_committed_execution": (bref, cid) in committed_pairs,
                    "is_active_head_commit": (bref, cid) in active_batch_cands,
                    "is_superseded_commit": (bref, cid) in superseded_by_batch_cand,
                    "has_controls_in_trusted_source": has_ctrl,
                    "has_step_series_in_trusted_source": has_ss,
                }))

    batches_index_p = out_p / "BATCHES_INDEX.jsonl"
    batches_index_p.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in batch_rows_out),
        encoding="utf-8",
    )

    sorted_ckpts = sorted(
        checkpoints_by_sha.values(),
        key=lambda c: (int(c["native_step"]), str(c["state_sha256"])),
    )
    branches_doc = {
        "schema": "trajectory.research_dev_branches.v1",
        "source_family_id": source_family_id,
        "active_head_branch_id": _redact_text(str(active_head.get("branch_id"))) if active_head.get("branch_id") else None,
        "active_head_chain": active_chain,
        "executions": executions_list,
        "rewinds": rewinds_list,
        "checkpoints": sorted_ckpts,
        "batch_candidates_indexed": len(batch_rows_out),
        "ledger_conflicts": ledger_conflicts[:64],
    }
    (out_p / "BRANCHES.json").write_text(
        json.dumps(branches_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "has_repair_ledger": True,
        "executions_exported": len(executions_list),
        "active_chain_length": len(active_chain),
        "rewinds_exported": len(rewinds_list),
        "checkpoints_exported": len(sorted_ckpts),
        "batch_candidates_indexed": len(batch_rows_out),
        "ledger_conflicts_count": len(ledger_conflicts),
        "branches_rel_path": "BRANCHES.json",
        "batches_index_rel_path": "BATCHES_INDEX.jsonl",
    }


def export_complete_dev_history(
    local_run_dir: str | Path,
    out_dir: str | Path,
    *,
    repair_dir: str | Path | None = None,
    source_family_id: str = "family_0",
    cursor_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export complete dual-source dev run history atomically into ``out_dir`` with optional incremental cursor."""
    run_raw = Path(local_run_dir)
    if run_raw.is_symlink() or not run_raw.is_dir():
        raise FileNotFoundError(f"Run directory not found or symlink: {local_run_dir}")
    run_p = run_raw.resolve()
    final_out_p = Path(out_dir).resolve()
    final_out_p.parent.mkdir(parents=True, exist_ok=True)
    # Build into a private staging sibling directory inside try/except so failures never leak temp dirs!
    stage_p = Path(tempfile.mkdtemp(prefix=f".{final_out_p.name}_stage_", dir=str(final_out_p.parent)))
    try:
        return _export_complete_dev_history_staged(
            run_p=run_p,
            stage_p=stage_p,
            final_out_p=final_out_p,
            repair_dir=repair_dir,
            source_family_id=source_family_id,
            cursor_path=cursor_path,
        )
    except Exception:
        shutil.rmtree(stage_p, ignore_errors=True)
        raise


def _export_complete_dev_history_staged(
    *,
    run_p: Path,
    stage_p: Path,
    final_out_p: Path,
    repair_dir: str | Path | None,
    source_family_id: str,
    cursor_path: str | Path | None,
) -> dict[str, Any]:
    import os as _os

    out_p = stage_p

    run_id = run_p.name
    release_id = "unknown"
    ctrl_p = _safe_child(run_p, "CONTROLLER.json")
    if ctrl_p is not None and ctrl_p.is_file():
        try:
            release_id = _redact_text(str(json.loads(ctrl_p.read_text(encoding="utf-8")).get("release_id") or "unknown"))
        except Exception:
            pass

    usage_paths: list[Path] = []
    root_usage = _safe_child(run_p, "usage.jsonl")
    if root_usage is not None and root_usage.is_file():
        usage_paths.append(root_usage)
    ctrl_root = _safe_child(run_p, "controllers")
    if ctrl_root is not None and ctrl_root.is_dir():
        for sub in sorted(ctrl_root.iterdir(), key=lambda p: p.name):
            if sub.is_symlink() or not sub.is_dir():
                continue
            su = _safe_child(sub, "usage.jsonl")
            if su is not None and su.is_file():
                usage_paths.append(su)
    usage_rows: list[dict[str, Any]] = []
    for up in usage_paths:
        for ln in up.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    usage_rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass

    hops = _discover_pi_hops(run_p)
    parsed = _parse_session_hops(run_p, hops)
    call_records = parsed["call_records"]
    res_hop = parsed["tool_results_by_hop_cid"]
    res_all = parsed["tool_results_by_cid"]
    req_hop = parsed["reqs_by_hop_cid"]
    req_all = parsed["reqs_by_cid"]
    meas_hop = parsed["meas_by_hop_cid"]
    meas_all = parsed["meas_by_cid"]
    conflicts = list(parsed["conflicts"])

    events: list[dict[str, Any]] = []
    n_matched_req = 0
    n_matched_meas = 0
    n_code_exact = 0
    n_missing_req = 0
    n_missing_res = 0
    total_img_with_data = 0

    for idx, tc in enumerate(call_records):
        hop_id = tc["hop"]
        tid = tc["tool_call_id"]
        tr = res_hop.get((hop_id, tid)) or res_all.get(tid)
        rq = req_hop.get((hop_id, tid)) or req_all.get(tid)
        ms = meas_hop.get((hop_id, tid)) or meas_all.get(tid)

        if rq is not None:
            n_matched_req += 1
        else:
            n_missing_req += 1
        if ms is not None:
            n_matched_meas += 1
        if tr is None:
            n_missing_res += 1
        else:
            total_img_with_data += int(tr["image_blocks_with_data"])

        py_code = tc.get("python_code_raw")
        rq_code = rq.get("code") if isinstance(rq, Mapping) else None
        code_exact = (py_code is not None and rq_code is not None and py_code == rq_code)
        if code_exact:
            n_code_exact += 1
        elif py_code is not None and rq is not None and rq_code is not None:
            conflicts.append({
                "kind": "session_vs_request_python_code_mismatch",
                "hop": hop_id,
                "call_id": tid,
            })

        events.append({
            "index": idx,
            "hop": hop_id,
            "session_file": tc["session_file"],
            "source_family_id": source_family_id,
            "run_id": run_id,
            "release_id": release_id,
            "tool_call_id": tid,
            "tool_name": tc["tool_name"],
            "arguments": tc["arguments_redacted"],
            "timestamp": tc["timestamp"],
            "result_timestamp": tr["timestamp"] if tr is not None else None,
            "has_result": tr is not None,
            "result_status": ("observed" if tr is not None else "no_result_observed"),
            "has_request_record": rq is not None,
            "request_status": ("matched" if rq is not None else "unavailable"),
            "request_file": rq["request_file"] if rq is not None else None,
            "transport_measurements": ms["transport_measurements"] if ms is not None else None,
            "python_code_exact_match_request": code_exact if py_code is not None else None,
            "python_code": _redact_text(py_code) if py_code is not None else None,
            # Filter raw model private reasoning from exported dev history (§3.1)
            "thinking_chars": tc["thinking_chars"],
            "is_error": tr["is_error"] if tr is not None else None,
            "output_excerpt": tr["text_redacted"] if tr is not None else None,
            "image_blocks_with_data": tr["image_blocks_with_data"] if tr is not None else 0,
            "image_evidence_status": (
                "present_in_tool_result_delivery_unverified"
                if (tr is not None and tr["image_blocks_with_data"] > 0)
                else "unavailable"
            ),
            "inferred_batch_refs": tr["inferred_batch_refs"] if tr is not None else [],
            "batch_link_provenance": "inferred_from_stdout" if (tr and tr["inferred_batch_refs"]) else "unavailable",
        })

    events_path = out_p / "SOLVER_EVENTS.jsonl"
    events_path.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
        encoding="utf-8",
    )

    # Optional authoritative repair ledger export (auto-detect run_p/repair or explicit repair_dir)
    resolved_repair: Path | None = None
    if repair_dir is not None:
        rep_raw = Path(repair_dir)
        if not rep_raw.is_symlink() and rep_raw.is_dir():
            resolved_repair = rep_raw.resolve()
    else:
        cand_rep = _safe_child(run_p, "repair")
        if cand_rep is not None and cand_rep.is_dir() and any(
            (cand_rep / sub).exists() for sub in ("ledger", "executions", "workbench_batches", "artifacts")
        ):
            resolved_repair = cand_rep

    ledger_summary: dict[str, Any] = {
        "has_repair_ledger": False,
        "executions_exported": 0,
        "active_chain_length": 0,
        "rewinds_exported": 0,
        "checkpoints_exported": 0,
        "batch_candidates_indexed": 0,
        "ledger_conflicts_count": 0,
        "branches_rel_path": None,
        "batches_index_rel_path": None,
    }
    if resolved_repair is not None:
        ledger_summary = _export_repair_ledger_and_batches(
            resolved_repair, out_p, source_family_id=source_family_id
        )

    # Write ONLY relative paths in public HISTORY_INDEX.json (never leak host absolute paths!)
    seen_ids = sorted({f"{e['hop']}:{e['tool_call_id']}" for e in events})
    export_digest = hashlib.sha256(
        json.dumps(
            {"run_id": run_id, "seen_ids": seen_ids, "batch_candidates_indexed": ledger_summary.get("batch_candidates_indexed", 0)},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    prev_cursor: dict[str, Any] = {}
    cp = Path(cursor_path).resolve() if cursor_path is not None else None
    if cp is not None and cp.is_file():
        try:
            prev_cursor = json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            prev_cursor = {}
    prev_seen = set(prev_cursor.get("seen_call_keys") or ())
    new_calls_count = sum(1 for k in seen_ids if k not in prev_seen)

    summary = {
        "schema": "trajectory.research_dev_history_index.v2",
        "source_family_id": source_family_id,
        "run_id": run_id,
        "release_id": release_id,
        "export_digest": export_digest,
        "incremental_new_calls": new_calls_count,
        "hops": parsed["hop_stats"],
        "total_tool_calls": len(call_records),
        "matched_tool_results": len(call_records) - n_missing_res,
        "unobserved_tool_results": n_missing_res,
        "matched_request_files": n_matched_req,
        "missing_request_files": n_missing_req,
        "matched_transport_measurements": n_matched_meas,
        "python_code_exact_matches": n_code_exact,
        "conflicts_count": len(conflicts),
        "conflicts": conflicts[:64],
        "tool_result_image_blocks_with_data": total_img_with_data,
        "usage_rows": len(usage_rows),
        "events_rel_path": "SOLVER_EVENTS.jsonl",
        **ledger_summary,
    }
    try:
        (out_p / "HISTORY_INDEX.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Atomic mirror publish: replace files into final_out_p cleanly without leaving half-written artifacts
        if final_out_p.exists():
            backup_p = Path(tempfile.mkdtemp(prefix=f".{final_out_p.name}_old_", dir=str(final_out_p.parent)))
            backup_p.rmdir()
            final_out_p.rename(backup_p)
            try:
                out_p.rename(final_out_p)
            except Exception:
                backup_p.rename(final_out_p)
                raise
            shutil.rmtree(backup_p, ignore_errors=True)
        else:
            out_p.rename(final_out_p)
        if cp is not None:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp_tmp = cp.with_name(f".{cp.name}.{_os.getpid()}.tmp")
            cp_tmp.write_text(
                json.dumps(
                    {"schema": "trajectory.history_export_cursor.v1", "run_id": run_id, "export_digest": export_digest, "seen_call_keys": seen_ids},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            cp_tmp.replace(cp)
        return summary
    except Exception:
        raise


__all__ = ["export_complete_dev_history"]
