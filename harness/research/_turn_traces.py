"""Sanitized, bounded per-turn trace extraction for Pass 2 observations and dev-only A/B feedback.

Single-responsibility module keeping ``harness.research.loop_events`` thin:
- Extracts full turn-by-turn Pass 2 conversion logs (``pi/sessions/*.jsonl`` across all relay hops)
  into ``TURN_TRACE.jsonl`` + ``TURN_LOG.md`` inside ``feedback/observations/<slug>/`` (strictly
  after caller's fail-closed ``obs_allowed`` provenance check).
- Extracts dev-only cold-start Solver turn timelines (from ``TRIALS.jsonl`` + ``trial_artifacts``
  + ``session_costs``) into ``turns/<cell_slug>_TRACE.jsonl`` + ``turns/<cell_slug>_TIMELINE.md``
  and computes ``advisory_phase_efficiency`` (``promotion_weight = 0.0``) for ``FEEDBACK.md/json``.
- Hard fail-closed isolation: NEVER exports timelines when ``is_dev_scope`` is False or ``scope``
  is not in ``('dev_handoff', 'same_clip_handoff_check')``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

# Explicit, auditable truncation ceilings for on-demand researcher trace files.
DEFAULT_PASS2_MAX_CODE_CHARS = 6000
DEFAULT_PASS2_MAX_STDOUT_CHARS = 3000
DEFAULT_PASS2_MAX_TURNS = 250
DEFAULT_SOLVER_MAX_CODE_CHARS = 4000
DEFAULT_SOLVER_MAX_STDOUT_CHARS = 2000

_DEV_ONLY_SCOPES: frozenset[str] = frozenset({"dev_handoff", "same_clip_handoff_check"})

_ABS_HOST_PATH_RE = re.compile(r"/(?:Users|root|home|mnt|tmp|private/var|var/folders)/[^\s\"')\],;}>`]+")
_SECRET_TOKEN_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{12,}"
    r"|Bearer\s+[A-Za-z0-9._-]{12,}"
    r"|(?:[A-Z0-9_]*?(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password))\s*[:=]\s*(?:\"[^\"\n]{4,}\"|'[^'\n]{4,}'|[^\s,;\"']{4,}))",
    re.IGNORECASE,
)
_EVAL_PASS_LINE_RE = re.compile(
    r"(?:\bqualified\s*=\s*True\b|\"qualified\"\s*:\s*true|\bphysics_qualified\s*=\s*True\b"
    r"|\"physics_qualified\"\s*:\s*true|\bhorizon_complete\s*=\s*True\b"
    r"|\"horizon_complete\"\s*:\s*true|\bPASS\b.*?(?:full|horizon|100%))",
    re.IGNORECASE,
)
_EVAL_SIGNAL_LINE_RE = re.compile(
    r"(?:\[eval\]|\[meter|first_failure|qualified|physics_qualified|horizon_complete|"
    r"max_valid|Traceback|Error:|Exception:|SUBMISSION|posture_review|review_rollout|"
    r"PASS|FAILED|FAIL)",
    re.IGNORECASE,
)
_MAX_VALID_RE = re.compile(
    r"(?:max_valid(?:_time_s)?|valid_s|t_valid|passed_to)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)"
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _scrub_text(raw: Any, *, max_chars: int = 0) -> str:
    s = str(raw or "")
    s = _SECRET_TOKEN_RE.sub("[REDACTED_SECRET]", s)
    s = _ABS_HOST_PATH_RE.sub("[REDACTED_PATH]", s)
    if max_chars > 0 and len(s) > max_chars:
        head = int(max_chars * 0.72)
        tail = max(0, max_chars - head - 48)
        omitted = len(s) - head - tail
        s = f"{s[:head]}\n... [truncated {omitted} chars] ...\n{s[-tail:] if tail > 0 else ''}"
    return s


def _summarize_stdout(raw: Any, *, max_chars: int) -> str:
    """Keep diagnostic/eval/error lines intact while bounding verbose numeric dumps."""
    s = _scrub_text(raw)
    if len(s) <= max_chars:
        return s.strip()
    lines = s.splitlines()
    picked: list[str] = []
    used = 0
    # Prioritize diagnostic/eval/error lines, plus head & tail context.
    priority_idx: set[int] = set(range(min(10, len(lines))))
    priority_idx.update(range(max(0, len(lines) - 10), len(lines)))
    for idx, ln in enumerate(lines):
        if _EVAL_SIGNAL_LINE_RE.search(ln):
            priority_idx.add(idx)
    for idx in sorted(priority_idx):
        ln = lines[idx][:400]
        if used + len(ln) + 1 > max_chars - 48:
            break
        picked.append(ln)
        used += len(ln) + 1
    omitted_lines = max(0, len(lines) - len(picked))
    if omitted_lines > 0:
        picked.append(f"... [omitted {omitted_lines} non-diagnostic lines]")
    return "\n".join(picked).strip()


def _hop_sort_key(path: Path) -> tuple[int, str]:
    name = path.name
    if name == "root":
        return (0, name)
    m_num = name.rsplit("_", 1)[-1]
    if m_num.isdigit():
        return (int(m_num), name)
    return (10**9, name)


def _scrub_obj(val: Any, *, max_chars: int = 400, depth: int = 0) -> Any:
    """Recursively scrub host paths and secrets from arbitrary JSON-like tool argument structures."""
    if depth >= 6:
        return _scrub_text(val, max_chars=max_chars)
    if isinstance(val, str):
        return _scrub_text(val, max_chars=max_chars)
    if isinstance(val, Mapping):
        return {
            _scrub_text(k, max_chars=120): _scrub_obj(v, max_chars=max_chars, depth=depth + 1)
            for k, v in list(val.items())[:64]
        }
    if isinstance(val, (list, tuple)):
        return [_scrub_obj(item, max_chars=max_chars, depth=depth + 1) for item in val[:64]]
    return val


def _safe_subpath(root_resolved: Path, *parts: str) -> Path | None:
    """Walk every path segment under ``root_resolved`` rejecting any symlink or escape outside ``root_resolved``."""
    cur = root_resolved
    for part in parts:
        cur = cur / part
        if cur.is_symlink() or not cur.exists():
            return None
        try:
            cur.resolve().relative_to(root_resolved)
        except ValueError:
            return None
    return cur


def _collect_pass2_session_files(run_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(hop_id, session_jsonl_path)`` across root + relay hops in chronological order."""
    out: list[tuple[str, Path]] = []
    if run_dir.is_symlink():
        return out
    r_res = run_dir.resolve()
    root_sess_dir = _safe_subpath(r_res, "pi", "sessions")
    if root_sess_dir is not None and root_sess_dir.is_dir():
        for jf in sorted(root_sess_dir.glob("*.jsonl")):
            safe_jf = _safe_subpath(r_res, "pi", "sessions", jf.name)
            if safe_jf is not None and safe_jf.is_file():
                out.append(("root", safe_jf))
    ctrl_dir = _safe_subpath(r_res, "controllers")
    if ctrl_dir is not None and ctrl_dir.is_dir():
        relay_dirs = sorted(
            (d for d in ctrl_dir.iterdir() if d.is_dir() and not d.is_symlink() and d.name.startswith("relay_")),
            key=_hop_sort_key,
        )
        for rd in relay_dirs:
            sdir = _safe_subpath(r_res, "controllers", rd.name, "pi", "sessions")
            if sdir is not None and sdir.is_dir():
                for jf in sorted(sdir.glob("*.jsonl")):
                    safe_jf = _safe_subpath(r_res, "controllers", rd.name, "pi", "sessions", jf.name)
                    if safe_jf is not None and safe_jf.is_file():
                        out.append((rd.name, safe_jf))
    return out


def extract_pass2_turn_trace(
    run_dir: str | Path,
    *,
    max_code_chars: int = DEFAULT_PASS2_MAX_CODE_CHARS,
    max_stdout_chars: int = DEFAULT_PASS2_MAX_STDOUT_CHARS,
    max_turns: int = DEFAULT_PASS2_MAX_TURNS,
) -> dict[str, Any]:
    """Parse Pass 2 ``pi/sessions/*.jsonl`` across all hops into sanitized per-turn records."""
    rdir = Path(run_dir).resolve()
    sess_files = _collect_pass2_session_files(rdir)
    turns: list[dict[str, Any]] = []
    by_call_id: dict[str, dict[str, Any]] = {}

    turn_seq = 0
    for hop_id, jf in sess_files:
        try:
            raw_text = jf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, Mapping) or rec.get("type") != "message":
                continue
            msg = rec.get("message")
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "")
            content = msg.get("content")
            ts = rec.get("timestamp") or msg.get("timestamp")

            if role == "assistant" and isinstance(content, list):
                notes: list[str] = []
                tool_calls: list[Mapping[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, Mapping):
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "text" and isinstance(blk.get("text"), str) and blk["text"].strip():
                        notes.append(blk["text"].strip())
                    elif btype == "thinking" and isinstance(blk.get("thinking"), str) and blk["thinking"].strip():
                        notes.append(blk["thinking"].strip()[:600])
                    elif btype == "toolCall" and isinstance(blk.get("name"), str):
                        tool_calls.append(blk)
                usage = msg.get("usage") if isinstance(msg.get("usage"), Mapping) else {}
                note_text = _scrub_text("\n".join(notes), max_chars=800) if notes else ""
                for tc in tool_calls:
                    if len(turns) >= max_turns:
                        break
                    turn_seq += 1
                    tname = str(tc.get("name") or "").strip()
                    tc_id = str(tc.get("id") or f"{hop_id}_t{turn_seq}")
                    targs = tc.get("arguments") if isinstance(tc.get("arguments"), Mapping) else {}
                    code_str = ""
                    args_summary: dict[str, Any] = {}
                    if tname == "python" and isinstance(targs.get("code"), str):
                        code_str = _scrub_text(targs["code"], max_chars=max_code_chars)
                    else:
                        args_summary = _scrub_obj(targs, max_chars=400)
                    entry: dict[str, Any] = {
                        "turn": turn_seq,
                        "hop": hop_id,
                        "timestamp": ts,
                        "tool_call_id": tc_id,
                        "tool": tname,
                        "assistant_note": note_text,
                        "code": code_str,
                        "args": args_summary if not code_str else {},
                        "is_error": False,
                        "stdout": "",
                        "image_count": 0,
                        "tokens": {
                            k: usage.get(k)
                            for k in ("input", "output", "cacheRead", "totalTokens")
                            if k in usage
                        } or None,
                    }
                    turns.append(entry)
                    by_call_id[tc_id] = entry

            elif role == "toolResult":
                tc_id = str(msg.get("toolCallId") or "")
                target = by_call_id.get(tc_id)
                if target is None:
                    continue
                target["is_error"] = bool(msg.get("isError"))
                txt_parts: list[str] = []
                img_cnt = 0
                if isinstance(content, list):
                    for blk in content:
                        if not isinstance(blk, Mapping):
                            continue
                        btype = str(blk.get("type") or "")
                        if btype == "text" and isinstance(blk.get("text"), str):
                            txt_parts.append(blk["text"])
                        elif btype == "image":
                            img_cnt += 1
                elif isinstance(content, str):
                    txt_parts.append(content)
                joined = "\n".join(txt_parts)
                target["stdout"] = _summarize_stdout(joined, max_chars=max_stdout_chars)
                target["image_count"] = img_cnt
                if not target["is_error"] and ("Traceback (most recent call last):" in joined or "ERROR:" in joined):
                    target["is_error"] = True

    python_turns = [t for t in turns if t["tool"] == "python"]
    error_turns = [t["turn"] for t in turns if t["is_error"]]
    first_eval_turn = next(
        (t["turn"] for t in python_turns if "eval_native" in t["code"] or "[eval]" in t["stdout"]),
        None,
    )
    commit_turns = [t["turn"] for t in turns if t["tool"] == "commit"]
    rewind_turns = [t["turn"] for t in turns if t["tool"] == "rewind"]
    finish_turns = [t["turn"] for t in turns if t["tool"] == "finish"]

    return {
        "schema": "trajectory.pass2_turn_trace_summary.v1",
        "session_files_scanned": len(sess_files),
        "n_turns": len(turns),
        "python_turns": len(python_turns),
        "error_turns": error_turns,
        "error_turn_count": len(error_turns),
        "first_eval_turn": first_eval_turn,
        "first_commit_turn": commit_turns[0] if commit_turns else None,
        "commit_turns": commit_turns,
        "rewind_turns": rewind_turns,
        "finish_turns": finish_turns,
        "turns": turns,
    }


def write_pass2_turn_traces(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    run_id: str,
    max_code_chars: int = DEFAULT_PASS2_MAX_CODE_CHARS,
    max_stdout_chars: int = DEFAULT_PASS2_MAX_STDOUT_CHARS,
    max_turns: int = DEFAULT_PASS2_MAX_TURNS,
) -> dict[str, Any]:
    """Write ``TURN_TRACE.jsonl`` and ``TURN_LOG.md`` into a Pass 2 observation directory."""
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    extracted = extract_pass2_turn_trace(
        run_dir,
        max_code_chars=max_code_chars,
        max_stdout_chars=max_stdout_chars,
        max_turns=max_turns,
    )
    turns = extracted["turns"]
    jsonl_lines = [json.dumps(t, ensure_ascii=False) for t in turns]
    _atomic_write_text(out_p / "TURN_TRACE.jsonl", ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "")

    md: list[str] = [
        f"# Pass 2 Turn-by-Turn Workbench Log (`{run_id}`)",
        "",
        f"- **Turns Extracted**: `{extracted['n_turns']}` (`python={extracted['python_turns']}`, `errors={extracted['error_turn_count']}`, `first_eval_turn={extracted['first_eval_turn']}`, `first_commit_turn={extracted['first_commit_turn']}`, `rewinds={len(extracted['rewind_turns'])}`)",
        "- Structured JSONL companion: `TURN_TRACE.jsonl` (read specific ranges on demand via `files.read_lines` / `files.search`).",
        "",
        "## Quick Turn Index",
        "",
        "| Turn | Hop | Tool | Err | Imgs | Highlight |",
        "|---:|---|---|---|---:|---|",
    ]
    for t in turns:
        first_line = ""
        if t["stdout"]:
            for ln in t["stdout"].splitlines():
                if _EVAL_SIGNAL_LINE_RE.search(ln):
                    first_line = ln.strip()[:120]
                    break
            if not first_line:
                first_line = t["stdout"].splitlines()[0].strip()[:120]
        elif t["code"]:
            first_line = t["code"].splitlines()[0].strip()[:120]
        first_line = first_line.replace("|", "\\|")
        md.append(
            f"| {t['turn']} | `{t['hop']}` | `{t['tool']}` | `{t['is_error']}` | {t['image_count']} | `{first_line}` |"
        )
    md.append("")
    md.append("## Turn Details")
    for t in turns:
        md.append(f"### Turn {t['turn']} (`{t['hop']}` / `{t['tool']}` | err=`{t['is_error']}` | imgs=`{t['image_count']}`)")
        if t["assistant_note"]:
            md.append(f"Note: {t['assistant_note']}")
        if t["code"]:
            md.extend(["```python", t["code"], "```"])
        elif t["args"]:
            md.append(f"Args: `{json.dumps(t['args'], ensure_ascii=False)[:800]}`")
        if t["stdout"]:
            md.extend(["```text", t["stdout"], "```"])
        md.append("")
    _atomic_write_text(out_p / "TURN_LOG.md", "\n".join(md) + "\n")

    return {
        "n_turns": extracted["n_turns"],
        "python_turns": extracted["python_turns"],
        "error_turn_count": extracted["error_turn_count"],
        "first_eval_turn": extracted["first_eval_turn"],
        "first_commit_turn": extracted["first_commit_turn"],
        "commit_turns": extracted["commit_turns"],
        "rewind_turns": extracted["rewind_turns"],
        "finish_turns": extracted["finish_turns"],
        "turn_trace_jsonl": "TURN_TRACE.jsonl",
        "turn_log_md": "TURN_LOG.md",
    }


def _safe_cell_slug(cell_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(cell_id or "cell")).strip("._-") or "cell"


def _extract_single_solver_timeline(
    *,
    trials_jsonl_path: Path,
    session_id_filter: str,
    cell_id: str,
    group: str,
    case_id: str,
    session_cost: Mapping[str, Any] | None = None,
    transcript_path: str | Path | None = None,
    max_code_chars: int = DEFAULT_SOLVER_MAX_CODE_CHARS,
    max_stdout_chars: int = DEFAULT_SOLVER_MAX_STDOUT_CHARS,
) -> dict[str, Any]:
    """Extract sanitized per-turn trace and phase-efficiency metrics for one dev solve arm."""
    rows: list[dict[str, Any]] = []
    if trials_jsonl_path.is_file() and not trials_jsonl_path.is_symlink():
        for raw_line in trials_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw_line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, Mapping):
                continue
            if str(rec.get("session_id") or "") != session_id_filter:
                continue
            rows.append(dict(rec))

    # Optional enrichment from local transcript when accessible (llm_wait_s, solve_visual_check events).
    tx_llm_wait_by_turn: dict[int, float] = {}
    tx_svc_events: list[dict[str, Any]] = []
    if transcript_path:
        tx_p = Path(transcript_path)
        if tx_p.is_file() and not tx_p.is_symlink():
            for raw_line in tx_p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    o = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(o, Mapping):
                    continue
                t_num = o.get("turn")
                if o.get("role") == "assistant" and isinstance(t_num, int):
                    if isinstance(o.get("llm_wait_s"), (int, float)):
                        tx_llm_wait_by_turn[t_num] = round(float(o["llm_wait_s"]), 3)
                elif o.get("role") == "solve_visual_check":
                    tx_svc_events.append({
                        "turn": t_num,
                        "status": o.get("status"),
                        "blocking_axes": list(o.get("blocking_axes") or ()),
                        "objective_discrepancy": _scrub_text(o.get("objective_discrepancy") or "", max_chars=240),
                    })

    turns: list[dict[str, Any]] = []
    first_eval_turn: int | None = None
    first_physics_pass_turn: int | None = None
    first_submit_turn: int | None = None
    error_turns: list[int] = []
    visual_show_turns: list[int] = []

    for idx, rec in enumerate(rows, start=1):
        res = rec.get("result") if isinstance(rec.get("result"), Mapping) else {}
        art_raw = rec.get("artifacts_dir")
        art_dir = Path(str(art_raw)) if isinstance(art_raw, str) and art_raw.strip() else None

        code_txt = ""
        full_stdout = ""
        full_err = str(res.get("error") or "")
        images_cnt = 0
        submission_obj = res.get("submission") if isinstance(res.get("submission"), Mapping) else None
        usage_trace = res.get("usage_trace") if isinstance(res.get("usage_trace"), Mapping) else {}

        if art_dir is not None and art_dir.is_dir() and not art_dir.is_symlink():
            code_p = art_dir / "CODE.py"
            if code_p.is_file() and not code_p.is_symlink():
                try:
                    code_txt = code_p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    code_txt = ""
            res_full_p = art_dir / "RESULT_FULL.json"
            if res_full_p.is_file() and not res_full_p.is_symlink():
                try:
                    rf = json.loads(res_full_p.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(rf, Mapping):
                        if isinstance(rf.get("stdout"), str):
                            full_stdout = rf["stdout"]
                        if isinstance(rf.get("error"), str) and rf["error"]:
                            full_err = rf["error"]
                        if isinstance(rf.get("images"), list):
                            images_cnt = len(rf["images"])
                        elif isinstance(rf.get("total_available_images"), int):
                            images_cnt = int(rf["total_available_images"])
                        if submission_obj is None and isinstance(rf.get("submission"), Mapping):
                            submission_obj = rf["submission"]
                        if not usage_trace and isinstance(rf.get("usage_trace"), Mapping):
                            usage_trace = rf["usage_trace"]
                except (OSError, ValueError, json.JSONDecodeError):
                    pass

        if not full_stdout and isinstance(res.get("stdout"), str):
            full_stdout = res["stdout"]
        if images_cnt == 0 and isinstance(res.get("images"), list):
            images_cnt = len(res["images"])

        status = str(res.get("status") or "unknown")
        cands = int(res.get("controlled_candidates") or usage_trace.get("candidates_evaluated") or 0)
        steps = int(res.get("controlled_steps") or 0)
        wall_s = round(float(res.get("wall_s") or 0.0), 3)
        has_eval = cands > 0 or ("eval_native" in code_txt) or ("[eval]" in full_stdout)
        if has_eval and first_eval_turn is None:
            first_eval_turn = idx

        # Detect physics pass on this turn (eval stdout or submitted RolloutResult posture_review / qualified flag).
        turn_phys_pass = False
        if has_eval and _EVAL_PASS_LINE_RE.search(full_stdout):
            turn_phys_pass = True
        if isinstance(submission_obj, Mapping):
            if submission_obj.get("physics_qualified") is True or submission_obj.get("qualified") is True:
                turn_phys_pass = True
        if turn_phys_pass and first_physics_pass_turn is None:
            first_physics_pass_turn = idx

        submitted = bool(usage_trace.get("candidate_submitted") or submission_obj is not None)
        if submitted and first_submit_turn is None:
            first_submit_turn = idx
        if status != "ok" or bool(full_err.strip()):
            error_turns.append(idx)
        if images_cnt > 0 or ".show(" in code_txt:
            visual_show_turns.append(idx)

        max_valid_s: float | None = None
        for m in _MAX_VALID_RE.finditer(full_stdout):
            try:
                v = float(m.group(1))
                if max_valid_s is None or v > max_valid_s:
                    max_valid_s = round(v, 4)
            except ValueError:
                pass

        turns.append({
            "turn": idx,
            "call_id": str(rec.get("call_id") or ""),
            "status": status,
            "wall_s": wall_s,
            "llm_wait_s": tx_llm_wait_by_turn.get(idx),
            "controlled_candidates": cands,
            "controlled_steps": steps,
            "has_eval": has_eval,
            "eval_physics_passed": turn_phys_pass,
            "max_valid_s_observed": max_valid_s,
            "images_count": images_cnt,
            "submitted": submitted,
            "help_queries": list(usage_trace.get("help_queries") or ())[:10],
            "desk_read": list(usage_trace.get("desk_files_read") or ())[:10],
            "desk_imported": list(usage_trace.get("desk_modules_imported") or ())[:10],
            "ext_methods_called": list(usage_trace.get("ext_methods_called") or ())[:12],
            "kin_methods_called": list(usage_trace.get("kin_methods_called") or ())[:12],
            "code": _scrub_text(code_txt, max_chars=max_code_chars),
            "stdout": _summarize_stdout(full_stdout, max_chars=max_stdout_chars),
            "error": _scrub_text(full_err, max_chars=1200) if full_err.strip() else "",
        })

    sc = session_cost if isinstance(session_cost, Mapping) else {}
    raw_turns = sc.get("turns_completed")
    if raw_turns is None:
        raw_turns = sc.get("turns")
    total_turns_reported = int(raw_turns) if isinstance(raw_turns, (int, float)) and not isinstance(raw_turns, bool) and int(raw_turns) > 0 else len(turns)
    prep_turns = (first_eval_turn - 1) if first_eval_turn is not None else len(turns)
    visual_polish_turns = (
        max(0, total_turns_reported - first_physics_pass_turn)
        if first_physics_pass_turn is not None
        else None
    )
    raw_svc = sc.get("solve_visual_checks_run")
    svc_count = int(raw_svc) if isinstance(raw_svc, (int, float)) and not isinstance(raw_svc, bool) else len(tx_svc_events)
    llm_wait_val = sc.get("llm_wait_s")
    if llm_wait_val is None and isinstance(sc.get("timing_breakdown"), Mapping):
        orch_st = sc["timing_breakdown"].get("orchestrator_stages")
        if isinstance(orch_st, Mapping):
            llm_wait_val = orch_st.get("llm_wait_s")

    phase_eff = {
        "cell_id": cell_id,
        "group": group,
        "case_id": case_id,
        "promotion_weight": 0.0,
        "python_turns_recorded": len(turns),
        "total_turns": total_turns_reported,
        "prep_turns_before_first_eval": prep_turns,
        "first_eval_turn": first_eval_turn,
        "first_physics_pass_turn": first_physics_pass_turn,
        "first_submit_turn": first_submit_turn,
        "error_turns": error_turns,
        "error_turn_count": len(error_turns),
        "visual_show_turns": visual_show_turns,
        "visual_polish_turns_after_first_phys": visual_polish_turns,
        "solve_visual_checks_run": svc_count,
        "llm_wait_s": llm_wait_val,
        "wall_s": sc.get("wall_s"),
        "stop_reason": sc.get("stop_reason"),
    }
    return {
        "phase_efficiency": phase_eff,
        "solve_visual_check_events": tx_svc_events,
        "turns": turns,
    }


def write_dev_solver_turn_timelines(
    *,
    pub_fb_dir: str | Path,
    eval_slug: str,
    scope: str,
    is_dev_scope: bool,
    per_case_entries: Sequence[Mapping[str, Any]],
    trials_jsonl_path: str | Path,
    transcripts_map: Mapping[str, Any] | None = None,
    max_code_chars: int = DEFAULT_SOLVER_MAX_CODE_CHARS,
    max_stdout_chars: int = DEFAULT_SOLVER_MAX_STDOUT_CHARS,
) -> dict[str, Any]:
    """Export dev-only per-arm cold-start Solver timelines and advisory phase-efficiency stats.

    Hard fail-closed isolation: refuses to export ANY turn timeline when ``is_dev_scope`` is
    False or ``scope`` is outside ``('dev_handoff', 'same_clip_handoff_check')``.
    """
    norm_scope = str(scope or "").strip().lower()
    if not is_dev_scope or norm_scope not in _DEV_ONLY_SCOPES:
        return {
            "exported": False,
            "reason": "non_dev_scope_blocked",
            "advisory_phase_efficiency": [],
            "timeline_files": {},
        }

    fb_dir = Path(pub_fb_dir).resolve()
    turns_dir = fb_dir / "turns"
    turns_dir.mkdir(parents=True, exist_ok=True)
    trials_p = Path(trials_jsonl_path)
    tx_map = transcripts_map or {}

    advisory_rows: list[dict[str, Any]] = []
    timeline_files: dict[str, dict[str, str]] = {}

    for cu in per_case_entries:
        cid = str(cu.get("case_id") or "")
        for grp in ("A", "B"):
            cell_id = str(cu.get(f"{grp}_cell_id") or f"{grp}:{cid}")
            sid = str(cu.get(f"{grp}_session_id") or "")
            sc = cu.get(f"{grp}_cost") if isinstance(cu.get(f"{grp}_cost"), Mapping) else {}
            tx_p = tx_map.get(cell_id) or tx_map.get(f"{grp}:{cid}")
            extracted = _extract_single_solver_timeline(
                trials_jsonl_path=trials_p,
                session_id_filter=sid,
                cell_id=cell_id,
                group=grp,
                case_id=cid,
                session_cost=sc,
                transcript_path=tx_p,
                max_code_chars=max_code_chars,
                max_stdout_chars=max_stdout_chars,
            )
            pe = extracted["phase_efficiency"]
            pe["physics_qualified"] = cu.get(f"{grp}_physics")
            pe["visual_verdict"] = cu.get(f"{grp}_visual")
            advisory_rows.append(pe)

            slug = _safe_cell_slug(cell_id)
            trace_name = f"{slug}_TRACE.jsonl"
            md_name = f"{slug}_TIMELINE.md"
            sandbox_trace_rel = f"feedback/loop_feedback/{eval_slug}/turns/{trace_name}"
            sandbox_md_rel = f"feedback/loop_feedback/{eval_slug}/turns/{md_name}"
            pe["sandbox_trace_jsonl"] = sandbox_trace_rel
            pe["sandbox_timeline_md"] = sandbox_md_rel
            timeline_files[cell_id] = {
                "trace_jsonl": sandbox_trace_rel,
                "timeline_md": sandbox_md_rel,
            }

            turns = extracted["turns"]
            _atomic_write_text(
                turns_dir / trace_name,
                ("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n") if turns else "",
            )

            md_lines = [
                f"# Cold-Start Solver Turn Timeline (`{cell_id}`)",
                "",
                f"- **Outcome**: `physics={pe['physics_qualified']}`, `visual={pe['visual_verdict']}`, `stop={pe['stop_reason']}`",
                f"- **Advisory Phase Efficiency (`promotion_weight=0.0`)**: "
                f"`total_turns={pe['total_turns']}`, `prep_before_eval={pe['prep_turns_before_first_eval']}`, "
                f"`first_eval_turn={pe['first_eval_turn']}`, `first_physics_pass_turn={pe['first_physics_pass_turn']}`, "
                f"`first_submit_turn={pe['first_submit_turn']}`, `error_turns={pe['error_turns']}`, "
                f"`visual_show_turns={pe['visual_show_turns']}`, `solve_visual_checks_run={pe['solve_visual_checks_run']}`",
                "",
                "## Turn Summary",
                "",
                "| Turn | Status | Cands | EvalPass | Imgs | Sub | Ext/Desk | Highlight |",
                "|---:|---|---:|---|---:|---|---|---|",
            ]
            for t in turns:
                ext_tag = ",".join(t["ext_methods_called"] or t["desk_imported"] or t["desk_read"])[:36]
                hl = ""
                if t["error"]:
                    hl = t["error"].splitlines()[-1].strip()[:100]
                elif t["stdout"]:
                    for ln in t["stdout"].splitlines():
                        if _EVAL_SIGNAL_LINE_RE.search(ln):
                            hl = ln.strip()[:100]
                            break
                    if not hl:
                        hl = t["stdout"].splitlines()[0].strip()[:100]
                elif t["code"]:
                    hl = t["code"].splitlines()[0].strip()[:100]
                hl = hl.replace("|", "\\|")
                md_lines.append(
                    f"| {t['turn']} | `{t['status']}` | {t['controlled_candidates']} | `{t['eval_physics_passed']}` | "
                    f"{t['images_count']} | `{t['submitted']}` | `{ext_tag}` | `{hl}` |"
                )
            if extracted["solve_visual_check_events"]:
                md_lines.extend(["", "## Pre-Stop / Post-Submit Visual Self-Check Events"])
                for ev in extracted["solve_visual_check_events"]:
                    md_lines.append(
                        f"- Turn `{ev['turn']}`: status=`{ev['status']}`, axes=`{ev['blocking_axes']}`, "
                        f"note={ev['objective_discrepancy']}"
                    )
            md_lines.extend(["", "## Per-Turn Code & Output"])
            for t in turns:
                md_lines.append(
                    f"### Turn {t['turn']} (`{t['status']}` | wall=`{t['wall_s']}s` | cands=`{t['controlled_candidates']}` | "
                    f"imgs=`{t['images_count']}` | sub=`{t['submitted']}`)"
                )
                if t["help_queries"]:
                    md_lines.append(f"- help_queries: `{t['help_queries']}`")
                if t["ext_methods_called"] or t["desk_read"] or t["desk_imported"]:
                    md_lines.append(
                        f"- desk/ext: `read={t['desk_read']}`, `imported={t['desk_imported']}`, `ext={t['ext_methods_called']}`"
                    )
                if t["code"]:
                    md_lines.extend(["```python", t["code"], "```"])
                if t["stdout"]:
                    md_lines.extend(["```text", t["stdout"], "```"])
                if t["error"]:
                    md_lines.extend(["```text", f"ERROR:\n{t['error']}", "```"])
                md_lines.append("")
            _atomic_write_text(turns_dir / md_name, "\n".join(md_lines) + "\n")

    return {
        "exported": True,
        "advisory_phase_efficiency": advisory_rows,
        "timeline_files": timeline_files,
    }


__all__ = [
    "DEFAULT_PASS2_MAX_CODE_CHARS",
    "DEFAULT_PASS2_MAX_STDOUT_CHARS",
    "DEFAULT_PASS2_MAX_TURNS",
    "DEFAULT_SOLVER_MAX_CODE_CHARS",
    "DEFAULT_SOLVER_MAX_STDOUT_CHARS",
    "extract_pass2_turn_trace",
    "write_dev_solver_turn_timelines",
    "write_pass2_turn_traces",
]
