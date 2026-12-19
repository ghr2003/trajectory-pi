"""Budget stop and breakpoint note helpers extracted for pass1/tools/video_pipeline.py."""
from __future__ import annotations

import json
from pathlib import Path


def _read_json(path: Path):
    return json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _resolve_root_run(local_run) -> Path:
    cur = Path(local_run).resolve()
    visited = {cur}
    while True:
        sess_path = cur / "SESSION.json"
        if not sess_path.is_file():
            return cur
        try:
            sess = _read_json(sess_path)
        except Exception:
            return cur
        parent_raw = sess.get("parent_run_dir") if isinstance(sess, dict) else None
        if not isinstance(parent_raw, str) or not parent_raw.strip():
            return cur
        parent = Path(parent_raw).resolve()
        if parent in visited:
            return cur
        visited.add(parent)
        cur = parent


def find_budget_stop(local_run: Path) -> Path | None:
    local = Path(local_run).resolve()
    root = _resolve_root_run(local)
    root_stop = root / "pi" / "BUDGET_STOP.json"
    if root_stop.is_file():
        return root_stop
    controllers_dir = root / "controllers"
    if controllers_dir.is_dir():
        for stop_path in sorted(controllers_dir.glob("*/pi/BUDGET_STOP.json")):
            if stop_path.is_file():
                return stop_path
    if local != root:
        local_stop = local / "pi" / "BUDGET_STOP.json"
        if local_stop.is_file():
            return local_stop
    return None


def breakpoint_note(focus: dict) -> str:
    head = focus["origin"]
    failure = focus.get("failure")
    detail = (
        f"First failed Native step {failure['native_step']} at reference {failure['reference_time_s']} s, "
        f"actual {failure['actual_time_s']} s, conditions {failure['conditions']}. "
        "Crossing triggers handoff. Verified continuation is reported separately."
        if failure else
        "No measured breakpoint. Check missing evidence or the available adjustment interval."
    )
    return "\n".join([
        f"Committed head rev {head['revision']} at reference {head['reference_time_s']} s, actual {head['actual_time_s']} s.",
        f"Stage 3 coverage {focus['coverage_reference_s']} s. Native observation {focus['observation']}. "
        f"Automatic prefix commit {focus['auto_committed']}.",
        f"Evidence batch {focus['batch_ref']}, candidate {focus['candidate_id']}.",
        f"Prefix selection {json.dumps(focus.get('selection', {}), sort_keys=True)}.",
        detail,
        'To request fresh geometry at this head, return a JSON block with "request_stage3_refinement" set to true.',
    ])
