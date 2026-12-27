"""Explicit Pass 2 run bootstrap; imports Pass 1 references and initializes GOAL_STATE without running physics."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def resolve_stop_after_reference_s(config: dict[str, Any], root: Path) -> float | None:
    raw = config.get("stop_after_reference_s")
    if raw is None and isinstance(config.get("repair"), dict):
        raw = config["repair"].get("stop_after_reference_s")
    if raw is None:
        prep_path = root / "PREPARE_REQUEST.json"
        if prep_path.is_file():
            try:
                prep_doc = json.loads(prep_path.read_text(encoding="utf-8"))
                if isinstance(prep_doc, dict):
                    raw = prep_doc.get("stop_after_reference_s")
                    if raw is None and isinstance(prep_doc.get("repair"), dict):
                        raw = prep_doc["repair"].get("stop_after_reference_s")
            except (OSError, ValueError, json.JSONDecodeError):
                raw = None
    if raw is None or raw is False or raw == "":
        return None
    if isinstance(raw, bool):
        raise ValueError("stop_after_reference_s must be a positive finite number")
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError("stop_after_reference_s must be a positive finite number")
    return val


def _atomic_write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def bootstrap_run(config: dict[str, Any], *, skip_python_check: bool = False) -> dict[str, Any]:
    if not isinstance(config, dict) or not config.get("run_root"):
        raise ValueError("Bootstrap config requires non-empty 'run_root'")
    root = Path(config["run_root"]).resolve()
    configured_py = config.get("python")
    if not skip_python_check and configured_py:
        if os.path.abspath(sys.executable) != os.path.abspath(str(configured_py)):
            raise ValueError("Configured Python environment differs")

    root.mkdir(parents=True, exist_ok=True)
    lock_file = (root / ".bootstrap.lock").open("a", encoding="utf-8")
    fcntl.flock(lock_file, fcntl.LOCK_EX)
    try:
        request_bytes = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        original = root / "BOOTSTRAP_REQUEST.json"
        created_request = not original.exists()
        if original.exists() and original.read_bytes() != request_bytes:
            raise ValueError("Run path already belongs to another bootstrap request")
        if created_request:
            with original.open("xb") as stream:
                stream.write(request_bytes)
                stream.flush()
                os.fsync(stream.fileno())

        complete = root / "BOOTSTRAP_COMPLETE.json"
        if complete.exists():
            return json.loads(complete.read_text(encoding="utf-8"))

        domain_path = root / "DOMAIN.json"
        repair_dir = root / "repair"
        ledger_dir = repair_dir / "ledger"
        goal_path_default = repair_dir / "GOAL_STATE.json"
        created_repair = not repair_dir.exists()
        created_ledger = not ledger_dir.exists()
        created_goal = not goal_path_default.exists()
        try:
            cfg = json.loads(request_bytes.decode("utf-8"))
            stop_after_s = resolve_stop_after_reference_s(cfg, root)
            if stop_after_s is not None:
                cfg["stop_after_reference_s"] = stop_after_s
                if isinstance(cfg.get("repair"), dict):
                    cfg["repair"]["stop_after_reference_s"] = stop_after_s

            task_end_s: float | None = None
            task_end_src: str | None = None
            try:
                from harness.task_clock import resolve_frozen_task_end_reference_s  # type: ignore[import-not-found]
                task_end_s, task_end_src = resolve_frozen_task_end_reference_s(cfg, root=root, inputs=cfg.get("inputs"))
            except ImportError:
                raw_te = cfg.get("task_end_reference_s")
                task_end_s = float(raw_te) if raw_te is not None else None
                task_end_src = "config:task_end_reference_s" if task_end_s is not None else None
            if task_end_s is not None:
                cfg["task_end_reference_s"] = float(task_end_s)
                if isinstance(cfg.get("repair"), dict):
                    cfg["repair"]["task_end_reference_s"] = float(task_end_s)

            _atomic_write_json(domain_path, cfg)

            ssh_cfg = cfg.get("ssh")
            ssh_host = ssh_cfg.get("host") if isinstance(ssh_cfg, dict) else None
            compute_cfg = cfg.get("compute")
            compute_host = compute_cfg.get("host") if isinstance(compute_cfg, dict) else None
            is_ssh_proxy = (
                (isinstance(ssh_host, str) and bool(ssh_host.strip()))
                or (
                    isinstance(compute_host, str)
                    and bool(compute_host.strip())
                    and compute_host.strip().lower() not in ("local", "localhost", "127.0.0.1", "::1")
                )
            )
            if not is_ssh_proxy and isinstance(cfg.get("repair"), dict) and cfg["repair"].get("experiment_protocol_ref"):
                try:
                    from harness.execution_ops import validate_frozen_protocol_authority  # type: ignore[import-not-found]
                    from harness.service import DomainTools  # type: ignore[import-not-found]
                except ImportError:
                    pass
                else:
                    _boot_tools = DomainTools(domain_path)
                    try:
                        validate_frozen_protocol_authority(_boot_tools)
                    finally:
                        _boot_tools.close()

            description = str((cfg.get("repair") or {}).get("frozen_task_description") or cfg.get("goal") or "")
            root_goal_info = {
                "task_id": cfg.get("task_id", "task_default"),
                "run_id": cfg.get("run_id", "run_default"),
                "head_revision": 0,
                "frozen_task_description": description,
                "task_end_reference_s": float(task_end_s) if task_end_s is not None else None,
                "task_end_source": task_end_src,
                "stop_after_reference_s": stop_after_s,
            }

            goal_state_doc: dict[str, Any] | None = None
            try:
                from harness.goal import load_goal_state  # type: ignore[import-not-found]
                goal_state_doc = load_goal_state(root, init_if_missing=True, root_goal_info=root_goal_info)
            except ImportError:
                goal_path = root / "repair" / "GOAL_STATE.json"
                if not goal_path.exists():
                    goal_state_doc = {
                        "schema": "trajectory.goal_state.v1",
                        "head_revision": 0,
                        "physics_qualified_progress_s": 0.0,
                        "delivery_status": "in_progress",
                        "stop_target_s": stop_after_s,
                        "stop_target_reached": False,
                        "ready_for_finish": False,
                        "finished": False,
                        "root_goal": root_goal_info,
                        "operational_goals": [],
                        "goal_evidence_progress": {
                            "evidenced_goals": 0,
                            "total_operational_goals": 0,
                            "triad_verified_goals": 0,
                            "triad_verified_goal_ids": [],
                        },
                        "solver_hypotheses": [],
                    }
                    _atomic_write_json(goal_path, goal_state_doc)

            result = {
                "schema": "trajectory.bootstrap_complete.v1",
                "config": str(domain_path),
                "run_root": str(root),
                "run_id": cfg.get("run_id"),
                "task_id": cfg.get("task_id"),
                "formal_start": "formal_reset",
                "experiment_started": False,
                "goal_initialized": goal_state_doc is not None,
            }
            if stop_after_s is not None:
                result["stop_after_reference_s"] = stop_after_s
            _atomic_write_json(complete, result)
            return result
        except Exception:
            if created_request and not complete.exists():
                original.unlink(missing_ok=True)
                domain_path.unlink(missing_ok=True)
                if created_goal:
                    goal_path_default.unlink(missing_ok=True)
                if created_ledger and ledger_dir.exists():
                    shutil.rmtree(ledger_dir, ignore_errors=True)
                if created_repair and repair_dir.is_dir():
                    try:
                        repair_dir.rmdir()
                    except OSError:
                        pass
            raise
    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Initialize a Pass 2 run directory from bootstrap config JSON.")
    parser.add_argument("--config", default=None, help="Path to bootstrap JSON (defaults to stdin)")
    parser.add_argument("--skip-python-check", action="store_true", help="Skip strict sys.executable match check")
    args = parser.parse_args(argv)

    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    else:
        cfg = json.load(sys.stdin)
    res = bootstrap_run(cfg, skip_python_check=args.skip_python_check)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
