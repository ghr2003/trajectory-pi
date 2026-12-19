"""JSON-RPC 2.0 daemon and CLI entry for Harness (`python -B -m harness.rpc_server`)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if os.environ["MUJOCO_GL"] in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import argparse
import json
from pathlib import Path
import time
import traceback
from typing import Any, Mapping

import core  # noqa: F401
from trajectory_protocol.bindings import canonical
from trajectory_protocol.errors import ProtocolError
from trajectory_protocol.validation import strict_loads

from .receipts import build_validation_receipt, resolve_release_metadata
from .service import DomainDaemon, DomainTools, catalog


def _failure_report(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, ProtocolError) and isinstance(getattr(exc, "report", None), dict):
        report = dict(exc.report)
        if report.get("kind") == "invalid_parameters":
            report.setdefault("stage", "validation")
        return report
    code = getattr(exc, "code", None)
    kind = "missing_input" if isinstance(exc, FileNotFoundError) else "tool_error"
    kind = {
        "invalid_request": "invalid_parameters",
        "invalid_parameters": "invalid_parameters",
        "schema_mismatch": "invalid_parameters",
        "capability_unavailable": "backend_unavailable",
        "resource_missing": "missing_input",
    }.get(code, kind)
    report = {
        "kind": kind,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "code": code,
    }
    if kind == "invalid_parameters":
        report["stage"] = "validation"
    return report


def dispatch(tools: DomainTools, request: Mapping[str, Any], *, budget: bool = False) -> dict[str, Any]:
    began = time.monotonic()
    try:
        if budget:
            ledger = tools.ledger
            op = request["operation"]
            if op == "reserve":
                val = ledger.reserve(request["operation_id"], request["upper_bound"])
            elif op == "started":
                val = ledger.budget_started(request["reservation"])
            elif op == "settle":
                val = ledger.settle(
                    request["reservation"],
                    request["measured_usage"],
                    request["evidence_ref"],
                    usage_uncertain=bool(request.get("usage_uncertain", False)),
                )
            elif op == "reconcile":
                val = ledger.reconcile(request["reservation"], request["recovery_evidence"])
            elif op == "remaining":
                val = ledger.remaining()
            elif op == "stop":
                val = ledger.request_stop(request["operation_id"])
            elif op == "stop_status":
                val = ledger.stop_status()
            else:
                raise ValueError(f"Unknown internal budget operation {op!r}")
            result: dict[str, Any] = {
                "content": [{"type": "text", "text": json.dumps(val, ensure_ascii=False, allow_nan=False)}],
                "details": {},
                "isError": False,
            }
        elif request.get("name") == "internal_repair_read":
            val = tools.internal_repair_read(request.get("parameters") or {})
            result = val
        elif request.get("name") == "internal_repair_goal":
            val = tools.internal_repair_goal(request.get("parameters") or {})
            result = {
                "content": [{"type": "text", "text": json.dumps(val, ensure_ascii=False, allow_nan=False)}],
                "details": {},
                "isError": not bool(val.get("ok", True)),
            }
        else:
            result = tools.call(
                str(request["name"]),
                request.get("parameters") or {},
                str(request.get("call_id") or "call_default"),
            )
    except Exception as exc:
        err = _failure_report(exc)
        err["traceback"] = traceback.format_exc()
        result = {
            "isError": True,
            "content": [{"type": "text", "text": json.dumps({"error": err}, ensure_ascii=False, allow_nan=False)}],
            "details": {},
        }

    if result.get("isError") and tools is not None and request.get("call_id") and request.get("name"):
        try:
            err_doc = json.loads(result["content"][0]["text"]).get("error") or {}
            if err_doc.get("stage") == "validation":
                req_params = request.get("parameters") if isinstance(request.get("parameters"), Mapping) else {}
                ep_id = str(req_params.get("episode_id")) if req_params.get("episode_id") else None
                result.setdefault("details", {})["validation_receipt"] = build_validation_receipt(
                    tools,
                    release_id=tools.release_id,
                    call_id=str(request["call_id"]),
                    tool_name=str(request["name"]),
                    request_payload=request,
                    error_doc=err_doc,
                    episode_id=ep_id,
                )
        except (ValueError, OSError) as exc:
            result.setdefault("details", {})["validation_receipt_error"] = str(exc)

    result["transport_measurements"] = {"remote_compute_ms": (time.monotonic() - began) * 1000.0}
    enc_t0 = time.monotonic()
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    result["transport_measurements"]["encode_ms"] = (time.monotonic() - enc_t0) * 1000.0
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Authoritative Harness JSON-RPC server")
    parser.add_argument("--config")
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--budget", action="store_true")
    parser.add_argument("--release-info", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)

    if args.catalog:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
        print(canonical(catalog(cfg)).decode("utf-8"))
        return
    if args.release_info:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
        print(canonical(resolve_release_metadata(cfg, catalog(cfg))).decode("utf-8"))
        return
    if not args.config:
        raise ValueError("--config is required")

    if args.budget or args.once:
        raw = sys.stdin.buffer.read(1048577)
        if len(raw) > 1048576:
            raise ValueError("Request exceeds 1 MiB")
        request = strict_loads(raw.decode("utf-8"))
        tools = DomainTools(args.config)
        print(json.dumps(dispatch(tools, request, budget=args.budget), ensure_ascii=False, allow_nan=False))
        return

    env_cfg = json.loads(Path(args.config).read_text(encoding="utf-8")).get("environment", {})
    for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
        if name in env_cfg:
            os.environ[name] = env_cfg[name]
    daemon = DomainDaemon(args.config)
    daemon.serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
