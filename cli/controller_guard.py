"""One local controller per formal run; lock lifetime encloses Node process."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")

DEFAULT_RESUME_PROMPT = (
    "Resume this same formal run. Read saved repair job status, the authoritative committed head, "
    "and any decision snapshot. Preserve request/job identities, actual head, scoped evidence and consumed budget. "
    "Do not repeat completed execution or perception. If the committed head has not yet reached task_end, "
    "CONTINUE advancing from the current committed head until task_end is reached and finish completes "
    "independent unassisted replay."
)


def _is_executable_file(path: str | Path | None) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def resolve_node_binary(
    cfg: dict | None = None,
    env: dict[str, str] | None = None,
    *,
    cli_node: str | None = None,
    base_dir: str | Path | None = None,
) -> str:
    """Resolve Node.js binary from --node, NODE_BIN, cfg.node_path, TRAJECTORY_NODE_BIN, or PATH."""
    cfg = cfg if isinstance(cfg, dict) else {}
    env = os.environ if env is None else env

    if cli_node:
        expanded = os.path.expandvars(os.path.expanduser(str(cli_node)))
        candidate = (
            os.path.abspath(str(Path(base_dir) / expanded))
            if base_dir and not os.path.isabs(expanded)
            else os.path.abspath(expanded)
        )
        if not _is_executable_file(candidate):
            raise SystemExit(f"Configured --node is not an executable file: {candidate}")
        return candidate

    env_node = env.get("NODE_BIN")
    if env_node:
        candidate = os.path.abspath(os.path.expandvars(os.path.expanduser(env_node)))
        if not _is_executable_file(candidate):
            raise SystemExit(f"NODE_BIN is not an executable file: {candidate}")
        return candidate

    cfg_node = cfg.get("node_path")
    if cfg_node:
        expanded = os.path.expandvars(os.path.expanduser(str(cfg_node)))
        candidate = (
            os.path.abspath(str(Path(base_dir) / expanded))
            if base_dir and not os.path.isabs(expanded)
            else os.path.abspath(expanded)
        )
        if not _is_executable_file(candidate):
            raise SystemExit(f"Configured cfg.node_path is not an executable file: {candidate}")
        return candidate

    legacy_env_node = env.get("TRAJECTORY_NODE_BIN")
    if legacy_env_node:
        candidate = os.path.abspath(os.path.expandvars(os.path.expanduser(legacy_env_node)))
        if not _is_executable_file(candidate):
            raise SystemExit(f"TRAJECTORY_NODE_BIN is not an executable file: {candidate}")
        return candidate

    found = shutil.which("node", path=env.get("PATH"))
    if found and _is_executable_file(found):
        return os.path.abspath(found)

    raise SystemExit(
        "Could not locate an executable node binary. Checked --node, NODE_BIN, cfg.node_path, "
        "TRAJECTORY_NODE_BIN, and PATH."
    )


def sanitize_proxy_for_log(proxy: str | None) -> str:
    if not proxy or not isinstance(proxy, str) or not proxy.strip():
        return "none"
    raw = proxy.strip()
    parsed = urlsplit(raw if "://" in raw else "http://" + raw)
    host = parsed.hostname
    if not host:
        return "configured(unparsed)"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        return "configured(unparsed)"
    return f"{host}:{port}" if port is not None else host


def _normalize_no_proxy(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return ",".join(items)
    if isinstance(value, str):
        return value.strip()
    return None


def build_controller_env(cfg: dict, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    network = cfg.get("network") if isinstance(cfg.get("network"), dict) else {}
    has_proxy_key = "proxy" in network
    raw_proxy = network.get("proxy")
    proxy = raw_proxy.strip() if isinstance(raw_proxy, str) else ""
    if proxy:
        for key in PROXY_ENV_KEYS:
            env[key] = proxy
        env["NODE_USE_ENV_PROXY"] = "1"
    elif has_proxy_key and raw_proxy == "":
        for key in PROXY_ENV_KEYS:
            env.pop(key, None)
        env.pop("NODE_USE_ENV_PROXY", None)
    else:
        for key in PROXY_ENV_KEYS:
            if env.get(key) == "":
                env.pop(key, None)

    cfg_no_proxy = _normalize_no_proxy(network.get("no_proxy"))
    if cfg_no_proxy is not None:
        if cfg_no_proxy:
            env["NO_PROXY"] = cfg_no_proxy
            env["no_proxy"] = cfg_no_proxy
        else:
            env.pop("NO_PROXY", None)
            env.pop("no_proxy", None)
    else:
        inherited_no_proxy = env.get("NO_PROXY") or env.get("no_proxy")
        if inherited_no_proxy:
            env["NO_PROXY"] = inherited_no_proxy
            env["no_proxy"] = inherited_no_proxy

    extra_ca = env.get("NODE_EXTRA_CA_CERTS")
    if extra_ca is not None and not Path(os.path.expandvars(os.path.expanduser(extra_ca))).is_file():
        env.pop("NODE_EXTRA_CA_CERTS", None)
    return env


def effective_proxy_from_env(env: dict[str, str]) -> str | None:
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        val = env.get(key)
        if val:
            return val
    return None


def resolve_opening_overview_images(cfg: dict, root: str | Path) -> list[Path]:
    raw = cfg.get("opening_overview_images") if isinstance(cfg, dict) else None
    if not isinstance(raw, (list, tuple)):
        return []
    root_dir = Path(root).resolve()
    parent_raw = cfg.get("parent_run_dir")
    parent_dir = Path(parent_raw).resolve() if isinstance(parent_raw, str) and parent_raw.strip() else None
    resolved: list[Path] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        cand = Path(item.strip())
        if not cand.is_absolute():
            local_cand = (root_dir / cand).resolve()
            if local_cand.is_file():
                cand = local_cand
            elif parent_dir is not None and (parent_dir / cand).resolve().is_file():
                cand = (parent_dir / cand).resolve()
            else:
                cand = local_cand
        else:
            cand = cand.resolve()
        if cand.is_file():
            key = str(cand)
            if key not in seen:
                seen.add(key)
                resolved.append(cand)
    return resolved


RELAY_HANDOFF_MAX_BYTES = 6144
_RELAY_PATH_SCRUB_RE = re.compile(r"/(?:Users|root|home)/[^\s\"')\],;}]*")
# Aligned 1:1 with frozen pi/session.mjs:HANDOFF_LIMITS schema constants.
RELAY_HANDOFF_LIMITS = {
    "max_frontier_checkpoints": 2,
    "max_brief_chars": 4096,
    "max_active_candidate_refs": 6,
    "max_falsified_hypotheses": 6,
    "max_evidence_refs_per_hypothesis": 4,
    "max_next_experiment_chars": 320,
    "max_hypothesis_chars": 240,
    "max_ref_chars": 200,
    "max_ref_note_chars": 100,
    "max_ref_field_chars": 80,
}


def _scrub_handoff_str(value: object, max_chars: int | None = None) -> str:
    text = _RELAY_PATH_SCRUB_RE.sub("[PATH]", str(value or "")).strip()
    if max_chars is not None and len(text) > max_chars:
        return text[: max(0, max_chars - 3)].rstrip() + "..."
    return text


def build_relay_handoff_prompt(handoff_path: Path, *, max_bytes: int = RELAY_HANDOFF_MAX_BYTES) -> str:
    if not handoff_path.is_file():
        raise SystemExit(f"Explicit --relay-handoff does not exist: {handoff_path}")
    raw_text = handoff_path.read_text(encoding="utf-8")
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in --relay-handoff {handoff_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise SystemExit(f"--relay-handoff must contain a JSON object: {handoff_path}")

    frontier = []
    for item in list(doc.get("frontier_checkpoints") or ())[: RELAY_HANDOFF_LIMITS["max_frontier_checkpoints"]]:
        if isinstance(item, dict):
            frontier.append({
                "checkpoint_id": item.get("checkpoint_id"),
                "revision": item.get("revision"),
                "reference_time_s": item.get("reference_time_s"),
                "active_issue": _scrub_handoff_str(item.get("active_issue"), RELAY_HANDOFF_LIMITS["max_hypothesis_chars"])
                if item.get("active_issue")
                else None,
            })

    active_refs = []
    for item in list(doc.get("active_candidate_refs") or ())[: RELAY_HANDOFF_LIMITS["max_active_candidate_refs"]]:
        if isinstance(item, dict):
            active_refs.append({
                k: _scrub_handoff_str(
                    v,
                    RELAY_HANDOFF_LIMITS["max_ref_note_chars"]
                    if k in ("note", "label")
                    else RELAY_HANDOFF_LIMITS["max_ref_field_chars"],
                )
                for k, v in item.items()
                if v is not None
            })
        elif item is not None:
            active_refs.append(_scrub_handoff_str(item, RELAY_HANDOFF_LIMITS["max_ref_chars"]))

    falsified = []
    for item in list(doc.get("falsified_hypotheses") or ())[: RELAY_HANDOFF_LIMITS["max_falsified_hypotheses"]]:
        if isinstance(item, dict):
            falsified.append({
                "hypothesis": _scrub_handoff_str(item.get("hypothesis"), RELAY_HANDOFF_LIMITS["max_hypothesis_chars"]),
                "evidence_refs": [
                    _scrub_handoff_str(r, RELAY_HANDOFF_LIMITS["max_ref_field_chars"])
                    for r in list(item.get("evidence_refs") or ())[: RELAY_HANDOFF_LIMITS["max_evidence_refs_per_hypothesis"]]
                ],
            })
        elif item is not None:
            falsified.append(_scrub_handoff_str(item, RELAY_HANDOFF_LIMITS["max_hypothesis_chars"]))

    next_exp = (
        _scrub_handoff_str(doc.get("next_discriminating_experiment"), RELAY_HANDOFF_LIMITS["max_next_experiment_chars"])
        if doc.get("next_discriminating_experiment")
        else None
    )
    brief = _scrub_handoff_str(doc.get("handoff_brief"), RELAY_HANDOFF_LIMITS["max_brief_chars"]) if doc.get("handoff_brief") else ""

    summary_obj = {
        "schema": "trajectory.relay_handoff_prompt.v1",
        "relay_reason": _scrub_handoff_str(doc.get("relay_reason"), RELAY_HANDOFF_LIMITS["max_ref_field_chars"]),
        "trigger_kind": _scrub_handoff_str(doc.get("trigger_kind"), RELAY_HANDOFF_LIMITS["max_ref_field_chars"]),
        "head_revision": doc.get("head_revision"),
        "head_reference_time_s": doc.get("head_reference_time_s"),
        "checkpoint_id": doc.get("checkpoint_id"),
        "pending_execution": doc.get("pending_execution"),
        "frontier_checkpoints": frontier,
        "active_candidate_refs": active_refs,
        "falsified_hypotheses": falsified,
        "next_discriminating_experiment": next_exp,
    }
    header = (
        "Fresh relay controller session initialized from authoritative head ledger and bounded handoff.\n"
        "Continue from the current committed head until task_end is reached and finish completes independent unassisted replay.\n\n"
    )

    def _render(cur_brief: str) -> str:
        payload = dict(summary_obj)
        if cur_brief:
            payload["handoff_brief"] = cur_brief
        return header + json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    prompt_text = _render(brief)
    while len(prompt_text.encode("utf-8")) > max_bytes and brief:
        excess = len(prompt_text.encode("utf-8")) - max_bytes
        cut = max(1, min(len(brief), max(RELAY_HANDOFF_LIMITS["max_ref_field_chars"], excess // 2)))
        brief = brief[: max(0, len(brief) - cut)].rstrip()
        if brief:
            brief = brief + "..."
        prompt_text = _render(brief)

    while len(prompt_text.encode("utf-8")) > max_bytes:
        if summary_obj.get("falsified_hypotheses"):
            summary_obj["falsified_hypotheses"].pop()
        elif summary_obj.get("active_candidate_refs"):
            summary_obj["active_candidate_refs"].pop()
        elif summary_obj.get("next_discriminating_experiment"):
            summary_obj["next_discriminating_experiment"] = None
        else:
            prompt_text = prompt_text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
            break
        prompt_text = _render("")
    return prompt_text


def main(argv_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Guardian launcher for the Pi Pass 2 controller.")
    parser.add_argument("--session", required=True, help="Path to SESSION.json")
    parser.add_argument("--resume", action="store_true", help="Resume an existing session")
    parser.add_argument("--prompt-file", default=None, help="Explicit prompt file to launch with (overrides DEFAULT_RESUME_PROMPT on --resume)")
    parser.add_argument("--relay-handoff", default=None, help="Path to SESSION_HANDOFF.json for bounded fresh relay prompt")
    parser.add_argument("--use-run-prompt", action="store_true", help="On --resume, read <run_dir>/PROMPT.txt instead of DEFAULT_RESUME_PROMPT")
    parser.add_argument("--node", default=None, help="Explicit path to Node.js >=22.19 executable")
    args = parser.parse_args(argv_list)

    session = Path(args.session).resolve()
    root = session.parent
    repo_root = Path(__file__).resolve().parents[1]
    session_bytes = session.read_bytes()
    cfg = json.loads(session_bytes)

    lock = Path(cfg.get("controller_lock_path", str(root / ".controller.lock"))).open("a", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise SystemExit("A controller already holds this run") from exc

    try:
        if session.read_bytes() != session_bytes:
            raise SystemExit("Session changed while acquiring controller ownership")

        if cfg.get("controller_mode") == "rule":
            raise SystemExit("controller_mode='rule' has been removed; use default LLM controller (pi/run.mjs)")
        if args.prompt_file:
            explicit_prompt_p = Path(args.prompt_file).resolve()
            if not explicit_prompt_p.is_file():
                raise SystemExit(f"Explicit --prompt-file does not exist: {explicit_prompt_p}")
            prompt = explicit_prompt_p.read_text(encoding="utf-8")
            if not prompt.strip():
                raise SystemExit(f"Explicit --prompt-file is empty: {explicit_prompt_p}")
        elif args.relay_handoff:
            prompt = build_relay_handoff_prompt(Path(args.relay_handoff).resolve(), max_bytes=RELAY_HANDOFF_MAX_BYTES)
        elif args.resume:
            run_prompt_p = root / "PROMPT.txt"
            prompt = run_prompt_p.read_text(encoding="utf-8") if args.use_run_prompt else DEFAULT_RESUME_PROMPT
        else:
            prompt = (root / "PROMPT.txt").read_text(encoding="utf-8")
        opening_images = (
            []
            if (
                args.resume
                or args.relay_handoff
                or cfg.get("restore_from_head") is True
                or bool(str(cfg.get("restore_episode_id") or "").strip())
            )
            else resolve_opening_overview_images(cfg, root)
        )

        launch_id = uuid.uuid4().hex
        launch_dir = root / "controller_launches" / launch_id
        launch_dir.mkdir(parents=True, exist_ok=False)
        frozen_session = launch_dir / "SESSION.json"
        prompt_path = launch_dir / "PROMPT.txt"
        receipt_path = launch_dir / "RECEIPT.json"
        frozen_session.write_bytes(session_bytes)
        prompt_path.write_text(prompt, encoding="utf-8")

        receipt = {
            "schema": "trajectory.controller_launch.v1",
            "launch_id": launch_id,
            "owner_pid": os.getpid(),
            "session_path": str(session),
            "session_sha256": hashlib.sha256(session_bytes).hexdigest(),
            "prompt_path": str(prompt_path),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "release_id": cfg["release"]["release_id"],
            "run_id": cfg["run_id"],
            "resume": args.resume,
            "opening_images": [str(p) for p in opening_images],
        }
        receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")

        env = build_controller_env(cfg)
        node_bin = resolve_node_binary(cfg, env, cli_node=args.node, base_dir=root)
        sys.stderr.write(f"[controller_guard] node={node_bin} proxy={sanitize_proxy_for_log(effective_proxy_from_env(env))}\n")
        sys.stderr.flush()

        argv = [
            node_bin,
            "--import",
            str(repo_root / "pi/network-diagnostics.mjs"),
            str(repo_root / "pi/run.mjs"),
            "--config",
            str(session),
            "--prompt-file",
            str(prompt_path),
            "--launch-receipt",
            str(receipt_path),
        ]
        for img_path in opening_images:
            argv.extend(["--image", str(img_path)])
        if args.resume:
            argv.append("--resume")
        if args.relay_handoff:
            argv.append("--relay")

        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL)
        status = {
            "status": "launching",
            "guardian_pid": os.getpid(),
            "controller_pid": proc.pid,
            "run_id": cfg["run_id"],
            "release_id": cfg["release"]["release_id"],
            "launch_receipt": str(receipt_path),
            "started_unix_s": time.time(),
            "resume": args.resume,
            "runtime_validation": "not_reported",
            "ready_receipt_path": str(root / "CONTROLLER_READY.json"),
        }
        (root / "CONTROLLER.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        result = proc.wait()
        controller_path = root / "CONTROLLER.json"
        existing_controller: dict[str, Any] = {}
        if controller_path.is_file():
            try:
                loaded = json.loads(controller_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing_controller = loaded
            except (OSError, json.JSONDecodeError):
                existing_controller = {}
        merged_status = {**existing_controller, **status}
        merged_status.update(
            status="returned" if result == 0 else "failed",
            returncode=result,
            finished_unix_s=time.time(),
        )
        controller_path.write_text(json.dumps(merged_status, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(result)
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        finally:
            lock.close()


if __name__ == "__main__":
    main()
