"""Local Mac Codex-subscription orchestrator for remote GPU Stage-F Scene Prelude repair.

Keeps ZERO OAuth credentials, ZERO API keys, and ZERO ``pi/node_modules`` on the remote GPU server:
  - Runs the VLM locally via ``verifier/llm_bridge_client.py`` -> local ``node pi/llm_bridge.mjs``
    using the user's ``openai-codex`` subscription (or optional ``openai`` API).
  - Drives remote ``python -m pass1.recon.scene_prelude_cli`` (pure Python + Blender 4.5 + MuJoCo)
    over SSH, fetching only the compact 3-panel comparison PNG per turn.
  - Once the remote read-only verifier certifies ``hard_passed == True``, optionally invokes
    ``scene_prelude_cli finalize`` to complete Stage 1 -> Stage 2 -> Stage 3 -> Pass-2 freeze.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence

from pass1.intake.policy import DEFAULT_RECON_POLICY
from pass1.recon.scene_prelude_agent import (
    SCENE_PRELUDE_SYSTEM_PROMPT,
    _canonical_op_signature,
    build_scene_prelude_prompt,
    parse_prelude_action,
)
from verifier.llm_bridge_client import invoke_vlm_request
from verifier.provider_auth import DEFAULT_PROVIDER, normalize_provider, resolve_codex_credential_path


_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_REMOTE_SECRET_SUFFIXES = (
    "_API_KEY",
    "_SECRET",
    "_SECRET_KEY",
    "_ACCESS_TOKEN",
    "_REFRESH_TOKEN",
    "_AUTH_TOKEN",
    "_BEARER_TOKEN",
    "_PASSWORD",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_AUTH_PATH",
)
_FORBIDDEN_REMOTE_SECRET_KEYS = frozenset(
    {
        "API_KEY",
        "AUTH_TOKEN",
        "ACCESS_TOKEN",
        "BEARER_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "CODEX_API_KEY",
        "CODEX_AUTH_PATH",
        "SECRET_KEY",
    }
)


def _validate_positive_timeout_s(val: Any, *, label: str) -> float:
    """SSOT validator for positive finite timeout seconds (rejects bool/np.bool_/None/non-numeric/non-finite/<=0)."""
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise ValueError(f"{label} must be a positive finite number (not bool), got {val!r}")
    if not isinstance(val, numbers.Real):
        raise ValueError(f"{label} must be a positive finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {val!r}")
    return fv


def _validate_positive_int(val: Any, *, label: str) -> int:
    """SSOT validator for positive integer turn/count bounds (rejects bool/np.bool_/float/None/<1)."""
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise ValueError(f"{label} must be a positive integer (not bool), got {val!r}")
    if not isinstance(val, numbers.Integral):
        raise ValueError(f"{label} must be a positive integer, got {val!r}")
    iv = int(val)
    if iv < 1:
        raise ValueError(f"{label} must be >= 1, got {val!r}")
    return iv


def _validate_ssh_host(host: str) -> str:
    h = str(host or "").strip()
    if not h or h.startswith("-") or any(ch.isspace() for ch in h):
        raise ValueError(f"Invalid SSH host identifier: {host!r}")
    return h


def _validate_remote_env(remote_env: Mapping[str, str] | None) -> dict[str, str]:
    """Validate remote shell env keys against injection and block secret/credential exfiltration to remote GPU."""
    out: dict[str, str] = {}
    for raw_k, raw_v in (remote_env or {}).items():
        key = str(raw_k)
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Unsafe remote environment variable name: {raw_k!r}")
        ku = key.upper()
        if ku in _FORBIDDEN_REMOTE_SECRET_KEYS or ku.endswith(_FORBIDDEN_REMOTE_SECRET_SUFFIXES):
            raise ValueError(
                f"Refusing to forward secret/credential environment variable {key!r} to remote GPU host"
            )
        out[key] = str(raw_v)
    return out


def _ssh_json(
    *,
    host: str,
    remote_python: str,
    remote_release_dir: str,
    cli_args: Sequence[str],
    remote_env: Mapping[str, str] | None = None,
    timeout_s: float = 300.0,
    allowed_returncodes: Sequence[int] = (0,),
) -> dict[str, Any]:
    safe_host = _validate_ssh_host(host)
    clean_env = _validate_remote_env(remote_env)
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in clean_env.items())
    arg_str = " ".join(shlex.quote(str(a)) for a in cli_args)
    remote_cmd = (
        f"cd {shlex.quote(remote_release_dir)} && "
        f"{env_prefix + ' ' if env_prefix else ''}"
        f"PYTHONPATH=. {shlex.quote(remote_python)} -B -m pass1.recon.scene_prelude_cli {arg_str}"
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=6",
            "--",
            safe_host,
            remote_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=float(timeout_s),
        check=False,
    )
    if proc.returncode not in tuple(int(c) for c in allowed_returncodes):
        raise RuntimeError(
            f"Remote scene_prelude_cli failed ({proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("Remote scene_prelude_cli produced empty stdout")
    return json.loads(lines[-1])


def _scp_pull(host: str, remote_path: str, local_dst: Path, timeout_s: float = 60.0) -> Path:
    """Safely stream a remote file to local_dst via quoted SSH cat (immune to scp remote shell expansion)."""
    safe_host = _validate_ssh_host(host)
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "--", safe_host, f"cat -- {shlex.quote(str(remote_path))}"],
        capture_output=True,
        timeout=float(timeout_s),
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err_txt = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"SSH file fetch failed for {safe_host}:{remote_path}: {err_txt}")
    local_dst.write_bytes(proc.stdout)
    return local_dst


def _needs_prelude_work(cur: Mapping[str, Any]) -> bool:
    if not bool(cur.get("hard_passed")):
        return True
    struct_rev = (cur.get("report") or {}).get("structural_articulation_review") or {}
    return bool(struct_rev.get("needed", False))


def orchestrate_remote_scene_prelude(
    *,
    host: str,
    remote_python: str,
    remote_release_dir: str,
    remote_checkpoint: str,
    remote_deployment: str | None = None,
    remote_blender_bin: str | None = None,
    remote_coacd_cache_dir: str | None = None,
    remote_extra_env: Mapping[str, str] | None = None,
    provider: str = DEFAULT_PROVIDER,
    model: str = "gpt-6.3-astra",
    thinking: str = "medium",
    node_bin: str | None = None,
    credential_path: str | None = None,
    auth_path: str | None = None,
    base_url: str | None = None,
    max_turns: int = 8,
    op_timeout_s: float = 300.0,
    finalize_intake_out: str | None = None,
    finalize_machine: str | None = None,
    finalize_stage3_mode: str | None = None,
    finalize_force_pass2: bool = False,
    finalize_skip_pass2_freeze: bool = False,
    finalize_timeout_s: float = 1200.0,
) -> dict[str, Any]:
    """Run the local-VLM -> remote-Blender/MuJoCo repair loop over SSH."""
    eff_max_turns = _validate_positive_int(max_turns, label="max_turns")
    eff_op_timeout_s = _validate_positive_timeout_s(op_timeout_s, label="op_timeout_s")
    eff_finalize_timeout_s = _validate_positive_timeout_s(finalize_timeout_s, label="finalize_timeout_s")
    started = time.monotonic()
    prov = normalize_provider(provider)
    cred = resolve_codex_credential_path(prov, credential_path)
    remote_env: dict[str, str] = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if remote_coacd_cache_dir:
        remote_env["SPLINE_COLLISION_CACHE_DIR"] = remote_coacd_cache_dir
    if remote_blender_bin:
        remote_env["SPLINE_BLENDER_BIN"] = remote_blender_bin
    if remote_extra_env:
        remote_env.update(_validate_remote_env(remote_extra_env))
    remote_env = _validate_remote_env(remote_env)

    policy = DEFAULT_RECON_POLICY
    cost_ledger = {
        "llm_turns": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "ops_attempted": 0,
        "ops_accepted": 0,
        "ops_rolled_back": 0,
    }

    with tempfile.TemporaryDirectory(prefix="scene_prelude_host_") as tmp_s:
        tmp_dir = Path(tmp_s)

        vr_args = ["verify-and-render", "--checkpoint", remote_checkpoint, "--multi-frame"]
        if remote_deployment:
            vr_args.extend(["--deployment", remote_deployment])
        cur = _ssh_json(
            host=host,
            remote_python=remote_python,
            remote_release_dir=remote_release_dir,
            cli_args=vr_args,
            remote_env=remote_env,
        )

        seen_sigs: set[str] = set()
        history: list[dict[str, Any]] = []

        for turn_idx in range(eff_max_turns):
            if not _needs_prelude_work(cur):
                break
            remote_img = str(cur["image_path"])
            img_ext = Path(remote_img).suffix or ".png"
            local_img = _scp_pull(host, remote_img, tmp_dir / f"turn_{turn_idx:02d}{img_ext}")
            user_prompt = build_scene_prelude_prompt(
                state_summary=cur["state_summary"],
                verify_report=cur["report"],
                turn_idx=turn_idx,
                max_turns=eff_max_turns,
                history=history,
                policy=policy,
            )
            req: dict[str, Any] = {
                "provider": prov,
                "model": str(model),
                "thinking": str(thinking),
                "system_prompt": SCENE_PRELUDE_SYSTEM_PROMPT,
                "user_text": user_prompt,
                "images": [{"path": str(local_img)}],
            }
            if cred:
                req["credential_path"] = cred
            if auth_path:
                req["auth_path"] = auth_path
            if base_url:
                req["base_url"] = base_url

            raw_res = invoke_vlm_request(req, node_bin=node_bin, timeout_s=240.0)
            cost_ledger["llm_turns"] += 1
            usage = raw_res.get("usage") if isinstance(raw_res.get("usage"), Mapping) else {}
            cost_ledger["input_tokens"] += int(usage.get("input", 0) or 0)
            cost_ledger["output_tokens"] += int(usage.get("output", 0) or 0)
            cost_ledger["total_tokens"] += int(usage.get("totalTokens", 0) or 0)

            try:
                action = parse_prelude_action(str(raw_res.get("text") or ""))
            except Exception as exc:
                history.append({"turn": turn_idx + 1, "error": f"invalid_action_json:{exc}"})
                continue

            if action["op"] == "abort_unfixable":
                history.append({"turn": turn_idx + 1, "op": "abort_unfixable", "rationale": action["rationale"]})
                break

            sig = _canonical_op_signature(action["op"], action["args"])
            if sig in seen_sigs and action["op"] != "render_scene_comparison":
                history.append({"turn": turn_idx + 1, "op": action["op"], "status": "rejected_duplicate_action"})
                continue
            seen_sigs.add(sig)
            cost_ledger["ops_attempted"] += 1

            op_args = [
                "apply-op",
                "--checkpoint",
                remote_checkpoint,
                "--op-json",
                json.dumps(action, ensure_ascii=False),
            ]
            struct_needed_cur = bool(
                ((cur.get("report") or {}).get("structural_articulation_review") or {}).get("needed", False)
            )
            if turn_idx == 0 or struct_needed_cur:
                op_args.append("--multi-frame")
            if remote_deployment:
                op_args.extend(["--deployment", remote_deployment])
            if remote_blender_bin:
                op_args.extend(["--blender-bin", remote_blender_bin])

            res = _ssh_json(
                host=host,
                remote_python=remote_python,
                remote_release_dir=remote_release_dir,
                cli_args=op_args,
                remote_env=remote_env,
                timeout_s=eff_op_timeout_s,
            )
            if res.get("accepted"):
                cost_ledger["ops_accepted"] += 1
                cur = res
                if action["op"] != "render_scene_comparison":
                    seen_sigs.clear()
                    seen_sigs.add(sig)
            else:
                cost_ledger["ops_rolled_back"] += 1
            history.append(
                {
                    "turn": turn_idx + 1,
                    "op": action["op"],
                    "rationale": action["rationale"],
                    "status": res.get("status"),
                    "accepted": bool(res.get("accepted")),
                    "error": res.get("error"),
                    "hard_passed": bool(res.get("hard_passed")),
                    "structural_review_needed": bool(
                        ((res.get("report") or {}).get("structural_articulation_review") or {}).get("needed", False)
                    ),
                    "hard_failures": (res.get("report") or {}).get("hard_failures"),
                }
            )
            if not _needs_prelude_work(cur):
                break

        if _needs_prelude_work(cur):
            rb_args = ["restore-best", "--checkpoint", remote_checkpoint]
            if remote_deployment:
                rb_args.extend(["--deployment", remote_deployment])
            cur = _ssh_json(
                host=host,
                remote_python=remote_python,
                remote_release_dir=remote_release_dir,
                cli_args=rb_args,
                remote_env=remote_env,
            )

        finalize_res: dict[str, Any] | None = None
        if bool(cur.get("hard_passed")) and finalize_intake_out and remote_deployment:
            fin_args = [
                "finalize",
                "--checkpoint",
                remote_checkpoint,
                "--intake-out",
                finalize_intake_out,
                "--deployment",
                remote_deployment,
            ]
            if finalize_machine:
                fin_args.extend(["--machine", finalize_machine])
            if finalize_stage3_mode:
                fin_args.extend(["--stage3-mode", finalize_stage3_mode])
            if finalize_force_pass2:
                fin_args.append("--force-pass2")
            if finalize_skip_pass2_freeze:
                fin_args.append("--skip-pass2-freeze")
            finalize_res = _ssh_json(
                host=host,
                remote_python=remote_python,
                remote_release_dir=remote_release_dir,
                cli_args=fin_args,
                remote_env=remote_env,
                timeout_s=eff_finalize_timeout_s,
                allowed_returncodes=(0, 2),
            )

    return {
        "schema": "pass1.recon.scene_prelude_host_result.v1",
        "host": host,
        "remote_checkpoint": remote_checkpoint,
        "hard_passed": bool(cur.get("hard_passed")),
        "hard_failures": (cur.get("report") or {}).get("hard_failures"),
        "structural_articulation_review": (cur.get("report") or {}).get("structural_articulation_review"),
        "cost_ledger": {**cost_ledger, "wall_s": round(time.monotonic() - started, 3)},
        "history": history,
        "finalize": finalize_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local Codex-subscription orchestrator for remote Scene Prelude repair.")
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-python", required=True)
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--deployment", default=None)
    ap.add_argument("--blender-bin", default=None)
    ap.add_argument("--coacd-cache-dir", default=None)
    ap.add_argument("--provider", default=DEFAULT_PROVIDER)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--thinking", default="medium")
    ap.add_argument("--node-bin", default=None)
    ap.add_argument("--credential-path", default=None)
    ap.add_argument("--auth-path", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--op-timeout-s", type=float, default=300.0)
    ap.add_argument("--finalize-intake-out", default=None)
    ap.add_argument("--finalize-machine", default=None)
    ap.add_argument("--finalize-stage3-mode", default=None)
    ap.add_argument("--finalize-force-pass2", action="store_true")
    ap.add_argument("--finalize-skip-pass2-freeze", action="store_true")
    ap.add_argument("--finalize-timeout-s", type=float, default=1200.0)
    args = ap.parse_args(argv)

    res = orchestrate_remote_scene_prelude(
        host=args.host,
        remote_python=args.remote_python,
        remote_release_dir=args.release_dir,
        remote_checkpoint=args.checkpoint,
        remote_deployment=args.deployment,
        remote_blender_bin=args.blender_bin,
        remote_coacd_cache_dir=args.coacd_cache_dir,
        provider=args.provider,
        model=args.model,
        thinking=args.thinking,
        node_bin=args.node_bin,
        credential_path=args.credential_path,
        auth_path=args.auth_path,
        base_url=args.base_url,
        max_turns=args.max_turns,
        op_timeout_s=args.op_timeout_s,
        finalize_intake_out=args.finalize_intake_out,
        finalize_machine=args.finalize_machine,
        finalize_stage3_mode=args.finalize_stage3_mode,
        finalize_force_pass2=args.finalize_force_pass2,
        finalize_skip_pass2_freeze=args.finalize_skip_pass2_freeze,
        finalize_timeout_s=args.finalize_timeout_s,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    fin = res.get("finalize")
    fin_ok = (not isinstance(fin, Mapping)) or (fin.get("status") == "complete")
    return 0 if (res.get("hard_passed") and fin_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
