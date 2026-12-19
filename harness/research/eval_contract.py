"""Single Source of Truth (SSOT) for Research Lab evaluation-contract alignment and cell identity.

Unifies:
1. Authoritative resolution, sanitization, digesting, and fail-closed verification of frozen
   ``evaluation.json`` physical-limit contracts across preflight, ``_worker.py``, ``materialize.py``,
   and ``judge.py`` so Research Lab never silently drops wrist force/torque limits checked in production.
2. Canonical paired evaluation cell identifiers (``A:<case>:s<seed>:a<attempt>``) and strict
   session-cost join semantics shared with ``pi/research_eval_identity.mjs``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


_VALID_PREDICATE_KEYS: tuple[str, ...] = (
    "metric",
    "value",
    "threshold",
    "comparison",
    "reducer",
    "unit",
    "window",
    "minimum_coverage",
    "sampling",
    "predicate_digest",
    "threshold_source",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _write_json_atomic(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sanitize_physical_limit_item(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"physical_limits entry must be a JSON object, got {type(raw).__name__}")
    out: dict[str, Any] = {}
    for k in _VALID_PREDICATE_KEYS:
        if k in raw:
            val = raw[k]
            if k == "window" and isinstance(val, Mapping):
                out[k] = {
                    wk: val[wk]
                    for wk in ("reference_start_s", "reference_end_s", "actual_start_s", "actual_end_s", "kind")
                    if wk in val
                }
            else:
                out[k] = val
    if not out.get("metric"):
        raise ValueError(f"physical_limits entry missing non-empty 'metric': {dict(raw)!r}")
    return out


def _sanitize_evaluation_doc(raw_doc: Any) -> dict[str, Any]:
    if not isinstance(raw_doc, Mapping):
        raise ValueError("Evaluation contract must be a JSON object")
    raw_limits = raw_doc.get("physical_limits")
    if raw_limits is not None and not isinstance(raw_limits, list):
        raise ValueError(f"Evaluation contract 'physical_limits' must be a list or null, got {type(raw_limits).__name__}")
    sanitized_limits = [_sanitize_physical_limit_item(item) for item in (raw_limits or ())]
    sanitized: dict[str, Any] = {
        "schema": str(raw_doc.get("schema") or "trajectory.evaluation_contract.v3"),
        "physical_limits": sanitized_limits,
    }
    if "physical_scope" in raw_doc and isinstance(raw_doc.get("physical_scope"), str):
        sanitized["physical_scope"] = str(raw_doc["physical_scope"])
    return sanitized


def canonical_evaluation_contract_digest(raw_doc: Mapping[str, Any]) -> str:
    """Compute a host-path-free canonical SHA-256 digest over executable physical-limit predicates."""
    sanitized = _sanitize_evaluation_doc(raw_doc)
    return _sha256_bytes(_canonical_json_bytes(sanitized))


def verify_evaluation_contract_file(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_canonical_sha256: str | None = None,
    allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed load & verify an evaluation contract JSON file (rejects file and parent-dir symlinks)."""
    raw_p = Path(path)
    # Reject symlinks on the file itself AND immediate containing case/cases directories (R2-P0-1)
    for check_p in (raw_p, raw_p.parent, raw_p.parent.parent):
        if check_p != check_p.parent and check_p.is_symlink():
            raise PermissionError(f"Symlink forbidden for evaluation contract or parent directory: {check_p}")
    if allowed_root is not None:
        from .isolation import assert_path_within

        p = assert_path_within(allowed_root, raw_p)
    else:
        p = raw_p.resolve()
    if p.is_symlink():
        raise PermissionError(f"Symlink forbidden for evaluation contract: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"Evaluation contract file not found: {p}")
    raw_bytes = p.read_bytes()
    file_sha = _sha256_bytes(raw_bytes)
    if expected_sha256 and file_sha.lower() != str(expected_sha256).strip().lower():
        raise ValueError(
            f"Evaluation contract SHA-256 mismatch for {p}: actual={file_sha} != expected={expected_sha256}"
        )
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in evaluation contract {p}: {exc}") from exc
    sanitized = _sanitize_evaluation_doc(doc)
    canon_sha = _sha256_bytes(_canonical_json_bytes(sanitized))
    if expected_canonical_sha256 and canon_sha.lower() != str(expected_canonical_sha256).strip().lower():
        raise ValueError(
            f"Evaluation contract canonical SHA-256 mismatch for {p}: actual={canon_sha} != expected={expected_canonical_sha256}"
        )
    limits = sanitized["physical_limits"]
    return {
        "path": str(p),
        "sha256": file_sha,
        "canonical_sha256": canon_sha,
        "physical_limit_count": len(limits),
        "has_physical_limits": len(limits) > 0,
        "status": "present" if limits else "present_no_limits",
        "sanitized_doc": sanitized,
    }


def resolve_case_evaluation_contract(
    case_spec: Mapping[str, Any] | None = None,
    *,
    observer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve the authoritative evaluation contract for a Research Lab case.

    Resolution order (fail-closed on any corrupt or explicitly declared missing file):
    1. Explicit ``evaluation_contract_path`` (or ``evaluation_path``) in ``case_spec``.
    2. Explicit declaration ``evaluation_contract_explicitly_none=True`` -> ``status='explicitly_none'``.
    3. Authoritative Pass-1 bridge sibling ``<observer_path.parent>/evaluation.json`` when present.
    4. Otherwise ``status='absent'`` (no contract file found; callers requiring formal limits must fail closed).
    """
    spec = dict(case_spec or {})
    explicit_raw = spec.get("evaluation_contract_path")
    if explicit_raw is None or str(explicit_raw).strip() == "":
        explicit_raw = spec.get("evaluation_path")

    exp_sha = str(spec.get("evaluation_contract_sha256") or "").strip() or None
    exp_canon_sha = str(spec.get("evaluation_contract_canonical_sha256") or "").strip() or None

    if explicit_raw is not None and str(explicit_raw).strip() != "":
        info = verify_evaluation_contract_file(
            str(explicit_raw),
            expected_sha256=exp_sha,
            expected_canonical_sha256=exp_canon_sha,
        )
        return {
            **{k: v for k, v in info.items() if k != "sanitized_doc"},
            "resolved_via": "explicit",
            "sanitized_doc": info["sanitized_doc"],
        }

    if spec.get("evaluation_contract_explicitly_none") is True:
        if exp_sha or exp_canon_sha:
            raise ValueError(
                "Contradictory evaluation contract spec: evaluation_contract_explicitly_none=True "
                "cannot coexist with expected evaluation_contract_sha256/canonical_sha256"
            )
        return {
            "path": None,
            "sha256": None,
            "canonical_sha256": None,
            "physical_limit_count": 0,
            "has_physical_limits": False,
            "status": "explicitly_none",
            "resolved_via": "explicit_none",
            "sanitized_doc": None,
        }

    obs_raw = observer_path if observer_path is not None else spec.get("observer_path")
    if obs_raw is not None and str(obs_raw).strip() != "":
        obs_p = Path(str(obs_raw)).resolve()
        sibling = obs_p.parent / "evaluation.json"
        if sibling.is_symlink() or sibling.exists():
            info = verify_evaluation_contract_file(
                sibling,
                expected_sha256=exp_sha,
                expected_canonical_sha256=exp_canon_sha,
            )
            return {
                **{k: v for k, v in info.items() if k != "sanitized_doc"},
                "resolved_via": "observer_sibling",
                "sanitized_doc": info["sanitized_doc"],
            }

    if exp_sha or exp_canon_sha:
        raise FileNotFoundError(
            "Expected evaluation contract digest is set, but no evaluation_contract_path or sibling "
            "evaluation.json could be resolved; refusing silent downgrade to 'absent'"
        )

    return {
        "path": None,
        "sha256": None,
        "canonical_sha256": None,
        "physical_limit_count": 0,
        "has_physical_limits": False,
        "status": "absent",
        "resolved_via": None,
        "sanitized_doc": None,
    }


def export_sanitized_evaluation_contract(
    case_spec: Mapping[str, Any],
    *,
    out_path: str | Path,
    observer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve and write a minimal, host-path-free read-only evaluation contract for worker/judge use."""
    resolved = resolve_case_evaluation_contract(case_spec, observer_path=observer_path)
    if resolved["path"] is None or resolved["sanitized_doc"] is None:
        return {
            "evaluation_contract_status": resolved["status"],
            "evaluation_contract_resolved_via": resolved["resolved_via"],
            "evaluation_contract_path": None,
            "evaluation_contract_source_path": None,
            "evaluation_contract_source_sha256": None,
            "evaluation_contract_sha256": None,
            "evaluation_contract_canonical_sha256": None,
            "evaluation_contract_physical_limit_count": 0,
        }

    dst = Path(out_path).resolve()
    payload = dict(resolved["sanitized_doc"])
    payload["source_sha256"] = resolved["sha256"]
    payload["canonical_sha256"] = resolved["canonical_sha256"]
    _write_json_atomic(dst, payload)
    sanitized_sha = _sha256_file(dst)
    return {
        "evaluation_contract_status": resolved["status"],
        "evaluation_contract_resolved_via": resolved["resolved_via"],
        "evaluation_contract_path": str(dst),
        "evaluation_contract_source_path": resolved["path"],
        "evaluation_contract_source_sha256": resolved["sha256"],
        "evaluation_contract_sha256": sanitized_sha,
        "evaluation_contract_canonical_sha256": resolved["canonical_sha256"],
        "evaluation_contract_physical_limit_count": int(resolved["physical_limit_count"]),
    }


def build_research_contract_evaluator(
    *,
    clip_path: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
    observer_path: str | Path,
    evaluation_contract_path: str | Path | None = None,
    expected_evaluation_contract_sha256: str | None = None,
    expected_evaluation_contract_canonical_sha256: str | None = None,
    evaluation_contract_explicitly_none: bool = False,
    start_state: np.ndarray | Sequence[float] | None = None,
    start_step: int = 0,
    window_s: tuple[float, float] = (0.0, 1.0),
    require_evaluation_contract: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Single authoritative NativeContractEvaluator factory for _worker, materialize, and judge."""
    from harness.native_contract_eval import NativeContractEvaluator

    spec: dict[str, Any] = {
        "observer_path": str(observer_path),
        "evaluation_contract_path": str(evaluation_contract_path) if evaluation_contract_path else None,
        "evaluation_contract_sha256": expected_evaluation_contract_sha256,
        "evaluation_contract_canonical_sha256": expected_evaluation_contract_canonical_sha256,
        "evaluation_contract_explicitly_none": bool(evaluation_contract_explicitly_none),
    }
    resolved = resolve_case_evaluation_contract(spec, observer_path=observer_path)
    if require_evaluation_contract and resolved["path"] is None and resolved["status"] != "explicitly_none":
        raise FileNotFoundError(
            f"Missing authoritative evaluation_contract_path for observer {observer_path} "
            f"(status={resolved['status']!r}); refusing silent physical-limit bypass"
        )
    ev = NativeContractEvaluator(
        clip_path,
        config_path,
        reference_path,
        observer_path,
        start_state=start_state,
        start_step=int(start_step),
        window_s=(float(window_s[0]), float(window_s[1])),
        evaluation_contract_path=resolved["path"],
    )
    meta = {
        "status": resolved["status"],
        "resolved_via": resolved["resolved_via"],
        "path": resolved["path"],
        "sha256": resolved["sha256"],
        "canonical_sha256": resolved["canonical_sha256"],
        "physical_limit_count": int(resolved["physical_limit_count"]),
    }
    return ev, meta


def extract_physical_limit_evidence(raw_res: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract raw wrist peaks and physical-limit failures/units from NativeContractEvaluator output."""
    if not isinstance(raw_res, Mapping):
        return {
            "wrist_max_force_by_hand": {},
            "wrist_max_torque_by_hand": {},
            "physical_limit_failures": [],
            "preflight_failures": [],
            "preflight_unknowns": [],
        }
    metrics = raw_res.get("metrics") if isinstance(raw_res.get("metrics"), Mapping) else {}
    all_fails = list(metrics.get("final_review_preflight_failures") or ())
    pl_fails = [
        f
        for f in all_fails
        if isinstance(f, Mapping)
        and (
            str(f.get("source") or "") == "frozen_evaluation_physical_limits"
            or str(f.get("metric") or "").startswith("wrist:")
        )
    ]
    return {
        "wrist_max_force_by_hand": dict(metrics.get("wrist_max_force_by_hand") or {}),
        "wrist_max_torque_by_hand": dict(metrics.get("wrist_max_torque_by_hand") or {}),
        "physical_limit_failures": pl_fails,
        "preflight_failures": all_fails,
        "preflight_unknowns": list(metrics.get("final_review_preflight_unknowns") or ()),
    }


def canonical_cell_id(
    group: str,
    case_id: str,
    *,
    seed: int | None = 0,
    attempt: int | None = 1,
) -> str:
    g = str(group or "").strip().upper()
    if g not in ("A", "B"):
        raise ValueError(f"Invalid arm group {group!r}: expected 'A' or 'B'")
    sd = 0 if seed is None else int(seed)
    att = 1 if attempt is None else int(attempt)
    return f"{g}:{str(case_id)}:s{sd}:a{att}"


def resolve_session_cost_for_cell(
    costs_by_session: Mapping[str, Any],
    *,
    group: str,
    case_id: str,
    seed: int | None = 0,
    cell_id: str | None = None,
    attempt: int | None = 1,
    allow_legacy_unseeded: bool = True,
) -> tuple[dict[str, Any], str | None]:
    """Resolve the exact session-cost entry for a (group, case_id, seed, attempt) cell without collision.

    Returns ``(cost_dict, error_tag)``. Rejects ambiguous multi-entry matches and payload/key contradictions.
    """
    if not isinstance(costs_by_session, Mapping):
        return {}, None
    grp = str(group or "").strip().upper()
    cid = str(case_id or "")
    sd = 0 if seed is None else int(seed)
    att = 1 if attempt is None else int(attempt)
    target_cid = str(cell_id or canonical_cell_id(grp, cid, seed=sd, attempt=att))

    def _contradicts_target(entry: Mapping[str, Any]) -> bool:
        e_grp = entry.get("group")
        if e_grp is not None and str(e_grp).strip().upper() != grp:
            return True
        e_cid = entry.get("case_id")
        if e_cid is not None and str(e_cid) != cid:
            return True
        if entry.get("seed") is not None and int(entry["seed"]) != sd:
            return True
        if entry.get("attempt") is not None and int(entry["attempt"]) != att:
            return True
        e_cell = entry.get("cell_id")
        if e_cell is not None and str(e_cell) != target_cid:
            return True
        return False

    matched_by_key: dict[str, dict[str, Any]] = {}
    for k, v in costs_by_session.items():
        if not isinstance(v, Mapping):
            continue
        k_str = str(k)
        if k_str == target_cid:
            if _contradicts_target(v):
                return {}, f"mismatched_session_cost_cell:{target_cid}"
            matched_by_key[k_str] = dict(v)
            continue
        v_cell = str(v.get("cell_id") or "")
        if v_cell == target_cid:
            if _contradicts_target(v):
                return {}, f"mismatched_session_cost_cell:{target_cid}"
            matched_by_key[k_str] = dict(v)
            continue
        if (
            str(v.get("group") or "").strip().upper() == grp
            and str(v.get("case_id") or "") == cid
            and v.get("seed") is not None
            and int(v["seed"]) == sd
            and (v.get("attempt") is None or int(v["attempt"]) == att)
        ):
            matched_by_key[k_str] = dict(v)

    legacy_key = f"{grp}:{cid}"
    if legacy_key in costs_by_session and isinstance(costs_by_session[legacy_key], Mapping) and legacy_key not in matched_by_key:
        leg = costs_by_session[legacy_key]
        if matched_by_key:
            # Mixing canonical/structured entries with a separate legacy key for the same (group, case_id) is ambiguous (R2-P1-1).
            return {}, f"duplicate_session_cost_cell:{grp}:{cid}:s{sd}"
        if allow_legacy_unseeded:
            if _contradicts_target(leg):
                return {}, f"mismatched_session_cost_cell:{target_cid}"
            return dict(leg), None

    if len(matched_by_key) > 1:
        return {}, f"duplicate_session_cost_cell:{grp}:{cid}:s{sd}"
    if len(matched_by_key) == 1:
        return next(iter(matched_by_key.values())), None

    return {}, None


__all__ = [
    "build_research_contract_evaluator",
    "canonical_cell_id",
    "canonical_evaluation_contract_digest",
    "export_sanitized_evaluation_contract",
    "extract_physical_limit_evidence",
    "resolve_case_evaluation_contract",
    "resolve_session_cost_for_cell",
    "verify_evaluation_contract_file",
]
