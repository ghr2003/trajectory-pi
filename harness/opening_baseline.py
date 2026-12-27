"""Read-only opening summary & content-addressed reusable short-window baseline evaluation.

Provides Solver at session start with:
- Exact task clock (dt_s, start_reference_s, task_end_reference_s, stop_after_reference_s)
- Dynamic objects, hand chains, and frozen phase_contract schedule (with explicit truncation metadata)
- Optional reusable short-window baseline ``eval_native([ctx.base()])`` result keyed strictly by
  ``(head_revision, start_state_digest, compiled_model_sha256, reference_sha256,
  native_contract_sha256, base_source, stop_on_failure, window_s)`` — charged truthfully against
  real budget meters (including ``native_steps``) on miss, skipped cleanly without failing static
  summary when budget is tight, and reused with 0 extra simulation across relays when valid on disk.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence
import uuid

from trajectory_protocol.errors import ProtocolError
from .task_clock import REFERENCE_TIME_EPS_S

# Display-only cap on initial-state geometry snapshot objects in opening_summary
# (remaining count is always reported in omitted_objects; all objects stay inspectable via ctx.kin).
DEFAULT_OPENING_GEOMETRY_MAX_OBJECTS = 3


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _sanitize_json_value(val: Any) -> Any:
    """Recursively convert readonly mappings / arrays / non-finite floats into strict JSON values."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(x) for x in val]
    if hasattr(val, "item") and callable(getattr(val, "item")):
        try:
            return _sanitize_json_value(val.item())
        except (TypeError, ValueError, RuntimeError, AttributeError):
            pass
    if hasattr(val, "tolist") and callable(getattr(val, "tolist")):
        try:
            return _sanitize_json_value(val.tolist())
        except (TypeError, ValueError, RuntimeError, AttributeError):
            pass
    return str(val)


_FILE_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_file_optional(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        st = path.stat()
        key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None
    cached = _FILE_SHA_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    dig = h.hexdigest()
    if len(_FILE_SHA_CACHE) > 256:
        _FILE_SHA_CACHE.clear()
    _FILE_SHA_CACHE[key] = dig
    return dig


def _resolve_reference_sha256(tools: Any) -> str | None:
    """Resolve authoritative Pass-1 reference NPZ SHA-256 via DomainTools scene sources first."""
    if callable(getattr(tools, "_resolve_scene_sources", None)):
        try:
            sources = tools._resolve_scene_sources()
            if isinstance(sources, (list, tuple)) and len(sources) >= 3 and sources[2]:
                s = _sha256_file_optional(Path(str(sources[2])))
                if s:
                    return s
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
            pass
    inputs = getattr(tools, "inputs", None) or {}
    cfg = getattr(tools, "config", None) or {}
    for src in (inputs, cfg.get("inputs") if isinstance(cfg.get("inputs"), Mapping) else {}):
        if not isinstance(src, Mapping):
            continue
        for k in ("reference", "retarget", "retarget_npz"):
            val = src.get(k)
            if isinstance(val, Mapping):
                if val.get("sha256"):
                    return str(val["sha256"])
                if val.get("path"):
                    p = Path(str(val["path"]))
                    if not p.is_absolute():
                        p = (Path(tools.root) / p).resolve()
                    s = _sha256_file_optional(p)
                    if s:
                        return s
            elif isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if not p.is_absolute():
                    p = (Path(tools.root) / p).resolve()
                s = _sha256_file_optional(p)
                if s:
                    return s
    return None


def _resolve_native_contract_sha256(tools: Any) -> str | None:
    if callable(getattr(tools, "_resolve_native_contract_path", None)):
        try:
            p = tools._resolve_native_contract_path()
            if p is not None:
                return _sha256_file_optional(Path(p))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
            pass
    return None


def _resolve_compiled_model_sha256(tools: Any, model: Any = None) -> str | None:
    if model is not None:
        from core.sim import model as sim_model

        return str(sim_model.hash_compiled_model(model))
    inputs = getattr(tools, "inputs", None) or {}
    fr = inputs.get("formal_reset") if isinstance(inputs, Mapping) else None
    if isinstance(fr, Mapping) and fr.get("compiled_model_sha256"):
        return str(fr["compiled_model_sha256"])
    return None


def compute_opening_baseline_key(
    *,
    head_revision: int,
    start_state_digest: str,
    reference_sha256: str | None,
    window_s: Sequence[float],
    compiled_model_sha256: str | None = None,
    native_contract_sha256: str | None = None,
    base_source: str = "pass1_ref",
    stop_on_failure: bool = True,
) -> str:
    payload = {
        "schema": "trajectory.opening_baseline_key.v2",
        "head_revision": int(head_revision),
        "start_state_digest": str(start_state_digest or ""),
        "compiled_model_sha256": str(compiled_model_sha256 or ""),
        "reference_sha256": str(reference_sha256 or ""),
        "native_contract_sha256": str(native_contract_sha256 or ""),
        "base_source": str(base_source or "pass1_ref"),
        "stop_on_failure": bool(stop_on_failure),
        "window_s": [float(window_s[0]), float(window_s[1])],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_path(root: Path) -> Path:
    return Path(root) / "repair" / "OPENING_BASELINE_CACHE.json"


def _read_cache(root: Path) -> dict[str, Any]:
    cp = _cache_path(root)
    if not cp.is_file():
        return {"schema": "trajectory.opening_baseline_cache.v1", "entries": {}}
    try:
        doc = json.loads(cp.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("entries"), dict):
            return doc
    except (OSError, ValueError):
        pass
    return {"schema": "trajectory.opening_baseline_cache.v1", "entries": {}}


def _atomic_write_json(path: Path, doc: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp = path.with_name(f".{path.name}.{nonce}.tmp")
    clean_doc = _sanitize_json_value(doc)
    tmp.write_text(
        json.dumps(clean_doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def lookup_opening_baseline_cache(tools: Any, baseline_key: str) -> dict[str, Any] | None:
    """Return cached baseline_eval entry iff key matches AND on-disk BATCH_HANDLE.json is intact
    and contains the matching ``(cid, compiled_digest)`` row.
    """
    cache_doc = _read_cache(Path(tools.root))
    ent = (cache_doc.get("entries") or {}).get(str(baseline_key))
    if not isinstance(ent, Mapping):
        return None
    bref = str(ent.get("batch_ref") or "").strip()
    cid = str(ent.get("cid") or "").strip()
    exp_cdig = str(ent.get("compiled_digest") or "").strip()
    if not bref or not cid:
        return None
    if callable(getattr(tools, "_find_batch_handle_path", None)):
        hp = tools._find_batch_handle_path(bref)
        if hp is None or not hp.is_file():
            return None
        try:
            handle_doc = json.loads(hp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(handle_doc, Mapping):
            return None
        scalar_idx = handle_doc.get("scalar_index")
        if not isinstance(scalar_idx, Mapping) or cid not in scalar_idx:
            return None
        row_meta = scalar_idx.get(cid)
        if not isinstance(row_meta, Mapping):
            return None
        actual_cdig = str(row_meta.get("compiled_digest") or "").strip()
        if exp_cdig and actual_cdig and actual_cdig != exp_cdig:
            return None
        if not (hp.parent / "ROWS.json").is_file():
            return None
    return dict(ent)


def record_opening_baseline_cache(root: str | Path, baseline_key: str, entry: Mapping[str, Any]) -> Path:
    root_p = Path(root)
    cache_doc = _read_cache(root_p)
    entries = dict(cache_doc.get("entries") or {})
    entries[str(baseline_key)] = _sanitize_json_value(dict(entry, baseline_key=str(baseline_key)))
    cache_doc["entries"] = entries
    return _atomic_write_json(_cache_path(root_p), cache_doc)


def _extract_compact_phases(
    phase_contract: Mapping[str, Any] | None,
    *,
    max_items: int = 24,
) -> tuple[list[dict[str, Any]], int, bool]:
    from .opening_contract_summary import extract_compact_phases

    return extract_compact_phases(phase_contract, max_items=max_items)


def _opening_geometry(ctx: Any) -> dict[str, Any]:
    """One frozen start-state snapshot on a cache miss. Never use live script data or preview controls."""
    objects = ctx.meta.get("objects") or ()
    if not objects:
        return {}
    try:
        data = ctx._resolve_data_for_ref("start", None)
    except Exception as exc:
        return {"objects": {}, "omitted_objects": len(objects), "unavailable": type(exc).__name__}
    nbody = int(len(data.xpos)) if hasattr(data, "xpos") else 0
    result: dict[str, Any] = {}
    for obj in objects[:DEFAULT_OPENING_GEOMETRY_MAX_OBJECTS]:
        if not isinstance(obj, Mapping) or "id" not in obj or obj.get("body_id") is None:
            continue
        oid = str(obj["id"])
        try:
            bid = int(obj["body_id"])
            if not (0 <= bid < nbody):
                raise IndexError(f"body_id {bid} out of bounds for nbody={nbody}")
            rec: dict[str, Any] = {
                "pos_m": data.xpos[bid].round(6).tolist(),
                "quat_wxyz": data.xquat[bid].round(6).tolist(),
            }
            if getattr(ctx, "model", None) is not None:
                try:
                    from workbench.kinematics_math import mesh_local_points

                    pts_info = mesh_local_points(ctx.model, bid, include_subtree=True)
                    if int(pts_info.get("point_count") or 0) == 0:
                        pts_info = mesh_local_points(ctx.model, bid, include_subtree=True, include_primitives=True)
                    if int(pts_info.get("point_count") or 0) > 0:
                        bmin = [_finite_float_or_none(x) for x in pts_info["bbox_min_m"]]
                        bmax = [_finite_float_or_none(x) for x in pts_info["bbox_max_m"]]
                        if len(bmin) == 3 and len(bmax) == 3 and all(v is not None for v in (*bmin, *bmax)):
                            bmin_r = [round(float(x), 6) for x in bmin]
                            bmax_r = [round(float(x), 6) for x in bmax]
                            rec["local_aabb_m"] = {
                                "min_m": bmin_r,
                                "max_m": bmax_r,
                                "size_m": [round(bmax_r[i] - bmin_r[i], 6) for i in range(3)],
                            }
                except Exception:
                    pass
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            result[oid] = {"unavailable": type(exc).__name__}
            continue
        try:
            report = ctx.kin.clearance_map(oid, ref="start")
            rec["clearance_mm_force_n"] = {
                c["chain_id"]: [c.get("clearance_mm"), c.get("normal_force_n")]
                for c in report.data.get("chains", ())
            }
        except (KeyError, TypeError, ValueError) as exc:
            rec["clearance_unavailable"] = type(exc).__name__
        result[oid] = rec
    return {"objects": result, "omitted_objects": max(0, len(objects) - len(result))}


def build_opening_summary(
    tools: Any,
    *,
    scene: Any = None,
    model: Any = None,
    phase_contract: Mapping[str, Any] | None = None,
    root_info: Mapping[str, Any] | None = None,
    head: Mapping[str, Any] | None = None,
    start_state_digest: str | None = None,
    window_s: Sequence[float] | None = None,
    baseline_skipped_reason: str | None = None,
) -> dict[str, Any]:
    """Build a compact read-only opening summary (task clock, objects, hand chains, phases, cached baseline)."""
    if head is None:
        snap = tools.ledger.snapshot()
        head = tools.ledger.head(snap)
    if root_info is None:
        root_info = tools._resolve_goal_root_info()
    head_rev = int(head.get("revision") or 0)
    sref = head.get("start_ref") if isinstance(head.get("start_ref"), Mapping) else {}
    start_ref_s = _finite_float_or_none(sref.get("reference_time_s")) or 0.0
    task_end_s = _finite_float_or_none(root_info.get("task_end_reference_s"))
    stop_after_s = _finite_float_or_none(root_info.get("stop_after_reference_s"))
    dt_s = _finite_float_or_none(getattr(scene, "dt", None))
    if dt_s is None and model is not None:
        dt_s = _finite_float_or_none(getattr(getattr(model, "opt", None), "timestep", None))
    eff_win = (
        [float(window_s[0]), float(window_s[1])]
        if isinstance(window_s, (list, tuple)) and len(window_s) == 2
        else None
    )

    rem_s = max(0.0, float(task_end_s) - start_ref_s) if task_end_s is not None else None
    rem_steps = (
        int(max(1, math.ceil(rem_s / dt_s - 1e-9)))
        if (rem_s is not None and rem_s > REFERENCE_TIME_EPS_S and dt_s and dt_s > 0.0)
        else (0 if rem_s is not None else None)
    )

    objects: list[str] = []
    if scene is not None:
        raw_objs = getattr(scene, "confidence_object_ids", None) or ()
        objects = [str(o) for o in raw_objs if str(o).strip()]
        if not objects and isinstance(getattr(scene, "owners", None), Mapping):
            seen_o: list[str] = []
            for ov in scene.owners.values():
                s = str(ov or "").strip()
                if s.startswith("object:"):
                    ent = s.split(":", 1)[1].strip()
                    if ent and ent not in seen_o:
                        seen_o.append(ent)
            objects = seen_o

    from .opening_contract_summary import (
        build_acceptance_contract_summary,
        build_scene_hand_physics_cards,
        build_source_trust_summary,
        format_opening_checkup_lines,
    )
    from .pass1_loader import resolve_hand_reference_provenance_for_tools

    hand_chains, physics_card = build_scene_hand_physics_cards(model, scene, dt_s=dt_s)

    prov_doc = resolve_hand_reference_provenance_for_tools(tools, scene=scene)
    source_trust = build_source_trust_summary(prov_doc)

    native_contract_doc: Mapping[str, Any] | None = None
    eval_contract_doc: Mapping[str, Any] | None = None
    if callable(getattr(tools, "_resolve_native_contract_path", None)):
        try:
            nc_p = tools._resolve_native_contract_path()
            if nc_p is not None and Path(nc_p).is_file():
                parsed_nc = json.loads(Path(nc_p).read_text(encoding="utf-8"))
                if isinstance(parsed_nc, Mapping):
                    native_contract_doc = parsed_nc
        except (OSError, ValueError, TypeError, ProtocolError):
            native_contract_doc = None
    if callable(getattr(tools, "_resolve_evaluation_contract_path", None)):
        try:
            ec_p = tools._resolve_evaluation_contract_path()
            if ec_p is not None and Path(ec_p).is_file():
                parsed_ec = json.loads(Path(ec_p).read_text(encoding="utf-8"))
                if isinstance(parsed_ec, Mapping):
                    eval_contract_doc = parsed_ec
        except (OSError, ValueError, TypeError, ProtocolError):
            eval_contract_doc = None
    acceptance_contract = build_acceptance_contract_summary(
        native_contract=native_contract_doc,
        evaluation_contract=eval_contract_doc,
        phase_contract=phase_contract,
    )

    phases, total_phases, phases_truncated = _extract_compact_phases(phase_contract)
    ref_sha = _resolve_reference_sha256(tools)
    model_sha = _resolve_compiled_model_sha256(tools, model=model)
    contract_sha = _resolve_native_contract_sha256(tools)
    eff_start_dig = str(start_state_digest or sref.get("state_sha256") or "")

    baseline_eval: dict[str, Any] | None = None
    baseline_key: str | None = None
    if eff_win is not None and eff_start_dig:
        baseline_key = compute_opening_baseline_key(
            head_revision=head_rev,
            start_state_digest=eff_start_dig,
            compiled_model_sha256=model_sha,
            reference_sha256=ref_sha,
            native_contract_sha256=contract_sha,
            base_source="pass1_ref",
            stop_on_failure=True,
            window_s=eff_win,
        )
        cached = lookup_opening_baseline_cache(tools, baseline_key)
        if cached is not None:
            baseline_eval = {**cached, "cached": True}

    out: dict[str, Any] = {
        "schema": "trajectory.opening_summary.v1",
        "head_revision": head_rev,
        "task_clock": {
            "dt_s": dt_s,
            "start_reference_s": start_ref_s,
            "task_end_reference_s": task_end_s,
            "stop_after_reference_s": stop_after_s,
            "remaining_s": rem_s,
            "remaining_steps_est": rem_steps,
            "short_window_s": eff_win,
        },
        "objects": objects,
        "hand_chains": hand_chains,
        "command_shapes": {
            "wrist_position_world_m": ["N", "H", 3], "wrist_quaternion_wxyz": ["N", "H", 4],
            "actuator_target": ["N", physics_card.get("nu", "nu")],
            "actual_time_s": ["N+1"], "reference_time_s": ["N+1"],
        },
        "physics_card": physics_card,
        "source_trust": source_trust,
        "acceptance_contract": acceptance_contract,
        "phases": phases,
        "total_phases": total_phases,
        "phases_truncated": phases_truncated,
        "baseline_key": baseline_key,
        "baseline_eval": baseline_eval,
    }
    # Optional read-only Pass-1 evidence provenance passthrough (e.g. mocap vs rgbd vs monocular_rgb).
    try:
        from .opening_contract_summary import _sanitize_blind_token
        qr_doc = None
        for cand in (
            Path(tools.root) / "input" / "quality_review.json",
            Path(tools.root) / "store" / "input" / "quality_review.json",
        ):
            if cand.is_file():
                parsed_qr = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(parsed_qr, Mapping):
                    qr_doc = parsed_qr
                    break
        if isinstance(qr_doc, Mapping) and isinstance(qr_doc.get("evidence_preflight"), Mapping):
            ep = qr_doc["evidence_preflight"]
            out["evidence_preflight"] = {
                "modality": _sanitize_blind_token(ep.get("modality", "unknown")),
                "evidence_tier": _sanitize_blind_token(ep.get("evidence_tier") or qr_doc.get("evidence_tier") or "unknown"),
                "depth_source": _sanitize_blind_token(ep.get("depth_source") or "unknown"),
                "scale_anchor": _sanitize_blind_token(ep.get("scale_anchor") or "unknown"),
                "warnings": [_sanitize_blind_token(w) for w in (ep.get("warnings") or ())[:6]],
            }
    except Exception:
        pass
    if baseline_skipped_reason:
        out["baseline_skipped_reason"] = str(baseline_skipped_reason)
    out["opening_checkup_lines"] = format_opening_checkup_lines(out)
    return out


def _derive_exact_base_step_bound(ctx: Any, eff_win: Sequence[float]) -> int:
    """Derive the exact analytical upper bound on ``native_steps`` (trace rows = T + 1) from
    ``ctx.base()`` using the same ``_slice_dense_to_window`` + ``apply_tail_policy`` pipeline
    as ``eval_native_batch`` (zero arbitrary padding constants).
    """
    from workbench.native_eval import _slice_dense_to_window, apply_tail_policy

    c0 = ctx.base()
    dense = _slice_dense_to_window(dict(c0.dense_commands), (float(eff_win[0]), float(eff_win[1])))
    dense = apply_tail_policy(dense, (float(eff_win[0]), float(eff_win[1])), c0.tail_mode)
    if "actuator_target" in dense:
        t_ctrl = int(len(dense["actuator_target"]))
        return max(1, t_ctrl + 1)
    ref_t = dense.get("reference_time_s")
    if ref_t is not None and len(ref_t) > 0:
        return max(1, int(len(ref_t)))
    return 2


def ensure_opening_baseline_eval(
    tools: Any,
    *,
    window_s: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Ensure a reusable short-window ``eval_native([ctx.base()])`` baseline exists for the current head.

    - Cache hit on content-addressed key with valid on-disk ``BATCH_HANDLE.json``: returns immediately
      with ``cached=True`` and 0 extra simulation.
    - Budget insufficient (checked via ``tools.ledger.can_start_batch``): skips simulation cleanly and
      returns the full read-only static opening summary with ``baseline_eval=None`` and
      ``baseline_skipped_reason``.
    - Cache miss with sufficient budget: executes a REAL budgeted ``tools.call('python', ...)``
      running ``ctx.eval_native([ctx.base()], window_s=..., stop_on_failure=True)``, settles all
      declared meters (including ``native_steps`` and ``candidate_steps``), persists to cache, and
      returns the full opening summary with ``cached=False``.
    """
    from .python_bridge import GoalAdapter

    snap = tools.ledger.snapshot()
    head = tools.ledger.head(snap)
    head_rev = int(head.get("revision") or 0)
    model, scene = tools._load_model_and_scene()
    root_info = tools._resolve_goal_root_info()
    pc = (tools.config.get("repair") or {}).get("phase_contract") or tools.config.get("phase_contract")
    if not isinstance(pc, Mapping) and scene is not None:
        cc = getattr(scene, "coupling_contract", None)
        if isinstance(cc, Mapping) and isinstance(cc.get("phase_interaction_contract"), Mapping):
            pc = cc["phase_interaction_contract"]

    params: dict[str, Any] = {}
    if isinstance(window_s, (list, tuple)) and len(window_s) == 2:
        params["window_s"] = [float(window_s[0]), float(window_s[1])]
    _ctx, start_state_digest, eff_win = tools._ensure_workbench_context(params, goal_adapter=GoalAdapter(tools))
    ref_sha = _resolve_reference_sha256(tools)
    model_sha = _resolve_compiled_model_sha256(tools, model=model)
    contract_sha = _resolve_native_contract_sha256(tools)
    bkey = compute_opening_baseline_key(
        head_revision=head_rev,
        start_state_digest=start_state_digest,
        compiled_model_sha256=model_sha,
        reference_sha256=ref_sha,
        native_contract_sha256=contract_sha,
        base_source="pass1_ref",
        stop_on_failure=True,
        window_s=eff_win,
    )

    cached = lookup_opening_baseline_cache(tools, bkey)
    if cached is not None:
        summary = build_opening_summary(
            tools,
            scene=scene,
            model=model,
            phase_contract=pc if isinstance(pc, Mapping) else None,
            root_info=root_info,
            head=head,
            start_state_digest=start_state_digest,
            window_s=eff_win,
        )
        summary["baseline_eval"] = {**cached, "cached": True}
        from .opening_contract_summary import format_opening_checkup_lines

        summary["opening_checkup_lines"] = format_opening_checkup_lines(summary)
        if callable(getattr(_ctx, "set_opening_summary", None)):
            _ctx.set_opening_summary(summary)
        _atomic_write_json(Path(tools.root) / "repair" / "OPENING_SUMMARY.json", summary)
        return summary

    def _skip_with_reason(reason: str) -> dict[str, Any]:
        summary_s = build_opening_summary(
            tools,
            scene=scene,
            model=model,
            phase_contract=pc if isinstance(pc, Mapping) else None,
            root_info=root_info,
            head=head,
            start_state_digest=start_state_digest,
            window_s=eff_win,
            baseline_skipped_reason=reason,
        )
        if callable(getattr(_ctx, "set_opening_summary", None)):
            _ctx.set_opening_summary(summary_s)
        _atomic_write_json(Path(tools.root) / "repair" / "OPENING_SUMMARY.json", summary_s)
        return summary_s

    if float(eff_win[1]) <= float(eff_win[0]) + 1e-9:
        return _skip_with_reason("empty_window")

    exact_max_steps = _derive_exact_base_step_bound(_ctx, eff_win)
    run_nonce = uuid.uuid4().hex[:8]
    op_id = f"opening_baseline_{bkey[:12]}_{run_nonce}"
    resv: dict[str, Any] | None = None
    upper_bound: dict[str, int] = {}
    if callable(getattr(tools.ledger, "budget_account", None)) and callable(getattr(tools.ledger, "reserve", None)):
        acct = tools.ledger.budget_account()
        acct_limits = acct.get("limits") if isinstance(acct, Mapping) and isinstance(acct.get("limits"), Mapping) else {}
        for meter, bound_val in (
            ("native_verifications", 1),
            ("native_steps", exact_max_steps),
            ("candidate_steps", exact_max_steps),
            ("max_tool_calls", 1),
            ("max_jobs", 1),
        ):
            if meter in acct_limits:
                upper_bound[meter] = int(bound_val)
        if upper_bound and callable(getattr(tools.ledger, "can_start_batch", None)):
            chk = tools.ledger.can_start_batch(upper_bound=upper_bound, purpose="opening_baseline")
            if not chk.allowed:
                return _skip_with_reason(str(chk.reason or "budget_exhausted"))
        if upper_bound:
            try:
                resv = tools.ledger.reserve(op_id, upper_bound, purpose="opening_baseline")
            except ProtocolError as exc:
                if getattr(exc, "code", None) == "budget_exhausted":
                    return _skip_with_reason("budget_exhausted")
                raise
            if callable(getattr(tools.ledger, "budget_started", None)):
                tools.ledger.budget_started(resv)

    py_code = (
        f"def _run_opening_baseline():\n"
        f"    def _clean_json(v):\n"
        f"        if v is None or isinstance(v, (bool, int, str)):\n"
        f"            return v\n"
        f"        if isinstance(v, float):\n"
        f"            return v if math.isfinite(v) else None\n"
        f"        if hasattr(v, 'items'):\n"
        f"            return {{str(k): _clean_json(val) for k, val in v.items()}}\n"
        f"        if isinstance(v, (list, tuple)):\n"
        f"            return [_clean_json(x) for x in v]\n"
        f"        if hasattr(v, 'item'):\n"
        f"            try:\n"
        f"                return _clean_json(v.item())\n"
        f"            except Exception:\n"
        f"                pass\n"
        f"        if hasattr(v, 'tolist'):\n"
        f"            try:\n"
        f"                return _clean_json(v.tolist())\n"
        f"            except Exception:\n"
        f"                pass\n"
        f"        return str(v)\n"
        f"    c0 = ctx.base()\n"
        f"    br = ctx.eval_native([c0], window_s=({float(eff_win[0])!r}, {float(eff_win[1])!r}), stop_on_failure=True)\n"
        f"    r0 = br[0]\n"
        f"    payload = _clean_json({{\n"
        f"        'batch_ref': br.batch_ref, 'cid': r0.cid, 'compiled_digest': r0.compiled_digest,\n"
        f"        'qualified': bool(r0.qualified), 'max_valid_time_s': float(r0.max_valid_time_s),\n"
        f"        'native_steps': int(getattr(r0, 'native_steps', 0) or 0),\n"
        f"        'first_failure': r0.first_failure,\n"
        f"        'wrist_pos_drift_mm': r0.wrist_pos_drift_mm, 'wrist_rot_drift_deg': r0.wrist_rot_drift_deg,\n"
        f"        'joint_drift_deg': r0.joint_drift_deg, 'wrist_max_force_n': r0.wrist_max_force_n,\n"
        f"    }})\n"
        f"    print('OPENING_BASELINE_JSON:' + json.dumps(payload, allow_nan=False))\n"
        f"_run_opening_baseline()\n"
        f"del _run_opening_baseline\n"
    )
    try:
        py_env = tools.call(
            "python",
            {"code": py_code, "window_s": [float(eff_win[0]), float(eff_win[1])]},
            op_id,
        )
        if py_env.get("isError"):
            raise RuntimeError(f"Opening baseline eval_native failed: {py_env.get('content')}")
        raw_txt = str((py_env.get("content") or [{}])[0].get("text") or "")
        parsed_res: dict[str, Any] | None = None
        for ln in reversed(raw_txt.splitlines()):
            if ln.startswith("OPENING_BASELINE_JSON:"):
                parsed_res = json.loads(ln[len("OPENING_BASELINE_JSON:"):])
                break
        if not isinstance(parsed_res, Mapping) or not parsed_res.get("batch_ref"):
            raise RuntimeError(f"Opening baseline eval_native did not emit structured result: {raw_txt[:300]}")

        measured_steps = int(parsed_res.get("native_steps") or 0)
        if measured_steps <= 0:
            measured_steps = exact_max_steps
        if resv is not None and callable(getattr(tools.ledger, "settle", None)):
            measured_usage: dict[str, int] = {}
            for meter in upper_bound:
                if meter in ("candidate_steps", "native_steps"):
                    measured_usage[meter] = int(measured_steps)
                else:
                    measured_usage[meter] = int(upper_bound[meter])
            tools.ledger.settle(resv, measured_usage, {"batch_ref": str(parsed_res["batch_ref"]), "opening_baseline_key": bkey})
    except Exception as exc:
        if resv is not None and callable(getattr(tools.ledger, "reconcile", None)):
            tools.ledger.reconcile(resv, {"error": f"{type(exc).__name__}: {exc}"})
        raise

    mvt = _finite_float_or_none(parsed_res.get("max_valid_time_s"))
    eval_summary = next((ln for ln in raw_txt.splitlines()
                         if ln.startswith(f"[eval] ref={parsed_res['batch_ref']} ")), None)
    entry = _sanitize_json_value({
        "eval_summary": eval_summary,
        "head_geometry": _opening_geometry(_ctx),
        "batch_ref": str(parsed_res["batch_ref"]),
        "cid": str(parsed_res["cid"]),
        "compiled_digest": str(parsed_res.get("compiled_digest") or ""),
        "qualified": bool(parsed_res.get("qualified")),
        "max_valid_time_s": mvt if mvt is not None else float(eff_win[0]),
        "native_steps": measured_steps,
        "first_failure": parsed_res.get("first_failure"),
        "wrist_pos_drift_mm": _finite_float_or_none(parsed_res.get("wrist_pos_drift_mm")),
        "wrist_rot_drift_deg": _finite_float_or_none(parsed_res.get("wrist_rot_drift_deg")),
        "joint_drift_deg": _finite_float_or_none(parsed_res.get("joint_drift_deg")),
        "wrist_max_force_n": _finite_float_or_none(parsed_res.get("wrist_max_force_n")),
        "window_s": [float(eff_win[0]), float(eff_win[1])],
        "head_revision": head_rev,
        "start_state_digest": start_state_digest,
        "compiled_model_sha256": model_sha,
        "reference_sha256": ref_sha,
        "native_contract_sha256": contract_sha,
        "budget_charged": bool(resv is not None),
    })
    record_opening_baseline_cache(tools.root, bkey, entry)

    summary = build_opening_summary(
        tools,
        scene=scene,
        model=model,
        phase_contract=pc if isinstance(pc, Mapping) else None,
        root_info=root_info,
        head=head,
        start_state_digest=start_state_digest,
        window_s=eff_win,
    )
    summary["baseline_eval"] = {**entry, "cached": False}
    from .opening_contract_summary import format_opening_checkup_lines

    summary["opening_checkup_lines"] = format_opening_checkup_lines(summary)
    if callable(getattr(_ctx, "set_opening_summary", None)):
        _ctx.set_opening_summary(summary)
    _atomic_write_json(Path(tools.root) / "repair" / "OPENING_SUMMARY.json", summary)
    return summary


__all__ = [
    "build_opening_summary",
    "compute_opening_baseline_key",
    "ensure_opening_baseline_eval",
    "lookup_opening_baseline_cache",
    "record_opening_baseline_cache",
]
