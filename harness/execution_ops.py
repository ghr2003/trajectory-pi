"""Authoritative commit, rewind, and finish execution operations for DomainTools."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from trajectory_protocol.errors import ProtocolError, require

from . import goal as wg
from .ledger import publish_artifact, publish_immutable, read_strict_json, utc_now
from .receipts import (
    build_cache_partitions,
    build_execution_event_envelope,
    build_tool_receipt,
)
from .slice_review import (
    _compact_physical_facts_for_receipt,
    _extract_commit_physical_facts,
    _finite_float,
    _load_prev_prefix_boundary_rows,
)

COMPACT_COMMIT_RECEIPT_MAX_BYTES = 15360  # 15 KB Phase 0A P0-1 bound

_CKPT_STEP_RE = re.compile(r"^ckpt_(\d+)_[0-9a-f]+$")


def _positive_int_or_none(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
        return int(val)
    return None


def _format_dense_controls_short_msg(ctrl_len: int, req_steps: int, state_samples: int) -> str:
    return (
        f"Candidate dense controls length ({ctrl_len}) < requested_prefix_steps ({req_steps}): "
        f"len(actuator_target)={ctrl_len} control steps vs state_samples={state_samples} "
        f"(omit requested_prefix_steps to commit the full qualified horizon)"
    )


def resolve_commit_control_steps(
    admitted: Mapping[str, Any] | None,
    dense: Mapping[str, Any] | None = None,
    step_series: Mapping[str, Any] | None = None,
    *,
    requested_prefix_steps: Any = None,
    checkpoint_id: str | None = None,
) -> Any:
    """Single Source of Truth for resolving commit control step count ``N`` (controls, NOT ``N+1`` state rows).

    Precedence:
    1. Explicit ``requested_prefix_steps`` is returned verbatim (never silently clamped so ``> N`` fails closed).
    2. Explicit ``checkpoint_id`` matching ``ckpt_<step>_<hex>``.
    3. Ground-truth full-horizon control count ``N`` when omitted:
       - ``len(dense['actuator_target'])`` (or wrist pose arrays / ``len(actual_time_s) - 1``);
       - ``admitted['control_steps']`` when positive int;
       - ``len(step_series['reference_times_s']) - 1`` (or ``times_s`` / ``n_steps``) when ``>= 2`` state samples;
       - ``admitted['requested_prefix_steps']`` / ``admitted['native_steps']`` only for pure synthetic mocks without
         ``dense`` or ``step_series``.
    """
    if requested_prefix_steps is not None:
        return requested_prefix_steps

    if checkpoint_id:
        m_ck = _CKPT_STEP_RE.match(str(checkpoint_id).strip())
        if m_ck:
            return int(m_ck.group(1))

    if isinstance(dense, Mapping):
        for key in ("actuator_target", "wrist_position_world_m", "wrist_quaternion_wxyz"):
            arr = dense.get(key)
            if arr is not None and hasattr(arr, "__len__"):
                n_ctrl = int(len(arr))
                if n_ctrl >= 1:
                    return n_ctrl
        for tkey in ("actual_time_s", "reference_time_s"):
            tarr = dense.get(tkey)
            if tarr is not None and hasattr(tarr, "__len__") and len(tarr) >= 2:
                return int(len(tarr) - 1)

    if isinstance(admitted, Mapping):
        cs = _positive_int_or_none(admitted.get("control_steps"))
        if cs is not None:
            return cs

    if isinstance(step_series, Mapping):
        for tkey in ("reference_times_s", "times_s"):
            tarr = step_series.get(tkey)
            if tarr is not None and hasattr(tarr, "__len__"):
                n_samples = int(len(tarr))
                if n_samples >= 2:
                    return n_samples - 1
                if n_samples == 1:
                    return 1
        ns = _positive_int_or_none(step_series.get("n_steps"))
        if ns is not None:
            return (ns - 1) if ns >= 2 else 1

    if isinstance(admitted, Mapping):
        for key in ("requested_prefix_steps", "native_steps"):
            val = _positive_int_or_none(admitted.get(key))
            if val is not None:
                return val

    return None


def resolve_candidate_for_commit(tools: Any, params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    from workbench.native_eval import admit_candidate
    from workbench.telemetry import load_step_series

    req_steps = params.get("requested_prefix_steps")
    if req_steps is None:
        req_steps = params.get("prefix_steps")
    bref = str(params.get("batch_ref") or "").strip()
    cid = str(params.get("candidate_id") or "").strip()
    chandle = str(params.get("candidate_handle") or "").strip()

    if not bref and (chandle or cid):
        res_bref, res_cid = tools._resolve_batch_and_cid_by_handle(chandle or cid)
        bref = bref or res_bref
        cid = cid or res_cid

    hp = tools._find_batch_handle_path(bref) if bref else None
    require(hp is not None and hp.is_file(), "binding_mismatch", f"Batch handle not found for batch_ref={bref!r}")
    bdir = hp.parent
    handle_doc = read_strict_json(hp)
    eff_cid = cid or chandle
    rows_p = bdir / str(handle_doc.get("rows_json") or "ROWS.json")
    row_meta: dict[str, Any] = {}
    if rows_p.is_file():
        rdoc = read_strict_json(rows_p)
        rows_l = rdoc if isinstance(rdoc, list) else list((rdoc or {}).get("rows") or ())
        for r in rows_l:
            if not isinstance(r, Mapping):
                continue
            rcid = str(r.get("candidate_id") or r.get("cid") or "")
            if rcid == eff_cid or (chandle and str(r.get("candidate_handle") or "") == chandle):
                row_meta = dict(r)
                eff_cid = rcid or eff_cid
                break

    admitted = admit_candidate(
        bdir,
        eff_cid,
        commit_steps=int(req_steps) if req_steps is not None else None,
        include_lookahead_tail=True,
    )
    cdir = Path(str(admitted.get("candidate_dir") or (bdir / "candidates" / eff_cid)))
    step_series: dict[str, Any] | None = None
    if (cdir / "STEP_SERIES.npz").is_file() and (cdir / "STEP_SERIES_META.json").is_file():
        step_series = load_step_series(cdir)
    elif isinstance(row_meta.get("step_series"), dict):
        step_series = row_meta["step_series"]

    full_steps = row_meta.get("native_steps")
    if full_steps is None and isinstance(step_series, Mapping):
        full_steps = step_series.get("n_steps")
        if full_steps is None and step_series.get("reference_times_s") is not None:
            full_steps = len(step_series["reference_times_s"])

    merged = dict(row_meta)
    merged.update(admitted)
    merged.setdefault("candidate_id", admitted.get("cid") or eff_cid)
    if full_steps is not None:
        merged["total_candidate_steps"] = int(full_steps)
    if handle_doc.get("phase_contract") is not None and merged.get("phase_contract") is None:
        merged["phase_contract"] = copy.deepcopy(handle_doc["phase_contract"])
    return merged, step_series


def _load_candidate_dense_controls(
    tools: Any,
    bref: str,
    cid: str,
    admitted: Mapping[str, Any],
) -> dict[str, Any] | None:
    cand_dirs: list[Path] = []
    if admitted.get("candidate_dir"):
        cand_dirs.append(Path(str(admitted["candidate_dir"])))
    if bref and cid:
        for base in (
            tools.root / "repair" / "workbench_batches",
            tools.root / "workbench_batches",
            tools.root / "batches",
        ):
            cand_dirs.append(base / bref / "candidates" / cid)
    for cdir in cand_dirs:
        ctrl_path = cdir / "CONTROLS.npz"
        if ctrl_path.is_file():
            with np.load(ctrl_path, allow_pickle=False) as z:
                return {k: np.array(z[k], copy=True) for k in z.files}
    return None


def _resolve_optional_tracking_spec(
    tools: Any,
    *,
    scene: Any = None,
    clip_path: str | Path | None = None,
    start_reference_s: float = 0.0,
) -> dict[str, Any] | None:
    cands: list[Path] = [tools.root / "OBJECT_PROGRESS.json"]
    req_p = getattr(tools, "_resolved_request_path", None)
    if req_p:
        cands.append(Path(str(req_p)).parent / "OBJECT_PROGRESS.json")
    for p in cands:
        if not p.is_file():
            continue
        try:
            doc = read_strict_json(p)
        except (OSError, ValueError):
            continue
        if isinstance(doc, Mapping) and doc.get("schema") == "bimanual.reference_tracking_spec.v1":
            return dict(doc)

    if scene is not None and clip_path is not None and hasattr(tools, "resolve"):
        nc_path: Path | None = None
        for key in ("native_contract",):
            try:
                cand = tools.resolve(key)
                if cand.is_file():
                    nc_path = cand
                    break
            except (ProtocolError, FileNotFoundError, OSError, ValueError):
                continue
        if nc_path is not None:
            nc_doc = read_strict_json(nc_path)
            if isinstance(nc_doc, Mapping) and nc_doc.get("schema") == "bimanual.reference_tracking.v1":
                from core.sim.reference_tracking_eval import prepare as prepare_tracking_spec

                cfg_doc = dict(nc_doc)
                if cfg_doc.get("semantic_observers") in (None, ()):
                    cfg_doc["semantic_observers"] = []
                return prepare_tracking_spec(clip_path, cfg_doc, float(start_reference_s), scene=scene)
    return None


def _execute_native_commit_prefix(
    tools: Any,
    *,
    head: Mapping[str, Any],
    call_id: str,
    new_rev: int,
    cid: str,
    cdig: str,
    bref: str,
    req_steps: int,
    sources: tuple[str, str, str],
    dense: Mapping[str, Any],
    admitted: Mapping[str, Any],
) -> dict[str, Any]:
    import core  # noqa: F401
    from core.sim.bimanual import (
        Scene,
        complete_checkpoint,
        stage,
        state_hash,
        write_command_continuation,
    )
    from core.sim.command_plan import VERSION as COMPILER_VERSION, compile_dense
    from core.sim.common import digest, sha256, write_json

    clip, config, reference = sources
    cached_scene = getattr(tools, "_scene_cache", None)
    if (
        cached_scene is not None
        and hasattr(cached_scene, "run")
        and hasattr(cached_scene, "checkpoint_clock")
        and hasattr(cached_scene, "restore")
    ):
        scene = cached_scene
    else:
        scene = Scene(clip, config, reference)

    head_rev = int(head.get("revision") or 0)
    head_start = head.get("start_ref") or {}
    ns_base = int(head_start.get("native_step") or 0)
    saved_state = scene.snapshot()
    try:
        prev_clock = scene.start_clock
        start_state: np.ndarray | None = None
        ckpt_aid = str((head_start.get("artifact_ref") or {}).get("artifact_id") or "").strip()
        if head_rev > 0 and ckpt_aid:
            art = tools.store.get_artifact(tools.task_id, ckpt_aid)
            if isinstance(art, Mapping) and art.get("path") and Path(str(art["path"])).is_file():
                doc = read_strict_json(Path(str(art["path"])))
                if isinstance(doc, Mapping) and doc.get("integration_state") is not None:
                    start_state = np.asarray(doc["integration_state"], dtype=np.float64)
                    if doc.get("clock_plan") is not None:
                        prev_clock = scene.checkpoint_clock(doc, start_state)
        if start_state is None:
            vec, _ = tools._resolve_start_state_for_head(head)
            start_state = np.asarray(vec, dtype=np.float64) if vec is not None else np.asarray(scene.reset, dtype=np.float64).copy()

        start_sha = state_hash(start_state)
        if head_start.get("kind") == "executed_checkpoint" and head_start.get("state_sha256"):
            require(
                head_start.get("state_sha256") == start_sha,
                "binding_mismatch",
                "Head checkpoint state_sha256 does not match resolved MuJoCo integration_state",
            )

        scene.restore(start_state)
        pos = np.asarray(dense["wrist_position_world_m"])
        quat = np.asarray(dense["wrist_quaternion_wxyz"])
        ctrl = np.asarray(dense["actuator_target"])
        act_t = np.asarray(dense["actual_time_s"], dtype=np.float64)
        ref_t = np.asarray(dense["reference_time_s"], dtype=np.float64)
        require(
            len(ctrl) >= req_steps and len(pos) >= req_steps and len(quat) >= req_steps
            and len(act_t) >= req_steps + 1 and len(ref_t) >= req_steps + 1,
            "schema_mismatch",
            _format_dense_controls_short_msg(len(ctrl), req_steps, len(act_t)),
        )
        pos_s = pos[:req_steps]
        quat_s = quat[:req_steps]
        ctrl_s = ctrl[:req_steps]
        act_s = act_t[: req_steps + 1]
        ref_s = ref_t[: req_steps + 1]

        lo_full = np.full(int(scene.m.nu), -np.inf, dtype=np.float64)
        hi_full = np.full(int(scene.m.nu), np.inf, dtype=np.float64)
        limited = np.asarray(scene.m.actuator_ctrllimited, dtype=bool)
        cr = np.asarray(scene.m.actuator_ctrlrange, dtype=np.float64)
        lo_full = np.where(limited, cr[:, 0], lo_full)
        hi_full = np.where(limited, cr[:, 1], hi_full)
        aids_arr = np.asarray(scene.b.aids, dtype=int)
        if aids_arr.size:
            lo_full[aids_arr] = np.maximum(lo_full[aids_arr], np.asarray(scene.lower, dtype=np.float64))
            hi_full[aids_arr] = np.minimum(hi_full[aids_arr], np.asarray(scene.upper, dtype=np.float64))

        binding_dict = {
            "task_id": tools.task_id,
            "run_id": tools.run_id,
            "release_id": tools.release_id,
            "scene_identity": scene.identity,
            "physics_identity": scene.identity,
            "experiment_protocol_ref": {"artifact_id": "harness_protocol"},
            "task_target_ref": {"artifact_id": "harness_target"},
            "budget_account_id": str(((tools.config.get("repair") or {}).get("budget_account") or {}).get("account_id") or "bounded"),
            "reference_intent_ref": {"artifact_id": "harness_intent"},
            "evaluation_contract_ref": {"artifact_id": "harness_eval_contract"},
            "start_ref": {
                "kind": "executed_checkpoint" if head_rev > 0 else "formal_reset",
                "state_sha256": start_sha,
                "scene_identity": scene.identity,
                "native_step": ns_base,
            },
            "base_command_ref": None,
            "command_compiler_version": COMPILER_VERSION,
            "observer_version": "bimanual.v1",
            "dependency_manifest_ref": {"artifact_id": "harness_deps"},
            "start_state_digest": start_sha,
        }
        plan = compile_dense(
            pos_s,
            quat_s,
            ctrl_s,
            act_s,
            ref_s,
            hand_order=[h["side"] for h in scene.b.hands],
            joint_names=[scene.m.joint(int(j)).name for j in scene.b.jids],
            actuator_names=[scene.m.actuator(i).name for i in range(scene.m.nu)],
            binding=binding_dict,
            actual_start_step=ns_base,
            dt_s=scene.dt,
            lower=lo_full,
            upper=hi_full,
        )
        require(
            abs(float(prev_clock.at(ns_base * scene.dt)) - float(plan.clock.at(ns_base * scene.dt))) < 1e-8,
            "binding_mismatch",
            "Committed prefix reference clock discontinuity at start step",
        )

        exec_id = f"execution_{hashlib.sha256(f'{call_id}:{new_rev}:{cid}:{cdig}'.encode('utf-8')).hexdigest()[:16]}"
        exec_dir = (tools.root / "repair" / "executions" / exec_id).resolve()
        native_dir = exec_dir / "native"
        exec_dir.mkdir(parents=True, exist_ok=True)
        out_p, temp = stage(native_dir)
        tracking_spec = _resolve_optional_tracking_spec(
            tools,
            scene=scene,
            clip_path=clip,
            start_reference_s=float(ref_s[0]),
        )
        with temp as tmp:
            dst = Path(tmp) / "prefix"
            dst.mkdir()
            last_row: dict[str, Any] | None = None
            with gzip.open(dst / "trace.jsonl.gz", "wt", compresslevel=1, encoding="utf-8") as actual:
                for row in scene.run(start_state, ns_base, req_steps, plan, plan.clock):
                    actual.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                    last_row = row
            require(last_row is not None, "runtime_error", "Empty native execution trace")
            end = complete_checkpoint(scene, ns_base + req_steps, plan.clock, plan, last_row["reference_time_s"])
            if tracking_spec is not None:
                from core.sim.reference_tracking_eval import annotate_execution

                end["reference_tracking"] = annotate_execution(dst, tracking_spec, device="cpu")
                end["time_s"] = float(scene.d.time)
            write_json(dst / "END.json", end)
            executed_cmd = write_command_continuation(scene, plan, req_steps, end, dst)
            receipt = {
                "schema": "bimanual.prefix.v2",
                "status": "executed",
                "identity": scene.identity,
                "native_start_step": ns_base,
                "native_end_step": ns_base + req_steps,
                "matched_rows": req_steps + 1,
                "start_sha256": start_sha,
                "end_state_sha256": end["state_sha256"],
                "start_clock_sha256": digest(prev_clock.segments),
                "reference_end_s": end["reference_time_s"],
                "branch": cid,
                "candidate_id": cid,
                "batch_ref": bref,
                "compiled_digest": cdig,
                "command_plan": {"path": "COMMAND/COMMAND.json", "sha256": executed_cmd["sha256"]},
                "command_compiled_digest": plan.digest,
                "clock_plan": plan.clock.to_dict(),
                "trace_sha256": sha256(dst / "trace.jsonl.gz"),
                "training_accepted": False,
            }
            if tracking_spec is not None:
                receipt["reference_tracking"] = end["reference_tracking"]
            write_json(dst / "RECEIPT.json", receipt)
            dst.rename(out_p)
    finally:
        scene.restore(saved_state)

    native_receipt_path = native_dir / "RECEIPT.json"
    native_end_path = native_dir / "END.json"
    native_receipt_aid = tools.register(native_receipt_path, "actual_execution")
    tools.register(native_end_path, "actual_execution")
    return {
        "execution_id": exec_id,
        "execution_dir": exec_dir,
        "native_dir": native_dir,
        "end": end,
        "receipt": receipt,
        "native_receipt_ref": {
            "path": str(native_receipt_path),
            "sha256": sha256(native_receipt_path),
            "artifact_id": native_receipt_aid,
        },
        "command_plan_ref": {
            "path": str((native_dir / "COMMAND" / "COMMAND.json").resolve()),
            "sha256": executed_cmd["sha256"],
        },
    }


def execute_commit(tools: Any, params: dict[str, Any], call_id: str) -> dict[str, Any]:
    snap = tools.ledger.snapshot()
    head = tools.ledger.head(snap)
    head_rev_before = int(head["revision"])
    ledger_rev_before = tools.ledger.revision(snap)
    if params.get("expected_head_revision") is not None:
        expected_rev = int(params["expected_head_revision"])
        tools.ledger.check_head(snap, expected_rev)
    else:
        expected_rev = head_rev_before

    commit_flag = bool(params.get("commit", True))
    raw_req_steps = params.get("requested_prefix_steps")
    if raw_req_steps is None:
        raw_req_steps = params.get("prefix_steps")
    ckpt_id = str(params.get("checkpoint_id") or "").strip() or None
    has_explicit_prefix = (raw_req_steps is not None) or bool(ckpt_id)

    admitted, step_series = resolve_candidate_for_commit(tools, params)

    cid = str(admitted.get("candidate_id") or params.get("candidate_id") or params.get("candidate_handle") or "")
    chandle = str(params.get("candidate_handle") or admitted.get("candidate_handle") or cid)
    cdig = str(admitted.get("compiled_digest") or "")
    bref = str(admitted.get("batch_ref") or params.get("batch_ref") or "")
    require(bool(cdig), "binding_mismatch", "Admitted candidate missing compiled_digest")

    head_start = head.get("start_ref") or {}
    cand_start = admitted.get("start_ref") or (admitted.get("binding") or {}).get("start_ref") or {}
    if head_start.get("kind") == "executed_checkpoint" and cand_start:
        require(
            cand_start.get("state_sha256") == head_start.get("state_sha256")
            and cand_start.get("native_step") == head_start.get("native_step"),
            "binding_mismatch",
            "Candidate start_checkpoint differs from active execution head",
        )

    dense_controls = _load_candidate_dense_controls(tools, bref, cid, admitted)
    if (
        isinstance(dense_controls, Mapping)
        and dense_controls.get("actuator_target") is not None
        and hasattr(dense_controls["actuator_target"], "__len__")
        and len(dense_controls["actuator_target"]) >= 1
    ):
        admitted["control_steps"] = int(len(dense_controls["actuator_target"]))

    req_steps = resolve_commit_control_steps(
        admitted,
        dense=dense_controls,
        step_series=step_series,
        requested_prefix_steps=raw_req_steps,
        checkpoint_id=ckpt_id,
    )
    require(
        isinstance(req_steps, int) and not isinstance(req_steps, bool) and req_steps >= 1,
        "schema_mismatch",
        "requested_prefix_steps must be a positive integer",
    )
    if isinstance(dense_controls, Mapping) and dense_controls.get("actuator_target") is not None:
        ctrl_arr = np.asarray(dense_controls["actuator_target"])
        pos_arr = dense_controls.get("wrist_position_world_m")
        quat_arr = dense_controls.get("wrist_quaternion_wxyz")
        act_arr = dense_controls.get("actual_time_s")
        ref_arr = dense_controls.get("reference_time_s")
        state_samples = int(len(act_arr)) if act_arr is not None else (int(len(ctrl_arr)) + 1)
        require(
            len(ctrl_arr) >= req_steps
            and (pos_arr is None or len(pos_arr) >= req_steps)
            and (quat_arr is None or len(quat_arr) >= req_steps)
            and (act_arr is None or len(act_arr) >= req_steps + 1)
            and (ref_arr is None or len(ref_arr) >= req_steps + 1),
            "schema_mismatch",
            _format_dense_controls_short_msg(len(ctrl_arr), req_steps, state_samples),
        )

    if commit_flag:
        if admitted.get("early_stopped") is True:
            raise ProtocolError(
                "commit_rejected",
                f"Cannot commit early-stopped candidate {cid!r} (stopped_step={admitted.get('stopped_step')})",
                bound_inputs={
                    "candidate_id": cid,
                    "batch_ref": bref,
                    "early_stopped": True,
                    "stopped_step": admitted.get("stopped_step"),
                    "first_failure": admitted.get("first_failure"),
                },
            )
        ff = admitted.get("first_failure")
        ff_status = ff.get("status") if isinstance(ff, Mapping) else None
        if not has_explicit_prefix and (
            admitted.get("qualified") is False
            or admitted.get("horizon_complete") is False
            or ff_status == "failed"
        ):
            raise ProtocolError(
                "commit_rejected",
                f"Cannot commit unqualified or incomplete candidate {cid!r} without explicit requested_prefix_steps",
                bound_inputs={
                    "candidate_id": cid,
                    "batch_ref": bref,
                    "qualified": admitted.get("qualified"),
                    "horizon_complete": admitted.get("horizon_complete"),
                    "first_failure": ff,
                },
            )
        first_dev_step = admitted.get("first_deviation_local_step")
        if (
            first_dev_step is not None
            and not isinstance(first_dev_step, bool)
            and int(req_steps) > int(first_dev_step)
        ):
            raise ProtocolError(
                "commit_rejected",
                f"Cannot commit requested_prefix_steps={int(req_steps)} past first_deviation_local_step={int(first_dev_step)} for candidate {cid!r}",
                bound_inputs={
                    "candidate_id": cid,
                    "batch_ref": bref,
                    "requested_prefix_steps": int(req_steps),
                    "first_deviation_local_step": int(first_dev_step),
                },
            )
        if getattr(tools, "_midrun_checker", None) is not None and callable(getattr(tools, "run_midrun_visual_check", None)):
            mid_res = tools.run_midrun_visual_check(
                {
                    "batch_ref": bref,
                    "candidate_id": cid,
                    "compiled_digest": cdig,
                    "requested_prefix_steps": int(req_steps),
                }
            )
            if isinstance(mid_res, Mapping) and str(mid_res.get("status") or "").upper() == "BLOCK":
                raise ProtocolError(
                    "commit_rejected",
                    f"Mid-run visual check BLOCKED commit for candidate {cid!r}: {mid_res.get('objective_discrepancy')}",
                    bound_inputs={
                        "candidate_id": cid,
                        "batch_ref": bref,
                        "compiled_digest": cdig,
                        "midrun_check": dict(mid_res),
                    },
                )

    pc = (
        admitted.get("phase_contract")
        or (tools.config.get("repair") or {}).get("phase_contract")
        or tools.config.get("phase_contract")
    )
    ref_tracks = admitted.get("ref_tracks") or (
        step_series.get("pass1_hand_tracks") if isinstance(step_series, Mapping) else None
    )
    if ref_tracks is None and tools._runtime_cache is not None:
        ref_tracks = getattr(tools._runtime_cache, "_ref_tracks", None)

    prev_boundary_rows = _load_prev_prefix_boundary_rows(tools, head)
    physical_facts = _extract_commit_physical_facts(
        admitted,
        prefix_steps=int(req_steps),
        step_series=step_series,
        dense_controls=dense_controls,
        ref_tracks=ref_tracks,
        phase_contract=pc,
        prev_boundary_rows=prev_boundary_rows,
    )
    compact_pf = _compact_physical_facts_for_receipt(physical_facts)

    ns_base = int(head_start.get("native_step") or 0)
    ns_end = ns_base + int(req_steps)
    win = physical_facts.get("committed_window_s") or admitted.get("window_s") or [
        float(head_start.get("reference_time_s") or 0.0),
        float(head_start.get("reference_time_s") or 0.0),
    ]
    t_start_s, t_end_s = float(win[0]), float(win[1])
    start_sha = str(head_start.get("state_sha256") or admitted.get("start_state_digest") or "")

    decision_doc = {
        "schema": "trajectory.repair_decision_receipt.v1",
        "candidate_id": cid,
        "candidate_handle": chandle,
        "compiled_digest": cdig,
        "batch_ref": bref,
        "requested_prefix_steps": int(req_steps),
        "checkpoint_id": ckpt_id,
        "expected_head_revision": expected_rev,
        "committed": commit_flag,
    }
    decision_ref = publish_artifact(tools, decision_doc, "decision", origin="commit")
    dec_aid = decision_ref["artifact_id"]

    root_info = tools._resolve_goal_root_info()
    ep_id = params.get("episode_id")

    if not commit_flag:
        gs_dry = wg.record_post_commit(
            tools.root,
            committed=False,
            head_revision=head_rev_before,
            parent_head_revision=head_rev_before,
            physics_qualified_progress_s=None,
            candidate_id=cid,
            compiled_digest=cdig,
            batch_ref=bref,
            start_state_digest=start_sha,
            contact_plan_digest=admitted.get("contact_plan_digest"),
            native_step_range=[ns_base, ns_end],
            reference_time_range=[t_start_s, t_end_s],
            evidence_artifact_id=dec_aid,
            goal_id=params.get("goal_id"),
            physical_facts=compact_pf,
            decision_receipt_artifact_id=dec_aid,
            root_goal_info=root_info,
            event_id=f"dry:{call_id}",
        )
        gs_dry_summary = tools.compact_goal_state(gs_dry)
        dry_receipt = {
            "status": "preview_only",
            "committed": False,
            "execution_head_mutated": False,
            "head_revision": head_rev_before,
            "candidate_id": cid,
            "candidate_handle": chandle,
            "compiled_digest": cdig,
            "batch_ref": bref,
            "admitted_prefix_steps": int(req_steps),
            "decision_receipt_artifact_id": dec_aid,
            "physical_facts": compact_pf,
            "goal_state": gs_dry_summary,
        }
        cache_delta = build_cache_partitions(
            head=head,
            goal_state_summary=gs_dry_summary,
            budget=tools.ledger.remaining(state=snap),
            ledger_revision=ledger_rev_before,
            episode_id=ep_id,
        )
        details = build_tool_receipt(
            event_id=f"dry:{call_id}",
            task_id=tools.task_id,
            run_id=tools.run_id,
            release_id=tools.release_id,
            ledger_revision=ledger_rev_before,
            expected_previous_revision=ledger_rev_before,
            head_revision=head_rev_before,
            cache_delta=cache_delta,
            episode_id=ep_id,
            extra={"committed": False},
        )
        return {
            "content": [{"type": "text", "text": json.dumps(dry_receipt, ensure_ascii=False, allow_nan=False, separators=(",", ":"))}],
            "details": details,
            "isError": False,
        }

    new_rev = head_rev_before + 1
    sources = tools._resolve_scene_sources() if hasattr(tools, "_resolve_scene_sources") else None
    native_exec: dict[str, Any] | None = None
    if sources is not None and dense_controls is not None:
        native_exec = _execute_native_commit_prefix(
            tools,
            head=head,
            call_id=call_id,
            new_rev=new_rev,
            cid=cid,
            cdig=cdig,
            bref=bref,
            req_steps=int(req_steps),
            sources=sources,
            dense=dense_controls,
            admitted=admitted,
        )
        end_doc = native_exec["end"]
        ns_end = int(end_doc["native_step"])
        t_end_s = float(end_doc["reference_time_s"])
        end_state_payload = {
            **end_doc,
            "head_revision": new_rev,
            "candidate_id": cid,
            "compiled_digest": cdig,
            "batch_ref": bref,
            "execution_id": native_exec["execution_id"],
            "native_dir": str(native_exec["native_dir"]),
        }
        end_ref = publish_artifact(tools, end_state_payload, "checkpoint", [dec_aid], origin="execution")
        end_sha = str(end_doc["state_sha256"])
    else:
        end_state_payload = {
            "schema": "trajectory.executed_checkpoint.v1",
            "head_revision": new_rev,
            "native_step": ns_end,
            "actual_time_s": t_end_s,
            "reference_time_s": t_end_s,
            "candidate_id": cid,
            "compiled_digest": cdig,
            "batch_ref": bref,
        }
        end_ref = publish_artifact(tools, end_state_payload, "checkpoint", [dec_aid], origin="execution")
        end_sha = end_ref["sha256"]

    prefix_entry = {
        "revision": new_rev,
        "candidate_id": cid,
        "compiled_digest": cdig,
        "batch_ref": bref,
        "start_ref": copy.deepcopy(head_start),
        "actual_end": {
            "kind": "executed_checkpoint",
            "native_step": ns_end,
            "actual_time_s": float(end_state_payload.get("actual_time_s", t_end_s)),
            "reference_time_s": t_end_s,
            "state_sha256": end_sha,
            "artifact_ref": end_ref,
        },
        "new_native_steps": int(req_steps),
        "decision_receipt_artifact_id": dec_aid,
        "end_artifact_id": end_ref["artifact_id"],
        "receipt_ref": decision_ref,
    }
    if native_exec is not None:
        prefix_entry["execution_id"] = native_exec["execution_id"]
        prefix_entry["execution_dir"] = str(native_exec["execution_dir"])
        prefix_entry["native_dir"] = str(native_exec["native_dir"])
        prefix_entry["native_receipt_ref"] = native_exec["native_receipt_ref"]
        prefix_entry["command_plan_ref"] = native_exec["command_plan_ref"]

    def _advance_head(cur: dict[str, Any], db: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del db
        tools.ledger.check_head(cur, expected_rev)
        cur_head = tools.ledger.head(cur)
        prefixes = list(cur_head.get("prefixes") or ())
        prefixes.append(prefix_entry)
        new_head = {
            "revision": new_rev,
            "start_ref": copy.deepcopy(prefix_entry["actual_end"]),
            "prefixes": prefixes,
            "branch_id": cid,
            "pending_execution": None,
            "tail_command_ref": admitted.get("command_plan_ref"),
        }
        return {
            "repair_heads": {"active": new_head},
            "repair_decisions": {dec_aid: decision_doc},
            "repair_execution_history": {f"rev_{new_rev}": prefix_entry},
        }, new_head

    write_res = tools.ledger.write(f"commit:{call_id}", "execution.commit", {"candidate_id": cid, "steps": int(req_steps)}, _advance_head)

    gs_commit = wg.record_post_commit(
        tools.root,
        committed=True,
        head_revision=new_rev,
        parent_head_revision=head_rev_before,
        physics_qualified_progress_s=t_end_s,
        candidate_id=cid,
        compiled_digest=cdig,
        batch_ref=bref,
        start_state_digest=start_sha,
        contact_plan_digest=admitted.get("contact_plan_digest"),
        native_step_range=[ns_base, ns_end],
        reference_time_range=[t_start_s, t_end_s],
        evidence_artifact_id=dec_aid,
        goal_id=params.get("goal_id"),
        physical_facts=compact_pf,
        decision_receipt_artifact_id=dec_aid,
        root_goal_info=root_info,
        event_id=f"commit:rev{new_rev}:{call_id}",
    )
    tools._runtime_cache_sig = None

    after_snap = tools.ledger.snapshot()
    after_head = tools.ledger.head(after_snap)
    from .actionable_summary import format_actionable_progress_summary

    dt_commit: float | None = tools._resolve_dt_s() if callable(getattr(tools, "_resolve_dt_s", None)) else None
    after_prefixes = list(after_head.get("prefixes") or ())
    gs_summary = tools.compact_goal_state(gs_commit, head=after_head)
    seam_commit = (
        ((compact_pf.get("dynamics_summary") or {}).get("smoothness_summary") or {}).get("seam")
        if isinstance(compact_pf, Mapping)
        else None
    )
    active_commit_goals = [
        g for g in (gs_commit.get("operational_goals") or ())
        if isinstance(g, Mapping) and g.get("status") != "superseded"
    ]
    commit_actionable = format_actionable_progress_summary(
        progress_s=float(t_end_s),
        task_end_s=_finite_float((gs_commit.get("root_goal") or {}).get("task_end_reference_s")),
        dt_s=dt_commit,
        active_goals=active_commit_goals,
        head_prefixes=after_prefixes,
        seam_info=seam_commit if isinstance(seam_commit, Mapping) else None,
        pending_count=1 if after_head.get("pending_execution") is not None else 0,
        ready=bool(gs_commit.get("ready_for_finish")),
    )
    compact_receipt: dict[str, Any] = {
        "status": "committed",
        "committed": True,
        "execution_head_mutated": True,
        "head_revision": new_rev,
        "expected_head_revision": expected_rev,
        "ledger_revision": write_res["ledger_revision"],
        "event_id": write_res["event_id"],
        "candidate_id": cid,
        "candidate_handle": chandle,
        "compiled_digest": cdig,
        "batch_ref": bref,
        "admitted_prefix_steps": int(req_steps),
        "decision_receipt_artifact_id": dec_aid,
        "end_artifact_id": end_ref["artifact_id"],
        "actual_end": {
            "kind": "executed_checkpoint",
            "native_step": ns_end,
            "actual_time_s": t_end_s,
            "reference_time_s": t_end_s,
            "state_sha256": end_sha,
        },
        "actionable_summary": commit_actionable,
        "physical_facts": compact_pf,
        "goal_state": gs_summary,
    }
    if ckpt_id is not None:
        compact_receipt["checkpoint_id"] = ckpt_id

    raw_txt = json.dumps(compact_receipt, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(raw_txt.encode("utf-8")) > COMPACT_COMMIT_RECEIPT_MAX_BYTES:
        if isinstance(compact_receipt.get("physical_facts"), dict):
            compact_receipt["physical_facts"].pop("smoothness", None)
            compact_receipt["physical_facts"].pop("contact_telemetry", None)
        raw_txt = json.dumps(compact_receipt, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    cache_delta = build_cache_partitions(
        head=after_head,
        goal_state_summary=gs_summary,
        budget=tools.ledger.remaining(state=after_snap),
        ledger_revision=write_res["ledger_revision"],
        episode_id=ep_id,
    )
    cmd_ref = (
        admitted.get("command_plan_ref")
        if isinstance(admitted.get("command_plan_ref"), Mapping)
        else (native_exec["command_plan_ref"] if native_exec is not None else None)
    )
    exec_env = build_execution_event_envelope(
        tools,
        release_id=tools.release_id,
        head_revision=new_rev,
        actual_end=prefix_entry["actual_end"],
        end_artifact_id=end_ref["artifact_id"],
        receipt_artifact_id=dec_aid,
        command_ref=cmd_ref,
    )
    details = build_tool_receipt(
        event_id=str(write_res["event_id"]),
        task_id=tools.task_id,
        run_id=tools.run_id,
        release_id=tools.release_id,
        ledger_revision=write_res["ledger_revision"],
        expected_previous_revision=ledger_rev_before,
        head_revision=new_rev,
        cache_delta=cache_delta,
        episode_id=ep_id,
        execution_envelope=exec_env,
        extra={"committed": True},
    )
    return {
        "content": [{"type": "text", "text": raw_txt}],
        "details": details,
        "isError": False,
    }


def execute_rewind(tools: Any, params: dict[str, Any], call_id: str) -> dict[str, Any]:
    snap = tools.ledger.snapshot()
    head = tools.ledger.head(snap)
    from_rev = int(head["revision"])
    ledger_rev_before = tools.ledger.revision(snap)
    if params.get("expected_head_revision") is not None:
        tools.ledger.check_head(snap, int(params["expected_head_revision"]))
    before_s = float(params["before_reference_time_s"])
    reason = str(params["reason"])

    prefixes = list(head.get("prefixes") or ())
    surviving: list[dict[str, Any]] = []
    superseded_commits: list[dict[str, Any]] = []
    for p in prefixes:
        t_end = _finite_float((p.get("actual_end") or {}).get("reference_time_s"))
        if t_end is not None and t_end < before_s - 1e-9:
            surviving.append(p)
        else:
            superseded_commits.append({
                "revision": p.get("revision"),
                "candidate_id": p.get("candidate_id"),
                "compiled_digest": p.get("compiled_digest"),
                "batch_ref": p.get("batch_ref"),
            })

    if surviving:
        target_last = surviving[-1]
        to_rev = int(target_last.get("revision") or 0)
        new_start_ref = copy.deepcopy(target_last["actual_end"])
        target_ref_s = float(new_start_ref.get("reference_time_s") or 0.0)
        branch_id = str(target_last.get("candidate_id") or "formal")
    else:
        to_rev = 0
        new_start_ref = {"kind": "formal_reset"}
        target_ref_s = 0.0
        branch_id = "formal"

    new_head = {
        "revision": to_rev,
        "start_ref": new_start_ref,
        "prefixes": surviving,
        "branch_id": branch_id,
        "pending_execution": None,
        "tail_command_ref": None,
    }
    rw_rec = {
        "from_head_revision": from_rev,
        "to_head_revision": to_rev,
        "before_reference_time_s": before_s,
        "target_reference_s": target_ref_s,
        "reason": reason,
        "superseded_commits": superseded_commits,
    }

    def _apply_rw(cur: dict[str, Any], db: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del db
        tools.ledger.check_head(cur, from_rev)
        return {
            "repair_heads": {"active": new_head},
            "repair_rewinds": {call_id: rw_rec},
        }, rw_rec

    write_res = tools.ledger.write(f"rewind:{call_id}", "checkpoint.rewind", {"before_s": before_s, "reason": reason}, _apply_rw)

    gs_rw = wg.record_post_rewind(
        tools.root,
        from_head_revision=from_rev,
        to_head_revision=to_rev,
        before_reference_time_s=before_s,
        reason=reason,
        target_reference_s=target_ref_s,
        physics_qualified_progress_s=target_ref_s,
        superseded_commits=superseded_commits,
        root_goal_info=tools._resolve_goal_root_info(),
        event_id=f"rewind:{call_id}",
    )
    tools._runtime_cache_sig = None

    after_snap = tools.ledger.snapshot()
    after_head = tools.ledger.head(after_snap)
    gs_summary = tools.compact_goal_state(gs_rw, head=after_head)
    ep_id = params.get("episode_id")
    cache_snapshot = build_cache_partitions(
        head=after_head,
        goal_state_summary=gs_summary,
        budget=tools.ledger.remaining(state=after_snap),
        ledger_revision=write_res["ledger_revision"],
        episode_id=ep_id,
    )
    details = build_tool_receipt(
        event_id=str(write_res["event_id"]),
        task_id=tools.task_id,
        run_id=tools.run_id,
        release_id=tools.release_id,
        ledger_revision=write_res["ledger_revision"],
        expected_previous_revision=ledger_rev_before,
        head_revision=to_rev,
        cache_snapshot=cache_snapshot,
        episode_id=ep_id,
    )
    payload = {
        "status": "rewound",
        "from_head_revision": from_rev,
        "to_head_revision": to_rev,
        "head_revision": to_rev,
        "target_reference_s": target_ref_s,
        "superseded_commits": superseded_commits,
        "ledger_revision": write_res["ledger_revision"],
        "goal_state": gs_summary,
    }
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))}],
        "details": details,
        "isError": False,
    }


def _is_native_prefix_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "RECEIPT.json").is_file()
        and (path / "trace.jsonl.gz").is_file()
        and (path / "END.json").is_file()
    )


def _scan_native_executions_index(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    found: list[tuple[Path, dict[str, Any]]] = []
    for base in (root / "repair" / "executions", root / "executions"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            cand = child / "native" if (child / "native").is_dir() else child
            if not _is_native_prefix_dir(cand):
                continue
            try:
                rec = read_strict_json(cand / "RECEIPT.json")
            except (OSError, ValueError):
                continue
            if isinstance(rec, Mapping):
                found.append((cand.resolve(), dict(rec)))
    return found


def _collect_committed_native_prefixes(tools: Any, head: Mapping[str, Any]) -> list[Path]:
    prefixes = list(head.get("prefixes") or ())
    if not prefixes:
        return []
    exec_index: list[tuple[Path, dict[str, Any]]] | None = None
    resolved: list[Path] = []
    for p in prefixes:
        if not isinstance(p, Mapping):
            return []
        cand_dirs: list[Path] = []
        for k in ("native_dir", "prefix_dir"):
            raw = p.get(k)
            if raw:
                rp = Path(str(raw))
                cand_dirs.append((rp if rp.is_absolute() else (tools.root / rp)).resolve())
        if p.get("execution_dir"):
            ed = Path(str(p["execution_dir"]))
            ed = (ed if ed.is_absolute() else (tools.root / ed)).resolve()
            cand_dirs.extend([ed / "native", ed])
        if p.get("execution_id"):
            eid = str(p["execution_id"]).strip()
            if eid:
                cand_dirs.extend([
                    (tools.root / "repair" / "executions" / eid / "native").resolve(),
                    (tools.root / "executions" / eid / "native").resolve(),
                ])
        for rk in ("native_receipt_ref", "receipt_ref"):
            ref_obj = p.get(rk)
            if isinstance(ref_obj, Mapping) and ref_obj.get("path"):
                rp = Path(str(ref_obj["path"]))
                rp = (rp if rp.is_absolute() else (tools.root / rp)).resolve()
                cand_dirs.append(rp.parent)
                if rp.parent.name != "native":
                    cand_dirs.append(rp.parent / "native")

        matched: Path | None = None
        for d in cand_dirs:
            if _is_native_prefix_dir(d):
                matched = d
                break

        if matched is None:
            if exec_index is None:
                exec_index = _scan_native_executions_index(tools.root)
            ns_start = (p.get("start_ref") or {}).get("native_step")
            ns_end = (p.get("actual_end") or {}).get("native_step")
            cdig = str(p.get("compiled_digest") or "").strip()
            for d, rec in exec_index:
                if d in resolved:
                    continue
                if ns_start is not None and rec.get("native_start_step") != int(ns_start):
                    continue
                if ns_end is not None and rec.get("native_end_step") != int(ns_end):
                    continue
                if cdig and rec.get("command_compiled_digest") and str(rec["command_compiled_digest"]) != cdig:
                    continue
                matched = d
                break

        if matched is None:
            return []
        resolved.append(matched)
    return resolved


def _resolve_finish_replay_inputs(
    tools: Any,
    params: Mapping[str, Any],
    head: Mapping[str, Any],
) -> tuple[list[Path], str, Path, tuple[str, str, str]] | None:
    prefix_dirs = _collect_committed_native_prefixes(tools, head)
    if not prefix_dirs:
        return None

    from core.shims.repair_min.scheduler import source_inputs

    candidates: list[str] = []
    for raw_c in (
        params.get("request_artifact_id"),
        tools.inputs.get("request"),
        tools.inputs.get("trajectory_request"),
        "TRAJECTORY_REQUEST.json",
    ):
        if raw_c is not None and str(raw_c).strip():
            candidates.append(str(raw_c).strip())

    for cand_aid in candidates:
        try:
            req_path = tools.resolve(cand_aid)
        except (ProtocolError, FileNotFoundError, OSError, ValueError):
            continue
        if not req_path.is_file():
            continue
        try:
            sources = source_inputs({"request_path": str(req_path)})
        except (ProtocolError, KeyError, TypeError, ValueError, OSError):
            continue
        clip, config, ref = sources
        if Path(clip).exists() and Path(config).is_file() and Path(ref).is_file():
            return prefix_dirs, cand_aid, req_path, sources
    return None


def _is_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _run_finish_replay_and_review(
    tools: Any,
    params: Mapping[str, Any],
    call_id: str,
    *,
    prefix_dirs: list[Path],
    req_aid: str,
    sources: tuple[str, str, str],
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], bool]:
    import shutil
    import core  # noqa: F401
    from core.frozen.final_review import evaluate_replay
    from core.sim.bimanual_replay import replay
    from library.review_triptych import generate_review_triptych
    from .replay_cache import compute_replay_cache_key, verify_replay_cache

    clip, config, ref = sources
    out = (tools.root / "outputs" / f"finish_{hashlib.sha256(call_id.encode('utf-8')).hexdigest()[:24]}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    replay_dir = out / "replay"

    # 1) Independent unassisted native replay (reuse ONLY when server-side online_finish_review matches exact content-addressed key)
    cache_info = compute_replay_cache_key(
        clip=clip,
        config=config,
        reference=ref,
        prefix_dirs=prefix_dirs,
        fps=30,
    )
    replay_cache_key = cache_info["replay_cache_key"]
    online_dir = (tools.root / "outputs" / "online_finish_review").resolve()
    verified_cache = verify_replay_cache(online_dir, replay_cache_key, require_triptych=True, require_closeups=False)
    reused_verified_cache = False

    if verified_cache is not None and (online_dir / "replay").is_dir():
        if replay_dir.exists():
            shutil.rmtree(replay_dir)
        # Never copy stale FINAL_REVIEW.json from online cache; step 2 always evaluates/gates it explicitly.
        shutil.copytree(online_dir / "replay", replay_dir, ignore=shutil.ignore_patterns("FINAL_REVIEW.json"))
        replay_res = read_strict_json(replay_dir / "RESULT.json")
        reused_verified_cache = True
    else:
        replay_res = replay(clip, config, ref, prefix_dirs, replay_dir)

    replay_result_path = replay_dir / "RESULT.json"
    replay_result_aid = tools.register(replay_result_path, "actual_execution")
    replay_for_eval = {
        **replay_res,
        "receipts": {"RESULT.json": replay_result_aid},
        "output_dir": str(replay_dir),
    }
    replay_receipt = {
        "schema": replay_res.get("schema"),
        "status": replay_res.get("status"),
        "all_states_identical": replay_res.get("all_states_identical"),
        "replayed_steps": replay_res.get("replayed_steps"),
        "reference_timeline_complete": replay_res.get("reference_timeline_complete"),
        "reference_tracking_chain_qualified": replay_res.get("reference_tracking_chain_qualified"),
        "retained_range": replay_res.get("retained_range"),
        "final_state_sha256": replay_res.get("final_state_sha256"),
        "trace_sha256": replay_res.get("trace_sha256"),
        "transitions_sha256": replay_res.get("transitions_sha256"),
        "output_dir": str(replay_dir),
        "replay_cache_key": replay_cache_key,
        "reused_verified_cache": reused_verified_cache,
        "receipts": {"RESULT.json": replay_result_aid},
    }

    # 2) Frozen final_review (NEVER skipped when CUDA is available)
    if _is_cuda_available():
        from .final_review_preflight import summarize_final_review_failures

        eval_params = {**params, "request_artifact_id": req_aid}
        fr_res = evaluate_replay(tools, eval_params, replay_for_eval)
        fr_diag = summarize_final_review_failures(fr_res)
        final_review_path = replay_dir / "FINAL_REVIEW.json"
        final_review_receipt = {
            "schema": fr_res.get("schema"),
            "status": "recorded",
            "objective_outcome": fr_res.get("objective_outcome"),
            "full_reference_coverage": fr_res.get("full_reference_coverage"),
            "duration_within_bounds": fr_res.get("duration_within_bounds"),
            "tracking_qualified": fr_res.get("tracking_qualified"),
            "human_review_status": fr_res.get("human_review_status"),
            "failed_conditions": fr_diag["failed_conditions"],
            "unknown_conditions": fr_diag["unknown_conditions"],
            "artifact_ref": fr_res.get("artifact_ref"),
            "path": str(final_review_path),
        }
        objective_passed = fr_res.get("objective_outcome") == "passed"
    else:
        final_review_receipt = {
            "status": "unavailable",
            "objective_outcome": "unknown",
            "error_code": "cuda_unavailable",
            "error": "CUDA is unavailable (torch.cuda.is_available() is False); FINAL_REVIEW.json requires CUDA execution",
            "cuda_available": False,
        }
        objective_passed = False

    # 3) White-box 3-way review triptych & deviation report (reuse verified server-side artifacts when key matches)
    if reused_verified_cache and (online_dir / "REVIEW_DEVIATION_REPORT.json").is_file() and (online_dir / "REVIEW_TRIPTYCH_PREVIEW.png").is_file():
        for fname in ("REVIEW_DEVIATION_REPORT.json", "REVIEW_TRIPTYCH_PREVIEW.png", "REVIEW_TRIPTYCH.mp4"):
            src_f = online_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, out / fname)
        dev_doc = read_strict_json(out / "REVIEW_DEVIATION_REPORT.json")
        rt_res = {
            "schema": dev_doc.get("schema") or "trajectory.review_triptych.v1",
            "report_path": str(out / "REVIEW_DEVIATION_REPORT.json"),
            "preview_path": str(out / "REVIEW_TRIPTYCH_PREVIEW.png"),
            "video_path": str(out / "REVIEW_TRIPTYCH.mp4") if (out / "REVIEW_TRIPTYCH.mp4").is_file() else None,
            "video_status": "generated" if (out / "REVIEW_TRIPTYCH.mp4").is_file() else "unavailable",
            "fps": int(dev_doc.get("fps") or 30),
            "frame_count": dev_doc.get("frame_count"),
        }
    else:
        staged_video_path: str | None = None
        for cand_vid in (out / "render" / "staged.mp4", out / "render" / "reference.mp4", Path(ref).parent / "reference.mp4"):
            if cand_vid.is_file():
                staged_video_path = str(cand_vid)
                break
        rt_res = generate_review_triptych(
            clip,
            config,
            ref,
            replay_dir,
            out,
            staged_video_path=staged_video_path,
            fps=30,
        )
    dev_path = Path(str(rt_res.get("report_path") or (out / "REVIEW_DEVIATION_REPORT.json")))
    dev_aid = tools.register(dev_path, "actual_execution") if dev_path.is_file() else None
    prev_raw = rt_res.get("preview_path")
    prev_path = Path(str(prev_raw)) if prev_raw else (out / "REVIEW_TRIPTYCH_PREVIEW.png")
    prev_aid = tools.register(prev_path, "actual_execution") if prev_path.is_file() else None

    vid_status = str(rt_res.get("video_status") or "").strip()
    vid_raw = rt_res.get("video_path")
    vid_path = Path(str(vid_raw)) if (vid_status != "unavailable" and vid_raw) else None
    vid_recorded = bool(vid_status != "unavailable" and vid_path is not None and vid_path.is_file())
    vid_aid = tools.register(vid_path, "actual_execution") if vid_recorded and vid_path is not None else None

    review_triptych_receipt = {
        "schema": rt_res.get("schema"),
        "status": "recorded" if (vid_recorded or dev_aid or prev_aid) else "unavailable",
        "video_status": vid_status or ("generated" if vid_recorded else "unavailable"),
        "video_error": rt_res.get("video_error"),
        "fps": int(rt_res.get("fps") or 30),
        "frame_count": rt_res.get("frame_count"),
        "video_path": str(vid_path) if vid_recorded and vid_path is not None else None,
        "triptych_artifact_id": vid_aid,
        "report_path": str(dev_path) if dev_path.is_file() else None,
        "deviation_report_artifact_id": dev_aid,
        "preview_path": str(prev_path) if prev_path.is_file() else None,
        "preview_artifact_id": prev_aid,
    }
    return out, replay_receipt, final_review_receipt, review_triptych_receipt, objective_passed


def _compute_prefix_chain_digest(tools: Any, head: Mapping[str, Any], task_end_s: float | None) -> str:
    prefixes_sig: list[dict[str, Any]] = []
    for p in head.get("prefixes") or ():
        if not isinstance(p, Mapping):
            continue
        rec_ref = p.get("receipt_ref") if isinstance(p.get("receipt_ref"), Mapping) else {}
        sref = p.get("start_ref") if isinstance(p.get("start_ref"), Mapping) else {}
        aend = p.get("actual_end") if isinstance(p.get("actual_end"), Mapping) else {}
        prefixes_sig.append({
            "start_step": sref.get("native_step"),
            "end_step": aend.get("native_step", p.get("native_end_step")),
            "committed_steps": p.get("new_native_steps", p.get("committed_steps")),
            "candidate_id": p.get("candidate_id"),
            "compiled_digest": p.get("compiled_digest"),
            "receipt_aid": rec_ref.get("artifact_id"),
            "receipt_sha256": rec_ref.get("sha256"),
            "state_sha256": aend.get("state_sha256") or p.get("end_state_sha256"),
        })
    payload = {
        "release_id": str(getattr(tools, "release_id", "") or ""),
        "head_revision": int(head.get("revision") or 0),
        "task_end_reference_s": float(task_end_s) if task_end_s is not None else None,
        "prefixes": prefixes_sig,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_goal_state_digest(gs: Mapping[str, Any]) -> str:
    goals_sig = []
    for g in gs.get("operational_goals") or ():
        if not isinstance(g, Mapping) or g.get("status") == "superseded":
            continue
        cp = g.get("contact_plan") if isinstance(g.get("contact_plan"), Mapping) else {}
        goals_sig.append({
            "goal_id": str(g.get("goal_id") or ""),
            "status": str(g.get("status") or ""),
            "tri_evidence_complete": bool(g.get("tri_evidence_complete")),
            "contact_plan_digest": cp.get("contact_plan_digest") or g.get("expected_contact_plan_digest"),
            "reference_time_range": g.get("reference_time_range"),
        })
    rg = gs.get("root_goal") if isinstance(gs.get("root_goal"), Mapping) else {}
    payload = {
        "task_end_reference_s": rg.get("task_end_reference_s"),
        "physics_qualified_progress_s": gs.get("physics_qualified_progress_s"),
        "ready_for_finish": bool(gs.get("ready_for_finish")),
        "goals": goals_sig,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _format_goal_gap_detail(
    g: Mapping[str, Any],
    head_prefixes: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    from .actionable_summary import format_goal_gap_detail

    return format_goal_gap_detail(g, head_prefixes)


def validate_frozen_protocol_authority(tools: Any) -> dict[str, Any] | None:
    """Validate ``tools`` against the frozen ``authority(RepairService(tools))`` contract.

    Returns the resolved authority bundle when ``repair.experiment_protocol_ref`` is configured,
    or ``None`` when no frozen experiment protocol is attached (e.g. standalone unit configs).
    Raises ``ProtocolError`` with exact release-ID diagnostics when release or protocol bindings differ.
    """
    repair_cfg = tools.config.get("repair") if isinstance(tools.config.get("repair"), Mapping) else {}
    raw_ref = repair_cfg.get("experiment_protocol_ref")
    if not raw_ref:
        return None
    if not isinstance(raw_ref, Mapping) or not str(raw_ref.get("artifact_id") or "").strip():
        raise ProtocolError(
            "binding_mismatch",
            f"Invalid repair.experiment_protocol_ref: expected mapping with non-empty artifact_id, got {raw_ref!r}",
        )
    import core  # noqa: F401
    from core.shims.repair_min.protocol import authority
    from core.shims.repair_min.service import RepairService

    service = RepairService(tools)
    try:
        return authority(service)
    except ProtocolError as exc:
        if exc.code == "binding_mismatch" and "Release mismatch" in str(exc):
            src_rel: str | None = None
            try:
                from core.shims.repair_min.files import read as _read_json

                pref = service.resolve_ref(repair_cfg["experiment_protocol_ref"])
                proto = _read_json(tools.resolve(pref["artifact_id"]))
                sref = service.resolve_ref(proto["source_manifest_ref"])
                sources = _read_json(tools.resolve(sref["artifact_id"]))
                src_rel = str(sources.get("release_id") or "")
            except Exception:
                src_rel = None
            svc_rel = str(getattr(service, "release_id", None) or "")
            detail = (
                f"Release mismatch: source_manifest.release_id={src_rel!r} != active service.release_id={svc_rel!r}. "
                "Rebuild the Pass-1 bridge (bridge_pyrua) via pass1/tools/prepare_from_pass1.py against the active deployed release."
            )
            raise ProtocolError(
                exc.code,
                detail,
                bound_inputs={
                    "source_manifest_release_id": src_rel,
                    "service_release_id": svc_rel,
                },
            ) from exc
        raise


def evaluate_finish_preflight(tools: Any, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Single-truth cheap pre-finish readiness audit shared by internal preflight RPC and ``execute_finish``."""
    from .actionable_summary import format_actionable_progress_summary
    from .task_clock import REFERENCE_TIME_EPS_S

    p = dict(params or {})
    snap = tools.ledger.snapshot()
    head = tools.ledger.head(snap)
    head_prefixes = list(head.get("prefixes") or ())
    head_rev = int(head["revision"])
    ledger_rev = tools.ledger.revision(snap)
    prog_s = _finite_float((head.get("start_ref") or {}).get("reference_time_s")) or 0.0
    root_info = tools._resolve_goal_root_info()
    gs = wg.load_goal_state(tools.root, init_if_missing=True, root_goal_info=root_info)
    assert gs is not None

    active_goals = [
        g for g in (gs.get("operational_goals") or ())
        if isinstance(g, Mapping) and g.get("status") != "superseded"
    ]
    unresolved_ids = [str(g.get("goal_id")) for g in active_goals if g.get("status") == "unresolved"]
    unverified_ids = [
        str(g.get("goal_id"))
        for g in active_goals
        if not (g.get("status") == "verified" and g.get("tri_evidence_complete") is True)
    ]
    task_end_s = _finite_float((gs.get("root_goal") or {}).get("task_end_reference_s"))
    internal_skip_replay = p.get("skip_replay") is True

    dt_s: float | None = None
    scene_c = getattr(tools, "_scene_cache", None)
    if scene_c is not None and getattr(scene_c, "dt", None):
        dt_s = _finite_float(getattr(scene_c, "dt"))
    elif getattr(tools, "_model_cache", None) is not None:
        dt_s = _finite_float(getattr(tools._model_cache.opt, "timestep", None))

    gaps: list[dict[str, Any]] = []
    if head.get("pending_execution") is not None:
        gaps.append({
            "code": "pending_execution_unresolved",
            "message": "Cannot finish while execution_head.pending_execution is unresolved",
        })
    if not (head_rev >= 1 and bool(head_prefixes)):
        gaps.append({
            "code": "no_committed_prefix",
            "message": "Cannot finish before at least one physically executed prefix is committed",
        })
    if unresolved_ids:
        gaps.append({
            "code": "unresolved_operational_goals",
            "goal_ids": unresolved_ids,
            "details": [_format_goal_gap_detail(g, head_prefixes) for g in active_goals if str(g.get("goal_id")) in unresolved_ids],
            "message": f"Cannot finish while operational goals remain unresolved: {unresolved_ids}",
        })
    if unverified_ids:
        gaps.append({
            "code": "unverified_operational_goals",
            "goal_ids": unverified_ids,
            "details": [_format_goal_gap_detail(g, head_prefixes) for g in active_goals if str(g.get("goal_id")) in unverified_ids],
            "message": f"Cannot finish before all operational goals are triad-verified: {unverified_ids}",
        })
    if task_end_s is None and not (internal_skip_replay and not active_goals):
        gaps.append({
            "code": "missing_frozen_task_end_reference_s",
            "message": "Cannot finish without authoritative frozen Pass-1 task_end_reference_s",
        })
    elif task_end_s is not None and prog_s < task_end_s - REFERENCE_TIME_EPS_S:
        rem_s = max(0.0, task_end_s - prog_s)
        rem_steps = int(max(1, math.ceil(rem_s / dt_s - 1e-9))) if (dt_s is not None and dt_s > 0.0) else None
        step_hint = f" (~{rem_steps} step{'s' if rem_steps != 1 else ''})" if rem_steps is not None else ""
        gaps.append({
            "code": "short_of_task_end",
            "progress_s": prog_s,
            "task_end_reference_s": task_end_s,
            "remaining_s": rem_s,
            "remaining_steps_est": rem_steps,
            "message": (
                f"Cannot finish before committed progress ({prog_s:.6f}s) reaches "
                f"task_end_reference_s ({task_end_s:.6f}s; short by {rem_s:.6f}s{step_hint})"
            ),
        })
    if not (bool(gs.get("ready_for_finish")) or (internal_skip_replay and task_end_s is None and not active_goals)):
        gaps.append({
            "code": "goal_state_not_ready",
            "message": "Goal state ready_for_finish is False",
        })

    if not internal_skip_replay:
        try:
            validate_frozen_protocol_authority(tools)
        except (ProtocolError, FileNotFoundError, ValueError, KeyError, TypeError) as exc:
            gap_entry: dict[str, Any] = {
                "code": "protocol_binding_mismatch",
                "error_code": str(getattr(exc, "code", None) or type(exc).__name__),
                "message": str(exc),
            }
            bound = exc.report.get("bound_inputs") if isinstance(getattr(exc, "report", None), Mapping) else None
            if isinstance(bound, Mapping) and bound:
                gap_entry["details"] = dict(bound)
            gaps.append(gap_entry)

    replay_inputs = None
    if not internal_skip_replay and not gaps:
        replay_inputs = _resolve_finish_replay_inputs(tools, p, head)
        if replay_inputs is None:
            gaps.append({
                "code": "missing_replay_inputs",
                "message": "Cannot finish without valid Pass-1 request and contiguous committed native/ prefix directories for independent replay",
            })

    ready = len(gaps) == 0
    actionable = format_actionable_progress_summary(
        progress_s=prog_s,
        task_end_s=task_end_s,
        dt_s=dt_s,
        active_goals=active_goals,
        head_prefixes=head_prefixes,
        pending_count=1 if head.get("pending_execution") is not None else 0,
        ready=ready,
        extra_gaps=gaps,
    )
    return {
        "schema": "trajectory.finish_preflight.v1",
        "ready": ready,
        "head_revision": head_rev,
        "ledger_revision": ledger_rev,
        "progress_s": prog_s,
        "task_end_reference_s": task_end_s,
        "prefix_chain_digest": _compute_prefix_chain_digest(tools, head, task_end_s),
        "goal_state_digest": _compute_goal_state_digest(gs),
        "blocking_gaps": gaps,
        "actionable_summary": actionable,
        "_internal": {
            "snap": snap,
            "head": head,
            "gs": gs,
            "root_info": root_info,
            "replay_inputs": replay_inputs,
        },
    }


def execute_finish(tools: Any, params: dict[str, Any], call_id: str) -> dict[str, Any]:
    preflight = evaluate_finish_preflight(tools, params)
    internal = preflight["_internal"]
    head = internal["head"]
    head_rev = int(preflight["head_revision"])
    ledger_rev_before = int(preflight["ledger_revision"])
    prog_s = float(preflight["progress_s"])
    root_info = internal["root_info"]
    prefix_chain_digest_before = str(preflight["prefix_chain_digest"])
    goal_state_digest_before = str(preflight["goal_state_digest"])

    if not preflight["ready"]:
        primary = preflight["blocking_gaps"][0]
        raise ProtocolError(
            "resolve_needed",
            str(primary["message"]),
            bound_inputs={
                "actionable_summary": preflight["actionable_summary"],
                "blocking_gaps": preflight["blocking_gaps"],
                "progress_s": preflight["progress_s"],
                "task_end_reference_s": preflight["task_end_reference_s"],
            },
        )

    req_aid = params.get("request_artifact_id") or tools.inputs.get("request") or "auto_resolved_request"
    prefix_ids = params.get("prefix_receipt_artifact_ids") or [
        (p.get("receipt_ref") or {}).get("artifact_id")
        for p in (head.get("prefixes") or ())
        if isinstance(p, Mapping) and isinstance(p.get("receipt_ref"), Mapping) and p["receipt_ref"].get("artifact_id")
    ]

    internal_skip_replay = params.get("skip_replay") is True
    finish_out_dir: Path | None = None
    replay_receipt: dict[str, Any] | None = None
    final_review_receipt: dict[str, Any] | None = None
    review_triptych_receipt: dict[str, Any] | None = None

    if internal_skip_replay:
        objective_passed = True
    else:
        replay_inputs = internal["replay_inputs"] or _resolve_finish_replay_inputs(tools, params, head)
        require(
            replay_inputs is not None,
            "resolve_needed",
            "Cannot finish without valid Pass-1 request and contiguous committed native/ prefix directories for independent replay",
        )
        prefix_dirs, resolved_req_aid, _, sources = replay_inputs
        req_aid = resolved_req_aid
        (
            finish_out_dir,
            replay_receipt,
            final_review_receipt,
            review_triptych_receipt,
            objective_passed,
        ) = _run_finish_replay_and_review(
            tools,
            params,
            call_id,
            prefix_dirs=prefix_dirs,
            req_aid=resolved_req_aid,
            sources=sources,
        )

    # Re-verify head, prefix chain, and goal state have not drifted before final delivery write.
    post_check = evaluate_finish_preflight(tools, params)
    require(
        post_check["ready"]
        and int(post_check["head_revision"]) == head_rev
        and str(post_check["prefix_chain_digest"]) == prefix_chain_digest_before
        and str(post_check["goal_state_digest"]) == goal_state_digest_before,
        "stale_head",
        "Execution head or goal state changed during finish replay/review; re-run finish against the latest state",
    )

    delivery_doc: dict[str, Any] = {
        "schema": "trajectory_harness.pi_delivery.v1",
        "task_id": tools.task_id,
        "run_id": tools.run_id,
        "release_id": tools.release_id,
        "head_revision": head_rev,
        "request_artifact_id": str(req_aid),
        "prefix_receipt_artifact_ids": list(prefix_ids),
        "physics_qualified_progress_s": prog_s,
        "objective_passed": objective_passed,
        "finished_at_utc": utc_now(),
    }
    if replay_receipt is not None:
        delivery_doc["replay"] = replay_receipt
    if final_review_receipt is not None:
        delivery_doc["final_review"] = final_review_receipt
    if review_triptych_receipt is not None:
        delivery_doc["review_triptych"] = review_triptych_receipt

    if finish_out_dir is not None:
        delivery_json_path = finish_out_dir / "DELIVERY.json"
        publish_immutable(delivery_json_path, delivery_doc)
        tools.register(delivery_json_path, "actual_execution")
    else:
        delivery_json_path = None

    deliv_ref = publish_artifact(tools, delivery_doc, "delivery", origin="finish")
    deliv_aid = deliv_ref["artifact_id"]

    def _mark_finish(cur: dict[str, Any], db: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del db
        tools.ledger.check_head(cur, head_rev)
        return {"repair_deliveries": {deliv_aid: delivery_doc}}, delivery_doc

    write_res = tools.ledger.write(
        f"finish:{call_id}",
        "execution.finish",
        {"delivery_artifact_id": deliv_aid, "head_revision": head_rev},
        _mark_finish,
    )

    gs_fin = wg.record_finish(
        tools.root,
        delivery_artifact_id=deliv_aid,
        head_revision=head_rev,
        physics_qualified_progress_s=prog_s,
        objective_passed=objective_passed,
        root_goal_info=root_info,
        event_id=f"finish:{call_id}",
    )
    after_snap = tools.ledger.snapshot()
    after_head = tools.ledger.head(after_snap)
    gs_summary = tools.compact_goal_state(gs_fin, head=after_head)
    ep_id = params.get("episode_id")
    cache_delta = build_cache_partitions(
        head=after_head,
        goal_state_summary=gs_summary,
        budget=tools.ledger.remaining(state=after_snap),
        ledger_revision=write_res["ledger_revision"],
        episode_id=ep_id,
    )
    details = build_tool_receipt(
        event_id=str(write_res["event_id"]),
        task_id=tools.task_id,
        run_id=tools.run_id,
        release_id=tools.release_id,
        ledger_revision=write_res["ledger_revision"],
        expected_previous_revision=ledger_rev_before,
        head_revision=head_rev,
        cache_delta=cache_delta,
        episode_id=ep_id,
        extra={"delivery_artifact_id": deliv_aid},
    )
    payload: dict[str, Any] = {
        "schema": "trajectory_harness.pi_delivery.v1",
        "status": "finished",
        "delivery_artifact_id": deliv_aid,
        "head_revision": head_rev,
        "objective_passed": objective_passed,
        "goal_state": gs_summary,
    }
    if replay_receipt is not None:
        payload["replay_result_artifact_id"] = replay_receipt["receipts"]["RESULT.json"]
    if final_review_receipt is not None:
        payload["final_review_status"] = final_review_receipt.get("objective_outcome") or final_review_receipt.get("status")
        fr_ref = final_review_receipt.get("artifact_ref")
        if isinstance(fr_ref, Mapping) and fr_ref.get("artifact_id"):
            payload["final_review_artifact_id"] = fr_ref["artifact_id"]
        if not objective_passed:
            failed_conds = final_review_receipt.get("failed_conditions")
            unknown_conds = final_review_receipt.get("unknown_conditions")
            if isinstance(failed_conds, list) and failed_conds:
                payload["final_review_failed_conditions"] = failed_conds
            if isinstance(unknown_conds, list) and unknown_conds:
                payload["final_review_unknown_conditions"] = unknown_conds
            flags = {
                k: final_review_receipt.get(k)
                for k in ("full_reference_coverage", "duration_within_bounds", "tracking_qualified")
                if k in final_review_receipt
            }
            if flags:
                payload["final_review_flags"] = flags
    if review_triptych_receipt is not None:
        payload["review_triptych_status"] = review_triptych_receipt.get("status")
        if review_triptych_receipt.get("triptych_artifact_id"):
            payload["review_triptych_artifact_id"] = review_triptych_receipt["triptych_artifact_id"]
        if review_triptych_receipt.get("preview_artifact_id"):
            payload["review_preview_artifact_id"] = review_triptych_receipt["preview_artifact_id"]
        if review_triptych_receipt.get("deviation_report_artifact_id"):
            payload["deviation_report_artifact_id"] = review_triptych_receipt["deviation_report_artifact_id"]
    if delivery_json_path is not None:
        payload["delivery_path"] = str(delivery_json_path)
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))}],
        "details": details,
        "isError": False,
    }
