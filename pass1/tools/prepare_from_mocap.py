#!/usr/bin/env python3
"""Free-replay-first gate -> optional Pass 2 white-box repair bridge for mocap clips.

Implements the cheap-first funnel:
  1. Run $0 operation_library_v1 validation (intake -> human_quality -> retarget
     -> unaided MuJoCo replay), or inspect an existing verified run directory.
  2. Case A (free replay passes): route='free_replay_pass', 0 LLM tokens, emit
     manifest ready for ops.py render / review / export.
  3. Case B (geometry/retarget passes, dynamics replay drops/slips):
     route='needs_pass2_repair', deterministically emit a Pass 2-compatible
     Canonical Task Bundle manifest (MOCAP_PASS2_HANDOFF.json) + formal reset
     so Pass 2 white-box repair can run without any RGB frontend/SAM3/SAM3D.
  4. Case C (intake, human_quality, or retarget fails): route='dropped_early'
     with exact drop_stage and drop_reason (zero physics/LLM wasted).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401

from library.common import GateError, arrays, load_clip, new_dir, read_json, resolve, sha256, write_json
from library.workflow import run as run_workflow, verify_artifacts


def _extract_binary_spans(
    mask: np.ndarray,
    times: np.ndarray,
    *,
    hand: str,
    obj: str,
    source: str,
    min_frames: int = 1,
) -> list[dict[str, Any]]:
    """Extract contiguous True spans as half-open frame indices and seconds."""
    active = np.asarray(mask, dtype=bool).reshape(-1)
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    if len(active) == 0 or len(active) != len(t):
        return []
    padded = np.r_[False, active, False]
    edges = np.flatnonzero(np.diff(padded)).reshape(-1, 2)
    spans: list[dict[str, Any]] = []
    for start, end in edges:
        if int(end - start) < min_frames:
            continue
        spans.append(
            {
                "hand": hand,
                "object": obj,
                "source": source,
                "start_frame": int(start),
                "end_frame": int(end),
                "start_s": float(t[start]),
                "end_s": float(t[end - 1]),
                "duration_s": float(t[end - 1] - t[start]),
            }
        )
    return spans


def _extract_contact_spans(
    meta: dict[str, Any],
    clip_arrays: dict[str, np.ndarray],
    rollout: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Collect deterministic contact spans from clip labels and replay channels."""
    hands = list(meta.get("hands", []))
    objects = list(meta.get("objects", []))
    t_clip = np.asarray(clip_arrays["timestamps"], dtype=np.float64)
    t_rel = t_clip - t_clip[0]

    label_spans: list[dict[str, Any]] = []
    if "contact" in clip_arrays:
        contact = np.asarray(clip_arrays["contact"])
        for hi, hand in enumerate(hands):
            for oi, obj in enumerate(objects):
                label_spans.extend(
                    _extract_binary_spans(
                        contact[:, hi, oi] == 1,
                        t_rel,
                        hand=hand,
                        obj=obj,
                        source="clip_contact_label",
                    )
                )

    observed_spans: list[dict[str, Any]] = []
    missing_spans: list[dict[str, Any]] = []
    if rollout is not None and "time_s" in rollout:
        t_sim = np.asarray(rollout["time_s"], dtype=np.float64)
        for hand in hands:
            for obj in objects:
                ckey = f"contact:{hand}:{obj}"
                if ckey in rollout:
                    observed_spans.extend(
                        _extract_binary_spans(
                            np.asarray(rollout[ckey]) > 0,
                            t_sim,
                            hand=hand,
                            obj=obj,
                            source="replay_observed_contact",
                        )
                    )
                mkey = f"expected_contact_missing:{hand}:{obj}"
                if mkey in rollout:
                    missing_spans.extend(
                        _extract_binary_spans(
                            np.asarray(rollout[mkey]) > 0,
                            t_sim,
                            hand=hand,
                            obj=obj,
                            source="expected_contact_missing",
                        )
                    )

    combined = label_spans if label_spans else observed_spans
    return {
        "primary_spans": combined,
        "clip_label_spans": label_spans,
        "replay_observed_spans": observed_spans,
        "expected_contact_missing_spans": missing_spans,
    }


def _build_failure_diagnostics(
    report: dict[str, Any],
    meta: dict[str, Any],
    rollout: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Summarize dynamics replay failure diagnostics for Pass 2 white-box repair."""
    sim_metrics = report.get("sim_metrics") or {}
    drop_reason = report.get("drop_reason") or ""
    reasons = [r for r in drop_reason.split(";") if r]
    failed_predicates = [p for p in sim_metrics.get("predicates", []) if not p.get("passed")]

    per_object_drift: dict[str, Any] = {}
    per_hand_object_contact: dict[str, Any] = {}
    if rollout is not None and "time_s" in rollout:
        t_sim = np.asarray(rollout["time_s"], dtype=np.float64)
        for obj in meta.get("objects", []):
            entry: dict[str, Any] = {}
            pos_key = f"reference_position_error:{obj}"
            rot_key = f"reference_rotation_error:{obj}"
            disp_key = f"displacement:{obj}"
            if pos_key in rollout:
                vals = np.asarray(rollout[pos_key], dtype=np.float64)
                finite = np.isfinite(vals)
                if finite.any():
                    entry["max_position_error_m"] = float(vals[finite].max())
                    entry["mean_position_error_m"] = float(vals[finite].mean())
                    exceed = finite & (vals > 0.03)
                    entry["first_position_drift_s"] = float(t_sim[np.flatnonzero(exceed)[0]]) if exceed.any() else None
            if rot_key in rollout:
                vals = np.asarray(rollout[rot_key], dtype=np.float64)
                finite = np.isfinite(vals)
                if finite.any():
                    entry["max_rotation_error_rad"] = float(vals[finite].max())
                    entry["mean_rotation_error_rad"] = float(vals[finite].mean())
            if disp_key in rollout:
                disp = np.asarray(rollout[disp_key], dtype=np.float64)
                if disp.ndim == 2 and len(disp):
                    norms = np.linalg.norm(disp, axis=1)
                    entry["max_displacement_m"] = float(norms.max())
                    entry["final_displacement_m"] = float(norms[-1])
            per_object_drift[obj] = entry

        for hand in meta.get("hands", []):
            for obj in meta.get("objects", []):
                pair_key = f"{hand}:{obj}"
                pair_summary: dict[str, Any] = {}
                ckey = f"contact:{hand}:{obj}"
                fkey = f"normal_force:{hand}:{obj}"
                mkey = f"expected_contact_missing:{hand}:{obj}"
                if ckey in rollout:
                    c = np.asarray(rollout[ckey])
                    pair_summary["contact_frame_fraction"] = float(np.mean(c > 0))
                if fkey in rollout:
                    f = np.asarray(rollout[fkey], dtype=np.float64)
                    pair_summary["max_normal_force_n"] = float(f.max()) if len(f) else 0.0
                if mkey in rollout:
                    miss = np.asarray(rollout[mkey]) > 0
                    pair_summary["expected_contact_missing_fraction"] = float(np.mean(miss))
                    pair_summary["first_contact_loss_s"] = float(t_sim[np.flatnonzero(miss)[0]]) if miss.any() else None
                per_hand_object_contact[pair_key] = pair_summary

    return {
        "drop_stage": report.get("drop_stage"),
        "drop_reason": drop_reason,
        "failure_reasons": reasons,
        "failed_predicates": failed_predicates,
        "sim_metrics_summary": {
            key: sim_metrics.get(key)
            for key in (
                "task_success",
                "task_scope",
                "steps",
                "timestep_s",
                "q_tracking_max_rad",
                "penetration_max_m",
                "self_penetration_max_m",
                "velocity_limit_ratio",
                "acceleration_limit_ratio",
                "torque_limit_ratio",
                "actual_joint_limit_violation_rad",
                "object_state_writes_after_initialization",
                "peak_acceleration_event",
            )
            if key in sim_metrics
        },
        "per_object_drift": per_object_drift,
        "per_hand_object_contact": per_hand_object_contact,
    }


def _export_formal_reset(
    out_dir: Path,
    scene_path: Path,
    model_cfg: dict[str, Any],
    meta: dict[str, Any],
    clip_arrays: dict[str, np.ndarray],
    retarget_arrays: dict[str, np.ndarray],
    report_model_hash: str | None = None,
) -> dict[str, Any]:
    """Deterministically materialize a reference_bundle.formal_reset.v1 snapshot at t=0."""
    import mujoco
    from scipy.spatial.transform import Rotation

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    with tempfile.TemporaryDirectory() as tmp:
        mjb = Path(tmp) / "scene.mjb"
        mujoco.mj_saveModel(model, str(mjb), None)
        compiled_hash = sha256(mjb)

    if report_model_hash and report_model_hash != compiled_hash:
        raise GateError("formal_reset_compiled_model_hash_mismatch")

    def pose_to_wxyz(pose: np.ndarray) -> np.ndarray:
        return Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]

    roots0 = np.asarray(retarget_arrays["root_pose"][0], dtype=np.float64)
    q0 = np.asarray(retarget_arrays["q_command"][0], dtype=np.float64)
    joint_names = [str(x) for x in np.asarray(retarget_arrays["joint_names"]).tolist()]

    initial_hand_roots: dict[str, list[list[float]]] = {}
    for idx, hand_cfg in enumerate(model_cfg.get("hands", [])):
        pose = roots0[idx]
        initial_hand_roots[hand_cfg["side"]] = pose.tolist()
        free_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hand_cfg["free_joint"])
        if free_id >= 0:
            adr = int(model.jnt_qposadr[free_id])
            data.qpos[adr : adr + 7] = np.r_[pose[:3, 3], pose_to_wxyz(pose)]
        driver_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand_cfg["mocap_body"])
        if driver_id >= 0 and int(model.body_mocapid[driver_id]) >= 0:
            mid = int(model.body_mocapid[driver_id])
            data.mocap_pos[mid] = pose[:3, 3]
            data.mocap_quat[mid] = pose_to_wxyz(pose)

    initial_q: dict[str, float] = {}
    for jname, val in zip(joint_names, q0.tolist()):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = float(val)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
        if aid >= 0:
            data.ctrl[aid] = float(val)
        initial_q[jname] = float(val)

    # Also match actuator_names when actuator name differs from joint name (e.g. demo fixture).
    offset = 0
    for hand_cfg in model_cfg.get("hands", []):
        anames = hand_cfg.get("actuator_names", [])
        for k, aname in enumerate(anames):
            if offset + k < len(q0):
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid >= 0:
                    data.ctrl[aid] = float(q0[offset + k])
        offset += len(anames)

    initial_objects = clip_arrays.get("object_initial_pose")
    if initial_objects is None and "object_pose" in clip_arrays:
        initial_objects = clip_arrays["object_pose"][0]

    initial_object_poses: dict[str, list[list[float]]] = {}
    clip_objects = list(meta.get("objects", []))
    for obj_cfg in model_cfg.get("objects", []):
        oid = obj_cfg["id"]
        if oid in clip_objects and initial_objects is not None:
            pose = np.asarray(initial_objects[clip_objects.index(oid)], dtype=np.float64)
            initial_object_poses[oid] = pose.tolist()
            if obj_cfg.get("free_joint"):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, obj_cfg["free_joint"])
                if jid >= 0:
                    adr = int(model.jnt_qposadr[jid])
                    data.qpos[adr : adr + 7] = np.r_[pose[:3, 3], pose_to_wxyz(pose)]

    for pname, pval in model_cfg.get("initial_joint_positions", {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, pname)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = float(pval)

    data.time = 0.0
    data.qvel[:] = 0.0
    data.qacc_warmstart[:] = 0.0
    data.xfrc_applied[:] = 0.0
    data.qfrc_applied[:] = 0.0
    mujoco.mj_forward(model, data)
    data.time = 0.0
    data.qvel[:] = 0.0
    data.qacc_warmstart[:] = 0.0
    data.xfrc_applied[:] = 0.0
    data.qfrc_applied[:] = 0.0

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec), dtype="<f8")
    mujoco.mj_getState(model, data, state, spec)
    state_digest = hashlib.sha256(state.astype("<f8", copy=False).tobytes()).hexdigest()

    arrays_path = out_dir / "FORMAL_RESET.npz"
    np.savez_compressed(arrays_path, integration_state=state)
    receipt_path = out_dir / "FORMAL_RESET.json"
    receipt = {
        "schema": "reference_bundle.formal_reset.v1",
        "mujoco_version": mujoco.__version__,
        "compiled_model_sha256": compiled_hash,
        "state_spec": "mjSTATE_INTEGRATION",
        "native_step": 0,
        "assistance": "none",
        "arrays": {"path": arrays_path.name, "sha256": sha256(arrays_path)},
        "state_sha256": state_digest,
        "provenance": "mocap_adapter",
        "initial_hand_roots": initial_hand_roots,
        "initial_object_poses": initial_object_poses,
        "initial_q": initial_q,
    }
    write_json(receipt_path, receipt)
    return {
        "schema": "reference_bundle.formal_reset.v1",
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": sha256(receipt_path),
        "arrays_path": str(arrays_path.resolve()),
        "arrays_sha256": sha256(arrays_path),
        "compiled_model_sha256": compiled_hash,
        "state_sha256": state_digest,
        "state_spec": "mjSTATE_INTEGRATION",
        "native_step": 0,
        "assistance": "none",
        "timestep_s": float(model.opt.timestep),
        "gravity": [float(x) for x in model.opt.gravity],
        "initial_hand_roots": initial_hand_roots,
        "initial_object_poses": initial_object_poses,
        "initial_q": initial_q,
    }


def _classify_route(report: dict[str, Any]) -> str:
    """Classify an operation_library_v1 run report into the cheap-first funnel route."""
    if report.get("automatic_pass") is True:
        return "free_replay_pass"
    if report.get("validation_level") == "geometry_pass" and report.get("drop_stage") == "simulation":
        return "needs_pass2_repair"
    if report.get("status") == "drop":
        return "dropped_early"
    return "pending_setup"


def _emit_pass2_handoff(
    out_dir: Path,
    run_dir: Path,
    report: dict[str, Any],
    clip_dir: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Deterministically build MOCAP_PASS2_HANDOFF.json for Case B."""
    meta, clip_arrays = load_clip(clip_dir)
    config = report.get("resolved_config") or read_json(config_path)
    model_cfg = config["model"]
    scene_path = resolve(config_path.parent, model_cfg["scene"])

    retarget_path = run_dir / "retarget.npz"
    if not retarget_path.is_file():
        raise GateError("missing_retarget_prior_for_pass2_handoff")
    retarget_arrays = arrays(retarget_path)

    rollout_path = run_dir / "rollout.npz"
    rollout_arrays = arrays(rollout_path) if rollout_path.is_file() else None

    report_model_hash = (report.get("hand_model") or {}).get("compiled_scene_sha256")
    formal_reset = _export_formal_reset(
        out_dir,
        scene_path,
        model_cfg,
        meta,
        clip_arrays,
        retarget_arrays,
        report_model_hash=report_model_hash,
    )

    contact_spans = _extract_contact_spans(meta, clip_arrays, rollout_arrays)
    failure_diagnostics = _build_failure_diagnostics(report, meta, rollout_arrays)

    t_ref = np.asarray(retarget_arrays["timestamps"], dtype=np.float64)
    duration_s = float(t_ref[-1] - t_ref[0])

    handoff: dict[str, Any] = {
        "schema": "mocap_pass2_handoff.v1",
        "bundle_schema": "canonical_task_bundle.v1",
        "route": "needs_pass2_repair",
        "provenance": "mocap_adapter",
        "source_provenance": meta.get("provenance") or meta.get("source", {}).get("dataset", "unknown"),
        "rgb_frontend_used": False,
        "skipped_stages": ["rgb_frontend", "sam3_masks", "sam3d_meshes", "egohand", "pi3_camera"],
        "llm_tokens_spent": 0,
        "clip_id": meta["clip_id"],
        "op_type": meta["op_type"],
        "hands": list(meta["hands"]),
        "objects": list(meta.get("objects", [])),
        "source": meta.get("source", {}),
        "license": meta.get("license", {}),
        "scene": {
            "path": str(scene_path),
            "sha256": sha256(scene_path),
            "config_path": str(config_path.resolve()),
            "config_sha256": sha256(config_path),
            "compiled_model_sha256": formal_reset["compiled_model_sha256"],
            "timestep_s": formal_reset["timestep_s"],
            "gravity": formal_reset["gravity"],
            "hardware_model": model_cfg.get("hardware_model"),
            "version": model_cfg.get("version"),
            "support_geoms": list(model_cfg.get("support_geoms", [])),
        },
        "formal_reset": formal_reset,
        "reference_prior": {
            "retarget_path": str(retarget_path.resolve()),
            "retarget_sha256": sha256(retarget_path),
            "clip_path": str((clip_dir / "clip.json").resolve()),
            "clip_sha256": sha256(clip_dir / "clip.json"),
            "trajectory_path": str((clip_dir / "trajectory.npz").resolve()),
            "trajectory_sha256": meta["trajectory_sha256"],
            "joint_names": [str(x) for x in np.asarray(retarget_arrays["joint_names"]).tolist()],
            "frames": int(len(t_ref)),
            "duration_s": duration_s,
            "retarget_metrics": report.get("retarget_metrics", {}),
        },
        "contact_spans": contact_spans,
        "failure_diagnostics": failure_diagnostics,
        "task_contract": config.get("task", {}),
        "free_replay_run": {
            "run_dir": str(run_dir.resolve()),
            "report_path": str((run_dir / "report.json").resolve()),
            "report_sha256": sha256(run_dir / "report.json"),
            "rollout_path": str(rollout_path.resolve()) if rollout_path.is_file() else None,
            "rollout_sha256": sha256(rollout_path) if rollout_path.is_file() else None,
        },
    }
    if "object_assets" in meta:
        handoff["object_assets"] = meta["object_assets"]
    if "triplet" in meta:
        handoff["triplet"] = meta["triplet"]
    if "grasp_type" in meta:
        handoff["grasp_type"] = meta["grasp_type"]

    handoff_path = out_dir / "MOCAP_PASS2_HANDOFF.json"
    write_json(handoff_path, handoff)
    return handoff


def prepare_from_mocap(
    out: str | Path,
    *,
    clip: str | Path | None = None,
    config: str | Path | None = None,
    existing_run: str | Path | None = None,
    runner: Callable[[Path, Path, Path], dict[str, Any]] = run_workflow,
) -> dict[str, Any]:
    """Execute the free-replay-first gate and emit Case A / Case B / Case C outputs."""
    out_dir = new_dir(out).resolve()

    if existing_run is not None:
        if clip is not None or config is not None:
            raise GateError("choose_either_clip_and_config_or_existing_run")
        run_dir = Path(existing_run).resolve(strict=True)
        report = verify_artifacts(run_dir)
        clip_dir = Path(report["source_clip"]).resolve(strict=True)
        config_path = Path(report["config_path"]).resolve(strict=True)
    else:
        if clip is None or config is None:
            raise GateError("clip_and_config_required")
        clip_dir = Path(clip).resolve()
        config_path = Path(config).resolve()
        run_dir = out_dir / "free_replay_run"
        report = runner(clip_dir, config_path, run_dir)

    route = _classify_route(report)
    clip_meta: dict[str, Any] = {}
    if (clip_dir / "clip.json").is_file():
        try:
            clip_meta = read_json(clip_dir / "clip.json")
        except Exception:
            clip_meta = {}

    ops_script = str((LIBRARY / "ops.py").resolve())
    manifest: dict[str, Any] = {
        "schema": "mocap_gate_manifest.v1",
        "route": route,
        "provenance": "mocap_adapter",
        "source_provenance": clip_meta.get("provenance") or report.get("source", {}).get("dataset", "unknown"),
        "rgb_frontend_used": False,
        "llm_tokens_spent": 0,
        "clip_id": report.get("clip_id") or clip_meta.get("clip_id"),
        "op_type": report.get("op_type") or clip_meta.get("op_type"),
        "validation_level": report.get("validation_level"),
        "workflow_status": report.get("status"),
        "clip_dir": str(clip_dir),
        "config_path": str(config_path),
        "run_dir": str(run_dir.resolve()),
        "report_path": str((run_dir / "report.json").resolve()),
        "report_sha256": sha256(run_dir / "report.json"),
        "handoff_manifest": None,
        "handoff_manifest_sha256": None,
    }

    if route == "free_replay_pass":
        manifest.update(
            {
                "ready_for": ["render", "review", "export"],
                "pending_requirements": list(report.get("pending_requirements", [])),
                "next_commands": {
                    "render": [sys.executable, ops_script, "render", str(run_dir), "--out", str(out_dir / "render")],
                    "review": [
                        sys.executable,
                        ops_script,
                        "review",
                        str(run_dir),
                        "--reviewer",
                        "<reviewer_id>",
                        "--decision",
                        "pass",
                        "--note",
                        "<review_note>",
                        "--evidence",
                        str(out_dir / "render"),
                    ],
                    "export": [sys.executable, ops_script, "export", str(run_dir), "--out", str(out_dir / "export")],
                },
            }
        )
    elif route == "needs_pass2_repair":
        handoff = _emit_pass2_handoff(out_dir, run_dir, report, clip_dir, config_path)
        handoff_path = out_dir / "MOCAP_PASS2_HANDOFF.json"
        manifest.update(
            {
                "drop_stage": report.get("drop_stage"),
                "drop_reason": report.get("drop_reason"),
                "handoff_manifest": str(handoff_path.resolve()),
                "handoff_manifest_sha256": sha256(handoff_path),
                "formal_reset_receipt": handoff["formal_reset"]["receipt_path"],
                "formal_reset_state_sha256": handoff["formal_reset"]["state_sha256"],
            }
        )
    elif route == "dropped_early":
        manifest.update(
            {
                "drop_stage": report.get("drop_stage"),
                "drop_reason": report.get("drop_reason"),
                "physics_steps_executed": 0,
                "source_metrics": report.get("source_metrics"),
                "retarget_metrics": report.get("retarget_metrics"),
            }
        )
    else:
        manifest.update(
            {
                "stopped_stage": report.get("stopped_stage"),
                "reason": report.get("reason"),
            }
        )

    manifest_path = out_dir / "MOCAP_GATE_MANIFEST.json"
    write_json(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, help="Canonical operation_library_v1 clip directory")
    parser.add_argument("--config", type=Path, help="operation_library_v1 scene/task config JSON")
    parser.add_argument(
        "--existing-run",
        type=Path,
        help="Optional already-completed ops.py run directory (verified by hash instead of re-running)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory for gate and handoff artifacts")
    args = parser.parse_args(argv)
    try:
        result = prepare_from_mocap(
            args.out,
            clip=args.clip,
            config=args.config,
            existing_run=args.existing_run,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "reason": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
