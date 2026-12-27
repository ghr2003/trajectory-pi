"""Independent W0-only physics replay, bound visual evidence judging, and sealed-plan A/B reporting."""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from core.sim.bimanual import Scene, state_hash as bimanual_state_hash
from harness.verifier import VerificationBundle, validate_blind_bundle

from .isolation import assert_path_within


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_image_magic(raw: bytes) -> bool:
    return raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:2] == b"\xff\xd8"


def _write_text_no_symlink(path: Path, text: str) -> None:
    """Write text atomically/safely while strictly refusing to follow or overwrite a symlink at any non-root ancestor."""
    if path.is_symlink():
        raise PermissionError(f"Refusing to write through symlink path: {path}")
    # Walk all ancestor directories. Only exempt OS top-level aliases directly under absolute root
    # (e.g. macOS /var -> /private/var); relative paths check EVERY ancestor component including top-level (R3-P2-1).
    cur = path.parent
    while True:
        is_abs_top_alias = cur.is_absolute() and cur != Path(cur.anchor) and cur.parent == Path(cur.anchor)
        if cur != Path(".") and cur != Path(cur.anchor) and not is_abs_top_alias and cur.is_symlink():
            raise PermissionError(f"Refusing to write through symlink ancestor {cur} for path: {path}")
        if cur == cur.parent:
            break
        cur = cur.parent
    path.write_text(text, encoding="utf-8")


def _compute_evidence_bundle_sha256(
    *,
    columns: list[str],
    has_real_demo: bool,
    evidence_images: list[Mapping[str, Any]],
) -> str:
    img_sig = [{"name": Path(str(im["path"])).name, "sha256": str(im["sha256"])} for im in evidence_images]
    bundle_id = f"blind_{_canonical_sha256([im['sha256'] for im in img_sig])[:12]}"
    return _canonical_sha256({
        "bundle_id": bundle_id,
        "columns": list(columns),
        "has_real_demo_frames": bool(has_real_demo),
        "images": img_sig,
    })


def validate_submitted_controls(
    controls_npz: str | Path,
    *,
    expected_n_steps: int,
    expected_nu: int,
    expected_n_hands: int,
    expected_actual_start_s: float,
    expected_reference_window_s: tuple[float, float],
    expected_actual_time_s: np.ndarray | None = None,
    expected_reference_time_s: np.ndarray | None = None,
    actuator_ctrlrange: np.ndarray | None = None,
    actuator_ctrllimited: np.ndarray | None = None,
    pointwise_time_tol_s: float = 1e-9,
    time_tol_s: float = 1e-4,
    require_exact_clocks: bool = False,
) -> dict[str, np.ndarray]:
    """Strictly validate submitted controls against exact pointwise dual clocks and actuator contracts."""
    cp = Path(controls_npz).resolve()
    if not cp.is_file():
        raise FileNotFoundError(f"Submitted controls file missing: {cp}")
    with np.load(cp, allow_pickle=False) as raw:
        data = {k: np.array(raw[k], copy=True) for k in raw.files}

    req = ("wrist_position_world_m", "wrist_quaternion_wxyz", "actuator_target", "actual_time_s", "reference_time_s")
    missing = [k for k in req if k not in data]
    if missing:
        raise ValueError(f"Submitted controls missing required arrays: {missing}")

    pos = np.asarray(data["wrist_position_world_m"], dtype=np.float32)
    quat = np.asarray(data["wrist_quaternion_wxyz"], dtype=np.float32)
    ctrl = np.asarray(data["actuator_target"], dtype=np.float32)
    act_raw = np.asarray(data["actual_time_s"], dtype=np.float64)
    ref_raw = np.asarray(data["reference_time_s"], dtype=np.float64)
    if act_raw.ndim != 1 or ref_raw.ndim != 1:
        raise ValueError(f"Dual clocks must be 1D arrays, got actual={act_raw.shape}, ref={ref_raw.shape}")
    act_t = act_raw
    ref_t = ref_raw

    T = int(expected_n_steps)
    if ctrl.shape != (T, int(expected_nu)):
        raise ValueError(f"actuator_target shape {ctrl.shape} != expected {(T, int(expected_nu))}")
    if pos.shape != (T, int(expected_n_hands), 3):
        raise ValueError(f"wrist_position_world_m shape {pos.shape} != expected {(T, int(expected_n_hands), 3)}")
    if quat.shape != (T, int(expected_n_hands), 4):
        raise ValueError(f"wrist_quaternion_wxyz shape {quat.shape} != expected {(T, int(expected_n_hands), 4)}")
    if act_t.shape != (T + 1,) or ref_t.shape != (T + 1,):
        raise ValueError(f"Dual clocks must have exact T+1={T + 1} length, got actual={act_t.shape}, ref={ref_t.shape}")

    for name, arr in (("pos", pos), ("quat", quat), ("ctrl", ctrl), ("actual_time_s", act_t), ("reference_time_s", ref_t)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in submitted {name}")
    if np.any(np.diff(act_t) <= 0.0):
        raise ValueError("Submitted actual_time_s must be strictly increasing")
    if np.any(np.diff(ref_t) < 0.0):
        raise ValueError("Submitted reference_time_s must be non-decreasing")

    if require_exact_clocks and (expected_actual_time_s is None or expected_reference_time_s is None):
        raise ValueError("Authoritative EXPECTED_CLOCKS.npz is required for strict pointwise validation")

    # Exact pointwise grid verification against trusted slice (zero 1ms/4ms drift allowed!)
    if expected_actual_time_s is not None:
        exp_act = np.asarray(expected_actual_time_s, dtype=np.float64).reshape(-1)
        if exp_act.shape != act_t.shape:
            raise ValueError(f"actual_time_s shape {act_t.shape} != trusted slice {exp_act.shape}")
        max_da = float(np.max(np.abs(act_t - exp_act)))
        if max_da > float(pointwise_time_tol_s):
            idx = int(np.argmax(np.abs(act_t - exp_act)))
            raise ValueError(
                f"Pointwise actual_time_s mismatch at idx={idx}: got {act_t[idx]:.9f}, expected {exp_act[idx]:.9f} (|d|={max_da:.3e}s)"
            )
    elif abs(float(act_t[0]) - float(expected_actual_start_s)) > time_tol_s:
        raise ValueError(f"Submitted actual_time_s[0]={act_t[0]:.6f} != expected {expected_actual_start_s:.6f}")

    if expected_reference_time_s is not None:
        exp_ref = np.asarray(expected_reference_time_s, dtype=np.float64).reshape(-1)
        if exp_ref.shape != ref_t.shape:
            raise ValueError(f"reference_time_s shape {ref_t.shape} != trusted slice {exp_ref.shape}")
        max_dr = float(np.max(np.abs(ref_t - exp_ref)))
        if max_dr > float(pointwise_time_tol_s):
            idx = int(np.argmax(np.abs(ref_t - exp_ref)))
            raise ValueError(
                f"Pointwise reference_time_s mismatch at idx={idx}: got {ref_t[idx]:.9f}, expected {exp_ref[idx]:.9f} (|d|={max_dr:.3e}s)"
            )
    else:
        if abs(float(ref_t[0]) - float(expected_reference_window_s[0])) > time_tol_s:
            raise ValueError(f"Submitted reference_time_s[0]={ref_t[0]:.6f} != expected {expected_reference_window_s[0]:.6f}")
        if abs(float(ref_t[-1]) - float(expected_reference_window_s[1])) > time_tol_s:
            raise ValueError(f"Submitted reference_time_s[-1]={ref_t[-1]:.6f} != expected {expected_reference_window_s[1]:.6f}")

    # Authoritative float32 unit quaternion norm bound matching core/sim/command_plan.py:80, 188
    q_norms = np.linalg.norm(quat.astype(np.float64), axis=-1)
    if not np.allclose(q_norms, 1.0, atol=2e-7, rtol=0.0):
        raise ValueError("Submitted wrist_quaternion_wxyz violates unit quaternion norm (atol=2e-7)")

    # Exact actuator ctrlrange bound matching core/sim/command_plan.py:81-82 (zero magic slack!)
    if actuator_ctrlrange is not None and actuator_ctrllimited is not None:
        cr = np.asarray(actuator_ctrlrange, dtype=np.float64)
        cl = np.asarray(actuator_ctrllimited, dtype=np.bool_).reshape(-1)
        if cr.shape == (int(expected_nu), 2) and cl.shape == (int(expected_nu),):
            lim_idx = np.flatnonzero(cl)
            if lim_idx.size > 0:
                c_lim = ctrl[:, lim_idx].astype(np.float64)
                lo = cr[lim_idx, 0][None, :]
                hi = cr[lim_idx, 1][None, :]
                if np.any(c_lim < lo) or np.any(c_lim > hi):
                    raise ValueError("Submitted actuator_target violates exact model actuator_ctrlrange")

    out: dict[str, np.ndarray] = {
        "wrist_position_world_m": np.ascontiguousarray(pos, dtype="<f4"),
        "wrist_quaternion_wxyz": np.ascontiguousarray(quat, dtype="<f4"),
        "actuator_target": np.ascontiguousarray(ctrl, dtype="<f4"),
        "actual_time_s": np.ascontiguousarray(act_t, dtype="<f8"),
        "reference_time_s": np.ascontiguousarray(ref_t, dtype="<f8"),
    }
    if "control_valid" in data:
        cv = np.asarray(data["control_valid"])
        if cv.dtype != np.bool_:
            raise ValueError(f"control_valid must have bool dtype (|b1), got {cv.dtype}")
        if cv.ndim not in (1, 2) or cv.shape[0] != T:
            raise ValueError(f"control_valid shape {cv.shape} invalid (expected ({T},) or ({T}, {int(expected_n_hands)}))")
        if cv.ndim == 2 and cv.shape[1] != int(expected_n_hands):
            raise ValueError(f"control_valid hand dimension {cv.shape[1]} != {int(expected_n_hands)}")
        if not bool(np.all(cv)):
            raise ValueError("Submitted control_valid contains False entries (invalid_control)")
        out["control_valid"] = np.ascontiguousarray(cv, dtype="|b1")
    return out


def _is_sha256_hex(val: Any) -> bool:
    s = str(val or "").strip()
    return len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s)


def _extract_contact_diff_advisory(
    scene: Scene,
    raw_res: Mapping[str, Any] | None,
    *,
    states_int: np.ndarray | None = None,
    fallback_rows: Sequence[Mapping[str, Any]] = (),
    first_failure: Mapping[str, Any] | None = None,
    start_step: int = 0,
) -> dict[str, Any] | None:
    """Build real read-only physical diagnostics & dual-ref wrist drift from trusted W0 replay (advisory only)."""
    from .judge_evidence import compute_trusted_replay_diagnostics

    trace_rows = raw_res.get("trace_rows") if isinstance(raw_res, Mapping) else None
    rows = list(trace_rows) if isinstance(trace_rows, list) and trace_rows else list(fallback_rows or ())
    if not rows:
        return None
    ff = first_failure if first_failure is not None else (raw_res.get("first_failure") if isinstance(raw_res, Mapping) else None)
    return compute_trusted_replay_diagnostics(
        scene=scene,
        trace_rows=rows,
        states_int=states_int,
        first_failure=ff,
        start_step=int(start_step),
    )


def _render_bound_blind_evidence(
    *,
    scene: Scene,
    priv: Mapping[str, Any],
    dense: Mapping[str, np.ndarray],
    states_int: np.ndarray | None,
    win_s: tuple[float, float],
    out_p: Path,
    trace_rows: Sequence[Mapping[str, Any]] = (),
    contact_diff_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render anonymized overview + native-RGB ROI close-up visual evidence and validate blind bundle hygiene."""
    from core.review.evidence_keyframes import (
        extract_object_motion_series_from_states,
        load_rgb_valid_info_for_video,
    )
    from .cases import decode_clip_rgb_frame_with_meta, resolve_clip_video_path, resolve_scene_visual_hooks
    from .judge_evidence import render_closeup_evidence_sheet, select_evidence_keyframes
    from workbench.renderer import PersistentRenderer

    rgb_res, staged_res, cam_track = resolve_scene_visual_hooks(
        scene, priv["clip_path"], priv["config_path"], priv["reference_path"]
    )
    video_path = resolve_clip_video_path(priv["clip_path"], priv["config_path"])
    rgb_valid_info = load_rgb_valid_info_for_video(video_path)

    ref_times_sim = np.asarray(dense["reference_time_s"], dtype=np.float64)
    obj_motion_series = (
        extract_object_motion_series_from_states(
            scene.m,
            getattr(scene, "b", None),
            ref_times_sim[: len(states_int)],
            states_int,
            win_s,
        )
        if isinstance(states_int, np.ndarray) and states_int.ndim == 2 and len(states_int) > 1
        else None
    )
    keyframes = select_evidence_keyframes(
        win_s,
        trace_rows=trace_rows,
        diagnostics=contact_diff_summary,
        object_motion_series=obj_motion_series,
        max_overview_frames=6,
        rgb_valid_info=rgb_valid_info,
        camera_track=cam_track,
    )
    sample_ts = [float(kf["time_s"]) for kf in keyframes]
    rows_render: list[dict[str, Any]] = []
    rgb_frame_diagnostics: list[dict[str, Any]] = []
    n_rgb_delivered = 0
    for ts in sample_ts:
        r_doc: dict[str, Any] = {"time_s": float(ts)}
        dec = decode_clip_rgb_frame_with_meta(video_path, float(ts), 384, 216, camera_track=cam_track)
        rgb_frame_diagnostics.append({k: v for k, v in dec.items() if k != "image"})
        if dec["delivered"] and dec["image"] is not None:
            r_doc["rgb_frame"] = dec["image"]
            n_rgb_delivered += 1
        if callable(staged_res):
            r_doc["staged"] = staged_res(float(ts))
        if isinstance(states_int, np.ndarray) and states_int.ndim == 2 and len(states_int) > 0:
            k_i = int(np.argmin(np.abs(ref_times_sim[: len(states_int)] - float(ts))))
            saved_s = scene.snapshot()
            try:
                scene.restore(states_int[k_i])
                r_doc["sim"] = {
                    "qpos": np.array(scene.d.qpos, dtype=np.float64, copy=True),
                    "qvel": np.array(scene.d.qvel, dtype=np.float64, copy=True),
                    "mocap_pos": np.array(scene.d.mocap_pos, dtype=np.float64, copy=True),
                    "mocap_quat": np.array(scene.d.mocap_quat, dtype=np.float64, copy=True),
                }
            finally:
                scene.restore(saved_s)
        rows_render.append(r_doc)

    if video_path is None or not video_path.is_file():
        rgb_delivery_status = "unavailable"
    elif n_rgb_delivered == len(sample_ts) and len(sample_ts) > 0:
        rgb_delivery_status = "delivered"
    else:
        rgb_delivery_status = "decode_failed"

    has_rgb_all = bool(rgb_delivery_status == "delivered")
    if has_rgb_all and callable(staged_res):
        cols: tuple[str, ...] = ("rgb", "staged", "sim")
    elif has_rgb_all:
        cols = ("rgb", "sim")
    else:
        cols = ("camera", "top")
    has_real_demo = bool(has_rgb_all and ("rgb" in cols))

    rend = PersistentRenderer()
    try:
        sheet_res = rend.render_compare_sheet(
            model=scene.m,
            rows=rows_render,
            compare=cols,
            scale="manipulation",
            out_path=out_p / "BLIND_SHEET.png",
            rgb_resolver=rgb_res if has_real_demo else None,
            camera_track=cam_track,
        )
    finally:
        rend.close()

    evidence_images: list[dict[str, Any]] = []
    wire_chunks_payload: list[dict[str, Any]] = []
    chunks = sheet_res.get("wire_chunks") or []
    for idx, ch in enumerate(chunks):
        b64 = str(ch.get("wire_b64") or "")
        if not b64:
            continue
        mime = str(ch.get("wire_mime_type") or "image/jpeg")
        ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".png"
        chunk_path = out_p / f"BLIND_CHUNK_{idx:02d}{ext}"
        raw_bytes = base64.b64decode(b64)
        chunk_path.write_bytes(raw_bytes)
        c_sha = hashlib.sha256(raw_bytes).hexdigest()
        evidence_images.append({
            "chunk_index": idx,
            "kind": "overview",
            "path": str(chunk_path),
            "sha256": c_sha,
            "bytes": len(raw_bytes),
            "mime_type": mime,
            "times_s": list(ch.get("times_s") or sample_ts),
        })
        wire_chunks_payload.append({
            "chunk_index": idx,
            "kind": "overview",
            "mimeType": mime,
            "data": b64,
            "sha256": c_sha,
            "times_s": list(ch.get("times_s") or sample_ts),
        })

    if not evidence_images and sheet_res.get("path") and Path(sheet_res["path"]).is_file():
        sp = Path(sheet_res["path"]).resolve()
        evidence_images.append({
            "chunk_index": 0,
            "kind": "overview",
            "path": str(sp),
            "sha256": _sha256_file(sp),
            "bytes": int(sp.stat().st_size),
            "mime_type": "image/png",
            "times_s": sample_ts,
        })

    # Native-resolution RGB ROI close-up + camera-matched sim crop + supplementary side/top sim views
    closeup_rows_meta: list[dict[str, Any]] = []
    closeup_render_error: str | None = None
    if has_real_demo:
        try:
            cu_pack = render_closeup_evidence_sheet(
                scene=scene,
                dense=dense,
                states_int=states_int,
                keyframes=keyframes,
                trace_rows=trace_rows,
                video_path=video_path,
                camera_track=cam_track,
                out_dir=out_p,
                max_closeup_rows=3,
                staged_resolver=staged_res,
            )
            if cu_pack is not None:
                cu_idx = len(evidence_images)
                evidence_images.append({
                    "chunk_index": cu_idx,
                    "kind": "closeup_roi",
                    "path": cu_pack["path"],
                    "sha256": cu_pack["sha256"],
                    "bytes": int(cu_pack["bytes"]),
                    "mime_type": cu_pack["mime_type"],
                    "times_s": list(cu_pack["times_s"]),
                })
                wire_chunks_payload.append({
                    "chunk_index": cu_idx,
                    "kind": "closeup_roi",
                    "mimeType": cu_pack["mime_type"],
                    "data": cu_pack["wire_b64"],
                    "sha256": cu_pack["sha256"],
                    "times_s": list(cu_pack["times_s"]),
                })
                closeup_rows_meta = list(cu_pack.get("closeup_rows") or ())
        except Exception as exc:
            closeup_rows_meta = []
            closeup_render_error = f"{type(exc).__name__}: {exc}"

    # Validate blind bundle hygiene using the exact VerificationBundle dataclass schema
    bundle_id = f"blind_{_canonical_sha256([im['sha256'] for im in evidence_images])[:12]}"
    blind_bundle = VerificationBundle(
        anonymous_id=bundle_id,
        reference_window_s=(float(win_s[0]), float(win_s[1])),
        composite_triptych_images=tuple(im["path"] for im in evidence_images),
        kinematic_and_contact_facts={
            "sample_times_s": sample_ts,
            "keyframes": keyframes,
            "columns": list(cols),
            "has_real_demo_frames": has_real_demo,
            "has_closeup_roi": bool(closeup_rows_meta),
            "rgb_delivery_status": rgb_delivery_status,
            "chunk_count": len(evidence_images),
        },
        embodiment_proportions={"mode": "short_window_blind_check"},
    )
    validate_blind_bundle(blind_bundle)

    evidence_sha = _compute_evidence_bundle_sha256(
        columns=list(cols),
        has_real_demo=has_real_demo,
        evidence_images=evidence_images,
    )
    return {
        "blind_sheet_path": str(sheet_res.get("path") or ""),
        "evidence_images": evidence_images,
        "evidence_bundle_sha256": evidence_sha,
        "has_real_demonstration_evidence": has_real_demo,
        "rgb_delivery_status": rgb_delivery_status,
        "rgb_frame_diagnostics": rgb_frame_diagnostics,
        "keyframes": keyframes,
        "closeup_rows": closeup_rows_meta,
        "closeup_render_error": closeup_render_error,
        "contact_diff_summary": dict(contact_diff_summary) if isinstance(contact_diff_summary, Mapping) else None,
        "columns": list(cols),
        "sample_times_s": sample_ts,
        "wire_chunks_payload": wire_chunks_payload,
    }


def evaluate_submission_w0(
    *,
    private_case_json: str | Path,
    controls_npz: str | Path | None,
    out_dir: str | Path,
    group: str,
    experiment_id: str | None = None,
    seed: int = 0,
    attempt: int = 1,
    cell_id: str | None = None,
    session_id: str | None = None,
    expected_workbench_digest: str | None = None,
    protocol_digest: str | None = None,
    visual_reviewer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    skip_visual: bool = False,
    mechanism_only_override: bool = False,
    session_stop_reason: str | None = None,
) -> dict[str, Any]:
    """Independently replay submitted controls on clean W0 over the full window and bind cryptographic evidence."""
    from .eval_contract import (
        build_research_contract_evaluator,
        canonical_cell_id,
        extract_physical_limit_evidence,
    )

    t0 = time.perf_counter()
    priv = json.loads(Path(private_case_json).read_text(encoding="utf-8"))
    pub = json.loads(Path(priv["public_case_dir"]).joinpath("CASE_PUBLIC.json").read_text(encoding="utf-8"))
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    case_id = str(priv["case_id"])
    win_s = (float(pub["reference_window_s"][0]), float(pub["reference_window_s"][1]))
    window_dur_s = max(0.0, win_s[1] - win_s[0])
    has_observer = bool(priv.get("observer_path") and Path(priv["observer_path"]).is_file())
    is_mech_only = bool(mechanism_only_override or (not has_observer))
    exp_clocks_sha = priv.get("expected_clocks_sha256") or pub.get("expected_clocks_sha256")
    eff_attempt = max(1, int(attempt))
    grp_upper = str(group).strip().upper()
    eff_cell_id = (
        str(cell_id).strip()
        if cell_id and str(cell_id).strip()
        else (canonical_cell_id(grp_upper, case_id, seed=int(seed), attempt=eff_attempt) if grp_upper in ("A", "B") else None)
    )

    binding_base = {
        "experiment_id": experiment_id,
        "case_id": case_id,
        "seed": int(seed),
        "attempt": eff_attempt,
        "cell_id": eff_cell_id,
        "session_id": str(session_id).strip() if session_id and str(session_id).strip() else None,
        "group": str(group),
        "expected_workbench_digest": expected_workbench_digest,
        "protocol_digest": protocol_digest,
        "start_state_sha256": pub["start_state_sha256"],
        "expected_clocks_sha256": exp_clocks_sha,
        "evaluation_contract_status": priv.get("evaluation_contract_status"),
        "evaluation_contract_sha256": priv.get("evaluation_contract_sha256"),
        "evaluation_contract_canonical_sha256": priv.get("evaluation_contract_canonical_sha256"),
        "expected_n_control_steps": int(pub["n_control_steps"]),
        "expected_reference_window_s": [round(float(win_s[0]), 6), round(float(win_s[1]), 6)],
        "expected_actual_window_s": [round(float(pub["actual_window_s"][0]), 6), round(float(pub["actual_window_s"][1]), 6)],
        "has_observer": has_observer,
        "mechanism_only": is_mech_only,
        "session_stop_reason": str(session_stop_reason).strip() if session_stop_reason else None,
    }

    if controls_npz is None or not Path(controls_npz).is_file():
        replay_id = _canonical_sha256({**binding_base, "controls_sha256": None})
        doc = {
            "schema": "trajectory.research_judge_result.v2",
            **binding_base,
            "replay_id": replay_id,
            "submitted": False,
            "validation_error": "no_submission",
            "controls_sha256": None,
            "end_state_sha256": None,
            "native_control_steps_simulated": 0,
            "native_steps_simulated": 0,
            "physics_qualified": False,
            "horizon_complete": False,
            "max_valid_time_s": round(win_s[0], 6),
            "first_failure": {"status": "no_submission"},
            "visual_verdict": "NOT_RUN",
            "visual_reason": "No candidate submitted",
            "visual_is_simulated_test": False,
            "visual_meta": {},
            "blind_sheet_path": None,
            "evidence_images": [],
            "evidence_bundle_sha256": None,
            "rgb_delivery_status": "not_requested",
            "has_real_demonstration_evidence": False,
            "formal_joint_pass": False,
            "joint_pass": False,
            "window_duration_s": round(window_dur_s, 6),
            "judge_wall_s": round(time.perf_counter() - t0, 4),
        }
        _write_text_no_symlink(out_p / "JUDGE_RESULT.json", json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        return doc

    with np.load(pub["start_state_npz"], allow_pickle=False) as st_z:
        start_state = np.asarray(st_z["integration_state"], dtype=np.float64).reshape(-1)
        native_step = int(st_z["native_step"])
        act_t0 = float(st_z["actual_time_s"])

    exp_act_arr: np.ndarray | None = None
    exp_ref_arr: np.ndarray | None = None
    ctrl_range: np.ndarray | None = None
    ctrl_limited: np.ndarray | None = None
    clocks_p = priv.get("expected_clocks_npz")
    if clocks_p and Path(clocks_p).is_file():
        with np.load(clocks_p, allow_pickle=False) as cz:
            exp_act_arr = np.asarray(cz["actual_time_s"], dtype=np.float64).reshape(-1)
            exp_ref_arr = np.asarray(cz["reference_time_s"], dtype=np.float64).reshape(-1)
            if "actuator_ctrlrange" in cz.files:
                ctrl_range = np.asarray(cz["actuator_ctrlrange"], dtype=np.float64)
            if "actuator_ctrllimited" in cz.files:
                ctrl_limited = np.asarray(cz["actuator_ctrllimited"], dtype=np.bool_)

    controls_sha = _sha256_file(Path(controls_npz).resolve())
    replay_id = _canonical_sha256({**binding_base, "controls_sha256": controls_sha})

    try:
        dense = validate_submitted_controls(
            controls_npz,
            expected_n_steps=int(pub["n_control_steps"]),
            expected_nu=int(pub["nu"]),
            expected_n_hands=int(pub["n_hands"]),
            expected_actual_start_s=act_t0,
            expected_reference_window_s=win_s,
            expected_actual_time_s=exp_act_arr,
            expected_reference_time_s=exp_ref_arr,
            actuator_ctrlrange=ctrl_range,
            actuator_ctrllimited=ctrl_limited,
            require_exact_clocks=True,
        )
    except Exception as exc:
        doc = {
            "schema": "trajectory.research_judge_result.v2",
            **binding_base,
            "replay_id": replay_id,
            "submitted": True,
            "validation_error": f"{type(exc).__name__}: {exc}",
            "controls_sha256": controls_sha,
            "end_state_sha256": None,
            "native_control_steps_simulated": 0,
            "native_steps_simulated": 0,
            "physics_qualified": False,
            "horizon_complete": False,
            "max_valid_time_s": round(win_s[0], 6),
            "first_failure": {"status": "invalid_controls", "reason": str(exc)},
            "visual_verdict": "NOT_RUN",
            "visual_reason": f"Control validation failed: {exc}",
            "visual_is_simulated_test": False,
            "visual_meta": {},
            "blind_sheet_path": None,
            "evidence_images": [],
            "evidence_bundle_sha256": None,
            "rgb_delivery_status": "not_requested",
            "has_real_demonstration_evidence": False,
            "formal_joint_pass": False,
            "joint_pass": False,
            "window_duration_s": round(window_dur_s, 6),
            "judge_wall_s": round(time.perf_counter() - t0, 4),
        }
        _write_text_no_symlink(out_p / "JUDGE_RESULT.json", json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        return doc

    scene = Scene(priv["clip_path"], priv["config_path"], priv["reference_path"])
    scene.restore(start_state)
    if not np.array_equal(np.asarray(scene.snapshot(), dtype=np.float64).reshape(-1), start_state):
        raise RuntimeError(f"Judge W0 Scene.restore mismatch for {case_id}")

    raw_res: dict[str, Any] | None = None
    fallback_rows: list[dict[str, Any]] = []
    ev_contract_runtime_meta: dict[str, Any] = {
        "status": priv.get("evaluation_contract_status") or "absent",
        "path": priv.get("evaluation_contract_path"),
        "sha256": priv.get("evaluation_contract_sha256"),
        "canonical_sha256": priv.get("evaluation_contract_canonical_sha256"),
        "physical_limit_count": int(priv.get("evaluation_contract_physical_limit_count") or 0),
    }
    ev_contract_error: str | None = None
    if has_observer:
        try:
            ev, ev_contract_runtime_meta = build_research_contract_evaluator(
                clip_path=priv["clip_path"],
                config_path=priv["config_path"],
                reference_path=priv["reference_path"],
                observer_path=priv["observer_path"],
                evaluation_contract_path=priv.get("evaluation_contract_path"),
                expected_evaluation_contract_sha256=priv.get("evaluation_contract_sha256"),
                expected_evaluation_contract_canonical_sha256=priv.get("evaluation_contract_canonical_sha256"),
                evaluation_contract_explicitly_none=(priv.get("evaluation_contract_status") == "explicitly_none"),
                start_state=start_state,
                start_step=native_step,
                window_s=win_s,
            )
            binding_base["evaluation_contract_status"] = ev_contract_runtime_meta.get("status")
            binding_base["evaluation_contract_sha256"] = ev_contract_runtime_meta.get("sha256")
            binding_base["evaluation_contract_canonical_sha256"] = ev_contract_runtime_meta.get("canonical_sha256")
            raw_res = ev(dense, window_s=win_s, scene=scene, stop_on_failure=False, use_prefix_cache=False)
            n_state_rows = len(raw_res.get("trace_rows") or ())
            n_ctrl_check = max(0, int(n_state_rows) - 1) if int(n_state_rows) > 0 else 0
            max_valid_s = float(raw_res.get("max_valid_time_s", win_s[0]))
            horizon_ok = bool(raw_res.get("horizon_complete", False)) and (n_ctrl_check == int(pub["n_control_steps"]))
            phys_ok = bool(
                raw_res.get("qualified", False)
                and horizon_ok
                and math.isfinite(max_valid_s)
                and (max_valid_s >= float(win_s[1]) - 1e-4)
            )
            first_failure = raw_res.get("first_failure") or {"status": "none"}
            states_int = raw_res.get("state_integration")
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            ev_contract_error = f"{type(exc).__name__}: {exc}"
            ev_contract_runtime_meta["status"] = "invalid"
            binding_base["evaluation_contract_status"] = "invalid"
            n_state_rows = 0
            max_valid_s = win_s[0]
            horizon_ok = False
            phys_ok = False
            first_failure = {
                "status": "evaluation_contract_error",
                "condition_id": "evaluation_contract_integrity",
                "reason": ev_contract_error,
            }
            states_int = None
    else:
        from workbench.native_eval import _default_simulate_dense

        sink: dict[str, Any] = {}
        try:
            rows = _default_simulate_dense(
                scene=scene,
                dense=dense,
                start_step=native_step,
                start_state=start_state,
                state_sink=sink,
                use_prefix_cache=False,
            )
            fallback_rows = list(rows)
            phys_ok = len(rows) == int(pub["n_state_steps"])
            horizon_ok = phys_ok
            first_failure = {"status": "none"} if phys_ok else {"status": "short_rollout"}
            max_valid_s = win_s[1] if phys_ok else win_s[0]
            states_int = sink.get("state_integration")
            n_state_rows = len(rows)
        except Exception as exc:
            phys_ok = False
            horizon_ok = False
            first_failure = {"status": "invalid_command", "reason": f"{type(exc).__name__}: {exc}"}
            max_valid_s = win_s[0]
            states_int = None
            n_state_rows = 0

    n_control_steps_sim = max(0, int(n_state_rows) - 1) if int(n_state_rows) > 0 else 0
    end_state_sha = (
        bimanual_state_hash(states_int[-1])
        if isinstance(states_int, np.ndarray) and states_int.ndim == 2 and len(states_int) > 0
        else None
    )
    eff_trace_rows = list(raw_res.get("trace_rows") or ()) if isinstance(raw_res, Mapping) else fallback_rows
    contact_diff_summary = _extract_contact_diff_advisory(
        scene,
        raw_res,
        states_int=states_int,
        fallback_rows=fallback_rows,
        first_failure=first_failure,
        start_step=native_step,
    )

    visual_verdict = "NOT_RUN"
    visual_reason = "Skipped because physics did not qualify"
    visual_meta: dict[str, Any] = {}
    if contact_diff_summary is not None:
        visual_meta["contact_diff_summary"] = contact_diff_summary
    blind_sheet_path: str | None = None
    evidence_images: list[dict[str, Any]] = []
    evidence_bundle_sha: str | None = None
    rgb_delivery_status = "not_requested"
    has_real_demo = False
    wire_chunks_payload: list[dict[str, Any]] = []

    if phys_ok:
        if skip_visual:
            visual_verdict = "UNKNOWN"
            visual_reason = "Visual review skipped by caller (--skip-visual)"
            rgb_delivery_status = "not_requested"
        else:
            try:
                ev_pack = _render_bound_blind_evidence(
                    scene=scene,
                    priv=priv,
                    dense=dense,
                    states_int=states_int,
                    win_s=win_s,
                    out_p=out_p,
                    trace_rows=eff_trace_rows,
                    contact_diff_summary=contact_diff_summary,
                )
                blind_sheet_path = ev_pack["blind_sheet_path"]
                evidence_images = ev_pack["evidence_images"]
                evidence_bundle_sha = ev_pack["evidence_bundle_sha256"]
                rgb_delivery_status = str(ev_pack.get("rgb_delivery_status") or "unavailable")
                has_real_demo = bool(ev_pack["has_real_demonstration_evidence"] and rgb_delivery_status == "delivered")
                wire_chunks_payload = ev_pack["wire_chunks_payload"]
                visual_meta["columns"] = ev_pack["columns"]
                visual_meta["sample_times_s"] = ev_pack["sample_times_s"]
                visual_meta["keyframes"] = ev_pack.get("keyframes") or []
                visual_meta["closeup_rows"] = ev_pack.get("closeup_rows") or []
                if ev_pack.get("closeup_render_error"):
                    visual_meta["closeup_render_error"] = ev_pack["closeup_render_error"]
                visual_meta["chunk_count"] = len(evidence_images)
                visual_meta["rgb_delivery_status"] = rgb_delivery_status
                visual_meta["rgb_frame_diagnostics"] = ev_pack.get("rgb_frame_diagnostics") or []
            except Exception as exc:
                visual_meta["sheet_render_error"] = f"{type(exc).__name__}: {exc}"
                rgb_delivery_status = "decode_failed"

            if callable(visual_reviewer):
                vres = visual_reviewer({
                    "replay_id": replay_id,
                    "evidence_bundle_sha256": evidence_bundle_sha,
                    "has_real_demonstration_evidence": has_real_demo,
                    "rgb_delivery_status": rgb_delivery_status,
                    "window_s": list(win_s),
                    "n_control_steps": n_control_steps_sim,
                    "end_state_sha256": end_state_sha,
                    "out_dir": str(out_p),
                    "blind_sheet_path": blind_sheet_path,
                    "wire_chunks": wire_chunks_payload,
                })
                raw_v = str(vres.get("verdict") or "UNKNOWN").upper()
                if raw_v in ("PASS", "NEEDS_REVISION") and (not evidence_images or not has_real_demo or rgb_delivery_status != "delivered"):
                    visual_verdict = "UNKNOWN"
                    visual_reason = f"Refused {raw_v}: real demonstration RGB evidence status={rgb_delivery_status!r}"
                elif raw_v in ("PASS", "NEEDS_REVISION", "UNKNOWN"):
                    visual_verdict = raw_v
                    visual_reason = str(vres.get("reason") or "")
                else:
                    visual_verdict = "UNKNOWN"
                    visual_reason = str(vres.get("reason") or "")
                visual_meta.update({k: v for k, v in vres.items() if k not in ("verdict", "reason")})
            else:
                visual_verdict = "UNKNOWN"
                visual_reason = (
                    "Pending host-side 1-round blind visual review"
                    if has_real_demo
                    else f"Real demonstration RGB frames unavailable (status={rgb_delivery_status}); verdict kept UNKNOWN"
                )

    formal_joint_pass = bool(
        phys_ok
        and horizon_ok
        and (ev_contract_error is None)
        and (not is_mech_only)
        and visual_verdict == "PASS"
        and has_real_demo
        and rgb_delivery_status == "delivered"
        and bool(evidence_bundle_sha)
        and len(evidence_images) > 0
    )

    pl_evidence = extract_physical_limit_evidence(raw_res)

    doc = {
        "schema": "trajectory.research_judge_result.v2",
        **binding_base,
        "replay_id": replay_id,
        "submitted": True,
        "validation_error": ev_contract_error,
        "controls_sha256": controls_sha,
        "end_state_sha256": end_state_sha,
        "native_control_steps_simulated": int(n_control_steps_sim),
        "native_steps_simulated": int(n_control_steps_sim),
        "physics_qualified": bool(phys_ok),
        "horizon_complete": bool(horizon_ok),
        "max_valid_time_s": round(max_valid_s, 6),
        "first_failure": first_failure,
        "physical_limits": {
            "contract_status": ev_contract_runtime_meta.get("status"),
            "contract_sha256": ev_contract_runtime_meta.get("sha256"),
            "contract_canonical_sha256": ev_contract_runtime_meta.get("canonical_sha256"),
            "limit_count": int(ev_contract_runtime_meta.get("physical_limit_count") or 0),
            **pl_evidence,
        },
        "visual_verdict": visual_verdict,
        "visual_reason": visual_reason,
        "visual_is_simulated_test": False,
        "visual_meta": visual_meta,
        "blind_sheet_path": blind_sheet_path,
        "evidence_images": evidence_images,
        "evidence_bundle_sha256": evidence_bundle_sha,
        "rgb_delivery_status": rgb_delivery_status,
        "has_real_demonstration_evidence": has_real_demo,
        "formal_joint_pass": formal_joint_pass,
        "joint_pass": formal_joint_pass,
        "window_duration_s": round(window_dur_s, 6),
        "judge_wall_s": round(time.perf_counter() - t0, 4),
    }
    _write_text_no_symlink(out_p / "JUDGE_RESULT.json", json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    if wire_chunks_payload:
        return {
            **doc,
            "wire_chunks": wire_chunks_payload,
            "blind_sheet_b64": wire_chunks_payload[0]["data"],
        }
    return doc


def record_visual_verdict(
    judge_result_json: str | Path,
    *,
    verdict: str,
    reason: str,
    expected_replay_id: str | None = None,
    expected_evidence_sha256: str | None = None,
    visual_cost: Mapping[str, Any] | None = None,
    simulated_test: bool = False,
) -> dict[str, Any]:
    """Attach bound blind visual verdict to ``JUDGE_RESULT.json``, verifying images, magic bytes, and recomputed digest."""
    jp = Path(judge_result_json).resolve()
    doc = json.loads(jp.read_text(encoding="utf-8"))
    v_norm = str(verdict or "UNKNOWN").strip().upper()
    if v_norm not in ("PASS", "NEEDS_REVISION", "UNKNOWN"):
        raise ValueError(f"Unsupported visual verdict {verdict!r}")

    if expected_replay_id is not None and str(expected_replay_id) != str(doc.get("replay_id") or ""):
        raise ValueError(
            f"Visual receipt replay_id mismatch: got {expected_replay_id!r}, expected {doc.get('replay_id')!r}"
        )
    if expected_evidence_sha256 is not None and str(expected_evidence_sha256) != str(doc.get("evidence_bundle_sha256") or ""):
        raise ValueError(
            f"Visual receipt evidence_bundle_sha256 mismatch: got {expected_evidence_sha256!r}, expected {doc.get('evidence_bundle_sha256')!r}"
        )

    if v_norm in ("PASS", "NEEDS_REVISION") and not simulated_test:
        if v_norm == "PASS":
            if not doc.get("physics_qualified"):
                raise ValueError("Cannot record visual PASS when physics_qualified is False")
            if not doc.get("horizon_complete"):
                raise ValueError("Cannot record visual PASS when horizon_complete is False")
            if doc.get("validation_error") is not None:
                raise ValueError("Cannot record visual PASS when validation_error is set")
            ff = doc.get("first_failure")
            if isinstance(ff, Mapping) and (ff.get("has_failure") is True or str(ff.get("status") or "none").lower() not in ("none", "", "ok")):
                raise ValueError(f"Cannot record visual PASS when first_failure indicates failure: {ff}")
        if not expected_replay_id or not expected_evidence_sha256:
            raise ValueError(f"Formal visual {v_norm} requires explicit expected_replay_id and expected_evidence_sha256")
        ev_imgs = doc.get("evidence_images") or []
        if not ev_imgs:
            raise ValueError(f"Cannot record visual {v_norm} without verified rendered evidence images")
        for im in ev_imgs:
            raw_path = Path(str(im.get("path") or ""))
            # Must live inside the judge output directory (rejects arbitrary external file paths!)
            p = assert_path_within(jp.parent, raw_path)
            if not p.is_file() or p.is_symlink():
                raise ValueError(f"Evidence image missing or symlink: {p}")
            blob = p.read_bytes()
            if not _is_valid_image_magic(blob):
                raise ValueError(f"Evidence image is not a valid PNG/JPEG binary: {p}")
            if hashlib.sha256(blob).hexdigest() != str(im.get("sha256") or ""):
                raise ValueError(f"Evidence image digest mismatch: {p}")
        cols = list((doc.get("visual_meta") or {}).get("columns") or ())
        recomputed_sha = _compute_evidence_bundle_sha256(
            columns=cols,
            has_real_demo=bool(doc.get("has_real_demonstration_evidence")),
            evidence_images=ev_imgs,
        )
        if recomputed_sha != str(doc.get("evidence_bundle_sha256") or "") or recomputed_sha != str(expected_evidence_sha256):
            raise ValueError(f"Recomputed evidence_bundle_sha256 ({recomputed_sha}) does not match recorded/expected digest")
        rgb_st = str(doc.get("rgb_delivery_status") or "").strip().lower()
        if not doc.get("has_real_demonstration_evidence") or ("rgb" not in cols) or rgb_st != "delivered":
            raise ValueError(
                f"Cannot record formal visual {v_norm} without real demonstration RGB frames "
                f"(rgb_delivery_status={rgb_st or 'missing'!r}); keep UNKNOWN or mark simulated_test=True"
            )

    if simulated_test and v_norm == "PASS":
        doc["visual_verdict"] = "SIMULATED_PASS"
        doc["visual_is_simulated_test"] = True
        doc["mechanism_only"] = True
        doc["formal_joint_pass"] = False
        doc["joint_pass"] = False
    else:
        doc["visual_verdict"] = v_norm
        doc["visual_is_simulated_test"] = bool(simulated_test)
        rgb_st_cur = str(doc.get("rgb_delivery_status") or "").strip().lower()
        formal_ok = bool(
            doc.get("physics_qualified")
            and doc.get("horizon_complete")
            and (not doc.get("mechanism_only"))
            and v_norm == "PASS"
            and doc.get("has_real_demonstration_evidence")
            and (rgb_st_cur == "delivered")
            and bool(doc.get("evidence_bundle_sha256"))
            and bool(doc.get("evidence_images"))
            and (not simulated_test)
        )
        doc["formal_joint_pass"] = formal_ok
        doc["joint_pass"] = formal_ok

    doc["visual_reason"] = str(reason or "")
    if visual_cost:
        doc.setdefault("visual_meta", {})["cost"] = dict(visual_cost)
    jp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def _audit_cell_integrity(
    row: Mapping[str, Any] | None,
    *,
    planned_spec: Mapping[str, Any] | None = None,
    cell_label: str = "",
) -> list[str]:
    """Detect verdict contradictions, short-window impersonation, and missing mandatory proof digests."""
    if row is None:
        return []
    errs: list[str] = []
    prefix = f"{cell_label}:" if cell_label else ""
    submitted = row.get("submitted")
    val_err = row.get("validation_error")
    phys_ok = bool(row.get("physics_qualified"))
    horizon_ok = row.get("horizon_complete")
    vis = str(row.get("visual_verdict") or "UNKNOWN").strip().upper()
    formal_jp = row.get("formal_joint_pass")
    mech_only = bool(row.get("mechanism_only"))
    sim_test = bool(row.get("visual_is_simulated_test"))
    has_demo = bool(row.get("has_real_demonstration_evidence"))
    rgb_status = str(row.get("rgb_delivery_status") or "").strip().lower()
    ff = row.get("first_failure")

    # 1) Internal contradictions on failed / unsubmitted cells
    if submitted is False or val_err:
        if phys_ok or formal_jp is True or vis == "PASS":
            errs.append(f"{prefix}contradictory_failed_submission_claims_pass")
        return errs

    if not phys_ok:
        if formal_jp is True or vis == "PASS":
            errs.append(f"{prefix}contradictory_physics_failed_claims_pass")
        return errs

    # 2) Physics-passing cell completeness & non-contradiction checks against trusted plan
    if horizon_ok is not True:
        errs.append(f"{prefix}short_window_or_missing_horizon_complete")
    if isinstance(ff, Mapping):
        ff_st = str(ff.get("status") or "none").strip().lower()
        if ff.get("has_failure") is True or ff_st not in ("none", "", "ok"):
            errs.append(f"{prefix}contradictory_first_failure_on_qualified_row:{ff_st}")

    for digest_key in ("replay_id", "controls_sha256", "end_state_sha256", "expected_clocks_sha256"):
        if not _is_sha256_hex(row.get(digest_key)):
            errs.append(f"{prefix}missing_or_invalid_{digest_key}")

    if isinstance(planned_spec, Mapping):
        plan_win = planned_spec.get("reference_window_s")
        if isinstance(plan_win, (list, tuple)) and len(plan_win) == 2:
            p0, p1 = float(plan_win[0]), float(plan_win[1])
            mv = row.get("max_valid_time_s")
            if mv is None or not math.isfinite(float(mv)) or float(mv) < p1 - 1e-4:
                errs.append(f"{prefix}wrong_endpoint_max_valid_time_s:{mv}<{p1}")
            exp_win = row.get("expected_reference_window_s")
            if isinstance(exp_win, (list, tuple)) and len(exp_win) == 2:
                if abs(float(exp_win[0]) - p0) > 1e-4 or abs(float(exp_win[1]) - p1) > 1e-4:
                    errs.append(f"{prefix}window_mismatch:{exp_win}!={list(plan_win)}")
            wd = row.get("window_duration_s")
            if wd is not None and math.isfinite(float(wd)) and abs(float(wd) - max(0.0, p1 - p0)) > 1e-3:
                errs.append(f"{prefix}window_duration_mismatch:{wd}!={round(max(0.0, p1 - p0), 6)}")
        exp_steps = planned_spec.get("n_control_steps")
        if exp_steps is not None:
            sim_steps = row.get("native_control_steps_simulated")
            if sim_steps is None or int(sim_steps) != int(exp_steps):
                errs.append(f"{prefix}control_steps_mismatch:{sim_steps}!={exp_steps}")

    # 3) Visual & formal_joint_pass contradictions and mandatory evidence proofs
    joint_p = row.get("joint_pass")
    if formal_jp is True or joint_p is True:
        if vis != "PASS" or mech_only or sim_test or not has_demo or rgb_status != "delivered" or formal_jp is not True or joint_p is False:
            errs.append(f"{prefix}contradictory_formal_joint_pass_flag")

    if vis in ("PASS", "NEEDS_REVISION") and not (mech_only or sim_test):
        if submitted is not True:
            errs.append(f"{prefix}visual_{vis.lower()}_requires_submitted_true")
        if vis == "PASS":
            if formal_jp is not True:
                errs.append(f"{prefix}contradictory_visual_pass_with_formal_joint_pass_{formal_jp}")
            if joint_p is not True:
                errs.append(f"{prefix}contradictory_visual_pass_with_joint_pass_{joint_p}")
        if not has_demo:
            errs.append(f"{prefix}visual_{vis.lower()}_without_real_demonstration_evidence")
        if rgb_status != "delivered":
            errs.append(f"{prefix}visual_{vis.lower()}_with_non_delivered_rgb:{rgb_status or 'missing'}")
        if not _is_sha256_hex(row.get("evidence_bundle_sha256")):
            errs.append(f"{prefix}visual_{vis.lower()}_missing_evidence_bundle_sha256")
        ev_imgs = row.get("evidence_images")
        if not isinstance(ev_imgs, list) or len(ev_imgs) == 0:
            errs.append(f"{prefix}visual_{vis.lower()}_missing_evidence_images")
        else:
            for idx_im, im in enumerate(ev_imgs):
                if not isinstance(im, Mapping) or not str(im.get("path") or "").strip() or not _is_sha256_hex(im.get("sha256")):
                    errs.append(f"{prefix}visual_{vis.lower()}_invalid_evidence_image_entry:{idx_im}")
        cols = (row.get("visual_meta") or {}).get("columns") if isinstance(row.get("visual_meta"), Mapping) else None
        if not isinstance(cols, list) or "rgb" not in cols:
            errs.append(f"{prefix}visual_{vis.lower()}_columns_missing_rgb")

    return errs


_UNDECIDED_SESSION_STOP_REASONS: frozenset[str] = frozenset({
    "wall_budget_exhausted",
    "cpu_budget_exhausted",
    "usage_incomplete_paused",
    "paused_incomplete_budget",
    "exec_error",
    "llm_error",
    "timeout",
    "infra_error",
})

_VALID_PAIR_REPORT_SCOPES: frozenset[str] = frozenset({
    "sealed_formal",
    "same_clip_handoff_check",
    "dev_handoff",
    "blind_val_loop",
    "unseen_video_transfer",
})


def _classify_side_outcome(
    row: Mapping[str, Any] | None,
    *,
    planned_spec: Mapping[str, Any] | None = None,
) -> str:
    """Classify one judge result strictly from ground-truth evidence BEFORE comparing A vs B.

    Returns one of: ``'missing'``, ``'passed'``, ``'failed'``, ``'undecided'``.
    Never returns ``'passed'`` or ``'failed'`` on visual judgements lacking verified RGB & evidence digests,
    and NEVER turns an arm timeout / infra error / incomplete-usage pause into a decided failure (which would fabricate a win for the other arm).
    """
    if row is None:
        return "missing"
    integrity_errs = _audit_cell_integrity(row, planned_spec=planned_spec)
    stop_reason = str(row.get("session_stop_reason") or "").strip().lower()
    if row.get("submitted") is False or row.get("validation_error"):
        if stop_reason in _UNDECIDED_SESSION_STOP_REASONS:
            return "undecided"
        return "undecided" if integrity_errs else "failed"
    phys_ok = bool(row.get("physics_qualified"))
    if not phys_ok:
        if stop_reason in _UNDECIDED_SESSION_STOP_REASONS:
            return "undecided"
        return "undecided" if integrity_errs else "failed"
    if bool(row.get("mechanism_only")) or bool(row.get("visual_is_simulated_test")):
        return "undecided"
    if integrity_errs:
        return "undecided"
    vis = str(row.get("visual_verdict") or "UNKNOWN").strip().upper()
    if vis not in ("PASS", "NEEDS_REVISION"):
        return "undecided"
    # Both PASS and NEEDS_REVISION require verified real RGB evidence & cryptographic digests!
    if not bool(row.get("has_real_demonstration_evidence")):
        return "undecided"
    if str(row.get("rgb_delivery_status") or "").strip().lower() != "delivered":
        return "undecided"
    if not _is_sha256_hex(row.get("evidence_bundle_sha256")):
        return "undecided"
    ev_imgs = row.get("evidence_images")
    if not isinstance(ev_imgs, list) or len(ev_imgs) == 0:
        return "undecided"
    cols = (row.get("visual_meta") or {}).get("columns") if isinstance(row.get("visual_meta"), Mapping) else None
    if not isinstance(cols, list) or "rgb" not in cols:
        return "undecided"
    return "passed" if vis == "PASS" else "failed"


def check_single_pair_regression(
    ra: Mapping[str, Any] | None,
    rb: Mapping[str, Any] | None,
    *,
    planned_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single-source-of-truth regression detector for one completed (Arm A, Arm B) pair.

    Used identically by ``build_pair_report`` and ``cli.research check-pair-regression`` (for
    ``blind_val_loop`` early-stop-on-regression). NEVER triggers on ``undecided``, missing cells,
    or infrastructure/timeout stop reasons.
    """
    cid = str((planned_spec or {}).get("case_id") or (ra or rb or {}).get("case_id") or "")
    errs_a = _audit_cell_integrity(ra, planned_spec=planned_spec, cell_label=f"A:{cid}")
    errs_b = _audit_cell_integrity(rb, planned_spec=planned_spec, cell_label=f"B:{cid}")
    side_a = _classify_side_outcome(ra, planned_spec=planned_spec)
    side_b = _classify_side_outcome(rb, planned_spec=planned_spec)
    a_phys = bool(ra and ra.get("physics_qualified") and not errs_a)
    b_phys = bool(rb and rb.get("physics_qualified") and not errs_b)
    b_stop = str(rb.get("session_stop_reason") or "").strip().lower() if isinstance(rb, Mapping) else ""
    b_infra_undecided = bool(errs_b) or (b_stop in _UNDECIDED_SESSION_STOP_REASONS) or (side_b == "undecided" and not b_phys)

    joint_regression = bool(side_a == "passed" and side_b == "failed")
    physics_regression = bool(ra is not None and rb is not None and a_phys and not b_phys and not b_infra_undecided)
    is_regression = bool(joint_regression or physics_regression)
    reason = None
    if joint_regression:
        reason = "only_A_passed"
    elif physics_regression:
        reason = "physics_regression"

    return {
        "is_regression": is_regression,
        "reason": reason,
        "joint_regression": joint_regression,
        "physics_regression": physics_regression,
        "A_state": side_a,
        "B_state": side_b,
        "A_physics": a_phys if ra is not None else None,
        "B_physics": b_phys if rb is not None else None,
        "integrity_errors": [*errs_a, *errs_b],
    }


def _collect_tool_usage_diagnostics(root: Path, snap: Mapping[str, Any]) -> dict[str, Any]:
    """Read-only diagnostic summary of newly introduced workbench/desk tools referenced in Group B solve sessions.

    Advisory only — never enters verdict selection or reward scoring.
    """
    import re as _re

    has_w1 = bool(snap.get("has_w1_diff")) if "has_w1_diff" in snap else True
    raw_patch = snap.get("patch_path")
    patch_path = Path(str(raw_patch)) if raw_patch else (root / "freeze" / "WORKBENCH.patch")
    added_symbols: list[str] = []
    if has_w1 and patch_path.is_file():
        try:
            for ln in patch_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("+") and not ln.startswith("+++"):
                    m = _re.match(r"^\+\s*(?:async\s+)?def\s+([A-Za-z][A-Za-z0-9_]*)\s*\(", ln)
                    if m and not m.group(1).startswith("_"):
                        added_symbols.append(m.group(1))
        except Exception:
            pass
    added_symbols = sorted(set(added_symbols))
    if not has_w1:
        added_modules: list[str] = []
    else:
        deliv_wb = snap.get("delivered_workbench_files")
        wb_src_files = (
            list(deliv_wb)
            if isinstance(deliv_wb, Sequence) and not isinstance(deliv_wb, (str, bytes))
            else [*(snap.get("added_files") or ()), *(snap.get("changed_files") or ())]
        )
        added_modules = sorted({Path(f).stem for f in wb_src_files if str(f).endswith(".py")})
    a1_files = sorted(str(k) for k in (snap.get("a1_files") or {}).keys())

    symbol_hits: dict[str, int] = {s: 0 for s in added_symbols}
    module_hits: dict[str, int] = {m: 0 for m in added_modules}
    a1_file_reads: dict[str, int] = {f: 0 for f in a1_files}
    b_turns_scanned = 0

    trials_p = root / "TRIALS.jsonl"
    if trials_p.is_file():
        for ln in trials_p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            sid = str(rec.get("session_id") or "")
            if not (sid.startswith("solve_B_") or (sid.startswith("eval_") and "_B_" in sid)):
                continue
            b_turns_scanned += 1
            file_accs = rec.get("file_accesses")
            if not isinstance(file_accs, list):
                res_obj = rec.get("result")
                file_accs = res_obj.get("file_accesses") if isinstance(res_obj, Mapping) else ()
            for fa in file_accs or ():
                if isinstance(fa, Mapping):
                    p = str(fa.get("path") or "")
                    for af in a1_files:
                        if p == f"desk/{af}" or p.endswith(f"/{af}"):
                            a1_file_reads[af] += 1
            art_dir = rec.get("artifacts_dir")
            code_txt = ""
            if isinstance(art_dir, str) and Path(art_dir).is_dir():
                for cname in ("CODE.py", "code.py"):
                    cf = Path(art_dir) / cname
                    if cf.is_file() and not cf.is_symlink():
                        try:
                            code_txt = cf.read_text(encoding="utf-8", errors="replace")
                        except Exception:
                            code_txt = ""
                        break
            if code_txt:
                for s in added_symbols:
                    if _re.search(rf"\b{_re.escape(s)}\b", code_txt):
                        symbol_hits[s] += 1
                for m in added_modules:
                    if _re.search(rf"\b{_re.escape(m)}\b", code_txt):
                        module_hits[m] += 1

    return {
        "advisory_only": True,
        "affects_verdict": False,
        "b_solve_turns_scanned": b_turns_scanned,
        "added_workbench_symbols": added_symbols,
        "symbol_turn_references": symbol_hits,
        "module_turn_references": module_hits,
        "a1_file_read_counts": a1_file_reads,
    }


def _sum_optional_metric(rows: list[Mapping[str, Any]], key: str) -> tuple[float | None, bool]:
    if not rows:
        return None, False
    total = 0.0
    complete = True
    for r in rows:
        if key == "total_tokens" and r.get("usage_complete") is False:
            complete = False
        val = r.get(key)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            complete = False
        else:
            total += float(val)
    return (round(total, 4) if complete else None), complete


def _preflight_satisfies_heldout_eval(
    preflight: Mapping[str, Any],
    planned_cases: Sequence[Mapping[str, Any]],
    *,
    expected_role: str = "sealed",
    ready_key: str = "ready_for_unseen_transfer",
    blockers_key: str = "unseen_transfer_blockers",
    require_calibration: bool = True,
) -> bool:
    """Fail-closed defense-in-depth verification of PREFLIGHT.json for held-out eval scopes.

    Shared SSOT gate for ``unseen_video_transfer`` (``expected_role='sealed'``) and
    ``blind_val_loop`` (``expected_role='blind_val'``). Strictly enforces Landlock,
    cross-split source isolation, observer + evaluation_contract presence, and
    negative-control failure on every planned held-out case.
    """
    if not isinstance(preflight, Mapping) or not planned_cases:
        return False
    if preflight.get("ok") is not True or preflight.get(ready_key) is not True:
        return False
    blockers = preflight.get(blockers_key)
    if not isinstance(blockers, list) or len(blockers) > 0:
        return False
    if "w1_import_isolation_ok" in preflight and preflight.get("w1_import_isolation_ok") is not True:
        return False
    if "redline_gate_self_test_ok" in preflight and preflight.get("redline_gate_self_test_ok") is not True:
        return False
    if "tail_leak_checks" in preflight:
        tail_checks = preflight.get("tail_leak_checks")
        if not isinstance(tail_checks, Mapping) or len(tail_checks) == 0:
            return False
        if any((not isinstance(v, Mapping) or v.get("ok") is not True) for v in tail_checks.values()):
            return False
        for spec in planned_cases:
            cid_t = str(spec.get("case_id") or "")
            t_entry = tail_checks.get(cid_t)
            if not isinstance(t_entry, Mapping) or t_entry.get("ok") is not True:
                return False
    iso = preflight.get("isolation")
    if not isinstance(iso, Mapping) or iso.get("enforced_for_pilot") is not True:
        return False
    if preflight.get("landlock_sealed_block_ok") is not True:
        return False
    src_iso = preflight.get("source_isolation")
    if not isinstance(src_iso, Mapping) or src_iso.get("ok") is not True or src_iso.get("hard_real_source_ok") is not True:
        return False

    cases_map = preflight.get("cases")
    replays = preflight.get("replay_checks")
    if not isinstance(cases_map, Mapping) or not isinstance(replays, Mapping):
        return False

    if require_calibration:
        cal_ids = preflight.get("calibration_positive_cases")
        if not isinstance(cal_ids, list) or len(cal_ids) == 0:
            return False
        has_verified_cal = False
        for raw_cid in cal_ids:
            cid = str(raw_cid or "")
            c_meta = cases_map.get(cid)
            r_meta = replays.get(cid)
            if not isinstance(c_meta, Mapping) or not isinstance(r_meta, Mapping):
                continue
            if str(c_meta.get("role") or "").strip().lower() not in ("dev", "facility_check"):
                continue
            if (
                r_meta.get("has_observer") is True
                and r_meta.get("positive_qualified") is True
                and r_meta.get("negative_qualified") is False
                and r_meta.get("negative_validation_error") is None
                and r_meta.get("draft_vs_positive_identical") is False
                and r_meta.get("repeat_deterministic") is not False
                and r_meta.get("ok") is True
            ):
                has_verified_cal = True
                break
        if not has_verified_cal:
            return False

    for spec in planned_cases:
        cid = str(spec.get("case_id") or "")
        c_meta = cases_map.get(cid)
        r_meta = replays.get(cid)
        if not isinstance(c_meta, Mapping) or not isinstance(r_meta, Mapping):
            return False
        if str(c_meta.get("role") or "").strip().lower() != expected_role:
            return False
        if str(c_meta.get("evaluation_contract_status") or "").strip().lower() != "present":
            return False
        if not (
            r_meta.get("has_observer") is True
            and r_meta.get("negative_qualified") is False
            and r_meta.get("negative_validation_error") is None
            and r_meta.get("draft_vs_positive_identical") is not True
            and r_meta.get("positive_qualified") is not False
            and r_meta.get("repeat_deterministic") is not False
            and r_meta.get("ok") is True
        ):
            return False
    return True


def _preflight_satisfies_unseen_transfer(
    preflight: Mapping[str, Any],
    planned_cases: Sequence[Mapping[str, Any]],
) -> bool:
    return _preflight_satisfies_heldout_eval(
        preflight,
        planned_cases,
        expected_role="sealed",
        ready_key="ready_for_unseen_transfer",
        blockers_key="unseen_transfer_blockers",
        require_calibration=True,
    )


def build_pair_report(
    lab_root: str | Path,
    *,
    pair_plan: Mapping[str, Any] | str | Path | None = None,
    eval_root: str | Path | None = None,
    snapshot_json: str | Path | None = None,
    summary_json: str | Path | None = None,
    scope: str = "sealed_formal",
) -> dict[str, Any]:
    """Compile strictly paired A/B judge results joined against the plan into PAIR_REPORT.{json,md}.

    When ``eval_root`` is provided (isolated ``eval/<eval_id>/`` trials), judge files, ``PAIR_PLAN.json``,
    ``EVAL_SNAPSHOT_SUMMARY.json``, and output ``PAIR_REPORT.{json,md}`` are read/written strictly inside
    ``eval_root`` without touching or mixing other evaluations or modifying frozen snapshots.
    """
    if str(scope) not in _VALID_PAIR_REPORT_SCOPES:
        raise ValueError(f"Unsupported pair report scope {scope!r}; expected one of {sorted(_VALID_PAIR_REPORT_SCOPES)}")
    root = Path(lab_root).resolve()
    work_root = Path(eval_root).resolve() if eval_root is not None else root
    preflight_p = root / "PREFLIGHT.json"
    preflight = json.loads(preflight_p.read_text(encoding="utf-8")) if preflight_p.is_file() else {}
    snap_path = Path(snapshot_json).resolve() if snapshot_json is not None else (root / "freeze" / "RESEARCH_SNAPSHOT.json")
    snap = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.is_file() else {}
    if summary_json is not None:
        pilot_meta_path = Path(summary_json).resolve()
    elif eval_root is not None and (work_root / "EVAL_SNAPSHOT_SUMMARY.json").is_file():
        pilot_meta_path = work_root / "EVAL_SNAPSHOT_SUMMARY.json"
    else:
        pilot_meta_path = root / "PILOT_SUMMARY.json"
    pilot_meta = json.loads(pilot_meta_path.read_text(encoding="utf-8")) if pilot_meta_path.is_file() else {}

    plan_doc: Mapping[str, Any] | None = None
    if isinstance(pair_plan, (str, Path)):
        pp = Path(pair_plan).resolve()
        if pp.is_file():
            plan_doc = json.loads(pp.read_text(encoding="utf-8"))
    elif isinstance(pair_plan, Mapping):
        plan_doc = pair_plan
    elif (work_root / "PAIR_PLAN.json").is_file():
        plan_doc = json.loads((work_root / "PAIR_PLAN.json").read_text(encoding="utf-8"))
    elif eval_root is None and isinstance(preflight.get("sealed_pair_plan"), Mapping):
        plan_doc = preflight["sealed_pair_plan"]

    judge_dir = work_root / "judge"
    raw_rows: list[dict[str, Any]] = []
    if judge_dir.is_dir():
        for jp in sorted(judge_dir.rglob("JUDGE_RESULT.json")):
            raw_rows.append(json.loads(jp.read_text(encoding="utf-8")))

    pairing_errors: list[str] = []
    planned_cases: list[dict[str, Any]] = []
    plan_exp_id: str | None = None
    plan_protocol_digest: str | None = None
    plan_wb_digests: dict[str, str | None] = {"A": None, "B": None}

    if plan_doc is None or not plan_doc.get("cases"):
        pairing_errors.append("missing_sealed_pair_plan")
    else:
        plan_scope = str(plan_doc.get("scope") or "").strip()
        if eval_root is not None and not plan_scope:
            pairing_errors.append("pair_plan_missing_scope")
        elif plan_scope and plan_scope != str(scope):
            pairing_errors.append(f"pair_plan_scope_mismatch:{plan_scope}!={scope}")
        plan_exp_id = str(plan_doc.get("experiment_id") or "").strip() or None
        plan_protocol_digest = str(plan_doc.get("protocol_digest") or "").strip() or None
        if not plan_exp_id:
            pairing_errors.append("pair_plan_missing_experiment_id")
        if not plan_protocol_digest:
            pairing_errors.append("pair_plan_missing_protocol_digest")
        if isinstance(plan_doc.get("expected_workbench_digests"), Mapping):
            plan_wb_digests = {
                "A": plan_doc["expected_workbench_digests"].get("A"),
                "B": plan_doc["expected_workbench_digests"].get("B"),
            }
        require_wb_digests = bool(
            eval_root is not None
            or ("expected_workbench_digests" in plan_doc)
            or bool(snap.get("w1_tree_sha256"))
        )
        if require_wb_digests:
            if not plan_wb_digests.get("A") or not plan_wb_digests.get("B"):
                pairing_errors.append("pair_plan_missing_expected_workbench_digests")
            elif snap:
                if snap.get("w0_tree_sha256") and plan_wb_digests.get("A") != snap.get("w0_tree_sha256"):
                    pairing_errors.append("pair_plan_w0_digest_mismatch_snapshot")
                if snap.get("w1_tree_sha256") and plan_wb_digests.get("B") != snap.get("w1_tree_sha256"):
                    pairing_errors.append("pair_plan_w1_digest_mismatch_snapshot")
        pre_cases_map = preflight.get("cases") if isinstance(preflight.get("cases"), Mapping) else {}
        if str(scope) in ("sealed_formal", "unseen_video_transfer", "blind_val_loop") and not pre_cases_map:
            pairing_errors.append("missing_preflight_case_authorization")
        for c in plan_doc["cases"]:
            cd = dict(c)
            cid_c = str(cd.get("case_id") or "")
            if not cd.get("start_state_sha256") or not cd.get("expected_clocks_sha256"):
                pairing_errors.append(f"pair_plan_missing_case_digests:{cid_c}")
            if pre_cases_map and cid_c:
                c_meta = pre_cases_map.get(cid_c)
                c_role = str(c_meta.get("role") or "").strip().lower() if isinstance(c_meta, Mapping) else "unknown"
                if str(scope) in ("sealed_formal", "unseen_video_transfer"):
                    if c_role != "sealed":
                        pairing_errors.append(f"non_sealed_case_in_formal_scope:{cid_c}:{c_role}")
                elif str(scope) == "blind_val_loop":
                    if c_role != "blind_val":
                        pairing_errors.append(f"non_blind_val_case_in_blind_val_scope:{cid_c}:{c_role}")
                else:
                    if c_role != "dev" and c_meta is None:
                        # P0-1 fix: verify dynamically materialized dev cases strictly via single authoritative resolver
                        try:
                            from .cases import resolve_authorized_dev_cases

                            dyn_ok = resolve_authorized_dev_cases(root, [cid_c])
                            if cid_c in dyn_ok and str(dyn_ok[cid_c].get("role") or "").strip().lower() == "dev":
                                c_role = "dev"
                        except Exception:
                            c_role = "unknown"
                    if c_role != "dev":
                        pairing_errors.append(f"non_dev_case_in_dev_scope:{cid_c}:{c_role}")
            planned_cases.append(cd)

    def _norm_seed(val: Any) -> int:
        return 0 if val is None else int(val)

    planned_by_key = {(str(c["case_id"]), _norm_seed(c.get("seed", 0))): c for c in planned_cases}
    if len(planned_by_key) != len(planned_cases):
        pairing_errors.append("duplicate_planned_case_seed_in_pair_plan")

    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in raw_rows:
        cid = str(r.get("case_id") or "")
        grp = str(r.get("group") or "").upper()
        try:
            r_seed = _norm_seed(r.get("seed", 0))
        except (TypeError, ValueError):
            pairing_errors.append(f"invalid_seed:{grp}:{cid}")
            continue
        if grp not in ("A", "B") or (cid, r_seed) not in planned_by_key:
            pairing_errors.append(f"unexpected_result_cell:{grp}:{cid}:seed={r_seed}")
            continue
        key = (cid, r_seed, grp)
        if key in indexed:
            pairing_errors.append(f"duplicate_result_cell:{grp}:{cid}:seed={r_seed}")
            continue
        spec = planned_by_key[(cid, r_seed)]
        if plan_exp_id is not None and r.get("experiment_id") != plan_exp_id:
            pairing_errors.append(f"experiment_id_mismatch:{grp}:{cid}:{r.get('experiment_id')}!={plan_exp_id}")
        if plan_protocol_digest is not None and r.get("protocol_digest") != plan_protocol_digest:
            pairing_errors.append(f"protocol_digest_mismatch:{grp}:{cid}")
        exp_wb = plan_wb_digests.get(grp)
        if exp_wb is not None and r.get("expected_workbench_digest") != exp_wb:
            pairing_errors.append(f"workbench_digest_mismatch:{grp}:{cid}")
        if spec.get("start_state_sha256") and r.get("start_state_sha256") != spec["start_state_sha256"]:
            pairing_errors.append(f"start_state_mismatch:{grp}:{cid}")
        if spec.get("expected_clocks_sha256") and r.get("expected_clocks_sha256") != spec["expected_clocks_sha256"]:
            pairing_errors.append(f"clocks_digest_mismatch:{grp}:{cid}")
        if spec.get("evaluation_contract_sha256") and r.get("evaluation_contract_sha256") != spec["evaluation_contract_sha256"]:
            pairing_errors.append(f"evaluation_contract_sha_mismatch:{grp}:{cid}")
        if (
            spec.get("evaluation_contract_canonical_sha256")
            and r.get("evaluation_contract_canonical_sha256") != spec["evaluation_contract_canonical_sha256"]
        ):
            pairing_errors.append(f"evaluation_contract_canonical_sha_mismatch:{grp}:{cid}")
        indexed[key] = r

    # Evaluate formal vs mechanism_only BEFORE deciding verdicts (never let a synthetic/missing preflight claim formal!)
    scope_str = str(scope)
    if scope_str == "sealed_formal":
        preflight_is_formal = bool(
            preflight
            and preflight.get("ok") is True
            and preflight.get("preflight_mode") == "formal_pilot"
            and preflight.get("ready_for_live_pilot") is True
        )
    elif scope_str == "unseen_video_transfer":
        preflight_is_formal = bool(
            preflight
            and preflight.get("ok") is True
            and (
                (preflight.get("preflight_mode") == "formal_pilot" and preflight.get("ready_for_live_pilot") is True)
                or _preflight_satisfies_unseen_transfer(preflight, planned_cases)
            )
        )
    elif scope_str == "blind_val_loop":
        preflight_is_formal = bool(
            preflight
            and preflight.get("ok") is True
            and _preflight_satisfies_heldout_eval(
                preflight,
                planned_cases,
                expected_role="blind_val",
                ready_key="ready_for_blind_val_loop",
                blockers_key="blind_val_loop_blockers",
                require_calibration=False,
            )
        )
    else:
        preflight_is_formal = bool(
            preflight
            and preflight.get("ok") is True
            and bool(preflight.get("ready_for_open_research") or preflight.get("ready_for_live_pilot"))
        )
    if preflight_is_formal and plan_protocol_digest and preflight.get("protocol_digest"):
        if str(preflight["protocol_digest"]) != str(plan_protocol_digest):
            pairing_errors.append("preflight_plan_protocol_digest_mismatch")

    paired_cases_detail: list[dict[str, Any]] = []
    both_passed: list[str] = []
    only_a_passed: list[str] = []
    only_b_passed: list[str] = []
    both_failed: list[str] = []
    unknown_or_incomplete: list[str] = []
    skipped_early_stop: list[str] = []
    physics_regressions: list[str] = []
    integrity_errors: list[str] = []

    plan_allows_early_stop = bool(isinstance(plan_doc, Mapping) and plan_doc.get("early_stop_on_regression"))
    summary_early_stopped = bool(pilot_meta.get("early_stopped_on_regression"))
    if (plan_allows_early_stop or summary_early_stopped) and str(scope) in ("sealed_formal", "unseen_video_transfer"):
        pairing_errors.append("early_stop_forbidden_in_formal_scope")

    # Detect & validate strict contiguous-prefix & stop-at-first-regression invariant for blind_val_loop
    early_stop_prefix_len: int | None = None
    if (
        str(scope) == "blind_val_loop"
        and plan_allows_early_stop
        and summary_early_stopped
        and len(planned_cases) > 1
    ):
        first_absent = None
        for idx_p, spec_p in enumerate(planned_cases):
            cid_p = str(spec_p["case_id"])
            seed_p = _norm_seed(spec_p.get("seed", 0))
            has_a = (cid_p, seed_p, "A") in indexed
            has_b = (cid_p, seed_p, "B") in indexed
            if not has_a and not has_b:
                first_absent = idx_p
                break
        if first_absent == 0:
            pairing_errors.append("early_stop_violates_contiguous_prefix_invariant")
        elif first_absent is not None and first_absent >= 1:
            prefix_complete = all(
                ((str(s["case_id"]), _norm_seed(s.get("seed", 0)), "A") in indexed)
                and ((str(s["case_id"]), _norm_seed(s.get("seed", 0)), "B") in indexed)
                for s in planned_cases[:first_absent]
            )
            suffix_empty = all(
                ((str(s["case_id"]), _norm_seed(s.get("seed", 0)), "A") not in indexed)
                and ((str(s["case_id"]), _norm_seed(s.get("seed", 0)), "B") not in indexed)
                for s in planned_cases[first_absent:]
            )
            if prefix_complete and suffix_empty:
                prefix_reg_flags = [
                    bool(
                        check_single_pair_regression(
                            indexed[(str(s["case_id"]), _norm_seed(s.get("seed", 0)), "A")],
                            indexed[(str(s["case_id"]), _norm_seed(s.get("seed", 0)), "B")],
                            planned_spec=s,
                        )["is_regression"]
                    )
                    for s in planned_cases[:first_absent]
                ]
                if not any(prefix_reg_flags):
                    pairing_errors.append("early_stop_claimed_without_confirmed_regression")
                elif not prefix_reg_flags[-1] or any(prefix_reg_flags[:-1]):
                    pairing_errors.append("early_stop_not_stopped_at_first_regression")
                else:
                    early_stop_prefix_len = first_absent
            else:
                pairing_errors.append("early_stop_violates_contiguous_prefix_invariant")

    for idx_case, spec in enumerate(planned_cases):
        cid = str(spec["case_id"])
        cseed = _norm_seed(spec.get("seed", 0))
        label = cid if sum(1 for x in planned_cases if str(x["case_id"]) == cid) == 1 else f"{cid}#s{cseed}"
        if early_stop_prefix_len is not None and idx_case >= early_stop_prefix_len:
            skipped_early_stop.append(label)
            paired_cases_detail.append({
                "case_id": cid,
                "seed": cseed,
                "outcome": "skipped_early_stop",
                "A_state": "skipped_early_stop",
                "B_state": "skipped_early_stop",
                "A_physics": None,
                "B_physics": None,
                "A_visual": "SKIPPED",
                "B_visual": "SKIPPED",
                "A_formal_joint_pass": False,
                "B_formal_joint_pass": False,
                "A_max_valid_time_s": None,
                "B_max_valid_time_s": None,
                "max_valid_delta_s": None,
            })
            continue

        ra = indexed.get((cid, cseed, "A"))
        rb = indexed.get((cid, cseed, "B"))
        if ra is None:
            pairing_errors.append(f"missing_cell:A:{cid}")
        if rb is None:
            pairing_errors.append(f"missing_cell:B:{cid}")

        errs_a = _audit_cell_integrity(ra, planned_spec=spec, cell_label=f"A:{cid}")
        errs_b = _audit_cell_integrity(rb, planned_spec=spec, cell_label=f"B:{cid}")
        integrity_errors.extend(errs_a)
        integrity_errors.extend(errs_b)
        pairing_errors.extend(errs_a)
        pairing_errors.extend(errs_b)

        reg_chk = check_single_pair_regression(ra, rb, planned_spec=spec)
        side_a = reg_chk["A_state"]
        side_b = reg_chk["B_state"]
        a_phys = bool(reg_chk["A_physics"])
        b_phys = bool(reg_chk["B_physics"])
        if reg_chk["physics_regression"]:
            physics_regressions.append(label)

        # Undecided / missing takes STRICT precedence over win/loss/both_failed!
        if side_a == "missing" or side_b == "missing":
            cat = "missing_pair"
            unknown_or_incomplete.append(label)
        elif side_a == "undecided" or side_b == "undecided":
            cat = "unknown_or_incomplete"
            unknown_or_incomplete.append(label)
        elif side_a == "passed" and side_b == "passed":
            cat = "both_passed"
            both_passed.append(label)
        elif side_a == "passed" and side_b == "failed":
            cat = "only_A_passed"
            only_a_passed.append(label)
        elif side_a == "failed" and side_b == "passed":
            cat = "only_B_passed"
            only_b_passed.append(label)
        else:
            cat = "both_failed"
            both_failed.append(label)

        a_max_s = float(ra["max_valid_time_s"]) if (ra and ra.get("max_valid_time_s") is not None) else None
        b_max_s = float(rb["max_valid_time_s"]) if (rb and rb.get("max_valid_time_s") is not None) else None
        delta_s = round(b_max_s - a_max_s, 6) if (a_max_s is not None and b_max_s is not None) else None

        paired_cases_detail.append({
            "case_id": cid,
            "seed": cseed,
            "outcome": cat,
            "A_state": side_a,
            "B_state": side_b,
            "A_physics": a_phys if ra else None,
            "B_physics": b_phys if rb else None,
            "A_visual": ra.get("visual_verdict") if ra else "MISSING",
            "B_visual": rb.get("visual_verdict") if rb else "MISSING",
            "A_formal_joint_pass": side_a == "passed",
            "B_formal_joint_pass": side_b == "passed",
            "A_max_valid_time_s": a_max_s,
            "B_max_valid_time_s": b_max_s,
            "max_valid_delta_s": delta_s,
        })

    pairing_valid = (len(planned_cases) > 0) and (len(pairing_errors) == 0)
    is_mechanism_only = bool(
        (not preflight_is_formal)
        or pilot_meta.get("mode") == "dry-run"
        or bool(pilot_meta.get("offline"))
        or any(bool(r.get("mechanism_only") or r.get("visual_is_simulated_test")) for r in raw_rows)
    )

    costs_by_session = pilot_meta.get("session_costs") if isinstance(pilot_meta.get("session_costs"), Mapping) else {}
    research_cost = pilot_meta.get("research_cost") if isinstance(pilot_meta.get("research_cost"), Mapping) else {}

    # Enrich paired_cases_detail with factual per-case costs, steps, errors, visual costs, and failure details
    trials_p = work_root / "TRIALS.jsonl"
    err_counts_by_sid: dict[str, int] = {}
    if trials_p.is_file() and not trials_p.is_symlink():
        for ln in trials_p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                trow = json.loads(ln)
            except json.JSONDecodeError:
                continue
            sid = str(trow.get("session_id") or "")
            res_obj = trow.get("result") if isinstance(trow.get("result"), Mapping) else {}
            if sid and str(res_obj.get("status") or "") != "ok":
                err_counts_by_sid[sid] = err_counts_by_sid.get(sid, 0) + 1

    from .eval_contract import canonical_cell_id, resolve_session_cost_for_cell

    eval_id_str = str(pilot_meta.get("eval_id") or "")
    seeds_by_case: dict[str, set[int]] = {}
    for pc in paired_cases_detail:
        seeds_by_case.setdefault(str(pc["case_id"]), set()).add(_norm_seed(pc.get("seed", 0)))

    for pc in paired_cases_detail:
        if pc.get("outcome") == "skipped_early_stop":
            pc["A_cell_id"] = None
            pc["B_cell_id"] = None
            pc["A_cost"] = {}
            pc["B_cost"] = {}
            pc["A_first_failure"] = None
            pc["B_first_failure"] = None
            continue
        cid = str(pc["case_id"])
        cseed = _norm_seed(pc.get("seed", 0))
        allow_legacy = len(seeds_by_case.get(cid) or ()) <= 1
        ra = indexed.get((cid, cseed, "A"))
        rb = indexed.get((cid, cseed, "B"))
        att_a = int((ra or {}).get("attempt") or 1)
        att_b = int((rb or {}).get("attempt") or 1)
        cell_a = (ra or {}).get("cell_id") or canonical_cell_id("A", cid, seed=cseed, attempt=att_a)
        cell_b = (rb or {}).get("cell_id") or canonical_cell_id("B", cid, seed=cseed, attempt=att_b)
        ca, err_a = resolve_session_cost_for_cell(
            costs_by_session,
            group="A",
            case_id=cid,
            seed=cseed,
            cell_id=cell_a,
            attempt=att_a,
            allow_legacy_unseeded=allow_legacy,
        )
        cb, err_b = resolve_session_cost_for_cell(
            costs_by_session,
            group="B",
            case_id=cid,
            seed=cseed,
            cell_id=cell_b,
            attempt=att_b,
            allow_legacy_unseeded=allow_legacy,
        )
        if err_a:
            pairing_errors.append(err_a)
        if err_b:
            pairing_errors.append(err_b)
        sid_a = (
            str((ra or {}).get("session_id") or ca.get("session_id") or "")
            or (f"eval_{eval_id_str}_A_{cid}" if (eval_id_str and allow_legacy) else "")
        )
        sid_b = (
            str((rb or {}).get("session_id") or cb.get("session_id") or "")
            or (f"eval_{eval_id_str}_B_{cid}" if (eval_id_str and allow_legacy) else "")
        )
        def _extract_visual_cost(jrow: Mapping[str, Any] | None) -> Any:
            if not isinstance(jrow, Mapping):
                return None
            vm = jrow.get("visual_meta")
            if isinstance(vm, Mapping) and vm.get("cost") is not None:
                return vm.get("cost")
            return jrow.get("visual_cost")

        pc["A_cell_id"] = cell_a
        pc["B_cell_id"] = cell_b
        pc["A_cost"] = {
            "cell_id": cell_a,
            "session_id": sid_a or None,
            "model_calls": ca.get("model_calls"),
            "total_tokens": ca.get("total_tokens"),
            "usage_complete": ca.get("usage_complete"),
            "wall_s": ca.get("wall_s"),
            "judge_wall_s": ra.get("judge_wall_s") if ra else None,
            "cpu_s": ca.get("cpu_s"),
            "controlled_candidates": ca.get("controlled_candidates"),
            "controlled_steps": ca.get("controlled_steps"),
            "native_control_steps_simulated": ra.get("native_control_steps_simulated") if ra else None,
            "python_errors": err_counts_by_sid.get(sid_a, 0) if sid_a else None,
            "visual_cost": _extract_visual_cost(ra),
            "stop_reason": ca.get("stop_reason"),
        }
        pc["B_cost"] = {
            "cell_id": cell_b,
            "session_id": sid_b or None,
            "model_calls": cb.get("model_calls"),
            "total_tokens": cb.get("total_tokens"),
            "usage_complete": cb.get("usage_complete"),
            "wall_s": cb.get("wall_s"),
            "judge_wall_s": rb.get("judge_wall_s") if rb else None,
            "cpu_s": cb.get("cpu_s"),
            "controlled_candidates": cb.get("controlled_candidates"),
            "controlled_steps": cb.get("controlled_steps"),
            "native_control_steps_simulated": rb.get("native_control_steps_simulated") if rb else None,
            "python_errors": err_counts_by_sid.get(sid_b, 0) if sid_b else None,
            "visual_cost": _extract_visual_cost(rb),
            "stop_reason": cb.get("stop_reason"),
        }
        pc["A_first_failure"] = ra.get("first_failure") if ra else None
        pc["B_first_failure"] = rb.get("first_failure") if rb else None

    pairing_valid = (len(planned_cases) > 0) and (len(pairing_errors) == 0)

    # Efficiency comparison STRICTLY on valid paired runs where BOTH Arm A and Arm B achieved formal joint pass!
    joint_both_cases = [pc for pc in paired_cases_detail if pc.get("outcome") == "both_passed"]
    if not pairing_valid or is_mechanism_only or not joint_both_cases:
        efficiency_comparison: dict[str, Any] = {
            "status": "unestimable",
            "n_joint_passed_pairs": len(joint_both_cases),
            "reason": (
                "invalid_pairing"
                if not pairing_valid
                else ("mechanism_only_run" if is_mechanism_only else "no_cases_where_both_arms_joint_passed")
            ),
            "cases": [],
        }
    else:
        eff_rows: list[dict[str, Any]] = []
        any_numeric_delta = False
        for pc in joint_both_cases:
            ca = pc["A_cost"]
            cb = pc["B_cost"]

            def _diff_opt(ka: Any, kb: Any) -> float | None:
                if (
                    isinstance(ka, (int, float)) and not isinstance(ka, bool)
                    and isinstance(kb, (int, float)) and not isinstance(kb, bool)
                ):
                    return round(float(kb) - float(ka), 4)
                return None

            w_d = _diff_opt(ca.get("wall_s"), cb.get("wall_s"))
            m_d = _diff_opt(ca.get("model_calls"), cb.get("model_calls"))
            t_d = _diff_opt(ca.get("total_tokens"), cb.get("total_tokens"))
            if w_d is not None or m_d is not None or t_d is not None:
                any_numeric_delta = True
            eff_rows.append({
                "case_id": pc["case_id"],
                "seed": pc["seed"],
                "A_wall_s": ca.get("wall_s"),
                "B_wall_s": cb.get("wall_s"),
                "wall_delta_s": w_d,
                "A_model_calls": ca.get("model_calls"),
                "B_model_calls": cb.get("model_calls"),
                "model_calls_delta": m_d,
                "A_total_tokens": ca.get("total_tokens"),
                "B_total_tokens": cb.get("total_tokens"),
                "total_tokens_delta": t_d,
                "A_controlled_candidates": ca.get("controlled_candidates"),
                "B_controlled_candidates": cb.get("controlled_candidates"),
                "A_controlled_steps": ca.get("controlled_steps"),
                "B_controlled_steps": cb.get("controlled_steps"),
            })
        efficiency_comparison = {
            "status": "estimated" if any_numeric_delta else "unestimable",
            "n_joint_passed_pairs": len(eff_rows),
            **({} if any_numeric_delta else {"reason": "all_efficiency_deltas_missing"}),
            "cases": eff_rows,
        }

    def _group_stats(g: str) -> dict[str, Any]:
        n_denom = len(planned_cases) if planned_cases else sum(1 for r in raw_rows if str(r.get("group") or "").upper() == g)
        g_pairs = [
            (c, indexed[(str(c["case_id"]), _norm_seed(c.get("seed", 0)), g)])
            for c in planned_cases
            if (str(c["case_id"]), _norm_seed(c.get("seed", 0)), g) in indexed
        ]
        g_rows = [r for _, r in g_pairs]
        phys_pass = sum(1 for c, r in g_pairs if r.get("physics_qualified") and not _audit_cell_integrity(r, planned_spec=c))
        vis_pass = sum(1 for c, r in g_pairs if _classify_side_outcome(r, planned_spec=c) == "passed")
        vis_sim = sum(1 for r in g_rows if r.get("visual_is_simulated_test"))
        vis_unknown = sum(1 for c, r in g_pairs if _classify_side_outcome(r, planned_spec=c) == "undecided")
        formal_jp = sum(1 for c, r in g_pairs if _classify_side_outcome(r, planned_spec=c) == "passed")
        joint_sec = sum(float(r.get("window_duration_s", 0.0)) for c, r in g_pairs if _classify_side_outcome(r, planned_spec=c) == "passed")

        # SSOT: reuse the cell-resolved cost dictionaries already computed in paired_cases_detail (P0-A fix).
        sess_rows = [
            pc.get(f"{g}_cost") if isinstance(pc.get(f"{g}_cost"), Mapping) else {}
            for pc in paired_cases_detail
            if pc.get("outcome") != "skipped_early_stop"
        ] if planned_cases else []
        solve_tokens, tok_ok = _sum_optional_metric(sess_rows, "total_tokens")
        solve_calls, calls_ok = _sum_optional_metric(sess_rows, "model_calls")
        solve_wall, wall_ok = _sum_optional_metric(sess_rows, "wall_s")
        solve_cpu, cpu_ok = _sum_optional_metric(sess_rows, "cpu_s")

        res_tok = research_cost.get("total_tokens") if g == "B" else 0.0
        res_tok_ok = (g == "A") or (research_cost.get("usage_complete") is True and res_tok is not None)
        amort_tok = (
            round((float(solve_tokens) + float(res_tok)) / joint_sec, 2)
            if (joint_sec > 0.0 and tok_ok and res_tok_ok and not is_mechanism_only)
            else "unestimable"
        )
        marg_tok = (
            round(float(solve_tokens) / joint_sec, 2)
            if (joint_sec > 0.0 and tok_ok and not is_mechanism_only)
            else "unestimable"
        )
        return {
            "n_planned": n_denom,
            "n_observed": len(g_rows),
            "n_cases": n_denom,
            "physics_passed": phys_pass,
            "visual_passed": vis_pass,
            "visual_simulated_test": vis_sim,
            "visual_unknown": vis_unknown,
            "joint_passed": formal_jp,
            "formal_joint_passed": formal_jp,
            "joint_pass_seconds": round(joint_sec, 4),
            "solve_total_tokens": solve_tokens if tok_ok else "incomplete",
            "solve_model_calls": solve_calls if calls_ok else "incomplete",
            "solve_wall_s": solve_wall if wall_ok else "incomplete",
            "solve_cpu_s": solve_cpu if cpu_ok else "incomplete",
            "amortized_tokens_per_joint_pass_s": amort_tok,
            "marginal_tokens_per_joint_pass_s": marg_tok,
        }

    stats_a = _group_stats("A")
    stats_b = _group_stats("B")
    explicit_deliv = snap.get("has_explicit_deliverable")
    has_sub_deliv = snap.get("has_substantive_deliverable")
    no_deliverable = bool(snap) and (
        explicit_deliv is False
        or has_sub_deliv is False
        or (not bool(snap.get("has_w1_diff")) and not bool(snap.get("has_a1_files")))
    )
    all_regressions = sorted(set(only_a_passed) | set(physics_regressions))

    if snap and snap.get("gate_passed") is False:
        verdict = "GATE_REJECTED"
        recommendation = f"Research output rejected by automated gate: {snap.get('gate_violations') or []}."
    elif no_deliverable:
        verdict = "NO_DELIVERABLE"
        recommendation = "Research session submitted no deliverable A1/W1 changes; A/B solver runs skipped cleanly."
    elif not pairing_valid:
        verdict = "INVALID_PAIRING"
        recommendation = f"Paired evaluation invalid against sealed plan ({len(pairing_errors)} error(s)); positive conclusion forbidden."
    elif len(all_regressions) > 0:
        verdict = "REGRESSION_REJECTED"
        recommendation = f"Confirmed regression detected on case(s) {all_regressions}; retain W0 and freeze auto-promotion."
    elif is_mechanism_only:
        verdict = "MECHANISM_ONLY"
        recommendation = "Mechanism verification only (synthetic/dry-run/no formal preflight or simulated visual check); capability gain NOT proven."
    elif len(unknown_or_incomplete) > 0:
        verdict = "COLLECT_MORE"
        recommendation = (
            f"Pending undecided case(s) {unknown_or_incomplete}; complete missing visual/demonstration evidence before claiming a positive signal."
        )
    elif len(only_b_passed) > 0:
        verdict = "SMALL_SAMPLE_POSITIVE_SIGNAL"
        recommendation = (
            f"Exploratory small-sample positive signal on {only_b_passed} with zero regressions and complete evidence; "
            f"capability gain is NOT yet proven (requires ablations and independent unseen video families)."
        )
    else:
        verdict = "COLLECT_MORE"
        recommendation = (
            "No net formal joint-pass gain yet on paired cases; inspect per-case costs, survival deltas, or expand independent sources."
        )

    tool_usage_diag = _collect_tool_usage_diagnostics(work_root, snap)

    # Dev trials and exploratory pilots ALWAYS keep capability_gain_proven=False!
    is_dev_eval = str(scope) in ("dev_handoff", "same_clip_handoff_check")
    capability_gain_proven = False
    report = {
        "schema": "trajectory.research_pair_report.v2",
        "scope": str(scope),
        "is_dev_eval": is_dev_eval,
        "is_pilot_exploratory": True,
        "mechanism_only": is_mechanism_only,
        "capability_gain_proven": capability_gain_proven,
        "pairing_valid": pairing_valid,
        "pairing_errors": pairing_errors,
        "integrity_errors": integrity_errors,
        "early_stopped_on_regression": bool(early_stop_prefix_len is not None),
        "n_evaluated_pairs": int(early_stop_prefix_len) if early_stop_prefix_len is not None else len(planned_cases),
        "n_skipped_early_stop": len(skipped_early_stop),
        "verdict": verdict,
        "recommendation": recommendation,
        "pending_cases": list(unknown_or_incomplete),
        "transitions": {
            "both_passed": both_passed,
            "only_A_passed": only_a_passed,
            "only_B_passed": only_b_passed,
            "both_failed": both_failed,
            "unknown_or_incomplete": unknown_or_incomplete,
            "skipped_early_stop": skipped_early_stop,
            "physics_regressions": physics_regressions,
        },
        "regressions": all_regressions,
        "efficiency_comparison": efficiency_comparison,
        "paired_cases": paired_cases_detail,
        "tool_usage_diagnostics": tool_usage_diag,
        "research_snapshot": {
            "gate_passed": snap.get("gate_passed"),
            "has_explicit_deliverable": snap.get("has_explicit_deliverable"),
            "has_w1_diff": snap.get("has_w1_diff"),
            "has_a1_files": snap.get("has_a1_files"),
            "requires_human_review": snap.get("requires_human_review", False),
            "changed_files": snap.get("changed_files") or [],
            "added_files": snap.get("added_files") or [],
            "new_numeric_constants": snap.get("new_numeric_constants") or {},
            "submission_note": snap.get("submission_note"),
        },
        "research_cost": dict(research_cost),
        "groups": {"A": stats_a, "B": stats_b},
        "per_case": raw_rows,
    }
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / "PAIR_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Research Lab Paired Report",
        "",
        f"- **Verdict**: `{verdict}`",
        f"- **Exploratory Pilot**: `True` | **Mechanism Only**: `{is_mechanism_only}` | **Pairing Valid**: `{pairing_valid}` | **Capability Gain Proven**: `{capability_gain_proven}`",
        f"- **Recommendation**: {recommendation}",
        f"- **Regressions (pass -> fail)**: `{all_regressions}`",
        f"- **Pending / Undecided Cases**: `{unknown_or_incomplete}`",
        f"- **Pairing Errors**: `{pairing_errors}`",
        f"- **W1 Patch**: `has_w1_diff={snap.get('has_w1_diff')}`, `changed={snap.get('changed_files') or []}`, `added={snap.get('added_files') or []}`",
        f"- **A1 Delivered Files**: `has_a1_files={snap.get('has_a1_files')}`",
        "",
        "## Group Summary",
        "",
        "| Group | Planned | Observed | Physics Pass | Visual PASS | Visual Sim | Undecided | Formal Joint Pass | Solve Tokens | Solve Calls | Wall (s) | Marginal Tok/s | Amortized Tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, st in (("A", stats_a), ("B", stats_b)):
        lines.append(
            f"| {g} | {st['n_planned']} | {st['n_observed']} | {st['physics_passed']} | {st['visual_passed']} "
            f"| {st['visual_simulated_test']} | {st['visual_unknown']} | {st['formal_joint_passed']} "
            f"| {st['solve_total_tokens']} | {st['solve_model_calls']} | {st['solve_wall_s']} "
            f"| {st['marginal_tokens_per_joint_pass_s']} | {st['amortized_tokens_per_joint_pass_s']} |"
        )
    lines.extend(["", "## Paired Transitions", "", "| Case | Seed | Outcome | A State | B State | A Phys | B Phys | A Visual | B Visual | Delta Valid (s) |", "|---|---:|---|---|---|---|---|---|---|---|"])
    for pc in paired_cases_detail:
        lines.append(
            f"| {pc['case_id']} | {pc['seed']} | {pc['outcome']} | {pc['A_state']} | {pc['B_state']} "
            f"| {pc['A_physics']} | {pc['B_physics']} | {pc['A_visual']} | {pc['B_visual']} | {pc['max_valid_delta_s']} |"
        )
    lines.extend([
        "",
        "## Efficiency Comparison (Joint-Passed Pairs Only)",
        "",
        f"- **Status**: `{efficiency_comparison['status']}` (`n_joint_passed_pairs={efficiency_comparison['n_joint_passed_pairs']}`"
        + (f", reason=`{efficiency_comparison['reason']}`" if efficiency_comparison.get("reason") else "")
        + ")",
        f"- **Linked Research Investment Cost**: `{json.dumps(dict(research_cost), ensure_ascii=False)}`",
    ])
    if efficiency_comparison["status"] == "estimated":
        lines.extend([
            "",
            "| Case | A Wall (s) | B Wall (s) | Wall Δ (s) | A Calls | B Calls | A Tokens | B Tokens |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for er in efficiency_comparison["cases"]:
            lines.append(
                f"| {er['case_id']} | {er['A_wall_s']} | {er['B_wall_s']} | {er['wall_delta_s']} "
                f"| {er['A_model_calls']} | {er['B_model_calls']} | {er['A_total_tokens']} | {er['B_total_tokens']} |"
            )
    (work_root / "PAIR_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def build_solve_visual_check_bundle(
    *,
    private_case_json: str | Path,
    controls_npz: str | Path,
    out_dir: str | Path,
    mechanism_only: bool = False,
) -> dict[str, Any]:
    """SSOT pre-stop visual-check bundle builder reusing ``evaluate_submission_w0`` without touching ``judge/``."""
    res = evaluate_submission_w0(
        private_case_json=private_case_json,
        controls_npz=controls_npz,
        out_dir=out_dir,
        group="SOLVE_CHECK",
        skip_visual=False,
        mechanism_only_override=bool(mechanism_only),
    )
    return {
        "schema": "trajectory.research_solve_visual_bundle.v1",
        "case_id": res.get("case_id"),
        "physics_qualified": bool(res.get("physics_qualified")),
        "validation_error": res.get("validation_error"),
        "first_failure": res.get("first_failure"),
        "has_real_demonstration_evidence": bool(res.get("has_real_demonstration_evidence")),
        "window_duration_s": res.get("window_duration_s"),
        "replay_id": res.get("replay_id"),
        "evidence_bundle_sha256": res.get("evidence_bundle_sha256"),
        "wire_chunks": list(res.get("wire_chunks") or ()),
    }


__all__ = [
    "build_pair_report",
    "build_solve_visual_check_bundle",
    "evaluate_submission_w0",
    "record_visual_verdict",
    "validate_submitted_controls",
]
