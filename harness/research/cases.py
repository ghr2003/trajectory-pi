"""Trusted case manifest verification, exact dual-clock slicing, and tail-leakage sentinel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from core.sim.bimanual import Scene, state_hash as bimanual_state_hash


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_verified_checkpoint(
    checkpoint_path: str | Path,
    *,
    scene: Scene,
    expected_state_sha256: str | None = None,
    expected_native_step: int | None = None,
) -> dict[str, Any]:
    """Load a checkpoint JSON and verify exact ``mjSTATE_INTEGRATION`` size, hash, and ``Scene.restore`` round-trip."""
    cp = Path(checkpoint_path).resolve()
    if not cp.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {cp}")
    doc = json.loads(cp.read_text(encoding="utf-8"))
    raw_state = doc.get("integration_state")
    if raw_state is None:
        raise ValueError(f"Checkpoint {cp} missing exact integration_state (qpos/qvel synthesis forbidden)")

    state = np.asarray(raw_state, dtype=np.float64).reshape(-1)
    int_sz = int(mujoco.mj_stateSize(scene.m, mujoco.mjtState.mjSTATE_INTEGRATION))
    if state.size != int_sz:
        raise ValueError(f"Checkpoint state length {state.size} != mjSTATE_INTEGRATION size {int_sz}")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"Checkpoint {cp} contains non-finite integration_state values")

    # Verify optional state_spec metadata when recorded
    spec = doc.get("state_spec")
    if isinstance(spec, Mapping):
        if spec.get("bitmask") is not None and int(spec["bitmask"]) != int(mujoco.mjtState.mjSTATE_INTEGRATION):
            raise ValueError(
                f"Checkpoint bitmask {spec['bitmask']} != runtime mjSTATE_INTEGRATION {int(mujoco.mjtState.mjSTATE_INTEGRATION)}"
            )
        if spec.get("length") is not None and int(spec["length"]) != int_sz:
            raise ValueError(f"Checkpoint state_spec.length {spec['length']} != {int_sz}")

    actual_sha = bimanual_state_hash(state)
    declared_sha = str(doc.get("state_sha256") or "").strip()
    if declared_sha and declared_sha != actual_sha:
        raise ValueError(f"Checkpoint state_sha256 mismatch: file declares {declared_sha}, computed {actual_sha}")
    if expected_state_sha256 and not actual_sha.startswith(str(expected_state_sha256).strip()):
        raise ValueError(f"Checkpoint state_sha256 {actual_sha} does not match expected {expected_state_sha256}")

    # Byte-exact restore round-trip on live Scene
    saved = scene.snapshot()
    try:
        scene.restore(state)
        restored = np.asarray(scene.snapshot(), dtype=np.float64).reshape(-1)
        if not np.array_equal(restored, state):
            raise ValueError(f"Scene.restore round-trip mismatch on checkpoint {cp}")
        act_t = float(scene.d.time)
        ref_t = float(scene.start_clock.at(act_t)) if hasattr(scene, "start_clock") else float(doc.get("reference_time_s", act_t))
    finally:
        scene.restore(saved)

    # Verify checkpoint metadata matches restored physical time, reference clock, and model metadata
    if doc.get("actual_time_s") is not None and abs(float(doc["actual_time_s"]) - act_t) > 1e-6:
        raise ValueError(
            f"Checkpoint metadata actual_time_s={float(doc['actual_time_s']):.9f} != restored scene.d.time={act_t:.9f}"
        )
    if (
        hasattr(scene, "start_clock")
        and doc.get("reference_time_s") is not None
        and abs(float(doc["reference_time_s"]) - ref_t) > 1e-4
    ):
        raise ValueError(
            f"Checkpoint metadata reference_time_s={float(doc['reference_time_s']):.9f} != scene.start_clock({act_t:.6f})={ref_t:.9f}"
        )
    scene_model_sha = str(getattr(scene, "compiled_model_sha256", "") or getattr(scene, "model_sha256", "") or "").strip()
    ckpt_model_sha = str(doc.get("compiled_model_sha256") or doc.get("model_sha256") or "").strip()
    if scene_model_sha and ckpt_model_sha and scene_model_sha != ckpt_model_sha:
        raise ValueError(f"Checkpoint model digest {ckpt_model_sha} != loaded scene model digest {scene_model_sha}")

    native_step = int(doc.get("native_step") if doc.get("native_step") is not None else round(act_t / float(scene.dt)))
    if expected_native_step is not None and native_step != int(expected_native_step):
        raise ValueError(f"Checkpoint native_step {native_step} != expected {expected_native_step}")

    return {
        "checkpoint_path": str(cp),
        "checkpoint_file_sha256": _sha256_file(cp),
        "state_sha256": actual_sha,
        "integration_state": state,
        "native_step": native_step,
        "actual_time_s": act_t,
        "reference_time_s": float(doc.get("reference_time_s", ref_t)),
        "mujoco_version": str(mujoco.__version__),
        "state_size": int_sz,
        "state_bitmask": int(mujoco.mjtState.mjSTATE_INTEGRATION),
        "model_sha256": scene_model_sha or ckpt_model_sha or None,
    }


def slice_controls_strict(
    controls_npz: str | Path,
    *,
    start_actual_time_s: float,
    start_reference_time_s: float,
    end_reference_time_s: float,
    out_npz: str | Path,
    time_tol_s: float = 1e-4,
) -> dict[str, Any]:
    """Strictly validate and slice ``CONTROLS.npz`` to exact ``T`` control steps and ``T+1`` dual clocks."""
    src = Path(controls_npz).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"CONTROLS.npz not found: {src}")
    with np.load(src, allow_pickle=False) as raw:
        data = {k: np.array(raw[k], copy=True) for k in raw.files}

    required = ("wrist_position_world_m", "wrist_quaternion_wxyz", "actuator_target", "actual_time_s", "reference_time_s")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"CONTROLS.npz {src} missing required arrays: {missing}")

    act_t = np.asarray(data["actual_time_s"], dtype=np.float64).reshape(-1)
    ref_t = np.asarray(data["reference_time_s"], dtype=np.float64).reshape(-1)
    pos = np.asarray(data["wrist_position_world_m"], dtype=np.float32)
    quat = np.asarray(data["wrist_quaternion_wxyz"], dtype=np.float32)
    ctrl = np.asarray(data["actuator_target"], dtype=np.float32)

    if act_t.size != ref_t.size or act_t.size < 2:
        raise ValueError(f"Invalid dual clock lengths: actual={act_t.size}, reference={ref_t.size}")
    n_orig = int(ctrl.shape[0])
    if act_t.size != n_orig + 1:
        raise ValueError(f"Strict T+1 clock invariant violated: clocks={act_t.size}, controls={n_orig}")
    if pos.shape[0] != n_orig or quat.shape[0] != n_orig:
        raise ValueError(f"Control array length mismatch: pos={pos.shape}, quat={quat.shape}, ctrl={ctrl.shape}")
    for name, arr in (("actual_time_s", act_t), ("reference_time_s", ref_t), ("pos", pos), ("quat", quat), ("ctrl", ctrl)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {name}")
    if np.any(np.diff(act_t) <= 0.0):
        raise ValueError("actual_time_s must be strictly increasing")
    if np.any(np.diff(ref_t) < 0.0):
        raise ValueError("reference_time_s must be non-decreasing")

    if abs(float(act_t[0]) - float(start_actual_time_s)) > time_tol_s:
        raise ValueError(
            f"Control start actual_time_s {act_t[0]:.6f} != checkpoint {start_actual_time_s:.6f}"
        )
    if abs(float(ref_t[0]) - float(start_reference_time_s)) > time_tol_s:
        raise ValueError(
            f"Control start reference_time_s {ref_t[0]:.6f} != checkpoint {start_reference_time_s:.6f}"
        )
    if float(end_reference_time_s) > float(ref_t[-1]) + time_tol_s:
        raise ValueError(
            f"Requested end_reference_time_s {end_reference_time_s:.6f} exceeds available control end {ref_t[-1]:.6f}"
        )

    # Exact index on reference_time_s (no implicit extrapolation!)
    idx_hits = np.flatnonzero(ref_t >= float(end_reference_time_s) - 1e-6)
    if idx_hits.size == 0:
        raise ValueError(f"No reference_time_s endpoint matching {end_reference_time_s:.6f}")
    end_idx = int(idx_hits[0])
    if abs(float(ref_t[end_idx]) - float(end_reference_time_s)) > 5e-3:
        raise ValueError(
            f"Requested end_reference_time_s {end_reference_time_s:.6f} not aligned to clock grid (nearest={ref_t[end_idx]:.6f})"
        )
    if end_idx < 1:
        raise ValueError(f"Target slice must contain >= 1 control step, got end_idx={end_idx}")

    sliced: dict[str, np.ndarray] = {
        "wrist_position_world_m": np.ascontiguousarray(pos[:end_idx], dtype="<f4"),
        "wrist_quaternion_wxyz": np.ascontiguousarray(quat[:end_idx], dtype="<f4"),
        "actuator_target": np.ascontiguousarray(ctrl[:end_idx], dtype="<f4"),
        "actual_time_s": np.ascontiguousarray(act_t[: end_idx + 1], dtype="<f8"),
        "reference_time_s": np.ascontiguousarray(ref_t[: end_idx + 1], dtype="<f8"),
    }
    if "control_valid" in data:
        cv = np.asarray(data["control_valid"])
        if cv.shape[0] >= end_idx:
            sliced["control_valid"] = np.ascontiguousarray(cv[:end_idx])

    dst = Path(out_npz).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **sliced)
    return {
        "path": str(dst),
        "sha256": _sha256_file(dst),
        "n_control_steps": int(end_idx),
        "n_state_steps": int(end_idx + 1),
        "actual_window_s": [float(sliced["actual_time_s"][0]), float(sliced["actual_time_s"][-1])],
        "reference_window_s": [float(sliced["reference_time_s"][0]), float(sliced["reference_time_s"][-1])],
        "nu": int(sliced["actuator_target"].shape[1]),
        "n_hands": int(sliced["wrist_position_world_m"].shape[1]),
    }


def slice_step_series_strict(
    src_cand_dir: str | Path,
    *,
    n_state_steps: int,
    out_dir: str | Path,
    allow_early_stopped: bool = False,
    expected_actual_time_s: np.ndarray | None = None,
    expected_reference_time_s: np.ndarray | None = None,
    time_tol_s: float = 1e-4,
) -> dict[str, Any]:
    """Rebuild a whitelisted, tail-free ``STEP_SERIES.npz`` + ``STEP_SERIES_META.json`` for ``n_state_steps`` states.

    When ``allow_early_stopped=True`` (used only for dev failed-draft exports), an
    early-stopped candidate whose recorded series has fewer than ``n_state_steps`` states
    is sliced strictly to its true observed final step without padding or fabrication,
    and explicitly marked ``early_stopped=True`` in metadata.
    """
    src_dir = Path(src_cand_dir).resolve()
    npz_src = src_dir / "STEP_SERIES.npz"
    meta_src = src_dir / "STEP_SERIES_META.json"
    if not npz_src.is_file() or not meta_src.is_file():
        raise FileNotFoundError(f"Missing STEP_SERIES files under {src_dir}")

    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    if not isinstance(meta, Mapping):
        raise ValueError(f"STEP_SERIES_META.json under {src_dir} must be a JSON object")
    k_requested = int(n_state_steps)
    if k_requested < 2:
        raise ValueError(f"n_state_steps must be >= 2, got {k_requested}")

    with np.load(npz_src, allow_pickle=False) as raw:
        raw_arrays = {k: np.array(raw[k], copy=True) for k in raw.files}

    if "times_s" not in raw_arrays or "reference_times_s" not in raw_arrays:
        raise ValueError(f"STEP_SERIES under {src_dir} missing required clock arrays (times_s / reference_times_s)")
    raw_ts = np.asarray(raw_arrays["times_s"], dtype=np.float64)
    raw_rt = np.asarray(raw_arrays["reference_times_s"], dtype=np.float64)
    if raw_ts.ndim != 1 or raw_rt.ndim != 1:
        raise ValueError(f"STEP_SERIES clocks must be 1D, got times_s={raw_ts.shape}, reference_times_s={raw_rt.shape}")
    times_s = raw_ts
    ref_t = raw_rt
    if times_s.size != ref_t.size:
        raise ValueError(
            f"STEP_SERIES clock mismatch: times_s has {times_s.size} vs reference_times_s {ref_t.size}"
        )
    if not np.all(np.isfinite(times_s)) or not np.all(np.isfinite(ref_t)):
        raise ValueError(f"STEP_SERIES under {src_dir} contains non-finite clock values (NaN/Inf)")
    if "n_steps" in meta:
        meta_n_steps = int(meta["n_steps"])
        if meta_n_steps != int(times_s.size):
            raise ValueError(
                f"STEP_SERIES_META.json n_steps={meta_n_steps} != STEP_SERIES.npz clock length {times_s.size}"
            )

    if times_s.size < k_requested:
        if not allow_early_stopped or times_s.size < 1:
            raise ValueError(f"STEP_SERIES has {times_s.size} states, cannot slice {k_requested}")
        k_states = int(times_s.size)
        early_stopped = True
    else:
        k_states = k_requested
        early_stopped = False

    sliced_ts = times_s[:k_states]
    sliced_rt = ref_t[:k_states]
    if k_states >= 2:
        if not bool(np.all(np.diff(sliced_ts) > 0.0)):
            raise ValueError(f"STEP_SERIES times_s[:{k_states}] is not strictly increasing")
        if not bool(np.all(np.diff(sliced_rt) >= -1e-9)):
            raise ValueError(f"STEP_SERIES reference_times_s[:{k_states}] is not monotonically non-decreasing")

    # Pointwise dual-clock alignment against authoritative CONTROLS.npz clocks (blocks shifted/stretched series)
    if expected_actual_time_s is not None:
        exp_act = np.asarray(expected_actual_time_s, dtype=np.float64)
        if exp_act.ndim != 1 or exp_act.size < k_states or not np.all(np.isfinite(exp_act[:k_states])):
            raise ValueError(f"Invalid expected_actual_time_s for k_states={k_states}")
        act_err = float(np.max(np.abs(sliced_ts - exp_act[:k_states])))
        if act_err > float(time_tol_s):
            raise ValueError(
                f"STEP_SERIES actual clock mismatch against controls: max_err={act_err:.6f}s > {time_tol_s:.6f}s"
            )
    if expected_reference_time_s is not None:
        exp_ref = np.asarray(expected_reference_time_s, dtype=np.float64)
        if exp_ref.ndim != 1 or exp_ref.size < k_states or not np.all(np.isfinite(exp_ref[:k_states])):
            raise ValueError(f"Invalid expected_reference_time_s for k_states={k_states}")
        ref_err = float(np.max(np.abs(sliced_rt - exp_ref[:k_states])))
        if ref_err > float(time_tol_s):
            raise ValueError(
                f"STEP_SERIES reference clock mismatch against controls: max_err={ref_err:.6f}s > {time_tol_s:.6f}s"
            )

    out_arrays: dict[str, np.ndarray] = {
        "times_s": sliced_ts,
        "reference_times_s": sliced_rt,
    }
    for key in ("state_integration", "state_ctrl", "step_max_self_pen_mm", "step_max_obj_table_pen_mm"):
        if key in raw_arrays:
            arr = raw_arrays[key]
            if arr.ndim < 1 or arr.shape[0] < k_states:
                raise ValueError(
                    f"STEP_SERIES array {key} has shape {arr.shape}, shorter than required {k_states}"
                )
            out_arrays[key] = arr[:k_states]

    # Slice per-hand wrist/joint arrays and per-object pose arrays strictly to [:k_states] (fail closed if short/missing)
    arr_index = meta.get("array_index") if isinstance(meta.get("array_index"), Mapping) else {}
    out_index: dict[str, list[str]] = {}
    for ak, spec in arr_index.items():
        if not isinstance(spec, list) or len(spec) < 1:
            continue
        kind = str(spec[0])
        if kind in ("wk", "obj", "pj"):
            if ak not in raw_arrays:
                raise ValueError(f"STEP_SERIES missing array {ak!r} declared in array_index")
            arr = raw_arrays[ak]
            if arr.ndim < 1 or arr.shape[0] < k_states:
                raise ValueError(
                    f"STEP_SERIES array {ak!r} has shape {arr.shape}, shorter than required {k_states}"
                )
            out_arrays[ak] = arr[:k_states]
            out_index[ak] = list(spec)
    for ak, arr in raw_arrays.items():
        if ak.startswith(("wk_", "obj_", "pj_")) and ak not in out_arrays:
            if arr.ndim < 1 or arr.shape[0] < k_states:
                raise ValueError(
                    f"STEP_SERIES array {ak!r} has shape {arr.shape}, shorter than required {k_states}"
                )

    # Strictly slice contact_table offsets[:k_states+1] and cut EVERY contact row array at offsets[k_states]!
    n_contacts = 0
    ct_strings_src = meta.get("contact_strings")
    if ct_strings_src is not None and not isinstance(ct_strings_src, Mapping):
        raise ValueError("STEP_SERIES_META.json contact_strings must be a mapping when present")
    ct_strings_map = ct_strings_src if isinstance(ct_strings_src, Mapping) else {}
    ct_strings_out: dict[str, list[Any]] = {}

    if "ct__step_offsets" in raw_arrays:
        raw_offs = raw_arrays["ct__step_offsets"]
        if raw_offs.ndim != 1 or not np.issubdtype(raw_offs.dtype, np.integer):
            raise ValueError(
                f"contact_table ct__step_offsets must be 1D integer array, got shape={raw_offs.shape}, dtype={raw_offs.dtype}"
            )
        offs = np.asarray(raw_offs, dtype=np.int64)
        if offs.size < k_states + 1:
            raise ValueError(f"contact_table step_offsets length {offs.size} < required {k_states + 1}")
        sliced_offs_64 = offs[: k_states + 1]
        if int(sliced_offs_64[0]) != 0 or not bool(np.all(np.diff(sliced_offs_64) >= 0)) or int(sliced_offs_64[-1]) < 0:
            raise ValueError(
                f"contact_table step_offsets violates CSR monotonicity/zero-origin invariant: "
                f"start={int(sliced_offs_64[0])}, end={int(sliced_offs_64[-1])}"
            )
        sliced_offs = sliced_offs_64.astype(np.int32, copy=True)
        n_contacts = int(sliced_offs[-1])
        out_arrays["ct__step_offsets"] = sliced_offs
        out_index["ct__step_offsets"] = ["ct", "", "step_offsets"]
        for ak, arr in raw_arrays.items():
            if ak.startswith("ct__") and ak != "ct__step_offsets":
                if arr.ndim < 1 or arr.shape[0] < n_contacts:
                    raise ValueError(
                        f"contact_table array {ak} shape {arr.shape} shorter than offset end ({n_contacts})"
                    )
                out_arrays[ak] = arr[:n_contacts]
                if ak in arr_index:
                    out_index[ak] = list(arr_index[ak])
        for k_str, v_str in ct_strings_map.items():
            if not isinstance(v_str, list):
                raise ValueError(f"contact_strings[{k_str!r}] must be a list, got {type(v_str).__name__}")
            if len(v_str) < n_contacts:
                raise ValueError(
                    f"contact_strings[{k_str!r}] length {len(v_str)} < offset end ({n_contacts})"
                )
            ct_strings_out[str(k_str)] = list(v_str[:n_contacts])
    else:
        orphan_ct = [ak for ak in raw_arrays if ak.startswith("ct__")]
        if orphan_ct:
            raise ValueError(f"STEP_SERIES has contact arrays {orphan_ct} without ct__step_offsets")
        for k_str, v_str in ct_strings_map.items():
            if not isinstance(v_str, list) or len(v_str) > 0:
                raise ValueError(
                    f"STEP_SERIES_META.json has non-empty contact_strings[{k_str!r}] without ct__step_offsets"
                )

    dst_dir = Path(out_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    npz_dst = dst_dir / "STEP_SERIES.npz"
    np.savez(npz_dst, **out_arrays)

    clean_meta = {
        "schema": "trajectory.candidate_step_series.v2",
        "n_steps": int(k_states),
        "observed_state_steps": int(k_states),
        "expected_state_steps": int(k_requested),
        "early_stopped": bool(early_stopped),
        "start_step": int(meta.get("start_step", 0)),
        "window_s": [float(sliced_rt[0]), float(sliced_rt[-1])],
        "hands": list(meta.get("hands") or ()),
        "tracked_entities": list(meta.get("tracked_entities") or ()),
        "static_entities": list(meta.get("static_entities") or ()),
        "lookup": meta.get("lookup") or {},
        "array_index": out_index,
        "contact_strings": ct_strings_out,
    }
    if isinstance(meta.get("passive_joint_types"), Mapping):
        clean_meta["passive_joint_types"] = {
            str(k): str(v) for k, v in meta["passive_joint_types"].items()
        }
    meta_dst = dst_dir / "STEP_SERIES_META.json"
    _write_json_atomic(meta_dst, clean_meta)
    return {
        "npz_path": str(npz_dst),
        "meta_path": str(meta_dst),
        "n_state_steps": int(k_states),
        "observed_state_steps": int(k_states),
        "expected_state_steps": int(k_requested),
        "early_stopped": bool(early_stopped),
        "n_contacts": int(n_contacts),
        "window_s": clean_meta["window_s"],
        "state0_sha256": (
            bimanual_state_hash(out_arrays["state_integration"][0])
            if "state_integration" in out_arrays and len(out_arrays["state_integration"]) > 0
            else None
        ),
    }


_STEP_SERIES_EXACT_ALLOWED_KEYS = frozenset({
    "times_s",
    "reference_times_s",
    "state_integration",
    "state_ctrl",
    "step_max_self_pen_mm",
    "step_max_obj_table_pen_mm",
})


def _is_allowed_step_series_key(key: str) -> bool:
    return key in _STEP_SERIES_EXACT_ALLOWED_KEYS or key.startswith(("wk_", "obj_", "pj_", "ct__"))


def verify_no_tail_leakage(
    public_dir: str | Path,
    *,
    max_reference_time_s: float,
    forbidden_tokens: Sequence[str] = (),
    tol_s: float = 1e-4,
) -> dict[str, Any]:
    """Sentinel check verifying zero out-of-window timestamps, unclipped contacts, or sealed tokens."""
    root = Path(public_dir).resolve()
    violations: list[str] = []
    files_checked = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        files_checked += 1
        rel = p.relative_to(root).as_posix()
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                # 1. Check finiteness & tail upper bound for ALL clock arrays (NaN cannot bypass np.max!)
                for tk in ("reference_time_s", "reference_times_s", "actual_time_s", "times_s"):
                    if tk in z.files:
                        t_arr = np.asarray(z[tk], dtype=np.float64)
                        if t_arr.ndim not in (0, 1):
                            violations.append(f"invalid_time_ndim:{rel}:{tk}:shape={t_arr.shape}")
                            continue
                        t_flat = t_arr.reshape(-1)
                        if t_flat.size > 0:
                            fin_mask = np.isfinite(t_flat)
                            if not bool(np.all(fin_mask)):
                                violations.append(f"non_finite_time:{rel}:{tk}")
                            if tk in ("reference_time_s", "reference_times_s") and bool(np.any(fin_mask)):
                                tmax = float(np.max(t_flat[fin_mask]))
                                if tmax > float(max_reference_time_s) + tol_s:
                                    violations.append(f"tail_time_leak:{rel}:{tk}={tmax:.6f}>{max_reference_time_s:.6f}")

                # 2. Verify CONTROLS.npz T vs T+1 clock invariant
                if "reference_time_s" in z.files and "actuator_target" in z.files:
                    r_arr = np.asarray(z["reference_time_s"])
                    a_arr = np.asarray(z["actuator_target"])
                    if r_arr.ndim != 1 or a_arr.ndim < 1:
                        violations.append(f"invalid_controls_shape:{rel}:ref={r_arr.shape},act={a_arr.shape}")
                    else:
                        n_clk = int(r_arr.shape[0])
                        n_act = int(a_arr.shape[0])
                        if n_act != n_clk - 1:
                            violations.append(f"unclipped_controls:{rel}:act={n_act}!=clk-1({n_clk - 1})")

                # 3. Verify STEP_SERIES.npz whitelist, state/kinematics/contact_table & meta invariants
                is_step_series = (p.name == "STEP_SERIES.npz") or ("reference_times_s" in z.files)
                if is_step_series:
                    if p.name == "STEP_SERIES.npz":
                        for k_name in z.files:
                            if not _is_allowed_step_series_key(k_name):
                                violations.append(f"unexpected_series_key:{rel}:{k_name}")
                    if "reference_times_s" not in z.files or "times_s" not in z.files:
                        violations.append(f"missing_series_clocks:{rel}")
                    else:
                        rt_arr = np.asarray(z["reference_times_s"], dtype=np.float64)
                        ts_arr = np.asarray(z["times_s"], dtype=np.float64)
                        if rt_arr.ndim != 1 or ts_arr.ndim != 1 or rt_arr.size < 1:
                            violations.append(f"invalid_series_clocks:{rel}:rt={rt_arr.shape},ts={ts_arr.shape}")
                        else:
                            n_st = int(rt_arr.shape[0])
                            for sk in z.files:
                                if sk in (
                                    "state_integration",
                                    "state_ctrl",
                                    "times_s",
                                    "step_max_self_pen_mm",
                                    "step_max_obj_table_pen_mm",
                                ) or sk.startswith(("wk_", "obj_", "pj_")):
                                    s_arr = np.asarray(z[sk])
                                    if s_arr.ndim < 1 or int(s_arr.shape[0]) != n_st:
                                        violations.append(f"unclipped_series_array:{rel}:{sk}={s_arr.shape}!={n_st}")

                            end_off: int | None = 0
                            if "ct__step_offsets" in z.files:
                                offs_raw = np.asarray(z["ct__step_offsets"])
                                if offs_raw.ndim != 1 or not np.issubdtype(offs_raw.dtype, np.integer):
                                    violations.append(
                                        f"invalid_contact_offsets:{rel}:shape={offs_raw.shape},dtype={offs_raw.dtype}"
                                    )
                                    end_off = None
                                elif int(offs_raw.shape[0]) != n_st + 1:
                                    violations.append(
                                        f"unclipped_contact_offsets:{rel}:len={offs_raw.shape[0]}!={n_st + 1}"
                                    )
                                    end_off = None
                                else:
                                    offs_64 = offs_raw.astype(np.int64, copy=False)
                                    if int(offs_64[0]) != 0 or not bool(np.all(np.diff(offs_64) >= 0)) or int(offs_64[-1]) < 0:
                                        violations.append(f"non_monotone_contact_offsets:{rel}")
                                        end_off = None
                                    else:
                                        end_off = int(offs_64[-1])
                                        for ck in z.files:
                                            if ck.startswith("ct__") and ck != "ct__step_offsets":
                                                c_arr = np.asarray(z[ck])
                                                if c_arr.ndim < 1 or int(c_arr.shape[0]) != end_off:
                                                    violations.append(
                                                        f"unclipped_contact_table:{rel}:{ck}={c_arr.shape}!={end_off}"
                                                    )
                            else:
                                for ck in z.files:
                                    if ck.startswith("ct__"):
                                        violations.append(f"orphan_contact_table:{rel}:{ck}")

                            meta_sib = p.with_name("STEP_SERIES_META.json")
                            if not meta_sib.is_file():
                                if p.name == "STEP_SERIES.npz":
                                    violations.append(f"missing_series_meta:{rel}")
                            else:
                                try:
                                    mdoc = json.loads(meta_sib.read_text(encoding="utf-8"))
                                    if not isinstance(mdoc, Mapping):
                                        violations.append(f"invalid_meta_json:{meta_sib.name}:not_object")
                                    else:
                                        if (
                                            "n_steps" not in mdoc
                                            or isinstance(mdoc["n_steps"], bool)
                                            or int(mdoc["n_steps"]) != n_st
                                        ):
                                            violations.append(
                                                f"series_meta_steps_mismatch:{meta_sib.name}:n_steps={mdoc.get('n_steps')}!={n_st}"
                                            )
                                        if "observed_state_steps" in mdoc and (
                                            isinstance(mdoc["observed_state_steps"], bool)
                                            or int(mdoc["observed_state_steps"]) != n_st
                                        ):
                                            violations.append(
                                                f"series_meta_observed_mismatch:{meta_sib.name}:"
                                                f"observed={mdoc['observed_state_steps']}!={n_st}"
                                            )
                                        exp_st = mdoc.get("expected_state_steps")
                                        if exp_st is not None:
                                            if isinstance(exp_st, bool):
                                                violations.append(
                                                    f"series_meta_expected_invalid:{meta_sib.name}:{exp_st!r}"
                                                )
                                            else:
                                                exp_st_i = int(exp_st)
                                                if exp_st_i < n_st:
                                                    violations.append(
                                                        f"series_meta_expected_lt_observed:{meta_sib.name}:{exp_st_i}<{n_st}"
                                                    )
                                                if "early_stopped" in mdoc:
                                                    if not isinstance(mdoc["early_stopped"], bool) or (
                                                        mdoc["early_stopped"] != (n_st < exp_st_i)
                                                    ):
                                                        violations.append(
                                                            f"series_meta_early_stopped_mismatch:{meta_sib.name}:"
                                                            f"early_stopped={mdoc['early_stopped']!r},n_st={n_st},expected={exp_st_i}"
                                                        )
                                        elif "early_stopped" in mdoc and not isinstance(mdoc["early_stopped"], bool):
                                            violations.append(
                                                f"series_meta_early_stopped_invalid:{meta_sib.name}:{mdoc['early_stopped']!r}"
                                            )
                                        win_s = mdoc.get("window_s")
                                        if win_s is not None:
                                            if (
                                                not isinstance(win_s, list)
                                                or len(win_s) != 2
                                                or not all(
                                                    not isinstance(x, bool)
                                                    and isinstance(x, (int, float))
                                                    and np.isfinite(float(x))
                                                    for x in win_s
                                                )
                                            ):
                                                violations.append(f"series_meta_invalid_window:{meta_sib.name}")
                                            else:
                                                w0, w1 = float(win_s[0]), float(win_s[1])
                                                if w1 > float(max_reference_time_s) + tol_s:
                                                    violations.append(
                                                        f"series_meta_tail_window:{meta_sib.name}:{w1:.6f}>{max_reference_time_s:.6f}"
                                                    )
                                                if bool(np.all(np.isfinite(rt_arr))) and (
                                                    abs(w0 - float(rt_arr[0])) > tol_s or abs(w1 - float(rt_arr[-1])) > tol_s
                                                ):
                                                    violations.append(
                                                        f"series_meta_window_mismatch:{meta_sib.name}:{win_s}"
                                                    )
                                        cstr = mdoc.get("contact_strings")
                                        if cstr is not None and end_off is not None:
                                            if not isinstance(cstr, Mapping):
                                                violations.append(f"invalid_contact_strings:{meta_sib.name}")
                                            else:
                                                for kstr, lst in cstr.items():
                                                    if not isinstance(lst, list) or len(lst) != end_off:
                                                        violations.append(
                                                            f"unclipped_contact_strings:{meta_sib.name}:{kstr}="
                                                            f"{len(lst) if isinstance(lst, list) else type(lst).__name__}!={end_off}"
                                                        )
                                except Exception as exc:
                                    violations.append(f"invalid_meta_json:{meta_sib.name}:{exc}")
        elif p.suffix in (".json", ".txt", ".md"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            for tok in forbidden_tokens:
                if tok and tok in txt:
                    violations.append(f"forbidden_token:{rel}:{tok!r}")
    return {
        "ok": len(violations) == 0,
        "files_checked": files_checked,
        "violations": violations,
    }


def export_sanitized_case(
    *,
    case_spec: Mapping[str, Any],
    scene: Scene,
    public_case_dir: str | Path,
    private_case_dir: str | Path,
    include_positive_in_public: bool = False,
) -> dict[str, Any]:
    """Export one verified case into sanitized public view and sealed private judge view."""
    cid = str(case_spec["case_id"])
    role = str(case_spec.get("role") or "sealed").strip().lower()
    end_ref_s = float(case_spec["end_reference_time_s"])

    ckpt = load_verified_checkpoint(
        case_spec["checkpoint_path"],
        scene=scene,
        expected_state_sha256=case_spec.get("expected_state_sha256"),
        expected_native_step=case_spec.get("expected_native_step"),
    )

    pub_dir = Path(public_case_dir).resolve()
    priv_dir = Path(private_case_dir).resolve()
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    # Save exact verified checkpoint for fork (no original host path or run_id leaked)
    start_state_npz = pub_dir / "START_STATE.npz"
    np.savez(
        start_state_npz,
        integration_state=np.ascontiguousarray(ckpt["integration_state"], dtype="<f8"),
        native_step=np.int64(ckpt["native_step"]),
        actual_time_s=np.float64(ckpt["actual_time_s"]),
        reference_time_s=np.float64(ckpt["reference_time_s"]),
    )

    neg_dir = Path(case_spec["negative_candidate_dir"]).resolve()
    neg_ctrl = slice_controls_strict(
        neg_dir / "CONTROLS.npz",
        start_actual_time_s=ckpt["actual_time_s"],
        start_reference_time_s=ckpt["reference_time_s"],
        end_reference_time_s=end_ref_s,
        out_npz=pub_dir / "DRAFT_CONTROLS.npz",
    )
    # Read authoritative sliced <f8 dual clocks upfront so STEP_SERIES is pointwise-validated against them
    with np.load(pub_dir / "DRAFT_CONTROLS.npz", allow_pickle=False) as dz:
        exp_act_t = np.ascontiguousarray(dz["actual_time_s"], dtype="<f8")
        exp_ref_t = np.ascontiguousarray(dz["reference_time_s"], dtype="<f8")

    neg_ss: dict[str, Any] | None = None
    has_neg_npz = (neg_dir / "STEP_SERIES.npz").is_file()
    has_neg_meta = (neg_dir / "STEP_SERIES_META.json").is_file()
    if has_neg_npz and has_neg_meta:
        neg_ss = slice_step_series_strict(
            neg_dir,
            n_state_steps=neg_ctrl["n_state_steps"],
            out_dir=pub_dir / "draft_series",
            allow_early_stopped=(role == "dev"),
            expected_actual_time_s=exp_act_t,
            expected_reference_time_s=exp_ref_t,
        )
        if not neg_ss["state0_sha256"] or neg_ss["state0_sha256"] != ckpt["state_sha256"]:
            raise ValueError(
                f"Case {cid}: draft STEP_SERIES state[0] hash {neg_ss['state0_sha256']} != checkpoint {ckpt['state_sha256']}"
            )
    elif has_neg_npz != has_neg_meta:
        raise FileNotFoundError(
            f"Incomplete STEP_SERIES under {neg_dir} for case {cid} "
            f"(npz={has_neg_npz}, meta={has_neg_meta})"
        )
    elif role == "dev":
        (pub_dir / "draft_series").mkdir(parents=True, exist_ok=True)
    else:
        raise FileNotFoundError(f"Missing STEP_SERIES files under {neg_dir} for sealed case {cid}")

    pos_ctrl: dict[str, Any] | None = None
    pos_ss: dict[str, Any] | None = None
    has_pos_dir = bool(case_spec.get("positive_candidate_dir"))
    has_pos_npz = bool(case_spec.get("positive_controls_npz"))
    if has_pos_dir and has_pos_npz:
        raise ValueError(f"Case {cid}: specify at most one of positive_candidate_dir or positive_controls_npz")
    if has_pos_dir or has_pos_npz:
        pos_out_root = (pub_dir / "dev_reference_solution") if include_positive_in_public else (priv_dir / "positive_control")
        pos_src = Path(case_spec["positive_candidate_dir"]).resolve() if has_pos_dir else None
        pos_npz = (pos_src / "CONTROLS.npz") if pos_src is not None else Path(case_spec["positive_controls_npz"]).resolve()
        pos_ctrl = slice_controls_strict(
            pos_npz,
            start_actual_time_s=ckpt["actual_time_s"],
            start_reference_time_s=ckpt["reference_time_s"],
            end_reference_time_s=end_ref_s,
            out_npz=pos_out_root / "CONTROLS.npz",
        )
        with np.load(pos_out_root / "CONTROLS.npz", allow_pickle=False) as pz:
            pos_act_t = np.ascontiguousarray(pz["actual_time_s"], dtype="<f8")
            pos_ref_t = np.ascontiguousarray(pz["reference_time_s"], dtype="<f8")

        shape_bad = (
            int(pos_ctrl["nu"]) != int(neg_ctrl["nu"])
            or int(pos_ctrl["n_hands"]) != int(neg_ctrl["n_hands"])
            or int(pos_ctrl["n_state_steps"]) != int(neg_ctrl["n_state_steps"])
        )
        clock_bad = not (
            pos_act_t.shape == exp_act_t.shape
            and pos_ref_t.shape == exp_ref_t.shape
            and bool(np.allclose(pos_act_t, exp_act_t, atol=1e-9, rtol=0.0))
            and bool(np.allclose(pos_ref_t, exp_ref_t, atol=1e-9, rtol=0.0))
        )
        if shape_bad or clock_bad:
            shutil.rmtree(pos_out_root, ignore_errors=True)
            if shape_bad:
                raise ValueError(
                    f"Case {cid}: positive controls shape mismatch vs draft "
                    f"(nu={pos_ctrl['nu']}/{neg_ctrl['nu']}, n_hands={pos_ctrl['n_hands']}/{neg_ctrl['n_hands']}, "
                    f"n_state_steps={pos_ctrl['n_state_steps']}/{neg_ctrl['n_state_steps']})"
                )
            raise ValueError(f"Case {cid}: positive controls dual clocks do not match draft clocks pointwise")

        if pos_src is not None:
            try:
                pos_ss = slice_step_series_strict(
                    pos_src,
                    n_state_steps=pos_ctrl["n_state_steps"],
                    out_dir=pos_out_root / "series",
                    allow_early_stopped=False,
                    expected_actual_time_s=pos_act_t,
                    expected_reference_time_s=pos_ref_t,
                )
                if not pos_ss["state0_sha256"] or pos_ss["state0_sha256"] != ckpt["state_sha256"]:
                    raise ValueError(
                        f"Case {cid}: positive STEP_SERIES state[0] hash {pos_ss['state0_sha256']} != checkpoint {ckpt['state_sha256']}"
                    )
            except Exception:
                shutil.rmtree(pos_out_root, ignore_errors=True)
                raise

    # Persist authoritative sliced <f8 dual clocks + actuator bounds in private dir for pointwise judge checks
    expected_clocks_npz = priv_dir / "EXPECTED_CLOCKS.npz"
    np.savez(
        expected_clocks_npz,
        actual_time_s=exp_act_t,
        reference_time_s=exp_ref_t,
        actuator_ctrlrange=np.ascontiguousarray(scene.m.actuator_ctrlrange, dtype="<f8"),
        actuator_ctrllimited=np.ascontiguousarray(scene.m.actuator_ctrllimited, dtype=np.bool_),
    )
    expected_clocks_sha = _sha256_file(expected_clocks_npz)

    from .eval_contract import export_sanitized_evaluation_contract

    eval_contract_meta = export_sanitized_evaluation_contract(
        case_spec,
        out_path=priv_dir / "EVALUATION_CONTRACT.json",
        observer_path=case_spec.get("observer_path"),
    )

    from pass1.clip_preflight import extract_clip_source_provenance

    clip_prov = extract_clip_source_provenance(case_spec["clip_path"])
    if clip_prov.get("clip_json_is_symlink") or clip_prov.get("clip_json_error"):
        raise ValueError(f"Case {cid}: untrusted or invalid clip.json ({clip_prov.get('clip_json_error')})")
    clip_seq = clip_prov.get("source_sequence_id")
    man_seq = str(case_spec.get("source_sequence_id") or "").strip() or None
    if clip_seq and man_seq and clip_seq != man_seq:
        raise ValueError(f"Case {cid}: manifest source_sequence_id={man_seq!r} contradicts clip.json={clip_seq!r}")
    clip_ann = clip_prov.get("source_annotation_sha256")
    man_ann = str(case_spec.get("source_annotation_sha256") or "").strip().lower() or None
    if clip_ann and man_ann and clip_ann != man_ann:
        raise ValueError(f"Case {cid}: manifest source_annotation_sha256={man_ann!r} contradicts clip.json={clip_ann!r}")
    src_dataset = (clip_prov.get("source_dataset") or str(case_spec.get("source_dataset") or "").strip().lower() or None)
    src_sequence = clip_seq or man_seq
    src_seq_key = f"{src_dataset or 'unknown'}::{src_sequence}" if src_sequence else None
    src_ann_sha = clip_ann or man_ann

    public_meta = {
        "schema": "trajectory.research_case_public.v1",
        "case_id": cid,
        "role": role,
        "native_step": ckpt["native_step"],
        "actual_window_s": neg_ctrl["actual_window_s"],
        "reference_window_s": neg_ctrl["reference_window_s"],
        "n_control_steps": neg_ctrl["n_control_steps"],
        "n_state_steps": neg_ctrl["n_state_steps"],
        "nu": neg_ctrl["nu"],
        "n_hands": neg_ctrl["n_hands"],
        "start_state_sha256": ckpt["state_sha256"],
        "start_state_npz": str(start_state_npz),
        "draft_controls_npz": neg_ctrl["path"],
        "draft_series_dir": str((pub_dir / "draft_series").resolve()),
        "draft_series_early_stopped": bool(neg_ss["early_stopped"]) if neg_ss is not None else None,
        "draft_series_observed_state_steps": int(neg_ss["observed_state_steps"]) if neg_ss is not None else None,
        "has_dev_reference_solution": bool(include_positive_in_public and pos_ctrl is not None),
        "dev_reference_controls_npz": pos_ctrl["path"] if (include_positive_in_public and pos_ctrl is not None) else None,
        "source_video_family_id": str(case_spec.get("source_video_family_id") or "family_0"),
        "source_dataset": src_dataset,
        "source_sequence_id": src_sequence,
        "source_sequence_key": src_seq_key,
        "source_annotation_sha256": src_ann_sha,
        "expected_clocks_sha256": expected_clocks_sha,
        "evaluation_contract_status": eval_contract_meta["evaluation_contract_status"],
        "evaluation_contract_sha256": eval_contract_meta["evaluation_contract_sha256"],
        "evaluation_contract_canonical_sha256": eval_contract_meta["evaluation_contract_canonical_sha256"],
        "evaluation_contract_physical_limit_count": eval_contract_meta["evaluation_contract_physical_limit_count"],
    }
    _write_json_atomic(pub_dir / "CASE_PUBLIC.json", public_meta)
    public_case_sha = _sha256_file(pub_dir / "CASE_PUBLIC.json")

    private_meta = {
        "schema": "trajectory.research_case_private.v1",
        "case_id": cid,
        "role": role,
        "clip_path": str(Path(case_spec["clip_path"]).resolve()),
        "config_path": str(Path(case_spec["config_path"]).resolve()),
        "reference_path": str(Path(case_spec["reference_path"]).resolve()),
        "observer_path": str(Path(case_spec["observer_path"]).resolve()) if case_spec.get("observer_path") else None,
        "evaluation_contract_path": eval_contract_meta["evaluation_contract_path"],
        "evaluation_contract_source_path": eval_contract_meta["evaluation_contract_source_path"],
        "evaluation_contract_source_sha256": eval_contract_meta["evaluation_contract_source_sha256"],
        "evaluation_contract_sha256": eval_contract_meta["evaluation_contract_sha256"],
        "evaluation_contract_canonical_sha256": eval_contract_meta["evaluation_contract_canonical_sha256"],
        "evaluation_contract_status": eval_contract_meta["evaluation_contract_status"],
        "evaluation_contract_resolved_via": eval_contract_meta["evaluation_contract_resolved_via"],
        "evaluation_contract_physical_limit_count": eval_contract_meta["evaluation_contract_physical_limit_count"],
        "source_video_family_id": str(case_spec.get("source_video_family_id") or "family_0"),
        "source_dataset": src_dataset,
        "source_sequence_id": src_sequence,
        "source_sequence_key": src_seq_key,
        "source_annotation_sha256": src_ann_sha,
        "checkpoint": {k: v for k, v in ckpt.items() if k != "integration_state"},
        "public_case_dir": str(pub_dir),
        "public_case_sha256": public_case_sha,
        "expected_clocks_npz": str(expected_clocks_npz),
        "expected_clocks_sha256": expected_clocks_sha,
        "draft_controls": neg_ctrl,
        "positive_controls": pos_ctrl,
        "draft_vs_positive_identical": bool(pos_ctrl is not None and pos_ctrl["sha256"] == neg_ctrl["sha256"]),
        "expected_negative_failure_step": case_spec.get("expected_negative_failure_step"),
        "expected_negative_condition_id": case_spec.get("expected_negative_condition_id"),
    }
    _write_json_atomic(priv_dir / "CASE_PRIVATE.json", private_meta)
    return {"public": public_meta, "private": private_meta}


def resolve_clip_video_path(
    clip_dir: str | Path,
    config_path: str | Path | None = None,
) -> Path | None:
    """Resolve the authoritative demonstration RGB video file for ``clip_dir``.

    Reuses ``core.review.review_triptych._resolve_video_path`` on ``clip.json`` (including
    ``source.video``) as the single source of truth, with clean fallbacks for legacy clip layouts.
    Returns an exact resolved file ``Path`` or ``None``.
    """
    import core  # noqa: F401
    from library.review_triptych import _resolve_video_path

    clip_p = Path(clip_dir).resolve()
    cfg_p = Path(config_path).resolve() if config_path is not None else (clip_p / "config.json")
    if not clip_p.is_dir():
        return None

    clip_json = clip_p / "clip.json"
    if clip_json.is_file():
        try:
            cdoc = json.loads(clip_json.read_text(encoding="utf-8"))
            if isinstance(cdoc, Mapping):
                resolved = _resolve_video_path(cdoc, clip_p, cfg_p)
                if resolved is not None and resolved.is_file():
                    return resolved.resolve()
                for raw in (
                    cdoc.get("source_video_path"),
                    (cdoc.get("source_video") or {}).get("path") if isinstance(cdoc.get("source_video"), Mapping) else None,
                ):
                    if isinstance(raw, str) and raw.strip():
                        vp = Path(raw.strip())
                        cands = [vp] if vp.is_absolute() else [clip_p / vp, clip_p.parent / vp, cfg_p.parent / vp]
                        for c in cands:
                            if c.is_file():
                                return c.resolve()
        except Exception:
            pass

    for cand in (
        clip_p / "source" / "video.mp4",
        clip_p / "video.mp4",
        clip_p / "source.mp4",
        clip_p.parent / "source.mp4",
        cfg_p.parent / "source.mp4",
    ):
        if cand.is_file():
            return cand.resolve()

    meta_json = clip_p / "meta.json"
    if meta_json.is_file():
        try:
            mdoc = json.loads(meta_json.read_text(encoding="utf-8"))
            if isinstance(mdoc, Mapping):
                resolved = _resolve_video_path(mdoc, clip_p, cfg_p)
                if resolved is not None and resolved.is_file():
                    return resolved.resolve()
                for vk in ("video_path", "source_video", "rgb_video", "video"):
                    vv = mdoc.get(vk)
                    if isinstance(vv, str) and vv.strip():
                        vp = Path(vv.strip())
                        cands = [vp] if vp.is_absolute() else [clip_p / vp, clip_p.parent / vp, cfg_p.parent / vp]
                        for c in cands:
                            if c.is_file():
                                return c.resolve()
        except Exception:
            pass
    return None


def resolve_clip_camera_track_files(
    clip_dir: str | Path,
    config_path: str | Path | None = None,
) -> list[Path]:
    """Return exact read-only files required by ``_try_load_camera_track`` (for minimal Landlock grants)."""
    clip_p = Path(clip_dir).resolve()
    cfg_p = Path(config_path).resolve() if config_path is not None else (clip_p / "config.json")
    found: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        if p.is_file():
            rp = p.resolve()
            s = str(rp)
            if s not in seen:
                seen.add(s)
                found.append(rp)

    for bdir in (clip_p.parent, cfg_p.parent):
        for bname in ("RESULT.json", "BUNDLE_RESULT.json"):
            bp = bdir / bname
            if bp.is_file():
                _add(bp)
                try:
                    bdoc = json.loads(bp.read_text(encoding="utf-8"))
                    cam_ref = ((bdoc.get("artifacts") or {}).get("camera") or {}).get("path")
                    if cam_ref:
                        cp = Path(str(cam_ref))
                        _add(cp if cp.is_absolute() else (bdir / cp))
                except Exception:
                    pass
    for cp in (
        clip_p / "camera.npz",
        clip_p.parent / "camera.npz",
        cfg_p.parent / "camera.npz",
        cfg_p.parent / "reference" / "camera.npz",
    ):
        _add(cp)
    return found


def decode_clip_rgb_frame_with_meta(
    video_path: Path | None,
    time_s: float,
    width: int = 384,
    height: int = 216,
    *,
    camera_track: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Decode one real demonstration RGB frame with explicit delivery status (never disguises placeholders)."""
    import core  # noqa: F401
    from core.review._video_stream import resolve_video_seek_time_s
    from library.review_triptych import _try_decode_video_frame

    t_req = float(time_s)
    src_pts_s: float | None = None
    src_frame_idx: int | None = None
    if camera_track is not None and len(camera_track.get("times", ())) > 0:
        t_arr = np.asarray(camera_track["times"], dtype=np.float64)
        track_rel_t = t_arr - float(t_arr[0])
        if track_rel_t.size > 0:
            cidx = int(np.argmin(np.abs(track_rel_t - t_req)))
            if abs(float(track_rel_t[cidx]) - t_req) <= 0.15:
                src_pts_s = float(camera_track["pts"][cidx])
                src_frame_idx = int(camera_track["frames"][cidx])

    seek_pts_s = resolve_video_seek_time_s(
        video_path,
        time_s=t_req,
        source_pts_s=src_pts_s,
        frame_index=src_frame_idx,
        relative_to_start=True,
    )
    img, status = _try_decode_video_frame(
        video_path,
        t_req,
        int(width),
        int(height),
        source_pts_s=seek_pts_s if seek_pts_s is not None else src_pts_s,
        frame_index=src_frame_idx,
    )
    if (img is None or status != "delivered") and video_path is not None and Path(video_path).is_file():
        from PIL import Image
        from library.review_triptych import _letterbox_image
        from .visual_primitives import decode_native_rgb_frame

        nat = decode_native_rgb_frame(video_path, t_req, camera_track=camera_track)
        if nat.get("delivered") and isinstance(nat.get("rgb"), np.ndarray):
            img = _letterbox_image(Image.fromarray(nat["rgb"], "RGB"), int(width), int(height))
            status = "delivered"
    return {
        "status": str(status),
        "delivered": bool(img is not None and status == "delivered"),
        "image": img,
        "requested_time_s": round(t_req, 6),
        "source_pts_s": round(src_pts_s, 6) if src_pts_s is not None else None,
        "frame_index": src_frame_idx,
        "video_name": video_path.name if video_path is not None else None,
    }


def probe_clip_rgb_decode(
    clip_dir: str | Path,
    config_path: str | Path,
    sample_times_s: Sequence[float],
) -> dict[str, Any]:
    """Probe real RGB decoding at ``sample_times_s`` during preflight without mutating scene state."""
    import core  # noqa: F401
    from library.review_triptych import _try_load_camera_track

    clip_p = Path(clip_dir).resolve()
    cfg_p = Path(config_path).resolve()
    video_path = resolve_clip_video_path(clip_p, cfg_p)
    cam_track = _try_load_camera_track(clip_p, cfg_p)
    samples: list[dict[str, Any]] = []
    n_delivered = 0
    for ts in sample_times_s:
        dec = decode_clip_rgb_frame_with_meta(video_path, float(ts), 384, 216, camera_track=cam_track)
        if dec["delivered"]:
            n_delivered += 1
        samples.append({k: v for k, v in dec.items() if k != "image"})
    if video_path is None:
        agg_status = "unavailable"
    elif not samples:
        agg_status = "not_requested"
    elif n_delivered == len(samples):
        agg_status = "delivered"
    else:
        agg_status = "decode_failed"
    return {
        "ok": bool(agg_status == "delivered"),
        "rgb_status": agg_status,
        "video_resolved": bool(video_path is not None and video_path.is_file()),
        "video_name": video_path.name if video_path is not None else None,
        "camera_track_loaded": cam_track is not None,
        "samples_requested": len(samples),
        "samples_delivered": n_delivered,
        "samples": samples,
    }


def resolve_scene_visual_hooks(
    scene: Scene,
    clip_dir: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
) -> tuple[Any | None, Any | None, Mapping[str, Any] | None]:
    """Build read-only ``(rgb_resolver, staged_snapshot_resolver, camera_track)`` without DomainTools.

    ``rgb_resolver(t_s)`` returns a structured native-decode dict (``is_native``, ``status``, ``rgb``,
    synchronized ``K``, ``frame_index``, ``source_pts_s``), explicitly tagging overview-only fallback
    thumbnails as ``is_native=False`` and never masking decode failures as native RGB.
    """
    clip_p = Path(clip_dir).resolve()
    cfg_p = Path(config_path).resolve()
    ref_p = Path(reference_path).resolve()
    rgb_res = None
    staged_res = None
    cam_track = None
    try:
        import core  # noqa: F401
        from core.review.closeup_roi import build_staged_snapshot_resolver, decode_native_rgb_frame
        from library.review_triptych import _try_load_camera_track

        cam_track = _try_load_camera_track(clip_p, cfg_p)
        video_path = resolve_clip_video_path(clip_p, cfg_p)
        if video_path is not None:
            def _resolve_rgb(t_s: float, *, native_only: bool = False) -> Any:
                doc = decode_native_rgb_frame(video_path, float(t_s), camera_track=cam_track)
                if doc.get("delivered") and doc.get("rgb") is not None:
                    return doc
                if native_only:
                    return doc
                dec = decode_clip_rgb_frame_with_meta(video_path, float(t_s), 384, 216, camera_track=cam_track)
                if dec["delivered"] and dec["image"] is not None:
                    im_t = dec["image"].convert("RGB")
                    return {
                        **doc,
                        "status": "thumbnail_fallback",
                        "delivered": True,
                        "is_native": False,
                        "decode_backend": "ffmpeg_thumbnail_384x216",
                        "rgb": np.ascontiguousarray(np.asarray(im_t, dtype=np.uint8)),
                        "width": int(im_t.width),
                        "height": int(im_t.height),
                    }
                return doc

            _resolve_rgb.video_path = video_path  # type: ignore[attr-defined]
            _resolve_rgb.camera_track = cam_track  # type: ignore[attr-defined]
            rgb_res = _resolve_rgb

        staged_res = build_staged_snapshot_resolver(scene, clip_p, ref_p)
    except Exception:
        pass
    return rgb_res, staged_res, cam_track


_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def resolve_authorized_dev_cases(
    lab_root: str | Path,
    case_ids: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Single authoritative dev-case authorization & integrity verifier for eval-snapshot, research_loop, and build_pair_report.

    Resolves both static preflight dev cases (`PREFLIGHT.json["cases"]`) and host-registered dynamic dev cases
    (`private/PREFLIGHT_BINDING.json["dev_cases"]`), rejecting sealed cases, symlinks anywhere inside `lab_root`,
    paths under `private/`, missing/mismatched 64-hex `public_case_sha256`, and future reference solutions.
    """
    from .isolation import assert_path_within

    root_p = Path(lab_root).resolve()
    preflight_p = assert_path_within(root_p, root_p / "PREFLIGHT.json")
    if not preflight_p.is_file():
        raise FileNotFoundError(f"Missing PREFLIGHT.json under {root_p}")
    preflight = json.loads(preflight_p.read_text(encoding="utf-8"))
    static_cases = preflight.get("cases") if isinstance(preflight.get("cases"), Mapping) else {}
    static_dev_ids = [
        str(k)
        for k, v in static_cases.items()
        if isinstance(v, Mapping) and str(v.get("role") or "").strip().lower() == "dev"
    ]

    binding_doc: dict[str, Any] = {}
    bind_raw = root_p / "private" / "PREFLIGHT_BINDING.json"
    if bind_raw.exists() or bind_raw.is_symlink():
        bind_p = assert_path_within(root_p, bind_raw)
        if bind_p.is_file():
            loaded_b = json.loads(bind_p.read_text(encoding="utf-8"))
            if isinstance(loaded_b, dict):
                binding_doc = loaded_b

    heldout_ids: set[str] = {
        str(k)
        for k, v in static_cases.items()
        if isinstance(v, Mapping) and str(v.get("role") or "").strip().lower() in ("sealed", "blind_val")
    }
    for bucket_key in ("sealed_cases", "blind_val_cases"):
        if isinstance(binding_doc.get(bucket_key), Mapping):
            heldout_ids.update(str(k) for k in binding_doc[bucket_key].keys())
    dyn_dev_map = binding_doc.get("dev_cases") if isinstance(binding_doc.get("dev_cases"), Mapping) else {}

    req_ids = [str(c) for c in case_ids] if case_ids is not None else list(static_dev_ids)
    if not req_ids:
        raise ValueError("eval-snapshot has no authorized dev cases to evaluate")

    priv_root = (root_p / "private").resolve()
    resolved: dict[str, dict[str, Any]] = {}
    for cid in req_ids:
        if not _SAFE_CASE_ID_RE.fullmatch(cid) or ".." in cid:
            raise ValueError(f"eval-snapshot refuses invalid case_id {cid!r}")
        if cid in heldout_ids:
            raise PermissionError(f"eval-snapshot refuses unauthorized or non-dev case {cid!r} (held-out)")
        if cid in static_dev_ids:
            resolved[cid] = dict(static_cases[cid])
            continue
        if cid not in dyn_dev_map or not isinstance(dyn_dev_map[cid], Mapping):
            avail = sorted(set(static_dev_ids) | (set(str(k) for k in dyn_dev_map.keys()) - heldout_ids))
            raise PermissionError(
                f"eval-snapshot refuses unauthorized or non-dev case {cid!r} (authorized dev_cases={avail})"
            )
        b_entry = dyn_dev_map[cid]
        pub_raw = str(b_entry.get("public_case_json") or "").strip()
        exp_sha = str(b_entry.get("public_case_sha256") or "").strip().lower()
        if not pub_raw:
            raise ValueError(f"eval-snapshot dynamic dev case {cid!r} missing public_case_json")
        if not _HEX64_RE.fullmatch(exp_sha):
            raise ValueError(f"eval-snapshot dynamic dev case {cid!r} missing valid 64-hex public_case_sha256")
        pub_p = assert_path_within(root_p, pub_raw)
        if pub_p.is_relative_to(priv_root):
            raise PermissionError(f"eval-snapshot dynamic dev case {cid!r} public_case_json must not reside under private/")
        if not pub_p.is_file():
            raise FileNotFoundError(f"eval-snapshot dynamic dev case {cid!r} missing public_case_json on disk: {pub_p}")
        raw_bytes = pub_p.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        if actual_sha != exp_sha:
            raise ValueError(f"eval-snapshot dynamic dev case {cid!r} public_case_sha256 mismatch ({actual_sha} != {exp_sha})")
        pub_doc = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(pub_doc, Mapping) or str(pub_doc.get("role") or "").strip().lower() != "dev" or str(pub_doc.get("case_id") or "") != cid:
            raise ValueError(f"eval-snapshot dynamic dev case {cid!r} failed role/case_id verification")
        if bool(pub_doc.get("has_dev_reference_solution")) or bool(pub_doc.get("dev_reference_controls_npz")):
            raise PermissionError(f"eval-snapshot refuses dynamic dev case {cid!r} containing future dev_reference_solution")
        priv_case_p = assert_path_within(root_p, root_p / "private" / "cases" / cid / "CASE_PRIVATE.json")
        if not priv_case_p.is_file():
            raise FileNotFoundError(f"eval-snapshot dynamic dev case {cid!r} missing private CASE_PRIVATE.json: {priv_case_p}")
        resolved[cid] = {
            **dict(pub_doc),
            "public_case_sha256": exp_sha,
        }
    return resolved


def _resolve_authorized_heldout_cases(
    lab_root: str | Path,
    case_ids: Sequence[str] | None,
    *,
    target_role: str,
    binding_key: str,
    other_binding_keys: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """SSOT verifier for strictly held-out non-dev cases (``sealed`` or ``blind_val``)."""
    from .isolation import assert_path_within

    root_p = Path(lab_root).resolve()
    preflight_p = assert_path_within(root_p, root_p / "PREFLIGHT.json")
    if not preflight_p.is_file():
        raise FileNotFoundError(f"Missing PREFLIGHT.json under {root_p}")
    preflight = json.loads(preflight_p.read_text(encoding="utf-8"))
    static_cases = preflight.get("cases") if isinstance(preflight.get("cases"), Mapping) else {}

    bind_raw = root_p / "private" / "PREFLIGHT_BINDING.json"
    binding_doc: dict[str, Any] = {}
    if bind_raw.exists() or bind_raw.is_symlink():
        bind_p = assert_path_within(root_p, bind_raw)
        if bind_p.is_file():
            loaded_b = json.loads(bind_p.read_text(encoding="utf-8"))
            if isinstance(loaded_b, dict):
                binding_doc = loaded_b

    forbidden_ids: set[str] = {
        str(k)
        for k, v in static_cases.items()
        if isinstance(v, Mapping) and str(v.get("role") or "").strip().lower() != target_role
    }
    for obk in other_binding_keys:
        if isinstance(binding_doc.get(obk), Mapping):
            forbidden_ids.update(str(k) for k in binding_doc[obk].keys())

    target_map = binding_doc.get(binding_key) if isinstance(binding_doc.get(binding_key), Mapping) else {}
    static_target_ids = [
        str(k)
        for k, v in static_cases.items()
        if isinstance(v, Mapping) and str(v.get("role") or "").strip().lower() == target_role
    ]
    req_ids = [str(c) for c in case_ids] if case_ids is not None else list(static_target_ids)
    if not req_ids:
        raise ValueError(f"eval-snapshot has no authorized {target_role} cases to evaluate")

    priv_root = (root_p / "private").resolve()
    resolved: dict[str, dict[str, Any]] = {}
    for cid in req_ids:
        if not _SAFE_CASE_ID_RE.fullmatch(cid) or ".." in cid:
            raise ValueError(f"eval-snapshot refuses invalid case_id {cid!r}")
        if cid in forbidden_ids:
            if target_role == "sealed":
                raise PermissionError(f"eval-snapshot refuses dev/non-unseen case {cid!r} in unseen/sealed scope")
            raise PermissionError(f"eval-snapshot refuses non-{target_role} case {cid!r} in {target_role} scope")
        if cid not in target_map or not isinstance(target_map[cid], Mapping):
            raise PermissionError(
                f"eval-snapshot refuses unauthorized case {cid!r} (authorized {binding_key}={sorted(target_map.keys())})"
            )
        b_entry = target_map[cid]
        pub_raw = str(b_entry.get("public_case_json") or "").strip()
        exp_sha = str(b_entry.get("public_case_sha256") or "").strip().lower()
        if not pub_raw or not _HEX64_RE.fullmatch(exp_sha):
            raise ValueError(f"eval-snapshot {target_role} case {cid!r} missing valid public_case_json/public_case_sha256")
        pub_p = assert_path_within(root_p, pub_raw)
        if pub_p.is_relative_to(priv_root):
            raise PermissionError(f"eval-snapshot {target_role} case {cid!r} public_case_json must not reside under private/")
        if not pub_p.is_file():
            raise FileNotFoundError(f"eval-snapshot {target_role} case {cid!r} missing public_case_json: {pub_p}")
        raw_bytes = pub_p.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        if actual_sha != exp_sha:
            raise ValueError(f"eval-snapshot {target_role} case {cid!r} public_case_sha256 mismatch ({actual_sha} != {exp_sha})")
        pub_doc = json.loads(raw_bytes.decode("utf-8"))
        if (
            not isinstance(pub_doc, Mapping)
            or str(pub_doc.get("role") or "").strip().lower() != target_role
            or str(pub_doc.get("case_id") or "") != cid
        ):
            raise ValueError(f"eval-snapshot {target_role} case {cid!r} failed role/case_id verification")
        if pub_doc.get("has_dev_reference_solution") is True or pub_doc.get("dev_reference_controls_npz"):
            raise PermissionError(f"eval-snapshot {target_role} case {cid!r} must not carry dev_reference_solution fields")
        priv_case_p = assert_path_within(root_p, root_p / "private" / "cases" / cid / "CASE_PRIVATE.json")
        if priv_case_p.is_symlink() or not priv_case_p.is_file():
            raise FileNotFoundError(f"eval-snapshot {target_role} case {cid!r} missing valid CASE_PRIVATE.json: {priv_case_p}")
        priv_doc = json.loads(priv_case_p.read_text(encoding="utf-8"))
        if not isinstance(priv_doc, Mapping) or str(priv_doc.get("role") or "").strip().lower() != target_role:
            raise PermissionError(f"eval-snapshot {target_role} case {cid!r} CASE_PRIVATE.json role is not {target_role!r}")
        ev_raw = priv_doc.get("evaluation_contract_path")
        if ev_raw:
            from .eval_contract import verify_evaluation_contract_file

            verify_evaluation_contract_file(
                str(ev_raw),
                expected_sha256=priv_doc.get("evaluation_contract_sha256"),
                expected_canonical_sha256=priv_doc.get("evaluation_contract_canonical_sha256"),
                allowed_root=(root_p / "private" / "cases" / cid),
            )
        resolved[cid] = {
            **dict(pub_doc),
            "public_case_sha256": exp_sha,
        }
    return resolved


def resolve_authorized_sealed_cases(
    lab_root: str | Path,
    case_ids: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Verify and resolve strictly non-dev sealed/unseen cases from trusted PREFLIGHT artifacts."""
    return _resolve_authorized_heldout_cases(
        lab_root,
        case_ids,
        target_role="sealed",
        binding_key="sealed_cases",
        other_binding_keys=("dev_cases", "blind_val_cases"),
    )


def resolve_authorized_blind_val_cases(
    lab_root: str | Path,
    case_ids: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Verify and resolve strictly held-out blind validation cases for loop-internal blind evaluation."""
    return _resolve_authorized_heldout_cases(
        lab_root,
        case_ids,
        target_role="blind_val",
        binding_key="blind_val_cases",
        other_binding_keys=("dev_cases", "sealed_cases"),
    )


__all__ = [
    "decode_clip_rgb_frame_with_meta",
    "export_sanitized_case",
    "load_verified_checkpoint",
    "probe_clip_rgb_decode",
    "resolve_authorized_blind_val_cases",
    "resolve_authorized_dev_cases",
    "resolve_authorized_sealed_cases",
    "resolve_clip_camera_track_files",
    "resolve_clip_video_path",
    "resolve_scene_visual_hooks",
    "slice_controls_strict",
    "slice_step_series_strict",
    "verify_no_tail_leakage",
]
