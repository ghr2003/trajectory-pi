"""Trusted host-side on-demand dynamic dev-case materialization & ancestor-verified branching.

Security & physics invariants:
- NEVER accepts raw ``integration_state`` arrays from untrusted worker code.
- ALWAYS starts from an authoritative read-only ancestor checkpoint verified against ``scene``
  (exact ``mjSTATE_INTEGRATION`` size, finite values, ``state_sha256``, and ``Scene.restore`` round-trip).
- Strict single-token identifier validation prevents ``rglob`` traversal/wildcard escapes (R12 P0-2)
  and refuses overwriting any existing ``sealed_cases``, ``dev_cases``, or ``private/cases/`` entry (R12 P0-3).
- Branch-aware ancestor selection & exact divergence alignment prevent stitching stale/wrong-branch
  checkpoints (R12 P1-1); dual-clock lookup resolves ``start_reference_time_s`` accurately (R12 P1-6).
- Strictly validates all controls against ``scene`` (``dt``, ``nu``, ``n_hands``, unit quaternions,
  ``actuator_ctrlrange``, non-accelerated ``reference_time_s``) so untrusted ``draft_controls_rel``
  cannot forge ``EXPECTED_CLOCKS.npz`` (R12 P1-2) and uses ``inward_float32_bounds`` (R12 P2-3).
- Writes dynamic cases to ``public_out_root`` (``research_session/history/dynamic_cases`` under orchestrator)
  so Solver's shared ``public/history`` is never polluted (R12 P1-4).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
from typing import Any, Mapping

import mujoco
import numpy as np

from core.sim.bimanual import Scene, state_hash as bimanual_state_hash

from .isolation import assert_path_within

_STRICT_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CLOCK_ALIGN_TOL_S = 1e-6  # Matches harness/research/cases.py:83


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _validate_strict_token(raw: str, *, field_name: str, max_len: int = 80) -> str:
    s = str(raw or "").strip()
    if not s or len(s) > max_len or s in (".", "..") or s.startswith(".") or ".." in s or not _STRICT_TOKEN_RE.match(s):
        raise ValueError(f"Invalid {field_name} {raw!r}: must match ^[A-Za-z0-9._-]+$ without leading '.' or '..'")
    return s


def _safe_slug(raw: str, max_len: int = 32) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._-")
    return (s or "case")[:max_len]


def _load_start_state_npz(path: Path, *, expected_state_size: int | None = None) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        integ = np.ascontiguousarray(np.asarray(z["integration_state"], dtype=np.float64).reshape(-1), dtype="<f8")
        step = int(z["native_step"])
        act_t = float(z["actual_time_s"])
        ref_t = float(z["reference_time_s"])
    if not np.all(np.isfinite(integ)) or not math.isfinite(act_t) or not math.isfinite(ref_t):
        raise ValueError(f"Non-finite checkpoint state in {path.name}")
    if expected_state_size is not None and int(integ.shape[0]) != int(expected_state_size):
        raise ValueError(f"Checkpoint state length {integ.shape[0]} != expected {expected_state_size}")
    return {
        "integration_state": integ,
        "native_step": step,
        "actual_time_s": act_t,
        "reference_time_s": ref_t,
        "state_sha256": bimanual_state_hash(integ),
        "path": str(path.resolve()),
    }


def _find_trusted_checkpoints(
    lab_root: Path,
    base_pub_meta: Mapping[str, Any],
    *,
    scene: Scene,
    extra_history_roots: tuple[Path, ...] = (),
) -> list[dict[str, Any]]:
    """Collect verified read-only checkpoints matching ``scene`` integration size & ``source_video_family_id``."""
    out: list[dict[str, Any]] = []
    seen_sha_step: set[tuple[int, str]] = set()
    int_sz = int(mujoco.mj_stateSize(scene.m, mujoco.mjtState.mjSTATE_INTEGRATION))
    base_family = str(base_pub_meta.get("source_video_family_id") or "")

    def _add(npz_path: Path, meta: Mapping[str, Any] | None = None, *, root_guard: Path | None = None) -> None:
        if root_guard is not None:
            try:
                npz_path = assert_path_within(root_guard, npz_path)
            except Exception:
                return
        if not npz_path.is_file() or npz_path.is_symlink():
            return
        try:
            ck = _load_start_state_npz(npz_path, expected_state_size=int_sz)
        except Exception:
            return
        declared_sha = str((meta or {}).get("state_sha256") or "").strip()
        if declared_sha and declared_sha != ck["state_sha256"]:
            return
        key = (ck["native_step"], ck["state_sha256"])
        if key in seen_sha_step:
            return
        seen_sha_step.add(key)
        ck["checkpoint_id"] = str((meta or {}).get("checkpoint_id") or npz_path.stem)
        ck["execution_id"] = (meta or {}).get("execution_id")
        ck["batch_ref"] = (meta or {}).get("batch_ref")
        ck["candidate_id"] = (meta or {}).get("candidate_id")
        ck["is_base_start"] = bool((meta or {}).get("is_base_start", False))
        out.append(ck)

    base_start = base_pub_meta.get("start_state_npz")
    if base_start:
        _add(
            Path(str(base_start)),
            {
                "checkpoint_id": "base_start",
                "state_sha256": base_pub_meta.get("start_state_sha256"),
                "is_base_start": True,
            },
        )

    roots_to_scan = [lab_root / "public" / "history", *extra_history_roots]
    visited_roots: set[str] = set()
    for hist_root in roots_to_scan:
        if not hist_root.is_dir():
            continue
        hr_res = hist_root.resolve()
        if str(hr_res) in visited_roots:
            continue
        visited_roots.add(str(hr_res))
        for br_json in sorted(hr_res.rglob("BRANCHES.json")):
            if br_json.is_symlink():
                continue
            try:
                br_safe = assert_path_within(hr_res, br_json)
                bdoc = json.loads(br_safe.read_text(encoding="utf-8"))
            except Exception:
                continue
            b_fam = str(bdoc.get("source_family_id") or "")
            if not b_fam:
                hi_p = br_safe.parent / "HISTORY_INDEX.json"
                if hi_p.is_file() and not hi_p.is_symlink():
                    try:
                        b_fam = str(json.loads(hi_p.read_text(encoding="utf-8")).get("source_family_id") or "")
                    except Exception:
                        b_fam = ""
            if not base_family or b_fam != base_family:
                continue
            for ck_m in bdoc.get("checkpoints") or ():
                if isinstance(ck_m, Mapping) and ck_m.get("rel_path"):
                    _add(br_safe.parent / str(ck_m["rel_path"]), ck_m, root_guard=hr_res)
    out.sort(key=lambda c: (int(c["native_step"]), str(c["checkpoint_id"])))
    return out


def _resolve_history_owner_family(path: Path, hist_root: Path) -> str:
    """Walk upward from ``path.parent`` to ``hist_root`` to resolve authoritative ``source_family_id``."""
    cur = path.parent.resolve()
    stop = hist_root.resolve()
    while True:
        for fname in ("BRANCHES.json", "HISTORY_INDEX.json", "CASE_PUBLIC.json"):
            meta_p = cur / fname
            if meta_p.is_file() and not meta_p.is_symlink():
                try:
                    safe_m = assert_path_within(stop, meta_p)
                    doc = json.loads(safe_m.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(doc, Mapping):
                    fam = str(doc.get("source_family_id") or doc.get("source_video_family_id") or "").strip()
                    if fam:
                        return fam
        if cur == stop or stop not in cur.parents:
            break
        cur = cur.parent
    return ""


def _resolve_branch_controls_npz(
    lab_root: Path,
    base_pub_meta: Mapping[str, Any],
    trusted_repair_dir: Path | None,
    branch_ref: str | None,
    *,
    extra_history_roots: tuple[Path, ...] = (),
) -> Path | None:
    """Resolve trusted controls NPZ for ``branch_ref`` strictly scoped to ``base_pub_meta``'s source family."""
    bref = str(branch_ref or "base").strip()
    if not bref or bref == "base":
        p = Path(str(base_pub_meta.get("draft_controls_npz") or ""))
        return p.resolve() if p.is_file() else None

    if bref.startswith("checkpoint:"):
        _validate_strict_token(bref[len("checkpoint:"):].strip(), field_name="checkpoint_id")
        return None

    base_family = str(base_pub_meta.get("source_video_family_id") or base_pub_meta.get("source_family_id") or "").strip()
    if not base_family:
        raise PermissionError(
            f"Refusing branch control resolution for {bref!r}: target case lacks authoritative source_video_family_id"
        )
    hist_roots = [r.resolve() for r in (lab_root / "public" / "history", *extra_history_roots) if r.is_dir()]

    def _find_exact_key_controls(ex_tok: str) -> tuple[Path | None, list[tuple[str, str]], list[str]]:
        want_name = f"{ex_tok}_CONTROLS.npz"
        matched_same: dict[str, Path] = {}
        matched_other: list[tuple[str, str]] = []
        matched_unowned: list[str] = []
        for hr in hist_roots:
            for kp in sorted(hr.rglob("*_CONTROLS.npz")):
                if kp.name != want_name or kp.is_symlink():
                    continue
                try:
                    safe_kp = assert_path_within(hr, kp)
                except Exception:
                    continue
                if not safe_kp.is_file():
                    continue
                owner_fam = _resolve_history_owner_family(safe_kp, hr)
                if owner_fam == base_family:
                    matched_same[str(safe_kp.resolve())] = safe_kp.resolve()
                elif owner_fam:
                    matched_other.append((owner_fam, str(safe_kp)))
                else:
                    matched_unowned.append(str(safe_kp))
        if len(matched_same) > 1:
            raise ValueError(
                f"Ambiguous branch controls for {ex_tok!r} in source_video_family_id={base_family!r}: "
                f"{sorted(matched_same.keys())}"
            )
        if len(matched_same) == 1:
            return next(iter(matched_same.values())), matched_other, matched_unowned
        return None, matched_other, matched_unowned

    if bref.startswith("execution:"):
        ex_id = _validate_strict_token(bref[len("execution:"):].strip(), field_name="execution_id")
        found, other_fams, unowned = _find_exact_key_controls(ex_id)
        if found is not None:
            return found
        # Check per-case bound trusted_repair_dir BEFORE failing on unrelated history families!
        if trusted_repair_dir is not None:
            cand = assert_path_within(trusted_repair_dir, f"executions/{ex_id}/native/COMMAND/CONTROLS.npz")
            if cand.is_file() and not cand.is_symlink():
                return cand.resolve()
        if other_fams or unowned:
            raise PermissionError(
                f"Refusing cross-family or unowned controls for {ex_id!r} (target family={base_family!r}; "
                f"other_families={sorted({f for f, _ in other_fams})}, unowned={len(unowned)})"
            )
        raise FileNotFoundError(f"Execution controls not found for branch_ref={bref!r}")

    if bref.startswith("batch:"):
        spec = bref[len("batch:"):].strip()
        if "/" not in spec:
            raise ValueError(f"branch_ref {bref!r} must have format 'batch:<batch_ref>/<candidate_id>'")
        raw_b, raw_c = spec.split("/", 1)
        batch_id = _validate_strict_token(raw_b, field_name="batch_ref")
        cand_id = _validate_strict_token(raw_c, field_name="candidate_id")
        if trusted_repair_dir is not None:
            cand = assert_path_within(
                trusted_repair_dir,
                f"workbench_batches/{batch_id}/candidates/{cand_id}/CONTROLS.npz",
            )
            if cand.is_file() and not cand.is_symlink():
                return cand.resolve()
        raise FileNotFoundError(f"Batch candidate controls not found for branch_ref={bref!r}")

    bare_tok = _validate_strict_token(bref, field_name="branch_ref")
    found_bare, other_bare, unowned_bare = _find_exact_key_controls(bare_tok)
    if found_bare is not None:
        return found_bare
    if other_bare or unowned_bare:
        raise PermissionError(
            f"Refusing cross-family or unowned controls for {bare_tok!r} (target family={base_family!r}; "
            f"other_families={sorted({f for f, _ in other_bare})}, unowned={len(unowned_bare)})"
        )
    raise FileNotFoundError(f"Controls not found for branch_ref={bref!r}")


def _validate_and_slice_controls_for_scene(
    controls_npz: Path,
    *,
    scene: Scene,
    start_actual_time_s: float,
    start_reference_time_s: float,
    end_reference_time_s: float,
    out_npz: Path,
    enforce_non_accelerated_ref: bool = True,
) -> dict[str, Any]:
    """Slice ``controls_npz`` from aligned ``k0`` to ``end_reference_time_s`` and validate full scene contract."""
    dt = float(scene.dt)
    nu = int(scene.m.nu)
    n_hands = len(scene.b.hands)
    with np.load(controls_npz, allow_pickle=False) as z:
        req = ("wrist_position_world_m", "wrist_quaternion_wxyz", "actuator_target", "actual_time_s", "reference_time_s")
        missing = [k for k in req if k not in z.files]
        if missing:
            raise ValueError(f"Controls {controls_npz.name} missing required arrays: {missing}")
        act_t = np.asarray(z["actual_time_s"], dtype=np.float64).reshape(-1)
        ref_t = np.asarray(z["reference_time_s"], dtype=np.float64).reshape(-1)
        pos = np.asarray(z["wrist_position_world_m"], dtype=np.float32)
        quat = np.asarray(z["wrist_quaternion_wxyz"], dtype=np.float32)
        ctrl = np.asarray(z["actuator_target"], dtype=np.float32)
        ctrl_valid = np.asarray(z["control_valid"]) if "control_valid" in z.files else None

    if ctrl.ndim != 2 or ctrl.shape[1] != nu:
        raise ValueError(f"Controls actuator_target shape {ctrl.shape} != (*, {nu})")
    T_all = int(ctrl.shape[0])
    if pos.shape != (T_all, n_hands, 3) or quat.shape != (T_all, n_hands, 4):
        raise ValueError(f"Controls wrist shapes pos={pos.shape}, quat={quat.shape} invalid for T={T_all}, hands={n_hands}")
    if act_t.shape != (T_all + 1,) or ref_t.shape != (T_all + 1,):
        raise ValueError(f"Controls dual clocks shape actual={act_t.shape}, ref={ref_t.shape} != ({T_all + 1},)")

    k0 = int(np.argmin(np.abs(act_t - float(start_actual_time_s))))
    if abs(float(act_t[k0]) - float(start_actual_time_s)) > _CLOCK_ALIGN_TOL_S or abs(float(ref_t[k0]) - float(start_reference_time_s)) > _CLOCK_ALIGN_TOL_S:
        raise ValueError(
            f"Controls {controls_npz.name} do not align with start clock "
            f"(act={start_actual_time_s:.6f}, ref={start_reference_time_s:.6f}; closest k={k0}: act={act_t[k0]:.6f}, ref={ref_t[k0]:.6f})"
        )
    if float(ref_t[-1]) + _CLOCK_ALIGN_TOL_S < float(end_reference_time_s):
        raise ValueError(
            f"Controls {controls_npz.name} end at ref_t={ref_t[-1]:.6f}s < requested end_reference_time_s={end_reference_time_s:.6f}s"
        )
    k1 = int(np.searchsorted(ref_t[k0:], float(end_reference_time_s) - _CLOCK_ALIGN_TOL_S, side="left")) + k0
    if k1 <= k0 or k1 >= len(ref_t):
        raise ValueError(f"Invalid slice bounds k0={k0}, k1={k1} for end_reference_time_s={end_reference_time_s:.6f}")

    s_act = np.ascontiguousarray(act_t[k0 : k1 + 1], dtype="<f8")
    s_ref = np.ascontiguousarray(ref_t[k0 : k1 + 1], dtype="<f8")
    s_pos = np.ascontiguousarray(pos[k0:k1], dtype="<f4")
    s_quat = np.ascontiguousarray(quat[k0:k1], dtype="<f4")
    s_ctrl = np.ascontiguousarray(ctrl[k0:k1], dtype="<f4")

    for name, arr in (("pos", s_pos), ("quat", s_quat), ("ctrl", s_ctrl), ("actual_time_s", s_act), ("reference_time_s", s_ref)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in sliced {name}")
    d_act = np.diff(s_act)
    d_ref = np.diff(s_ref)
    if np.any(d_act <= 0.0) or not np.allclose(d_act, dt, atol=1e-7, rtol=0.0):
        raise ValueError(f"Controls actual_time_s step violates scene dt={dt:.6f}s (min={float(np.min(d_act)):.6f}, max={float(np.max(d_act)):.6f})")
    if np.any(d_ref < -1e-12):
        raise ValueError("Controls reference_time_s must be non-decreasing")
    if enforce_non_accelerated_ref and np.any(d_ref > d_act + _CLOCK_ALIGN_TOL_S):
        raise ValueError("Controls reference_time_s advances faster than actual_time_s (forged compressed clock)")

    q_norms = np.linalg.norm(s_quat.astype(np.float64), axis=-1)
    if not np.allclose(q_norms, 1.0, atol=2e-7, rtol=0.0):
        raise ValueError("Controls wrist_quaternion_wxyz violates unit quaternion norm (atol=2e-7)")

    cr = np.asarray(scene.m.actuator_ctrlrange, dtype=np.float64)
    cl = np.asarray(scene.m.actuator_ctrllimited, dtype=np.bool_).reshape(-1)
    lim_idx = np.flatnonzero(cl)
    if lim_idx.size > 0:
        c_lim = s_ctrl[:, lim_idx].astype(np.float64)
        if np.any(c_lim < cr[lim_idx, 0][None, :]) or np.any(c_lim > cr[lim_idx, 1][None, :]):
            raise ValueError("Controls actuator_target violates exact model actuator_ctrlrange")

    payload: dict[str, np.ndarray] = {
        "wrist_position_world_m": s_pos,
        "wrist_quaternion_wxyz": s_quat,
        "actuator_target": s_ctrl,
        "actual_time_s": s_act,
        "reference_time_s": s_ref,
    }
    if ctrl_valid is not None:
        cv = np.asarray(ctrl_valid[k0:k1])
        if cv.dtype != np.bool_ or not bool(np.all(cv)):
            raise ValueError("Controls control_valid must be all-True bool")
        payload["control_valid"] = np.ascontiguousarray(cv, dtype="|b1")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    n_steps = int(k1 - k0)
    return {
        "path": str(out_npz.resolve()),
        "sha256": _sha256_file(out_npz),
        "n_control_steps": n_steps,
        "n_state_steps": n_steps + 1,
        "nu": nu,
        "n_hands": n_hands,
        "actual_window_s": [round(float(s_act[0]), 6), round(float(s_act[-1]), 6)],
        "reference_window_s": [round(float(s_ref[0]), 6), round(float(s_ref[-1]), 6)],
    }


def _build_pass1_reference_draft_controls(
    scene: Scene,
    *,
    start_actual_time_s: float,
    start_reference_time_s: float,
    end_reference_time_s: float,
    out_npz: Path,
) -> dict[str, Any]:
    """Build deterministic Pass-1 reference-track draft controls using ``inward_float32_bounds`` (R12 P2-3)."""
    from scipy.spatial.transform import Rotation
    from core.sim.command_plan import inward_float32_bounds

    dt = float(scene.dt)
    ref_dur = float(end_reference_time_s) - float(start_reference_time_s)
    if ref_dur <= 1e-9:
        raise ValueError(f"end_reference_time_s ({end_reference_time_s}) must exceed start_reference_time_s ({start_reference_time_s})")
    n_steps = max(1, int(math.ceil((ref_dur - 1e-9) / dt)))
    act_t = np.ascontiguousarray(
        float(start_actual_time_s) + np.arange(n_steps + 1, dtype=np.float64) * dt,
        dtype="<f8",
    )
    ref_t = np.ascontiguousarray(
        np.minimum(
            float(end_reference_time_s),
            float(start_reference_time_s) + np.arange(n_steps + 1, dtype=np.float64) * dt,
        ),
        dtype="<f8",
    )
    ref_t[0] = float(start_reference_time_s)
    ref_t[-1] = float(end_reference_time_s)

    n_hands = len(scene.b.hands)
    nu = int(scene.m.nu)
    pos = np.zeros((n_steps, n_hands, 3), dtype="<f4")
    quat = np.zeros((n_steps, n_hands, 4), dtype="<f4")
    quat[..., 0] = 1.0
    ctrl = np.zeros((n_steps, nu), dtype="<f4")

    scene_t = np.asarray(scene.t, dtype=np.float64)
    q_cmd = getattr(scene, "q_command", None)
    root_pose = getattr(scene, "root_pose", None)
    aids = np.asarray(scene.b.aids, dtype=np.int64) if hasattr(scene.b, "aids") else np.arange(nu, dtype=np.int64)
    ctrl_lo_raw = np.asarray(scene.m.actuator_ctrlrange[:, 0], dtype=np.float64)
    ctrl_hi_raw = np.asarray(scene.m.actuator_ctrlrange[:, 1], dtype=np.float64)
    ctrl_lo, ctrl_hi = inward_float32_bounds(ctrl_lo_raw, ctrl_hi_raw)
    ctrl_lim = np.asarray(scene.m.actuator_ctrllimited, dtype=bool)

    for k in range(n_steps):
        tq = float(ref_t[k + 1])
        ri = int(np.argmin(np.abs(scene_t - tq))) if scene_t.size > 0 else 0
        if root_pose is not None and ri < len(root_pose):
            for hi in range(n_hands):
                hp = np.asarray(root_pose[ri, hi], dtype=np.float64)
                if hp.shape == (4, 4) and np.all(np.isfinite(hp)):
                    pos[k, hi] = hp[:3, 3].astype(np.float32)
                    q_xyzw = Rotation.from_matrix(hp[:3, :3]).as_quat()
                    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
                    q_n = float(np.linalg.norm(q_wxyz))
                    if q_n > 1e-12:
                        q_wxyz /= q_n
                    quat[k, hi] = q_wxyz.astype(np.float32)
        if q_cmd is not None and ri < len(q_cmd):
            qc = np.asarray(q_cmd[ri], dtype=np.float64).reshape(-1)
            row_c = np.zeros(nu, dtype=np.float64)
            if len(aids) == len(qc):
                row_c[aids] = qc
            elif len(qc) == nu:
                row_c[:] = qc
            row_c = np.where(ctrl_lim, np.clip(row_c, ctrl_lo, ctrl_hi), row_c)
            ctrl[k] = row_c.astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        wrist_position_world_m=pos,
        wrist_quaternion_wxyz=quat,
        actuator_target=ctrl,
        actual_time_s=act_t,
        reference_time_s=ref_t,
    )
    return {
        "path": str(out_npz.resolve()),
        "sha256": _sha256_file(out_npz),
        "n_control_steps": int(n_steps),
        "n_state_steps": int(n_steps + 1),
        "nu": int(nu),
        "n_hands": int(n_hands),
        "actual_window_s": [round(float(act_t[0]), 6), round(float(act_t[-1]), 6)],
        "reference_window_s": [round(float(ref_t[0]), 6), round(float(ref_t[-1]), 6)],
        "source": "pass1_reference_track",
    }


def _replay_from_ancestor(
    *,
    scene: Scene,
    observer_path: str | None,
    clip_path: str,
    config_path: str,
    reference_path: str,
    ancestor_ck: Mapping[str, Any],
    controls_npz: Path | None,
    target_step: int,
    max_replay_steps: int,
    stop_on_failure: bool = False,
    evaluation_contract_path: str | None = None,
    expected_evaluation_contract_sha256: str | None = None,
    expected_evaluation_contract_canonical_sha256: str | None = None,
    evaluation_contract_explicitly_none: bool = False,
) -> dict[str, Any]:
    """Deterministically integrate from ``ancestor_ck`` to ``target_step`` after verifying ``Scene.restore``."""
    anc_step = int(ancestor_ck["native_step"])
    anc_state = np.asarray(ancestor_ck["integration_state"], dtype=np.float64).reshape(-1)
    n_needed = int(target_step) - anc_step
    if n_needed < 0:
        raise ValueError(f"target_step ({target_step}) precedes ancestor checkpoint step ({anc_step})")

    # Always verify byte-exact Scene.restore round-trip even when n_needed == 0 (R12 P1-1)!
    scene.restore(anc_state)
    if not np.array_equal(np.asarray(scene.snapshot(), dtype=np.float64).reshape(-1), anc_state):
        raise RuntimeError(f"Trusted Scene.restore round-trip mismatch on ancestor checkpoint {ancestor_ck.get('checkpoint_id')}")

    if n_needed == 0:
        return {
            "integration_state": anc_state.copy(),
            "native_step": anc_step,
            "actual_time_s": float(ancestor_ck["actual_time_s"]),
            "reference_time_s": float(ancestor_ck["reference_time_s"]),
            "state_sha256": str(ancestor_ck["state_sha256"]),
            "replay_steps_used": 0,
            "stopped_early": False,
            "upstream_qualified": True,
            "upstream_first_failure": None,
        }

    if n_needed > int(max_replay_steps):
        raise RuntimeError(
            f"Materialize replay requires {n_needed} steps (from ancestor step {anc_step} to {target_step}), "
            f"exceeding remaining budget {max_replay_steps}"
        )
    if controls_npz is None or not controls_npz.is_file():
        raise ValueError("Upstream controls NPZ is required when target_step > ancestor_step")

    dt = float(scene.dt)
    nu = int(scene.m.nu)
    n_hands = len(scene.b.hands)
    with np.load(controls_npz, allow_pickle=False) as z:
        act_t = np.asarray(z["actual_time_s"], dtype=np.float64).reshape(-1)
        ref_t = np.asarray(z["reference_time_s"], dtype=np.float64).reshape(-1)
        pos = np.asarray(z["wrist_position_world_m"], dtype=np.float32)
        quat = np.asarray(z["wrist_quaternion_wxyz"], dtype=np.float32)
        ctrl = np.asarray(z["actuator_target"], dtype=np.float32)

    anc_act = float(ancestor_ck["actual_time_s"])
    anc_ref = float(ancestor_ck["reference_time_s"])
    k0 = int(np.argmin(np.abs(act_t - anc_act)))
    if abs(float(act_t[k0]) - anc_act) > _CLOCK_ALIGN_TOL_S or abs(float(ref_t[k0]) - anc_ref) > _CLOCK_ALIGN_TOL_S:
        raise ValueError(
            f"Upstream controls {controls_npz.name} do not align with ancestor checkpoint "
            f"(act={anc_act:.6f}, ref={anc_ref:.6f}; closest k={k0}: act={act_t[k0]:.6f}, ref={ref_t[k0]:.6f})"
        )
    k1 = k0 + n_needed
    if k1 > ctrl.shape[0] or k1 >= act_t.shape[0]:
        raise ValueError(
            f"Upstream controls {controls_npz.name} have only {ctrl.shape[0] - k0} steps after ancestor, "
            f"need {n_needed} to reach step {target_step}"
        )

    s_act = np.ascontiguousarray(act_t[k0 : k1 + 1], dtype="<f8")
    s_ref = np.ascontiguousarray(ref_t[k0 : k1 + 1], dtype="<f8")
    s_pos = np.ascontiguousarray(pos[k0:k1], dtype="<f4")
    s_quat = np.ascontiguousarray(quat[k0:k1], dtype="<f4")
    s_ctrl = np.ascontiguousarray(ctrl[k0:k1], dtype="<f4")

    if s_ctrl.shape != (n_needed, nu) or s_pos.shape != (n_needed, n_hands, 3) or s_quat.shape != (n_needed, n_hands, 4):
        raise ValueError("Upstream controls shape mismatch against scene")
    if not all(np.all(np.isfinite(a)) for a in (s_act, s_ref, s_pos, s_quat, s_ctrl)):
        raise ValueError("Non-finite values in upstream controls")
    if not np.allclose(np.diff(s_act), dt, atol=1e-7, rtol=0.0) or np.any(np.diff(s_ref) < -1e-12):
        raise ValueError("Upstream controls violate scene dt or monotonic reference_time_s")
    if np.any(np.diff(s_ref) > np.diff(s_act) + _CLOCK_ALIGN_TOL_S):
        raise ValueError("Upstream controls reference_time_s advances faster than actual_time_s (forged accelerated clock)")
    if not np.allclose(np.linalg.norm(s_quat.astype(np.float64), axis=-1), 1.0, atol=2e-7, rtol=0.0):
        raise ValueError("Upstream controls violate unit quaternion norm (atol=2e-7)")
    cr = np.asarray(scene.m.actuator_ctrlrange, dtype=np.float64)
    cl = np.asarray(scene.m.actuator_ctrllimited, dtype=np.bool_).reshape(-1)
    lim_idx = np.flatnonzero(cl)
    if lim_idx.size > 0:
        c_lim = s_ctrl[:, lim_idx].astype(np.float64)
        if np.any(c_lim < cr[lim_idx, 0][None, :]) or np.any(c_lim > cr[lim_idx, 1][None, :]):
            raise ValueError("Upstream controls violate model actuator_ctrlrange")

    dense_slice = {
        "wrist_position_world_m": s_pos,
        "wrist_quaternion_wxyz": s_quat,
        "actuator_target": s_ctrl,
        "actual_time_s": s_act,
        "reference_time_s": s_ref,
    }

    stopped_early = False
    upstream_qualified = True
    first_fail: dict[str, Any] | None = None
    if observer_path and Path(observer_path).is_file():
        from .eval_contract import build_research_contract_evaluator

        win_replay = (float(s_ref[0]), float(s_ref[-1]))
        ev, _ev_meta = build_research_contract_evaluator(
            clip_path=clip_path,
            config_path=config_path,
            reference_path=reference_path,
            observer_path=observer_path,
            evaluation_contract_path=evaluation_contract_path,
            expected_evaluation_contract_sha256=expected_evaluation_contract_sha256,
            expected_evaluation_contract_canonical_sha256=expected_evaluation_contract_canonical_sha256,
            evaluation_contract_explicitly_none=bool(evaluation_contract_explicitly_none),
            start_state=anc_state,
            start_step=anc_step,
            window_s=win_replay,
        )
        res = ev(dense_slice, window_s=win_replay, scene=scene, stop_on_failure=bool(stop_on_failure), use_prefix_cache=False)
        states = res.get("state_integration")
        if not isinstance(states, np.ndarray) or states.ndim != 2 or len(states) == 0:
            raise RuntimeError("Upstream replay produced no state_integration array")
        n_exec_steps = max(0, len(states) - 1)
        stopped_early = bool(n_exec_steps < n_needed)
        upstream_qualified = bool(res.get("qualified", False)) and not stopped_early
        first_fail = res.get("first_failure") if isinstance(res.get("first_failure"), Mapping) else None
        reached_state = np.ascontiguousarray(states[-1], dtype="<f8")
        reached_step = anc_step + n_exec_steps
        reached_act = float(s_act[n_exec_steps])
        reached_ref = float(s_ref[n_exec_steps])
    else:
        from workbench.native_eval import _default_simulate_dense

        sink: dict[str, Any] = {}
        rows = _default_simulate_dense(
            scene=scene,
            dense=dense_slice,
            start_step=anc_step,
            start_state=anc_state,
            state_sink=sink,
            use_prefix_cache=False,
        )
        states = sink.get("state_integration")
        n_exec_steps = max(0, len(rows) - 1)
        stopped_early = bool(n_exec_steps < n_needed)
        upstream_qualified = not stopped_early
        reached_state = np.ascontiguousarray(states[-1], dtype="<f8")
        reached_step = anc_step + n_exec_steps
        reached_act = float(s_act[n_exec_steps])
        reached_ref = float(s_ref[n_exec_steps])

    return {
        "integration_state": reached_state,
        "native_step": int(reached_step),
        "actual_time_s": float(reached_act),
        "reference_time_s": float(reached_ref),
        "state_sha256": bimanual_state_hash(reached_state),
        "replay_steps_used": int(n_exec_steps),
        "stopped_early": bool(stopped_early),
        "upstream_qualified": bool(upstream_qualified),
        "upstream_first_failure": dict(first_fail) if isinstance(first_fail, Mapping) else None,
    }


def _select_branch_compatible_checkpoints(
    ckpts: list[dict[str, Any]],
    *,
    branch_ref: str,
) -> list[dict[str, Any]]:
    """Restrict automatic ancestor selection to checkpoints compatible with ``branch_ref`` (R12 P1-1)."""
    bref = str(branch_ref or "base").strip()
    if not bref or bref == "base":
        return [ck for ck in ckpts if ck.get("is_base_start")]
    if bref.startswith("execution:"):
        ex_id = _validate_strict_token(bref[len("execution:"):].strip(), field_name="execution_id")
        return [ck for ck in ckpts if ck.get("is_base_start") or ck.get("execution_id") == ex_id]
    if bref.startswith("batch:"):
        spec = bref[len("batch:"):].strip()
        if "/" in spec:
            raw_b, raw_c = spec.split("/", 1)
            b_tok = _validate_strict_token(raw_b, field_name="batch_ref")
            c_tok = _validate_strict_token(raw_c, field_name="candidate_id")
            return [
                ck for ck in ckpts
                if ck.get("is_base_start") or (ck.get("batch_ref") == b_tok and ck.get("candidate_id") == c_tok)
            ]
    return [ck for ck in ckpts if ck.get("is_base_start")]


def _resolve_target_step_from_ref_time(
    start_reference_time_s: float,
    *,
    ancestor_ck: Mapping[str, Any],
    replay_ctrl_npz: Path | None,
    dt: float,
) -> int:
    """Resolve ``start_reference_time_s`` via exact dual-clock table before falling back to equal-rate ``dt`` (R12 P1-6)."""
    target_ref = float(start_reference_time_s)
    anc_step = int(ancestor_ck["native_step"])
    anc_act = float(ancestor_ck["actual_time_s"])
    anc_ref = float(ancestor_ck["reference_time_s"])
    if abs(target_ref - anc_ref) <= _CLOCK_ALIGN_TOL_S:
        return anc_step
    if replay_ctrl_npz is not None and replay_ctrl_npz.is_file():
        with np.load(replay_ctrl_npz, allow_pickle=False) as z:
            act_t = np.asarray(z["actual_time_s"], dtype=np.float64).reshape(-1)
            ref_t = np.asarray(z["reference_time_s"], dtype=np.float64).reshape(-1)
        k0 = int(np.argmin(np.abs(act_t - anc_act)))
        if abs(float(act_t[k0]) - anc_act) <= _CLOCK_ALIGN_TOL_S and abs(float(ref_t[k0]) - anc_ref) <= _CLOCK_ALIGN_TOL_S:
            tail_ref = ref_t[k0:]
            if tail_ref.size > 0 and float(tail_ref[-1]) + _CLOCK_ALIGN_TOL_S >= target_ref:
                rel_k = int(np.searchsorted(tail_ref, target_ref - _CLOCK_ALIGN_TOL_S, side="left"))
                return anc_step + rel_k
    return anc_step + max(0, int(round((target_ref - anc_ref) / dt)))


def materialize_dev_case(
    *,
    lab_root: str | Path,
    base_case_id: str,
    end_reference_time_s: float,
    branch_ref: str = "base",
    start_step: int | None = None,
    start_reference_time_s: float | None = None,
    checkpoint_id: str | None = None,
    upstream_controls_rel: str | None = None,
    draft_controls_rel: str | None = None,
    research_desk_dir: str | Path | None = None,
    research_scratch_dir: str | Path | None = None,
    public_out_root: str | Path | None = None,
    trusted_repair_dir: str | Path | None = None,
    max_replay_steps: int = 20000,
    stop_on_upstream_failure: bool = False,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Create a verified, read-only dynamic dev case from an authorized ancestor checkpoint.

    Registers the new dev case in ``private/PREFLIGHT_BINDING.json["dev_cases"]`` only.
    Never modifies ``sealed_cases``, ``sealed_pair_plan``, or any existing case.
    """
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    root = Path(lab_root).resolve()
    bind_p = root / "private" / "PREFLIGHT_BINDING.json"
    if not bind_p.is_file():
        raise FileNotFoundError(f"Missing PREFLIGHT_BINDING.json under {root}")
    bind_doc = json.loads(bind_p.read_text(encoding="utf-8"))
    dev_cases = bind_doc.get("dev_cases") if isinstance(bind_doc.get("dev_cases"), Mapping) else {}
    sealed_cases = bind_doc.get("sealed_cases") if isinstance(bind_doc.get("sealed_cases"), Mapping) else {}
    if str(base_case_id) not in dev_cases:
        raise PermissionError(
            f"base_case_id {base_case_id!r} is not an authorized dev case; allowed={sorted(dev_cases.keys())}"
        )

    pub_base_root = (
        Path(public_out_root).resolve()
        if public_out_root is not None
        else (root / "public" / "history" / "dynamic_cases").resolve()
    )
    # Pre-validate explicit case_id BEFORE running any MuJoCo replay (R12 P0-3 & P1-5)!
    explicit_cid: str | None = None
    if case_id is not None:
        explicit_cid = _validate_strict_token(case_id, field_name="case_id", max_len=64)
        if (
            explicit_cid in sealed_cases
            or explicit_cid in dev_cases
            or (root / "private" / "cases" / explicit_cid).exists()
            or (pub_base_root / explicit_cid).exists()
        ):
            raise PermissionError(f"Dynamic dev case_id {explicit_cid!r} already exists or collides with a protected case")

    base_handle = dict(dev_cases[str(base_case_id)])
    base_pub_meta = json.loads(Path(base_handle["public_case_json"]).read_text(encoding="utf-8"))
    scene = Scene(base_handle["clip_path"], base_handle["config_path"], base_handle["reference_path"])
    dt = float(scene.dt)

    rep_dir: Path | None = None
    if trusted_repair_dir:
        rep_dir = Path(trusted_repair_dir).resolve()
    elif base_handle.get("trusted_repair_dir"):
        rep_dir = Path(str(base_handle["trusted_repair_dir"])).resolve()
    elif bind_doc.get("trusted_dev_repair_dir"):
        # Legacy single-video binding fallback ONLY when all dev cases share one (family, sequence/clip) identity
        dev_vkeys = {
            (
                str(h.get("source_video_family_id") or ""),
                str(h.get("source_sequence_key") or h.get("clip_path") or ""),
            )
            for h in dev_cases.values()
            if isinstance(h, Mapping)
        }
        if len(dev_vkeys) <= 1:
            rep_dir = Path(str(bind_doc["trusted_dev_repair_dir"])).resolve()

    def _resolve_worker_rel_npz(rel_str: str | None) -> Path | None:
        if not rel_str:
            return None
        s = str(rel_str).strip().lstrip("/")
        if s.startswith("desk/") and research_desk_dir is not None:
            p = assert_path_within(Path(research_desk_dir).resolve(), s[len("desk/"):])
        elif s.startswith("scratch/") and research_scratch_dir is not None:
            p = assert_path_within(Path(research_scratch_dir).resolve(), s[len("scratch/"):])
        else:
            raise PermissionError(
                f"Worker-provided controls path {rel_str!r} must reside under desk/ or scratch/"
            )
        if p.is_symlink() or not p.is_file() or p.suffix.lower() != ".npz":
            raise FileNotFoundError(f"Controls NPZ not found: {rel_str}")
        return p.resolve()

    upstream_ctrl_override = _resolve_worker_rel_npz(upstream_controls_rel)
    draft_ctrl_override = _resolve_worker_rel_npz(draft_controls_rel)

    extra_hist_list: list[Path] = []
    cand_hist_parent = pub_base_root.parent.resolve()
    if cand_hist_parent.is_dir():
        try:
            cand_hist_parent.relative_to(root)
            is_inside_root = True
        except ValueError:
            is_inside_root = False
        priv_root_res = (root / "private").resolve()
        pub_root_res = (root / "public").resolve()
        pub_cases_res = (root / "public" / "cases").resolve()
        if (
            is_inside_root
            and cand_hist_parent != root
            and cand_hist_parent != pub_root_res
            and priv_root_res not in (cand_hist_parent, *cand_hist_parent.parents)
            and pub_cases_res not in (cand_hist_parent, *cand_hist_parent.parents)
            and cand_hist_parent not in priv_root_res.parents
            and cand_hist_parent not in pub_cases_res.parents
        ):
            extra_hist_list.append(cand_hist_parent)
    extra_hist = tuple(extra_hist_list)
    ckpts = _find_trusted_checkpoints(root, base_pub_meta, scene=scene, extra_history_roots=extra_hist)
    if not ckpts:
        raise RuntimeError(f"No verified ancestor checkpoints found for dev case {base_case_id!r}")

    selected_ck: dict[str, Any] | None = None
    if checkpoint_id:
        want_ck = _validate_strict_token(checkpoint_id, field_name="checkpoint_id")
        for ck in ckpts:
            if ck["checkpoint_id"] == want_ck or ck["state_sha256"].startswith(want_ck):
                selected_ck = ck
                break
        if selected_ck is None:
            raise FileNotFoundError(f"Verified checkpoint {checkpoint_id!r} not found")
    elif str(branch_ref).startswith("checkpoint:"):
        want_ck = _validate_strict_token(str(branch_ref)[len("checkpoint:"):].strip(), field_name="checkpoint_id")
        for ck in ckpts:
            if ck["checkpoint_id"] == want_ck or ck["state_sha256"].startswith(want_ck):
                selected_ck = ck
                break
        if selected_ck is None:
            raise FileNotFoundError(f"Verified checkpoint {want_ck!r} not found")

    branch_ctrl_npz = _resolve_branch_controls_npz(
        root, base_pub_meta, rep_dir, branch_ref, extra_history_roots=extra_hist
    )
    replay_ctrl_npz = upstream_ctrl_override or branch_ctrl_npz

    # Select branch-compatible ancestor checkpoint BEFORE resolving target_step
    if selected_ck is None:
        if upstream_ctrl_override is not None:
            # Must align strictly with upstream_ctrl_override's start clock; NEVER fall back to post-divergence checkpoints!
            with np.load(upstream_ctrl_override, allow_pickle=False) as uz:
                u_act0 = float(np.asarray(uz["actual_time_s"], dtype=np.float64).reshape(-1)[0])
                u_ref0 = float(np.asarray(uz["reference_time_s"], dtype=np.float64).reshape(-1)[0])
            compat = _select_branch_compatible_checkpoints(ckpts, branch_ref=branch_ref)
            aligned = [
                ck for ck in (compat or ckpts)
                if abs(float(ck["actual_time_s"]) - u_act0) <= _CLOCK_ALIGN_TOL_S
                and abs(float(ck["reference_time_s"]) - u_ref0) <= _CLOCK_ALIGN_TOL_S
            ]
            if not aligned:
                raise ValueError(
                    f"upstream_controls_rel start clock (act={u_act0:.6f}, ref={u_ref0:.6f}) "
                    f"does not match any verified ancestor checkpoint (refusing to stitch post-divergence state)"
                )
            selected_ck = aligned[0]
        else:
            compat = _select_branch_compatible_checkpoints(ckpts, branch_ref=branch_ref)
            if not compat:
                raise ValueError(f"No verified ancestor checkpoint compatible with branch_ref={branch_ref!r}")
            if start_step is not None:
                eligible = [ck for ck in compat if int(ck["native_step"]) <= int(start_step)]
            elif start_reference_time_s is not None:
                eligible = [ck for ck in compat if float(ck["reference_time_s"]) <= float(start_reference_time_s) + _CLOCK_ALIGN_TOL_S]
            else:
                eligible = [compat[0]]
            if not eligible:
                raise ValueError(f"Requested start precedes all verified checkpoints compatible with branch_ref={branch_ref!r}")
            selected_ck = eligible[-1]

    if start_step is not None:
        target_step = int(start_step)
    elif start_reference_time_s is not None:
        target_step = _resolve_target_step_from_ref_time(
            float(start_reference_time_s),
            ancestor_ck=selected_ck,
            replay_ctrl_npz=replay_ctrl_npz,
            dt=dt,
        )
    else:
        target_step = int(selected_ck["native_step"])

    if target_step < int(selected_ck["native_step"]):
        raise ValueError(
            f"Requested start_step={target_step} precedes selected checkpoint {selected_ck['checkpoint_id']} "
            f"(step={selected_ck['native_step']})"
        )
    if upstream_ctrl_override is not None:
        with np.load(upstream_ctrl_override, allow_pickle=False) as uz_chk:
            u_act0_chk = float(np.asarray(uz_chk["actual_time_s"], dtype=np.float64).reshape(-1)[0])
            u_ref0_chk = float(np.asarray(uz_chk["reference_time_s"], dtype=np.float64).reshape(-1)[0])
        if (
            abs(u_act0_chk - float(selected_ck["actual_time_s"])) > _CLOCK_ALIGN_TOL_S
            or abs(u_ref0_chk - float(selected_ck["reference_time_s"])) > _CLOCK_ALIGN_TOL_S
        ):
            raise ValueError(
                f"upstream_controls_rel starts at (act={u_act0_chk:.6f}, ref={u_ref0_chk:.6f}), "
                f"which does not match selected checkpoint {selected_ck['checkpoint_id']} "
                f"(act={selected_ck['actual_time_s']:.6f}, ref={selected_ck['reference_time_s']:.6f}); "
                f"refusing to silently truncate pre-checkpoint edits"
            )
    if upstream_ctrl_override is not None and target_step == int(selected_ck["native_step"]):
        raise ValueError(
            f"upstream_controls_rel was provided, but target_step ({target_step}) == ancestor step "
            f"({selected_ck['native_step']}); advance start_step past the ancestor or pass draft_controls_rel instead"
        )
    if target_step > int(selected_ck["native_step"]) and replay_ctrl_npz is None:
        raise ValueError(
            f"Advancing from ancestor step {selected_ck['native_step']} to {target_step} requires "
            f"branch controls or upstream_controls_rel"
        )

    end_ref = float(end_reference_time_s)
    if not math.isfinite(end_ref):
        raise ValueError(f"end_reference_time_s must be finite, got {end_reference_time_s!r}")
    if start_reference_time_s is not None and end_ref <= float(start_reference_time_s) + _CLOCK_ALIGN_TOL_S:
        raise ValueError(f"end_reference_time_s ({end_ref}) must exceed start_reference_time_s ({start_reference_time_s})")
    if target_step == int(selected_ck["native_step"]) and end_ref <= float(selected_ck["reference_time_s"]) + _CLOCK_ALIGN_TOL_S:
        raise ValueError(
            f"end_reference_time_s ({end_ref:.6f}) must exceed checkpoint reference_time_s ({selected_ck['reference_time_s']:.6f})"
        )

    reached = _replay_from_ancestor(
        scene=scene,
        observer_path=base_handle.get("observer_path"),
        clip_path=base_handle["clip_path"],
        config_path=base_handle["config_path"],
        reference_path=base_handle["reference_path"],
        ancestor_ck=selected_ck,
        controls_npz=replay_ctrl_npz,
        target_step=target_step,
        max_replay_steps=int(max_replay_steps),
        stop_on_failure=bool(stop_on_upstream_failure),
        evaluation_contract_path=base_handle.get("evaluation_contract_path"),
        expected_evaluation_contract_sha256=base_handle.get("evaluation_contract_sha256"),
        expected_evaluation_contract_canonical_sha256=base_handle.get("evaluation_contract_canonical_sha256"),
        evaluation_contract_explicitly_none=(
            str(base_handle.get("evaluation_contract_status") or "").strip().lower() == "explicitly_none"
        ),
    )

    def _cpu_elapsed() -> float:
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        return round(max(0.0, (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)), 4)

    if reached["stopped_early"] or (stop_on_upstream_failure and not reached["upstream_qualified"]):
        return {
            "ok": False,
            "stopped_early": bool(reached["stopped_early"]),
            "upstream_qualified": bool(reached["upstream_qualified"]),
            "requested_start_step": int(target_step),
            "actual_reached_step": int(reached["native_step"]),
            "actual_reached_reference_time_s": round(float(reached["reference_time_s"]), 6),
            "ancestor_checkpoint_id": selected_ck["checkpoint_id"],
            "replay_steps_used": int(reached["replay_steps_used"]),
            "cpu_s": _cpu_elapsed(),
            "upstream_first_failure": reached["upstream_first_failure"],
            "case_id": None,
            "reason": (
                f"Upstream replay did not cleanly reach step {target_step} "
                f"(reached={reached['native_step']}, qualified={reached['upstream_qualified']}, "
                f"stopped_early={reached['stopped_early']})"
            ),
        }

    if end_ref <= float(reached["reference_time_s"]) + _CLOCK_ALIGN_TOL_S:
        return {
            "ok": False,
            "stopped_early": False,
            "upstream_qualified": bool(reached["upstream_qualified"]),
            "replay_steps_used": int(reached["replay_steps_used"]),
            "cpu_s": _cpu_elapsed(),
            "case_id": None,
            "error": (
                f"end_reference_time_s ({end_ref:.6f}) must exceed materialized "
                f"start_reference_time_s ({reached['reference_time_s']:.6f})"
            ),
        }

    slug_seed = hashlib.sha256(
        json.dumps(
            {
                "base": base_case_id,
                "branch": branch_ref,
                "start_step": reached["native_step"],
                "start_sha": reached["state_sha256"],
                "end_ref": round(end_ref, 6),
                "up": str(upstream_controls_rel or ""),
                "draft": str(draft_controls_rel or ""),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:10]
    new_cid = explicit_cid if explicit_cid is not None else f"dyn_{_safe_slug(base_case_id, 16)}_s{reached['native_step']}_{slug_seed}"
    if (
        new_cid in sealed_cases
        or new_cid in dev_cases
        or (root / "private" / "cases" / new_cid).exists()
        or (pub_base_root / new_cid).exists()
    ):
        return {
            "ok": False,
            "stopped_early": False,
            "replay_steps_used": int(reached["replay_steps_used"]),
            "cpu_s": _cpu_elapsed(),
            "case_id": None,
            "error": f"Dynamic dev case_id {new_cid!r} already exists or collides with a protected case",
        }

    pub_dir = assert_path_within(pub_base_root, new_cid)
    priv_dir = assert_path_within(root / "private" / "cases", new_cid)
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup_partial_case() -> None:
        shutil.rmtree(pub_dir, ignore_errors=True)
        shutil.rmtree(priv_dir, ignore_errors=True)

    committed_case = False
    try:
        start_state_npz = pub_dir / "START_STATE.npz"
        np.savez(
            start_state_npz,
            integration_state=np.ascontiguousarray(reached["integration_state"], dtype="<f8"),
            native_step=np.int64(reached["native_step"]),
            actual_time_s=np.float64(reached["actual_time_s"]),
            reference_time_s=np.float64(reached["reference_time_s"]),
        )

        # Slice draft controls cleanly from aligned k0; explicit draft_controls_rel errors MUST NOT be swallowed (R12 P1-2)!
        draft_info: dict[str, Any] | None = None
        if draft_ctrl_override is not None:
            try:
                draft_info = _validate_and_slice_controls_for_scene(
                    draft_ctrl_override,
                    scene=scene,
                    start_actual_time_s=float(reached["actual_time_s"]),
                    start_reference_time_s=float(reached["reference_time_s"]),
                    end_reference_time_s=end_ref,
                    out_npz=pub_dir / "DRAFT_CONTROLS.npz",
                    enforce_non_accelerated_ref=True,
                )
                draft_info["source"] = str(draft_controls_rel)
            except Exception as exc:
                _cleanup_partial_case()
                return {
                    "ok": False,
                    "stopped_early": False,
                    "replay_steps_used": int(reached["replay_steps_used"]),
                    "cpu_s": _cpu_elapsed(),
                    "case_id": None,
                    "error": f"Invalid draft_controls_rel {draft_controls_rel!r}: {exc}",
                }
        else:
            for src_cand, src_lbl in (
                (upstream_ctrl_override, str(upstream_controls_rel or "")),
                (branch_ctrl_npz, str(branch_ref)),
            ):
                if src_cand is not None and src_cand.is_file():
                    try:
                        draft_info = _validate_and_slice_controls_for_scene(
                            src_cand,
                            scene=scene,
                            start_actual_time_s=float(reached["actual_time_s"]),
                            start_reference_time_s=float(reached["reference_time_s"]),
                            end_reference_time_s=end_ref,
                            out_npz=pub_dir / "DRAFT_CONTROLS.npz",
                            enforce_non_accelerated_ref=True,
                        )
                        draft_info["source"] = src_lbl
                        break
                    except ValueError:
                        draft_info = None
        if draft_info is None:
            draft_info = _build_pass1_reference_draft_controls(
                scene,
                start_actual_time_s=float(reached["actual_time_s"]),
                start_reference_time_s=float(reached["reference_time_s"]),
                end_reference_time_s=end_ref,
                out_npz=pub_dir / "DRAFT_CONTROLS.npz",
            )

        with np.load(pub_dir / "DRAFT_CONTROLS.npz", allow_pickle=False) as dz:
            exp_act_t = np.ascontiguousarray(dz["actual_time_s"], dtype="<f8")
            exp_ref_t = np.ascontiguousarray(dz["reference_time_s"], dtype="<f8")
        expected_clocks_npz = priv_dir / "EXPECTED_CLOCKS.npz"
        np.savez(
            expected_clocks_npz,
            actual_time_s=exp_act_t,
            reference_time_s=exp_ref_t,
            actuator_ctrlrange=np.ascontiguousarray(scene.m.actuator_ctrlrange, dtype="<f8"),
            actuator_ctrllimited=np.ascontiguousarray(scene.m.actuator_ctrllimited, dtype=np.bool_),
        )
        expected_clocks_sha = _sha256_file(expected_clocks_npz)

        draft_series_dir = pub_dir / "draft_series"
        draft_series_dir.mkdir(parents=True, exist_ok=True)
        public_meta = {
            "schema": "trajectory.research_case_public.v1",
            "case_id": new_cid,
            "role": "dev",
            "dynamic_materialized": True,
            "base_case_id": str(base_case_id),
            "branch_ref": str(branch_ref),
            "ancestor_checkpoint_id": selected_ck["checkpoint_id"],
            "ancestor_native_step": int(selected_ck["native_step"]),
            "replay_steps_used": int(reached["replay_steps_used"]),
            "upstream_qualified": bool(reached["upstream_qualified"]),
            "upstream_first_failure": reached["upstream_first_failure"],
            "native_step": int(reached["native_step"]),
            "actual_window_s": draft_info["actual_window_s"],
            "reference_window_s": draft_info["reference_window_s"],
            "n_control_steps": int(draft_info["n_control_steps"]),
            "n_state_steps": int(draft_info["n_state_steps"]),
            "nu": int(draft_info["nu"]),
            "n_hands": int(draft_info["n_hands"]),
            "start_state_sha256": str(reached["state_sha256"]),
            "start_state_npz": str(start_state_npz.resolve()),
            "draft_controls_npz": draft_info["path"],
            "draft_controls_source": draft_info.get("source"),
            "draft_series_dir": str(draft_series_dir.resolve()),
            "has_dev_reference_solution": False,
            "dev_reference_controls_npz": None,
            "source_video_family_id": str(base_pub_meta.get("source_video_family_id") or "family_0"),
            "source_dataset": base_handle.get("source_dataset") or base_pub_meta.get("source_dataset"),
            "source_sequence_id": base_handle.get("source_sequence_id") or base_pub_meta.get("source_sequence_id"),
            "source_sequence_key": base_handle.get("source_sequence_key") or base_pub_meta.get("source_sequence_key"),
            "source_annotation_sha256": (
                base_handle.get("source_annotation_sha256") or base_pub_meta.get("source_annotation_sha256")
            ),
            "expected_clocks_sha256": expected_clocks_sha,
            "evaluation_contract_status": (
                base_handle.get("evaluation_contract_status") or base_pub_meta.get("evaluation_contract_status")
            ),
            "evaluation_contract_sha256": (
                base_handle.get("evaluation_contract_sha256") or base_pub_meta.get("evaluation_contract_sha256")
            ),
            "evaluation_contract_canonical_sha256": (
                base_handle.get("evaluation_contract_canonical_sha256")
                or base_pub_meta.get("evaluation_contract_canonical_sha256")
            ),
            "evaluation_contract_physical_limit_count": int(
                base_handle.get("evaluation_contract_physical_limit_count")
                if base_handle.get("evaluation_contract_physical_limit_count") is not None
                else (base_pub_meta.get("evaluation_contract_physical_limit_count") or 0)
            ),
        }
        _write_json_atomic(pub_dir / "CASE_PUBLIC.json", public_meta)
        public_case_sha = _sha256_file(pub_dir / "CASE_PUBLIC.json")

        # Stage self-contained EVALUATION_CONTRACT.json inside the dynamic case's own private dir (R2-P0-2)
        dyn_ev_contract_path: str | None = None
        base_ev_raw = base_handle.get("evaluation_contract_path")
        if base_ev_raw:
            from .eval_contract import verify_evaluation_contract_file

            ev_verified = verify_evaluation_contract_file(
                str(base_ev_raw),
                expected_sha256=base_handle.get("evaluation_contract_sha256"),
                expected_canonical_sha256=base_handle.get("evaluation_contract_canonical_sha256"),
            )
            dst_ev_p = priv_dir / "EVALUATION_CONTRACT.json"
            tmp_ev_p = priv_dir / f".EVALUATION_CONTRACT.json.{os.getpid()}.tmp"
            tmp_ev_p.write_bytes(Path(ev_verified["path"]).read_bytes())
            os.replace(tmp_ev_p, dst_ev_p)
            dyn_ev_contract_path = str(dst_ev_p.resolve())

        private_meta = {
            "schema": "trajectory.research_case_private.v1",
            "case_id": new_cid,
            "role": "dev",
            "dynamic_materialized": True,
            "base_case_id": str(base_case_id),
            "branch_ref": str(branch_ref),
            "clip_path": base_handle["clip_path"],
            "config_path": base_handle["config_path"],
            "reference_path": base_handle["reference_path"],
            "observer_path": base_handle.get("observer_path"),
            "evaluation_contract_path": dyn_ev_contract_path,
            "evaluation_contract_sha256": base_handle.get("evaluation_contract_sha256"),
            "evaluation_contract_canonical_sha256": base_handle.get("evaluation_contract_canonical_sha256"),
            "evaluation_contract_status": base_handle.get("evaluation_contract_status"),
            "evaluation_contract_physical_limit_count": int(
                base_handle.get("evaluation_contract_physical_limit_count")
                if base_handle.get("evaluation_contract_physical_limit_count") is not None
                else (base_pub_meta.get("evaluation_contract_physical_limit_count") or 0)
            ),
            "source_video_family_id": str(base_pub_meta.get("source_video_family_id") or "family_0"),
            "source_dataset": base_handle.get("source_dataset") or base_pub_meta.get("source_dataset"),
            "source_sequence_id": base_handle.get("source_sequence_id") or base_pub_meta.get("source_sequence_id"),
            "source_sequence_key": base_handle.get("source_sequence_key") or base_pub_meta.get("source_sequence_key"),
            "source_annotation_sha256": (
                base_handle.get("source_annotation_sha256") or base_pub_meta.get("source_annotation_sha256")
            ),
            "checkpoint": {
                "native_step": int(reached["native_step"]),
                "actual_time_s": float(reached["actual_time_s"]),
                "reference_time_s": float(reached["reference_time_s"]),
                "state_sha256": str(reached["state_sha256"]),
                "ancestor_checkpoint_id": selected_ck["checkpoint_id"],
                "replay_steps_used": int(reached["replay_steps_used"]),
                "upstream_qualified": bool(reached["upstream_qualified"]),
                "upstream_first_failure": reached["upstream_first_failure"],
            },
            "public_case_dir": str(pub_dir.resolve()),
            "public_case_sha256": public_case_sha,
            "expected_clocks_npz": str(expected_clocks_npz.resolve()),
            "expected_clocks_sha256": expected_clocks_sha,
            "draft_controls": draft_info,
            "positive_controls": None,
            "draft_vs_positive_identical": False,
        }
        _write_json_atomic(priv_dir / "CASE_PRIVATE.json", private_meta)

        new_dev_cases = dict(dev_cases)
        new_dev_cases[new_cid] = {
            "public_case_json": str((pub_dir / "CASE_PUBLIC.json").resolve()),
            "public_case_sha256": public_case_sha,
            "clip_path": base_handle["clip_path"],
            "config_path": base_handle["config_path"],
            "reference_path": base_handle["reference_path"],
            "observer_path": base_handle.get("observer_path"),
            "evaluation_contract_path": dyn_ev_contract_path,
            "evaluation_contract_sha256": base_handle.get("evaluation_contract_sha256"),
            "evaluation_contract_canonical_sha256": base_handle.get("evaluation_contract_canonical_sha256"),
            "evaluation_contract_status": base_handle.get("evaluation_contract_status"),
            "evaluation_contract_physical_limit_count": int(
                base_handle.get("evaluation_contract_physical_limit_count")
                if base_handle.get("evaluation_contract_physical_limit_count") is not None
                else (base_pub_meta.get("evaluation_contract_physical_limit_count") or 0)
            ),
            "source_video_family_id": str(base_pub_meta.get("source_video_family_id") or "family_0"),
            "source_dataset": base_handle.get("source_dataset") or base_pub_meta.get("source_dataset"),
            "source_sequence_id": base_handle.get("source_sequence_id") or base_pub_meta.get("source_sequence_id"),
            "source_sequence_key": base_handle.get("source_sequence_key") or base_pub_meta.get("source_sequence_key"),
            "source_annotation_sha256": (
                base_handle.get("source_annotation_sha256") or base_pub_meta.get("source_annotation_sha256")
            ),
            **({"trusted_repair_dir": str(rep_dir)} if rep_dir is not None else {}),
        }
        updated_bind = dict(bind_doc)
        updated_bind["dev_cases"] = new_dev_cases
        _write_json_atomic(bind_p, updated_bind)
        committed_case = True
    finally:
        if not committed_case:
            _cleanup_partial_case()

    return {
        "ok": True,
        "stopped_early": False,
        "upstream_qualified": bool(reached["upstream_qualified"]),
        "case_id": new_cid,
        "base_case_id": str(base_case_id),
        "branch_ref": str(branch_ref),
        "ancestor_checkpoint_id": selected_ck["checkpoint_id"],
        "ancestor_native_step": int(selected_ck["native_step"]),
        "native_step": int(reached["native_step"]),
        "actual_window_s": draft_info["actual_window_s"],
        "reference_window_s": draft_info["reference_window_s"],
        "n_control_steps": int(draft_info["n_control_steps"]),
        "start_state_sha256": str(reached["state_sha256"]),
        "replay_steps_used": int(reached["replay_steps_used"]),
        "cpu_s": _cpu_elapsed(),
        "draft_controls_source": draft_info.get("source"),
        "upstream_first_failure": reached["upstream_first_failure"],
        "public_case_json": str((pub_dir / "CASE_PUBLIC.json").resolve()),
    }


__all__ = ["materialize_dev_case"]
