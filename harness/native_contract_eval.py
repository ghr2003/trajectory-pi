"""Picklable native MuJoCo contract evaluator and scene factory for Workbench eval_native."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_CHECKPOINT_INTERVAL_S = 1.0  # Rule-based 1.0 s checkpoint cadence for commit(checkpoint_id=...)


class SceneFactory:
    """Picklable Pass-1 ``core.sim.bimanual.Scene`` factory safe for ProcessPoolExecutor workers."""

    def __init__(self, clip_path: str | Path, config_path: str | Path, reference_path: str | Path) -> None:
        self.clip_path = str(Path(clip_path).resolve())
        self.config_path = str(Path(config_path).resolve())
        self.reference_path = str(Path(reference_path).resolve())
        sig: list[tuple[str, int, int]] = []
        for raw in (self.clip_path, self.config_path, self.reference_path):
            p = Path(raw)
            try:
                st = p.stat()
                sig.append((raw, int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                sig.append((raw, 0, 0))
        self.cache_key: tuple[tuple[str, int, int], ...] = tuple(sig)

    def __call__(self) -> Any:
        import core  # noqa: F401
        from core.sim.bimanual import Scene

        return Scene(self.clip_path, self.config_path, self.reference_path)


def _format_checkpoint_id(step_index: int, ref_time_s: float) -> str:
    tag = hashlib.sha256(f"{int(step_index)}:{float(ref_time_s):.9f}".encode("utf-8")).hexdigest()[:8]
    return f"ckpt_{int(step_index)}_{tag}"


def _build_checkpoints(
    trace_rows: Sequence[Mapping[str, Any]],
    qualified_prefix: np.ndarray,
    interval_s: float,
) -> tuple[list[dict[str, Any]], str | None]:
    if len(trace_rows) <= 1 or not np.any(qualified_prefix):
        return [], None
    qual_indices = np.flatnonzero(qualified_prefix)
    last_qual_idx = int(qual_indices[-1])
    if last_qual_idx < 1:
        return [], None

    step_indices: list[int] = []
    last_ckpt_ref = float(trace_rows[0]["reference_time_s"])
    cadence = max(0.0, float(interval_s))
    for k in range(1, last_qual_idx + 1):
        if not bool(qualified_prefix[k]):
            break
        rt = float(trace_rows[k]["reference_time_s"])
        if cadence <= 0.0 or (rt - last_ckpt_ref) >= cadence - 1e-9 or k == last_qual_idx:
            step_indices.append(k)
            last_ckpt_ref = rt

    checkpoints: list[dict[str, Any]] = []
    for k in step_indices:
        row = trace_rows[k]
        obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else {}
        rt = float(row["reference_time_s"])
        checkpoints.append({
            "checkpoint_id": _format_checkpoint_id(k, rt),
            "step_index": int(k),
            "native_step": int(row.get("native_step", k)),
            "reference_time_s": round(rt, 6),
            "actual_time_s": round(float(obs.get("time_s", 0.0)), 6),
            "qualified": bool(qualified_prefix[k]),
        })
    best_id = checkpoints[-1]["checkpoint_id"] if checkpoints else None
    return checkpoints, best_id


def _extract_first_failure(
    *,
    qualified: bool,
    summary: Mapping[str, Any],
    arrays: Mapping[str, Any],
    spec: Mapping[str, Any],
    trace_rows: Sequence[Mapping[str, Any]],
    first_dev_step: int | None,
    first_dev_ref_s: float | None,
) -> dict[str, Any]:
    if qualified:
        return {"status": "none"}

    T = len(trace_rows)
    step_idx = int(first_dev_step) if (first_dev_step is not None and 0 <= int(first_dev_step) < T) else 0
    ref_t = float(first_dev_ref_s) if first_dev_ref_s is not None else float(trace_rows[step_idx]["reference_time_s"])
    act_t = float((trace_rows[step_idx].get("observation") or {}).get("time_s", 0.0))
    nat_step = int(trace_rows[step_idx].get("native_step", step_idx))

    raw_cids = arrays.get("condition_ids")
    cids = [str(c) for c in (raw_cids.tolist() if hasattr(raw_cids, "tolist") else (raw_cids or ()))]
    cond_ok = arrays.get("condition_ok")
    cond_known = arrays.get("condition_known")
    cond_act = arrays.get("condition_active")
    cond_vals = arrays.get("condition_values")
    cond_thrs = arrays.get("condition_thresholds")
    cond_enf = arrays.get("condition_enforced")

    if cids and cond_ok is not None and cond_known is not None and cond_act is not None:
        ok_np = cond_ok[0].detach().cpu().numpy() if hasattr(cond_ok, "detach") else np.asarray(cond_ok[0])
        known_np = cond_known[0].detach().cpu().numpy() if hasattr(cond_known, "detach") else np.asarray(cond_known[0])
        act_np = cond_act[0].detach().cpu().numpy() if hasattr(cond_act, "detach") else np.asarray(cond_act[0])
        vals_np = cond_vals[0].detach().cpu().numpy() if (cond_vals is not None and hasattr(cond_vals, "detach")) else (
            np.asarray(cond_vals[0]) if cond_vals is not None else None
        )
        thrs_np = cond_thrs[0].detach().cpu().numpy() if (cond_thrs is not None and hasattr(cond_thrs, "detach")) else (
            np.asarray(cond_thrs[0]) if cond_thrs is not None else None
        )
        enf_np = np.asarray(cond_enf, dtype=bool) if cond_enf is not None else np.ones(len(cids), dtype=bool)

        for only_enforced in (True, False):
            for ci, cid in enumerate(cids):
                if ci >= ok_np.shape[-1]:
                    continue
                if only_enforced and ci < len(enf_np) and not bool(enf_np[ci]):
                    continue
                if bool(known_np[step_idx, ci]) and bool(act_np[step_idx, ci]) and not bool(ok_np[step_idx, ci]):
                    act_val = float(vals_np[step_idx, ci]) if vals_np is not None else None
                    thr_val = float(thrs_np[step_idx, ci]) if thrs_np is not None else None
                    return {
                        "status": "failed",
                        "condition_id": cid,
                        "local_step": step_idx,
                        "step_index": step_idx,
                        "native_step": nat_step,
                        "reference_time_s": round(ref_t, 6),
                        "actual_time_s": round(act_t, 6),
                        "actual": act_val,
                        "threshold": thr_val,
                        "reason": (
                            f"{cid} failed at step={step_idx} (ref_t={ref_t:.4f}s): "
                            f"actual={act_val:.6g}, threshold={thr_val:.6g}"
                            if (act_val is not None and thr_val is not None)
                            else f"{cid} failed at step={step_idx} (ref_t={ref_t:.4f}s)"
                        ),
                    }

    # Check per-entity tracking tolerance violation if no discrete condition row failed
    entities = list((spec.get("entities") or {}).keys())
    pos_err = arrays.get("entity_position_error_m")
    rot_err = arrays.get("entity_rotation_error_rad")
    if pos_err is not None and rot_err is not None and entities:
        pe_np = pos_err[0].detach().cpu().numpy() if hasattr(pos_err, "detach") else np.asarray(pos_err[0])
        re_np = rot_err[0].detach().cpu().numpy() if hasattr(rot_err, "detach") else np.asarray(rot_err[0])
        tol_cfg = (spec.get("config") or {}).get("entities") or {}
        for ei, ename in enumerate(entities):
            if ei >= pe_np.shape[-1]:
                continue
            p_val = float(pe_np[step_idx, ei])
            r_val = float(re_np[step_idx, ei])
            t_row = tol_cfg.get(ename) or {}
            p_lim = float(t_row.get("position_tolerance_m", math.inf))
            r_lim = float(t_row.get("rotation_tolerance_rad", math.inf))
            if p_val > p_lim:
                return {
                    "status": "failed",
                    "entity": ename,
                    "condition_id": f"entity_position_error:{ename}",
                    "local_step": step_idx,
                    "step_index": step_idx,
                    "native_step": nat_step,
                    "reference_time_s": round(ref_t, 6),
                    "actual_time_s": round(act_t, 6),
                    "actual": p_val,
                    "threshold": p_lim,
                    "reason": f"{ename} position error {p_val:.4f}m > tolerance {p_lim:.4f}m at ref_t={ref_t:.4f}s",
                }
            if r_val > r_lim:
                return {
                    "status": "failed",
                    "entity": ename,
                    "condition_id": f"entity_rotation_error:{ename}",
                    "local_step": step_idx,
                    "step_index": step_idx,
                    "native_step": nat_step,
                    "reference_time_s": round(ref_t, 6),
                    "actual_time_s": round(act_t, 6),
                    "actual": r_val,
                    "threshold": r_lim,
                    "reason": f"{ename} rotation error {r_val:.4f}rad > tolerance {r_lim:.4f}rad at ref_t={ref_t:.4f}s",
                }

    reason = str(summary.get("reason") or f"tracking contract failed at step={step_idx} (ref_t={ref_t:.4f}s)")
    return {
        "status": "failed",
        "condition_id": "reference_tracking",
        "local_step": step_idx,
        "step_index": step_idx,
        "native_step": nat_step,
        "reference_time_s": round(ref_t, 6),
        "actual_time_s": round(act_t, 6),
        "reason": reason,
    }


def _build_incremental_failure_checker(
    *,
    spec: Mapping[str, Any],
    scene: Any,
    contact_bindings: Sequence[Mapping[str, Any]],
    start_state: np.ndarray | None = None,
) -> Any:
    """Build a per-step predicate returning ``True`` on the first guaranteed hard contract failure."""
    from core.frozen.phase_interactions import (
        AIRBORNE_ROLES,
        REGIONS,
        core_bounds,
        interaction_spans,
    )
    from core.sim.contact_tracking import activation_mask, assemble_native_loads, decode_native_loads
    from core.sim.reference_tracking_eval import (
        DEFAULT_STATIONARY_POSITION_TOLERANCE_M,
        DEFAULT_STATIONARY_ROTATION_TOLERANCE_RAD,
    )
    from library.coupling_modes import load_contract
    from workbench.kinematics_math import (
        mat3_to_quat_wxyz,
        quat_angle_diff_rad,
        quat_hemisphere_align,
        quat_slerp_wxyz,
    )

    contract, reference = load_contract(spec["coupling_contract"])
    ref_times = np.asarray(reference["reference_time_s"], dtype=np.float64).reshape(-1)
    ref_poses = np.asarray(reference["reference_body_pose"], dtype=np.float64)
    cap_entities = list(spec["capture_entities"])
    entities_cfg = (spec.get("config") or {}).get("entities") or {}
    phase_cfg = spec["config"]["phase_interaction_contract"]
    phase_entities = phase_cfg.get("entities") or {}
    phase_hands = list(spec.get("phase_hands") or contract.get("hands") or ())
    policy = spec["phase_evaluation"]
    force_thr = float(policy["contact_force_n"])
    grace_s = float(policy["contact_transition_grace_s"])
    sustain_s = float(spec["rest_speed_sustain_s"])

    # Precompute entity tracking specs
    ent_specs: list[tuple[str, int, float, float, float, float, list[tuple[float, float, bool]]]] = []
    for ename, track in (spec.get("entities") or {}).items():
        if track.get("status") != "available":
            continue
        slot = cap_entities.index(ename)
        tol = entities_cfg[ename]
        dyn_p = float(tol["position_tolerance_m"])
        dyn_r = float(tol["rotation_tolerance_rad"])
        stat_p = float(tol.get("stationary_position_tolerance_m", min(dyn_p, DEFAULT_STATIONARY_POSITION_TOLERANCE_M)))
        stat_r = float(tol.get("stationary_rotation_tolerance_rad", min(dyn_r, DEFAULT_STATIONARY_ROTATION_TOLERANCE_RAD)))
        phases = list(phase_entities.get(ename) or ())
        p_bounds = [
            (float(ph["reference_times_s"][0]), float(ph["reference_times_s"][1]), bool(ph.get("stationary")))
            for ph in phases
        ]
        ent_specs.append((ename, slot, dyn_p, dyn_r, stat_p, stat_r, p_bounds))

    # Precompute ballistic core intervals & airborne load spans
    ballistic_intervals: list[tuple[str, int, float, float]] = []
    airborne_spans: list[tuple[str, int, str, int, float, float, list[list[int]]]] = []
    region_idx = {r: i for i, r in enumerate(REGIONS)}
    for ei, ename in enumerate(spec["entities"]):
        slot = cap_entities.index(ename)
        phases = list(phase_entities.get(ename) or ())
        for ph in phases:
            if ph.get("ballistic"):
                c_lo, c_hi = core_bounds(ph, grace_s)
                ballistic_intervals.append((ename, slot, float(c_lo), float(c_hi)))
        for sp_idx, sp in enumerate(interaction_spans(phases)):
            inter = sp["interaction"]
            role = str(inter["role"])
            if role not in AIRBORNE_ROLES:
                continue
            hand = str(inter["hand"])
            if hand not in phase_hands:
                continue
            h_idx = phase_hands.index(hand)
            c_lo, c_hi = core_bounds(sp, grace_s)
            groups = (
                [[r for g in inter["load_groups"] for r in g]]
                if role == "regrasp"
                else inter["load_groups"]
            )
            grp_indices = [[region_idx[r] for r in g] for g in groups]
            airborne_spans.append((f"{ename}:{sp_idx}:{role}:{hand}", ei, hand, h_idx, float(c_lo), float(c_hi), grp_indices))

    enforced_bindings = [(bi, rel) for bi, rel in enumerate(contact_bindings) if rel.get("enforce")]
    enforced_passive = [
        (pb, int(pb["slot"]), float(pb["tolerance"]))
        for pb in (spec.get("passive_joint_bindings") or ())
        if pb.get("enforce", True)
    ]
    passive_prev_q: dict[str, float | None] = {str(pb["name"]): None for pb, _, _ in enforced_passive}
    if enforced_passive and scene is not None and getattr(scene, "m", None) is not None:
        import mujoco as _mj

        d_init = _mj.MjData(scene.m)
        if start_state is not None:
            _mj.mj_setState(scene.m, d_init, np.asarray(start_state, dtype=np.float64), _mj.mjtState.mjSTATE_INTEGRATION)
        elif getattr(scene, "reset", None) is not None:
            _mj.mj_setState(scene.m, d_init, np.asarray(scene.reset, dtype=np.float64), _mj.mjtState.mjSTATE_INTEGRATION)
        else:
            _mj.mj_resetData(scene.m, d_init)
        for pb, _, _ in enforced_passive:
            qadr = pb.get("qposadr")
            if qadr is not None and 0 <= int(qadr) < int(scene.m.nq):
                q0_v = float(d_init.qpos[int(qadr)])
                if math.isfinite(q0_v):
                    passive_prev_q[str(pb["name"])] = q0_v
    ref_passive_qpos = (
        np.asarray(reference["reference_passive_qpos"], dtype=np.float64)
        if enforced_passive and "reference_passive_qpos" in reference
        else None
    )
    geom_entity = contract.get("geom_entity") or ()
    geom_hand = contract.get("geom_hand") or ()
    geom_region = contract.get("geom_region") or ()
    obj_index_by_cap = {cap_entities.index(name): i for i, name in enumerate(contract["entities"])}
    n_hands = len(phase_hands)
    n_objs = len(contract["entities"])
    bad_since: dict[tuple[str, int], float] = {}

    def _interp_ref_pose(slot: int, ref_t: float) -> tuple[np.ndarray, np.ndarray]:
        if ref_times.size == 1 or ref_t <= float(ref_times[0]):
            return ref_poses[0, slot, :3], ref_poses[0, slot, 3:7]
        if ref_t >= float(ref_times[-1]):
            return ref_poses[-1, slot, :3], ref_poses[-1, slot, 3:7]
        r_i = int(np.searchsorted(ref_times, ref_t, side="right"))
        r_i = max(1, min(len(ref_times) - 1, r_i))
        l_i = r_i - 1
        dt = float(ref_times[r_i] - ref_times[l_i])
        u = float(np.clip((ref_t - float(ref_times[l_i])) / dt, 0.0, 1.0)) if dt > 1e-12 else 0.0
        p = (1.0 - u) * ref_poses[l_i, slot, :3] + u * ref_poses[r_i, slot, :3]
        qa = quat_hemisphere_align(np.stack([ref_poses[l_i, slot, 3:7], ref_poses[r_i, slot, 3:7]], axis=0))
        q = quat_slerp_wxyz(qa[0], qa[1], np.array([u]))[0]
        return p, q

    def _check_step(ti: int, row: Mapping[str, Any]) -> bool:
        obs = row.get("observation") or {}
        if ti == 0:
            if enforced_passive:
                from core.sim.passive_joints import extract_passive_joint_state

                for pb, _, _ in enforced_passive:
                    jname = str(pb["name"])
                    q0_obs, _ = extract_passive_joint_state(obs, pb, prev_q=passive_prev_q.get(jname))
                    if math.isfinite(q0_obs):
                        passive_prev_q[jname] = q0_obs
            return False
        ref_t = float(row.get("reference_time_s", 0.0))
        act_t = float(obs.get("time_s", 0.0))
        if not (math.isfinite(ref_t) and math.isfinite(act_t)):
            return True
        if ref_times.size > 0 and (ref_t < float(ref_times[0]) - 1e-10 or ref_t > float(ref_times[-1]) + 1e-10):
            return True

        cstates = obs.get("coupling_states") or {}
        for ename, slot, dyn_p, dyn_r, stat_p, stat_r, p_bounds in ent_specs:
            st = cstates.get(ename)
            if not isinstance(st, Mapping):
                return True
            mat = np.asarray(st.get("root_pose"), dtype=np.float64)
            if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
                return True
            p_cur = mat[:3, 3]
            q_cur = mat3_to_quat_wxyz(mat[:3, :3])
            p_ref, q_ref = _interp_ref_pose(slot, ref_t)
            p_err = float(np.linalg.norm(p_cur - p_ref))
            r_err = float(quat_angle_diff_rad(q_cur, q_ref))
            is_stat = False
            n_ph = len(p_bounds)
            for idx_p, (lo, hi, st_flag) in enumerate(p_bounds):
                if st_flag and (ref_t >= lo) and ((ref_t <= hi) if idx_p == n_ph - 1 else (ref_t < hi)):
                    is_stat = True
                    break
            p_lim = stat_p if is_stat else dyn_p
            r_lim = stat_r if is_stat else dyn_r
            if (not math.isfinite(p_err)) or (not math.isfinite(r_err)) or p_err > p_lim or r_err > r_lim:
                return True

        if enforced_passive and ref_passive_qpos is not None:
            from core.sim.passive_joints import extract_passive_joint_state

            for pb, pslot, ptol in enforced_passive:
                jname = str(pb["name"])
                q_act_v, _ = extract_passive_joint_state(obs, pb, prev_q=passive_prev_q.get(jname))
                if not math.isfinite(q_act_v):
                    return True
                passive_prev_q[jname] = q_act_v
                q_ref_v = float(np.interp(ref_t, ref_times, ref_passive_qpos[:, pslot]))
                if abs(q_act_v - q_ref_v) > ptol:
                    return True

        contacts = obs.get("contacts")
        if contacts is None:
            return True

        # Check ballistic collisions & airborne load groups if active in core
        need_forces = any(c_lo <= ref_t <= c_hi for _, _, c_lo, c_hi in ballistic_intervals) or any(
            c_lo <= ref_t <= c_hi for _, _, _, _, c_lo, c_hi, _ in airborne_spans
        )
        if need_forces and geom_entity and geom_hand and geom_region:
            n_cap = len(cap_entities)
            pair_mat = np.zeros((n_cap, n_cap), dtype=np.float64)
            reg_forces = np.zeros((n_hands, n_objs, len(REGIONS)), dtype=np.float64)
            for c in contacts:
                if not c.get("active_constraint"):
                    continue
                g = c.get("geom_ids")
                if not g or len(g) != 2 or any(gi < 0 or gi >= len(geom_entity) for gi in g):
                    return True
                a_e, b_e = int(geom_entity[g[0]]), int(geom_entity[g[1]])
                if a_e == b_e:
                    continue
                fn = float(c.get("normal_force_n", 0.0))
                if not math.isfinite(fn):
                    return True
                fn = max(0.0, fn)
                pair_mat[a_e, b_e] += fn
                pair_mat[b_e, a_e] += fn
                for s_i in (0, 1):
                    hg, og = g[s_i], g[1 - s_i]
                    hi_v, ri_v = int(geom_hand[hg]), int(geom_region[hg])
                    oi_v = obj_index_by_cap.get(int(geom_entity[og]))
                    if 0 <= hi_v < n_hands and 0 <= ri_v < len(REGIONS) and oi_v is not None:
                        reg_forces[hi_v, oi_v, ri_v] += fn

            for _ename, slot, c_lo, c_hi in ballistic_intervals:
                if c_lo <= ref_t <= c_hi:
                    other_max = max((pair_mat[slot, j] for j in range(n_cap) if j != slot), default=0.0)
                    if other_max > 0.0:
                        return True

            for sp_key, ei, _hand, h_idx, c_lo, c_hi, grp_indices in airborne_spans:
                if not (c_lo <= ref_t <= c_hi):
                    for gi in range(len(grp_indices)):
                        bad_since.pop((sp_key, gi), None)
                    continue
                for gi, reg_cols in enumerate(grp_indices):
                    f_grp = float(np.sum(reg_forces[h_idx, ei, reg_cols]))
                    key = (sp_key, gi)
                    if f_grp >= force_thr:
                        bad_since.pop(key, None)
                    else:
                        t_start_bad = bad_since.get(key)
                        if t_start_bad is None:
                            bad_since[key] = act_t
                            t_start_bad = act_t
                        if sustain_s <= 1e-9 or (act_t - t_start_bad) >= sustain_s - 1e-12:
                            return True

        # Check enforced contact_bindings on this step
        if enforced_bindings:
            import torch

            decoded = decode_native_loads([row], contact_bindings)
            loads_t = assemble_native_loads([decoded], contact_bindings, 1, device="cpu")
            clk_t = torch.tensor([[ref_t]], dtype=torch.float64)
            for bi, rel in enforced_bindings:
                a = loads_t[:, :, bi]
                if bool((~torch.isfinite(a).all(-1) | (a < 0).any(-1) | (a[:, :, 3] > 0)).item()):
                    return True
                act_m = activation_mask(rel, clk_t, a)
                if bool(act_m.item()) and float(a[0, 0, 0].item()) < float(rel["min_load_n"]):
                    return True

        return False

    return _check_step


class NativeContractEvaluator:
    """Picklable MuJoCo rollout + ``reference_tracking_eval`` contract evaluator."""

    def __init__(
        self,
        clip_path: str | Path,
        config_path: str | Path,
        reference_path: str | Path,
        observer_path: str | Path,
        *,
        start_state: np.ndarray | Sequence[float] | None = None,
        start_step: int = 0,
        window_s: tuple[float, float] = (0.0, 1.0),
        checkpoint_interval_s: float = DEFAULT_CHECKPOINT_INTERVAL_S,
        evaluation_contract_path: str | Path | None = None,
    ) -> None:
        self.clip_path = str(Path(clip_path).resolve())
        self.config_path = str(Path(config_path).resolve())
        self.reference_path = str(Path(reference_path).resolve())
        self.observer_path = str(Path(observer_path).resolve())
        self.start_state = np.asarray(start_state, dtype=np.float64).copy() if start_state is not None else None
        self.start_step = int(start_step)
        self.window_s = (float(window_s[0]), float(window_s[1]))
        self.checkpoint_interval_s = float(checkpoint_interval_s)
        self.evaluation_contract_path = (
            str(Path(evaluation_contract_path).resolve()) if evaluation_contract_path is not None else None
        )

    def with_start(
        self,
        *,
        start_state: np.ndarray | Sequence[float] | None,
        start_step: int,
        window_s: tuple[float, float],
    ) -> "NativeContractEvaluator":
        return NativeContractEvaluator(
            self.clip_path,
            self.config_path,
            self.reference_path,
            self.observer_path,
            start_state=start_state,
            start_step=start_step,
            window_s=window_s,
            checkpoint_interval_s=self.checkpoint_interval_s,
            evaluation_contract_path=self.evaluation_contract_path,
        )

    def __call__(
        self,
        dense: Mapping[str, Any],
        *,
        window_s: tuple[float, float] | None = None,
        scene: Any = None,
        start_state: Any = None,
        start_step: int | None = None,
        stop_on_failure: bool = False,
        use_prefix_cache: bool = True,
    ) -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "NativeContractEvaluator requires PyTorch ('torch') to evaluate the Pass-1 reference tracking contract"
            ) from exc

        import core  # noqa: F401
        from core.sim.bimanual import Scene
        from core.sim.contact_tracking import _native_loads
        from core.sim.reference_tracking_eval import (
            evaluate as eval_tracking_contract,
            native_observation,
            poses_from_matrices,
            prepare as prepare_tracking_spec,
            resolve_device,
        )
        from workbench.native_eval import _default_simulate_dense, _slice_dense_to_window
        from workbench.timing import StageTimer

        timer = StageTimer(
            expected_stages=("setup_and_spec_s", "physics_sim_s", "contract_eval_s"),
            meta={"stop_on_failure": bool(stop_on_failure), "scene_created_in_call": scene is None},
        )
        with timer.stage("setup_and_spec_s"):
            eff_scene = scene if scene is not None else Scene(self.clip_path, self.config_path, self.reference_path)
            eff_state = start_state if start_state is not None else self.start_state
            eff_step = int(self.start_step if start_step is None else start_step)
            eff_win = tuple(float(x) for x in window_s) if window_s is not None else self.window_s
            eff_dense = _slice_dense_to_window(dense, eff_win)
            ref_t = np.asarray(eff_dense.get("reference_time_s", ()), dtype=np.float64).reshape(-1)

            observer_cfg = json.loads(Path(self.observer_path).read_text(encoding="utf-8"))
            if isinstance(observer_cfg, dict) and observer_cfg.get("semantic_observers") in (None, ()):
                observer_cfg = dict(observer_cfg)
                observer_cfg["semantic_observers"] = []

            dev = resolve_device("cpu")
            step_check_fn = None
            spec_pre: dict[str, Any] | None = None
            if stop_on_failure:
                try:
                    if eff_state is not None:
                        saved_pre = eff_scene.snapshot()
                        try:
                            eff_scene.restore(eff_state)
                            start_ref_guess = float(eff_scene.start_clock.at(eff_scene.d.time))
                        finally:
                            eff_scene.restore(saved_pre)
                    else:
                        start_ref_guess = float(ref_t[0]) if ref_t.size > 0 else float(eff_win[0])
                    spec_pre = prepare_tracking_spec(self.clip_path, observer_cfg, start_ref_guess, scene=eff_scene)
                    step_check_fn = _build_incremental_failure_checker(
                        spec=spec_pre,
                        scene=eff_scene,
                        contact_bindings=spec_pre.get("contact_bindings") or (),
                        start_state=eff_state,
                    )
                except Exception:
                    step_check_fn = None

        state_sink: dict[str, Any] = {}
        try:
            with timer.stage("physics_sim_s"):
                trace_rows = _default_simulate_dense(
                    scene=eff_scene,
                    dense=eff_dense,
                    start_step=eff_step,
                    start_state=eff_state,
                    state_sink=state_sink,
                    step_check_fn=step_check_fn,
                    use_prefix_cache=bool(use_prefix_cache),
                )
        except Exception as exc:
            fail_t = float(ref_t[0]) if ref_t.size > 0 else float(eff_win[0])
            exc_msg = str(exc)
            cond_id = "actuator_bounds"
            if exc_msg.startswith("invalid_command:"):
                parts = exc_msg.split(":", 2)
                if len(parts) >= 2 and parts[1].strip():
                    cond_id = parts[1].strip()
            return {
                "trace_rows": [],
                "qualified": False,
                "horizon_complete": False,
                "max_valid_time_s": fail_t,
                "first_failure": {
                    "status": "invalid_command",
                    "condition_id": cond_id,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "reference_time_s": round(fail_t, 6),
                },
                "checkpoints": [],
                "best_checkpoint_id": None,
                "metrics": {},
                "state_integration": None,
                "state_ctrl": None,
                "stage_timing": timer.finish(),
            }

        stopped_early = bool(state_sink.get("stopped_early", False))
        state_integration = state_sink.get("state_integration")
        state_ctrl = state_sink.get("state_ctrl")

        if len(trace_rows) < 2:
            fail_t = float(trace_rows[0]["reference_time_s"]) if trace_rows else float(eff_win[0])
            return {
                "trace_rows": trace_rows,
                "qualified": False,
                "horizon_complete": False,
                "max_valid_time_s": fail_t,
                "first_failure": {
                    "status": "failed",
                    "condition_id": "horizon_too_short",
                    "reason": f"Trace length {len(trace_rows)} < 2",
                    "reference_time_s": round(fail_t, 6),
                },
                "checkpoints": [],
                "best_checkpoint_id": None,
                "metrics": {},
                "state_integration": state_integration,
                "state_ctrl": state_ctrl,
                "stage_timing": timer.finish(),
            }

        with timer.stage("contract_eval_s"):
            start_ref_s = float(trace_rows[0]["reference_time_s"])
            if spec_pre is not None and abs(float(spec_pre.get("start_reference_s", math.nan)) - start_ref_s) < 1e-9:
                spec = spec_pre
            else:
                spec = prepare_tracking_spec(self.clip_path, observer_cfg, start_ref_s, scene=eff_scene)
            poses = poses_from_matrices(
                [[s["observation"]["coupling_states"][e]["root_pose"] for e in spec["capture_entities"]] for s in trace_rows],
                device=dev,
            )[None]
            loads = _native_loads(trace_rows, spec["contact_bindings"], device=dev) if spec.get("contact_bindings") else None
            ref_times = [[float(s["reference_time_s"]) for s in trace_rows]]
            act_times = torch.as_tensor([[float(s["observation"]["time_s"]) for s in trace_rows]], device=dev, dtype=torch.float64)
            coupling_obs = native_observation(trace_rows, spec)
            passive_bindings = spec.get("passive_joint_bindings") or []
            eval_kwargs: dict[str, Any] = dict(
                device=dev,
                coupling_observation=coupling_obs,
                actual_times=act_times,
            )
            if passive_bindings:
                from core.sim.passive_joints import extract_passive_joint_state

                prev_qs: list[float | None] = [None] * len(passive_bindings)
                p_rows = []
                for s in trace_rows:
                    obs_s = s.get("observation")
                    row_vals = []
                    for bi, pb in enumerate(passive_bindings):
                        qv, _ = extract_passive_joint_state(obs_s, pb, prev_q=prev_qs[bi])
                        if math.isfinite(qv):
                            prev_qs[bi] = qv
                        row_vals.append(qv)
                    p_rows.append(row_vals)
                eval_kwargs["passive_joint_actual"] = torch.as_tensor([p_rows], device=dev, dtype=torch.float64)

            summaries, arrays = eval_tracking_contract(
                poses,
                spec,
                ref_times,
                loads,
                **eval_kwargs,
            )
            summary = summaries[0]
            raw_metrics = dict(summary.get("metrics") or {})
            first_dev_step = raw_metrics.get("first_deviation_local_step")
            first_dev_ref_s = raw_metrics.get("first_deviation_reference_s")
            qualified = (summary.get("status") == "available") and (first_dev_step is None) and (not stopped_early)
            horizon_complete = bool(len(trace_rows) > 1) and (not stopped_early)
            max_valid_time_s = float(raw_metrics.get("qualified_reference_end_s", trace_rows[-1]["reference_time_s"]))

            first_failure = _extract_first_failure(
                qualified=qualified,
                summary=summary,
                arrays=arrays,
                spec=spec,
                trace_rows=trace_rows,
                first_dev_step=first_dev_step,
                first_dev_ref_s=first_dev_ref_s,
            )

            qp_raw = arrays.get("qualified_prefix")
            if qp_raw is not None:
                qp_np = qp_raw[0].detach().cpu().numpy().astype(bool).copy()
            else:
                qp_np = np.ones(len(trace_rows), dtype=bool) if qualified else np.zeros(len(trace_rows), dtype=bool)

            # SSOT preflight against frozen final_review phase coverage (contained spans only)
            # and frozen evaluation.json physical_limits (e.g. wrist torque_norm / force_norm).
            from .final_review_preflight import (
                evaluate_contained_phase_review,
                evaluate_physical_limits_preflight,
            )

            physical_limits = None
            if self.evaluation_contract_path:
                ev_path = Path(self.evaluation_contract_path)
                if not ev_path.is_file():
                    raise FileNotFoundError(
                        f"Configured evaluation_contract_path does not exist: {ev_path}"
                    )
                ev_doc = json.loads(ev_path.read_text(encoding="utf-8"))
                if not isinstance(ev_doc, Mapping):
                    raise ValueError(f"Evaluation contract at {ev_path} must be a JSON object")
                raw_pl = ev_doc.get("physical_limits")
                if raw_pl is not None and not isinstance(raw_pl, list):
                    raise ValueError(
                        f"Evaluation contract at {ev_path} has invalid physical_limits type {type(raw_pl).__name__}"
                    )
                physical_limits = raw_pl

            pr_preflight = evaluate_contained_phase_review(arrays, spec, trace_rows)
            pl_preflight = evaluate_physical_limits_preflight(trace_rows, physical_limits)
            preflight_failures = list(pl_preflight["failed_conditions"]) + list(pr_preflight["failed_conditions"])
            preflight_unknowns = list(pr_preflight.get("unknown_conditions") or ())
            preflight_error = pr_preflight.get("error") if pr_preflight.get("status") == "error" else None
            preflight_blockers = preflight_failures + preflight_unknowns

            if preflight_blockers:
                preflight_blockers.sort(
                    key=lambda r: (int(r.get("first_violation_step", len(trace_rows))), str(r.get("metric") or ""))
                )
                earliest = preflight_blockers[0]
                earliest_step = max(0, min(len(trace_rows) - 1, int(earliest["first_violation_step"])))
                qp_np[earliest_step:] = False
                qualified = False
                qual_idx = np.flatnonzero(qp_np)
                if qual_idx.size > 0:
                    max_valid_time_s = float(trace_rows[int(qual_idx[-1])]["reference_time_s"])
                else:
                    max_valid_time_s = float(trace_rows[0]["reference_time_s"])
                raw_metrics["qualified_reference_end_s"] = max_valid_time_s
                raw_metrics["qualified_progress_s"] = max(0.0, max_valid_time_s - float(trace_rows[0]["reference_time_s"]))

                prev_step = first_failure.get("local_step") if first_failure.get("status") != "none" else None
                if first_failure.get("status") == "none" or (
                    isinstance(prev_step, int) and earliest_step < prev_step
                ):
                    first_failure = {
                        "status": "unknown" if earliest.get("passed") is None else "failed",
                        "condition_id": str(earliest["metric"]),
                        "local_step": int(earliest["local_step"]),
                        "step_index": int(earliest["step_index"]),
                        "native_step": int(earliest["native_step"]),
                        "reference_time_s": earliest["reference_time_s"],
                        "actual_time_s": earliest["actual_time_s"],
                        "actual": earliest["value"],
                        "threshold": earliest["threshold"],
                        "comparison": earliest.get("comparison"),
                        "unit": earliest.get("unit"),
                        "source": earliest.get("source"),
                        "reason": str(earliest["reason"]),
                    }
                    first_dev_step = int(earliest["local_step"])
                    first_dev_ref_s = float(earliest["reference_time_s"])

            checkpoints, best_ckpt_id = _build_checkpoints(trace_rows, qp_np, self.checkpoint_interval_s)

        metrics_out: dict[str, Any] = {
            "status": "failed" if stopped_early else str(summary.get("status") or "available"),
            "worst_error_ratio": raw_metrics.get("worst_error_ratio"),
            "mean_error_ratio": raw_metrics.get("mean_error_ratio"),
            "qualified_progress_s": raw_metrics.get("qualified_progress_s"),
            "qualified_reference_end_s": raw_metrics.get("qualified_reference_end_s"),
            "planned_reference_start_s": raw_metrics.get("planned_reference_start_s"),
            "planned_reference_end_s": raw_metrics.get("planned_reference_end_s"),
            "first_deviation_local_step": first_dev_step,
            "first_deviation_reference_s": first_dev_ref_s,
            "early_stopped": stopped_early,
            "stopped_step": (len(trace_rows) - 1) if stopped_early else None,
            "wrist_max_force_by_hand": pl_preflight["wrist_max_force_by_hand"],
            "wrist_max_torque_by_hand": pl_preflight["wrist_max_torque_by_hand"],
            "final_review_preflight_failures": preflight_failures,
            "final_review_preflight_unknowns": preflight_unknowns,
            **({"final_review_preflight_error": preflight_error} if preflight_error else {}),
            "entities": {},
        }
        for ename, edata in (summary.get("entities") or {}).items():
            if not isinstance(edata, Mapping):
                continue
            p_peak = edata.get("position_peak_m")
            r_peak = edata.get("rotation_peak_rad")
            metrics_out["entities"][str(ename)] = {
                "status": edata.get("status"),
                "position_peak_m": p_peak,
                "rotation_peak_rad": r_peak,
            }
            if p_peak is not None:
                metrics_out[f"{ename}_position_peak_m"] = p_peak
            if r_peak is not None:
                metrics_out[f"{ename}_rotation_peak_rad"] = r_peak

        return {
            "trace_rows": trace_rows,
            "qualified": qualified,
            "horizon_complete": horizon_complete,
            "max_valid_time_s": max_valid_time_s,
            "first_failure": first_failure,
            "checkpoints": checkpoints,
            "best_checkpoint_id": best_ckpt_id,
            "metrics": metrics_out,
            "state_integration": state_integration,
            "state_ctrl": state_ctrl,
            "prefix_cache_reused_steps": int(state_sink.get("prefix_cache_reused_steps") or 0),
            "stage_timing": timer.finish(),
        }


__all__ = [
    "DEFAULT_CHECKPOINT_INTERVAL_S",
    "NativeContractEvaluator",
    "SceneFactory",
]
