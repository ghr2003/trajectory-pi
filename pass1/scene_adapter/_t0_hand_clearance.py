"""Stage-3 geometric_init_v1 whole-hand t=0 clearance against dynamic objects.

Anchored strictly inside ``adapter.assemble()`` AFTER ``materialize_hand_trajectories`` and BEFORE
``evaluate_scene_hand_support_preflight``, ``authored_kinematics``, ``hand_reference_audit``, and
locked ``export_original_reset.py``.

Why this exists:
  Under Track 2/3 ``geometric_init_v1``, monocular/RGB-D hand recovery can leave a non-tip hand segment
  (e.g. proximal phalanx or palm) penetrating a dynamic object at t=0 by ~5–15 mm. Because locked
  ``export_original_reset.py`` freezes hands at t=0 during MuJoCo environment-support settling, any
  initial hand-object overlap acts as a rigid piston that shoves the object past the 10 mm settle cap.

Guarantees:
  - Strictly no-op unless ``stage3_mode == "geometric_init_v1"``.
  - Never mutates ``q_video``, ``wrist_video``, or ``MjModel``.
  - Applies the minimal bounded normal retraction to ``products['hands'][side]['wrist']`` (capped at
    ``STAGE3_WRIST_EDIT_CAP_M``), blended smoothly over ``initial_calibration.settle_damping_time_s``
    using a C1 half-cosine window so ``formal_reset`` and ``retarget.npz[0]`` agree bit-for-bit.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import mujoco
import numpy as np

DEFAULT_TARGET_CLEARANCE_M: float = 0.001
MAX_RETRACT_ITERS: int = 12


def _body_subtree(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    tree = {int(root_body_id)}
    for bid in range(int(root_body_id) + 1, int(model.nbody)):
        if int(model.body_parentid[bid]) in tree:
            tree.add(bid)
    return tree


def _set_scene_t0_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    mapping: Mapping[str, Any],
    records: Mapping[str, Any],
) -> None:
    from library.model import pose_quaternion, set_free

    mujoco.mj_resetData(model, data)
    ids = list(map(str, products["fit"]["object_ids"]))
    for entity, spec in document["entities"].items():
        if mapping[entity]["kind"] != "free":
            continue
        body_id = model.body(mapping[entity]["body_name"]).id
        joint_id = int(model.body_jntadr[body_id])
        pose = products["fit"]["T_world_object"][ids.index(spec["asset_id"]), 0]
        set_free(model, data, joint_id, pose, native=True)

    for side, rec in records.items():
        hand = products["hands"][side]
        pose = hand["wrist"][0]
        set_free(model, data, model.joint(rec["free_joint"]).id, pose, native=True)
        driver = int(model.body_mocapid[model.body(rec["wrist_driver"]).id])
        if driver >= 0:
            data.mocap_pos[driver] = pose[:3, 3]
            data.mocap_quat[driver] = pose_quaternion(pose, native=True)
        for col, (jn, an) in enumerate(zip(rec["joint_names"], rec["actuator_names"])):
            jid = model.joint(jn).id
            aid = model.actuator(an).id
            q0 = float(hand["q"][0, col])
            data.qpos[model.jnt_qposadr[jid]] = q0
            data.ctrl[aid] = q0

    p_names = products.get("passive_joint_names") or ()
    p_pos = products.get("passive_joint_positions")
    if p_names and p_pos is not None:
        for col, jn in enumerate(p_names):
            jid = model.joint(str(jn)).id
            data.qpos[model.jnt_qposadr[jid]] = float(p_pos[0, col])

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def ensure_t0_hand_object_clearance(
    model: mujoco.MjModel,
    document: Mapping[str, Any],
    products: dict[str, Any],
    mapping: Mapping[str, Any],
    records: Mapping[str, Any],
    *,
    stage3_mode: str,
    max_wrist_shift_m: float = 0.060,
    target_clearance_m: float = DEFAULT_TARGET_CLEARANCE_M,
) -> dict[str, Any]:
    """Retract penetrating whole-hand geoms away from dynamic objects at t=0 under ``geometric_init_v1``."""
    if str(stage3_mode) != "geometric_init_v1":
        return {"applied": False, "reason": f"skipped_stage3_mode:{stage3_mode}", "by_side": {}}

    dynamic_bodies: set[int] = set()
    for entity, spec in document["entities"].items():
        if mapping[entity]["kind"] == "free":
            bid = int(model.body(mapping[entity]["body_name"]).id)
            dynamic_bodies |= _body_subtree(model, bid)
    if not dynamic_bodies:
        return {"applied": False, "reason": "no_dynamic_objects", "by_side": {}}

    hand_bodies_by_side: dict[str, set[int]] = {}
    for side, rec in records.items():
        root_id = int(model.body(rec["root_body"]).id)
        hand_bodies_by_side[side] = _body_subtree(model, root_id)

    data = mujoco.MjData(model)
    cal = document.get("initial_calibration") if isinstance(document.get("initial_calibration"), Mapping) else {}
    blend_dur = float(cal.get("settle_damping_time_s") or 0.2)
    time_s = np.asarray(products["time_s"], dtype=np.float64)
    clock = time_s - float(time_s[0])

    # Pre-check initial penetrations
    _set_scene_t0_state(model, data, document, products, mapping, records)

    all_hand_bodies: set[int] = set()
    for hb_set in hand_bodies_by_side.values():
        all_hand_bodies |= hb_set

    def _measure_side_contacts(side: str) -> tuple[float, float, list[tuple[float, np.ndarray, str, str, bool]]]:
        """Measure t=0 penetrations of ``side`` hand against BOTH dynamic objects and static environment (worktop).

        Returns ``(max_dyn_pen_m, max_static_pen_m, hits)`` where each hit is
        ``(pen_m, push_unit_vec, hand_geom_name, other_geom_name, is_dynamic)``.
        """
        hb = hand_bodies_by_side[side]
        hits: list[tuple[float, np.ndarray, str, str, bool]] = []
        max_dyn_pen = 0.0
        max_static_pen = 0.0
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            dist = float(con.dist)
            if dist >= 0.0:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if b1 in hb and b2 not in hb:
                if b2 in all_hand_bodies:
                    continue
                is_dyn = b2 in dynamic_bodies
                # MuJoCo contact normal points from geom1 -> geom2; push geom1 (hand) along -normal
                push = -np.asarray(con.frame[:3], dtype=np.float64)
                gn_h = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"g{g1}"
                gn_o = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"g{g2}"
            elif b2 in hb and b1 not in hb:
                if b1 in all_hand_bodies:
                    continue
                is_dyn = b1 in dynamic_bodies
                push = np.asarray(con.frame[:3], dtype=np.float64)
                gn_h = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"g{g2}"
                gn_o = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"g{g1}"
            else:
                continue
            nmag = float(np.linalg.norm(push))
            if nmag <= 1e-9:
                continue
            pen = -dist
            if is_dyn:
                max_dyn_pen = max(max_dyn_pen, pen)
            else:
                max_static_pen = max(max_static_pen, pen)
            hits.append((pen, push / nmag, gn_h, gn_o, is_dyn))
        hits.sort(key=lambda item: (0 if item[4] else 1, -item[0]))
        return max_dyn_pen, max_static_pen, hits

    by_side: dict[str, Any] = {}
    any_applied = False

    for side in sorted(records.keys()):
        init_dyn_pen, init_stat_pen, init_hits = _measure_side_contacts(side)
        if init_dyn_pen <= 1e-6:
            by_side[side] = {
                "applied": False,
                "initial_max_pen_m": 0.0,
                "final_max_pen_m": 0.0,
                "initial_static_pen_m": round(float(init_stat_pen), 6),
                "final_static_pen_m": round(float(init_stat_pen), 6),
                "wrist_shift_m": 0.0,
            }
            continue

        orig_wrist0 = products["hands"][side]["wrist"][0].copy()
        cum_delta = np.zeros(3, dtype=np.float64)
        cur_dyn_pen = init_dyn_pen
        cur_stat_pen = init_stat_pen
        cur_hits = init_hits
        dyn_hits0 = [h for h in init_hits if h[4]]
        worst_pair_init = [dyn_hits0[0][2], dyn_hits0[0][3]] if dyn_hits0 else None
        max_allowed_stat_pen = init_stat_pen + 1e-6

        def _clip_delta(d: np.ndarray) -> np.ndarray:
            nrm = float(np.linalg.norm(d))
            if nrm > float(max_wrist_shift_m):
                return d * (float(max_wrist_shift_m) / nrm)
            return d

        def _eval_candidate(cand_delta: np.ndarray) -> tuple[float, float, list[tuple[float, np.ndarray, str, str, bool]]]:
            products["hands"][side]["wrist"][0, :3, 3] = orig_wrist0[:3, 3] + cand_delta
            _set_scene_t0_state(model, data, document, products, mapping, records)
            return _measure_side_contacts(side)

        for _ in range(MAX_RETRACT_ITERS):
            if cur_dyn_pen <= 1e-6:
                break
            dyn_hits = [h for h in cur_hits if h[4]]
            if not dyn_hits:
                break

            # Build candidate escape steps:
            # 1) Weighted dynamic normal sum (and its z>=0 clamped variant so table is never penetrated)
            # 2) Deepest single dynamic contact normal (and z>=0 clamped variant)
            # 3) Orthogonal / upward escape probes (+Z, horizontal tangents) for sandwiched or table-pinned hands!
            step_vec = np.zeros(3, dtype=np.float64)
            w_sum = 0.0
            for pen_i, push_i, _, _, _ in dyn_hits:
                need_i = pen_i + float(target_clearance_m)
                w_i = pen_i * pen_i + 1e-8
                step_vec += w_i * (need_i * push_i)
                w_sum += w_i
            if w_sum > 0.0:
                step_vec /= w_sum

            worst_pen, worst_push, _, _, _ = dyn_hits[0]
            worst_step = (worst_pen + float(target_clearance_m)) * worst_push
            mag_esc = max(cur_dyn_pen + float(target_clearance_m), 0.008)

            cand_steps: list[np.ndarray] = [
                step_vec,
                np.array([step_vec[0], step_vec[1], max(0.0, step_vec[2])], dtype=np.float64),
                worst_step,
                np.array([worst_step[0], worst_step[1], max(0.0, worst_step[2])], dtype=np.float64),
                np.array([0.0, 0.0, mag_esc], dtype=np.float64),
                np.array([0.0, 0.0, 2.0 * mag_esc], dtype=np.float64),
            ]
            # Add horizontal orthogonal directions when normals cancel (e.g., sandwiched between two objects)
            for hx, hy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                cand_steps.append(np.array([hx * mag_esc, hy * mag_esc, 0.0], dtype=np.float64))
                cand_steps.append(np.array([hx * mag_esc, hy * mag_esc, mag_esc], dtype=np.float64))

            best_cand: tuple[np.ndarray, float, float, list[tuple[float, np.ndarray, str, str, bool]]] | None = None
            for st_vec in cand_steps:
                if float(np.linalg.norm(st_vec)) < 1e-6:
                    continue
                cand_delta = _clip_delta(cum_delta + st_vec)
                if float(np.linalg.norm(cand_delta - cum_delta)) < 1e-6:
                    continue
                n_dyn, n_stat, n_hits = _eval_candidate(cand_delta)
                # Hard safety invariant: NEVER increase static/worktop penetration!
                if n_stat > max_allowed_stat_pen:
                    continue
                if n_dyn < cur_dyn_pen - 1e-6 or (n_dyn <= 1e-6 and cur_dyn_pen > 1e-6):
                    if best_cand is None:
                        best_cand = (cand_delta, n_dyn, n_stat, n_hits)
                    else:
                        # Prefer strictly smaller dynamic pen; tie-break by smaller total wrist shift
                        prev_d, prev_dyn, _, _ = best_cand
                        if (n_dyn < prev_dyn - 1e-5) or (
                            abs(n_dyn - prev_dyn) <= 1e-5
                            and float(np.linalg.norm(cand_delta)) < float(np.linalg.norm(prev_d))
                        ):
                            best_cand = (cand_delta, n_dyn, n_stat, n_hits)

            if best_cand is not None:
                cum_delta, cur_dyn_pen, cur_stat_pen, cur_hits = best_cand
                products["hands"][side]["wrist"][0, :3, 3] = orig_wrist0[:3, 3] + cum_delta
                _set_scene_t0_state(model, data, document, products, mapping, records)
            else:
                # Plateau escape (e.g., flat bottom face of a box pressing hand against worktop or dual-box sandwich):
                # probe multi-scale radii up to max_wrist_shift_m along candidate rays and bisect to minimal clearance shift!
                cap_m = float(max_wrist_shift_m)
                probe_dirs: list[np.ndarray] = [
                    np.array([0.0, 0.0, 1.0]),
                    np.array([1.0, 0.0, 0.0]),
                    np.array([-1.0, 0.0, 0.0]),
                    np.array([0.0, 1.0, 0.0]),
                    np.array([0.0, -1.0, 0.0]),
                    np.array([0.70710678, 0.70710678, 0.0]),
                    np.array([-0.70710678, 0.70710678, 0.0]),
                    np.array([0.70710678, -0.70710678, 0.0]),
                    np.array([-0.70710678, -0.70710678, 0.0]),
                    np.array([0.70710678, 0.0, 0.70710678]),
                    np.array([-0.70710678, 0.0, 0.70710678]),
                    np.array([0.0, 0.70710678, 0.70710678]),
                    np.array([0.0, -0.70710678, 0.70710678]),
                ]
                radii = sorted(
                    {
                        r
                        for r in (2.0 * mag_esc, 0.35 * cap_m, 0.55 * cap_m, 0.75 * cap_m, cap_m)
                        if r > mag_esc and r <= cap_m + 1e-9
                    }
                )
                plateau_best: tuple[np.ndarray, float, float, list[tuple[float, np.ndarray, str, str, bool]]] | None = None
                for u_dir in probe_dirs:
                    found_r: float | None = None
                    found_eval: tuple[np.ndarray, float, float, list[tuple[float, np.ndarray, str, str, bool]]] | None = None
                    for rad in radii:
                        cd = _clip_delta(cum_delta + rad * u_dir)
                        nd, ns, nh = _eval_candidate(cd)
                        if ns <= max_allowed_stat_pen and (nd < cur_dyn_pen - 1e-5 or nd <= 1e-6):
                            found_r = rad
                            found_eval = (cd, nd, ns, nh)
                            break
                    if found_r is not None and found_eval is not None:
                        # Bisect inward along u_dir to find the minimal shift achieving <= found_eval[1] + 1e-5
                        lo_r = 0.0
                        hi_r = found_r
                        target_dyn = found_eval[1]
                        best_ray = found_eval
                        for _ in range(8):
                            mid_r = 0.5 * (lo_r + hi_r)
                            cd_m = _clip_delta(cum_delta + mid_r * u_dir)
                            nd_m, ns_m, nh_m = _eval_candidate(cd_m)
                            if ns_m <= max_allowed_stat_pen and nd_m <= target_dyn + 1e-5:
                                hi_r = mid_r
                                best_ray = (cd_m, nd_m, ns_m, nh_m)
                            else:
                                lo_r = mid_r
                        if plateau_best is None:
                            plateau_best = best_ray
                        else:
                            p_cd, p_dyn, _, _ = plateau_best
                            if (best_ray[1] < p_dyn - 1e-5) or (
                                abs(best_ray[1] - p_dyn) <= 1e-5
                                and float(np.linalg.norm(best_ray[0])) < float(np.linalg.norm(p_cd))
                            ):
                                plateau_best = best_ray

                if plateau_best is not None:
                    cum_delta, cur_dyn_pen, cur_stat_pen, cur_hits = plateau_best
                    products["hands"][side]["wrist"][0, :3, 3] = orig_wrist0[:3, 3] + cum_delta
                    _set_scene_t0_state(model, data, document, products, mapping, records)
                else:
                    products["hands"][side]["wrist"][0, :3, 3] = orig_wrist0[:3, 3] + cum_delta
                    _set_scene_t0_state(model, data, document, products, mapping, records)
                    break

        shift_norm = float(np.linalg.norm(cum_delta))
        if shift_norm > 1e-7:
            # Apply smooth C1 half-cosine prefix blend from t=0 (restoring frame 0 first, then blending)
            wrist_track = products["hands"][side]["wrist"]
            wrist_track[0] = orig_wrist0
            phase = np.clip(clock / max(blend_dur, 1e-4), 0.0, 1.0)
            w_hold = 0.5 * (1.0 + np.cos(np.pi * phase))
            active = w_hold > 0.0
            if np.any(active):
                idx = np.flatnonzero(active)
                wrist_track[idx, :3, 3] += w_hold[idx, None] * cum_delta[None, :]
            wrist_track[0, :3, 3] = orig_wrist0[:3, 3] + cum_delta
            any_applied = True

        by_side[side] = {
            "applied": bool(shift_norm > 1e-7),
            "initial_max_pen_m": round(float(init_dyn_pen), 6),
            "final_max_pen_m": round(float(cur_dyn_pen), 6),
            "initial_static_pen_m": round(float(init_stat_pen), 6),
            "final_static_pen_m": round(float(cur_stat_pen), 6),
            "worst_pair_init": worst_pair_init,
            "wrist_shift_m": round(shift_norm, 6),
            "wrist_delta_m": [round(float(x), 6) for x in cum_delta.tolist()],
            "blend_duration_s": round(blend_dur, 4),
        }

    return {"applied": any_applied, "stage3_mode": str(stage3_mode), "by_side": by_side}


__all__ = ["ensure_t0_hand_object_clearance"]
