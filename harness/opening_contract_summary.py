"""Read-only SSOT extractors for frozen acceptance thresholds and MuJoCo contact physics summaries.

Shared by both Production ``harness/opening_baseline.py`` and Research Eval ``harness/research/_worker.py``.
Design guarantees:
- Zero arbitrary constants: every tolerance/limit comes directly from the frozen contract JSONs or
  compiled ``mujoco.MjModel`` arrays.
- Zero hardware/anatomy/task/object prose leakage: strips free-text ``threshold_source`` fields,
  sanitizes metric/unit tokens against blind-word and hardware-brand patterns, and uses strictly
  anonymous ``chain_id`` / integer ``geom_id`` identifiers.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import mujoco

from harness.verifier import _FORBIDDEN_BLIND_FINGER_COUNT_RE, _FORBIDDEN_BLIND_WORDS_RE

_BLIND_AND_BRAND_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sharpa(?:[ _-]wave)?(?:[ _-]se)?|shadow(?:[ _-]?hand)?|allegro(?:[ _-]?hand)?|inspire(?:[ _-]?hand)?|"
    r"curls?|spreads?|pinch(?:es|ing)?|approach(?:es|ing|ed)?|close_grasp|"
    r"grasp(?:s|ed|ing)?|grip(?:s|ped|ping)?|squeeze(?:s|d|ing)?|"
    r"thumb|index|middle|ring|pinky|digit_?\d+|"
    r"spoon|mug|cup|bowl"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _round_finite_list(vals: Sequence[Any], digits: int = 6) -> list[float]:
    out: list[float] = []
    for x in vals:
        fv = _finite_float_or_none(x)
        if fv is None:
            return []
        out.append(round(fv, digits))
    return out


def _sanitize_blind_token(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    text = _BLIND_AND_BRAND_TOKEN_RE.sub("[REDACTED]", text)
    text = _FORBIDDEN_BLIND_WORDS_RE.sub("[REDACTED]", text)
    text = _FORBIDDEN_BLIND_FINGER_COUNT_RE.sub("[REDACTED]", text)
    return text


def _extract_geom_contact_params(model: mujoco.MjModel, gid: int) -> dict[str, Any]:
    return {
        "condim": int(model.geom_condim[gid]),
        "friction": _round_finite_list(model.geom_friction[gid, :3]),
        "solref": _round_finite_list(model.geom_solref[gid, :2]),
        "solimp": _round_finite_list(model.geom_solimp[gid, :5]),
    }


def _active_collision_geoms_for_body(model: mujoco.MjModel, bid: int) -> list[int]:
    if not (0 <= bid < int(model.nbody)):
        return []
    gadr = int(model.body_geomadr[bid])
    gnum = int(model.body_geomnum[bid])
    out: list[int] = []
    for gid in range(gadr, gadr + gnum):
        if int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0:
            out.append(int(gid))
    return out


def extract_compact_phases(
    phase_contract: Mapping[str, Any] | None,
    *,
    max_items: int = 24,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Extract compact, blind-word-clean phase schedule via ``workbench.telemetry._extract_contract_phase_entries``."""
    if not isinstance(phase_contract, Mapping):
        return [], 0, False
    from workbench.telemetry import _extract_contract_phase_entries

    raw = [p for p in _extract_contract_phase_entries(phase_contract) if isinstance(p, Mapping)]
    total = len(raw)
    cap = max(1, int(max_items))
    truncated = total > cap
    out: list[dict[str, Any]] = []
    for p in raw[:cap]:
        tr = p.get("reference_times_s")
        t0 = _finite_float_or_none(tr[0]) if isinstance(tr, (list, tuple)) and len(tr) == 2 else None
        t1 = _finite_float_or_none(tr[1]) if isinstance(tr, (list, tuple)) and len(tr) == 2 else None
        out.append({
            "phase_id": p.get("phase_id"),
            "entity": p.get("entity"),
            "hands": list(p.get("hands") or ()),
            "role": p.get("role"),
            "reference_times_s": [round(t0, 6), round(t1, 6)] if (t0 is not None and t1 is not None) else None,
        })
    return out, total, truncated


def build_acceptance_contract_summary(
    *,
    native_contract: Mapping[str, Any] | None = None,
    evaluation_contract: Mapping[str, Any] | None = None,
    phase_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract compact, blind-word-clean numeric acceptance tolerances from frozen contracts."""
    entity_tolerances: dict[str, dict[str, float]] = {}
    passive_joint_tolerances: dict[str, dict[str, Any]] = {}
    if isinstance(native_contract, Mapping):
        raw_ents = native_contract.get("entities")
        if isinstance(raw_ents, Mapping):
            for oid, spec in sorted(raw_ents.items(), key=lambda kv: str(kv[0])):
                if not isinstance(spec, Mapping):
                    continue
                row: dict[str, float] = {}
                for k in (
                    "position_tolerance_m",
                    "rotation_tolerance_rad",
                    "stationary_position_tolerance_m",
                    "stationary_rotation_tolerance_rad",
                ):
                    fv = _finite_float_or_none(spec.get(k))
                    if fv is not None:
                        row[k] = round(fv, 6)
                if row:
                    entity_tolerances[str(oid)] = row
        raw_pjs = native_contract.get("passive_joints")
        if isinstance(raw_pjs, Mapping):
            for jname, jspec in sorted(raw_pjs.items(), key=lambda kv: str(kv[0])):
                if not isinstance(jspec, Mapping):
                    continue
                tol_v = _finite_float_or_none(jspec.get("tolerance"))
                clean_jname = _sanitize_blind_token(jname)
                if tol_v is not None and clean_jname:
                    passive_joint_tolerances[clean_jname] = {
                        "tolerance": round(tol_v, 6),
                        "enforce": bool(jspec.get("enforce", True)),
                    }

    physical_limits: list[dict[str, Any]] = []
    task_conditions: list[dict[str, Any]] = []
    timing_policy: dict[str, Any] = {}
    if isinstance(evaluation_contract, Mapping):
        seen_pl: set[tuple[str, str, float, str]] = set()
        raw_pl = evaluation_contract.get("physical_limits")
        pl_items = raw_pl if isinstance(raw_pl, Sequence) and not isinstance(raw_pl, (str, bytes)) else ()
        for item in pl_items:
            if not isinstance(item, Mapping):
                continue
            metric = _sanitize_blind_token(item.get("metric"))
            comp = str(item.get("comparison") or "").strip()
            val = _finite_float_or_none(item.get("value"))
            unit = _sanitize_blind_token(item.get("unit"))
            if not metric or not comp or val is None:
                continue
            key = (metric, comp, round(val, 6), unit)
            if key in seen_pl:
                continue
            seen_pl.add(key)
            rec: dict[str, Any] = {"metric": metric, "comparison": comp, "value": round(val, 6)}
            if unit:
                rec["unit"] = unit
            physical_limits.append(rec)
        physical_limits.sort(key=lambda r: (r["metric"], r["comparison"], r["value"]))

        if not entity_tolerances:
            seen_tc: set[tuple[str, str, float, str]] = set()
            raw_tc = evaluation_contract.get("task_conditions")
            tc_items = raw_tc if isinstance(raw_tc, Sequence) and not isinstance(raw_tc, (str, bytes)) else ()
            for item in tc_items:
                if not isinstance(item, Mapping):
                    continue
                metric = _sanitize_blind_token(item.get("metric"))
                comp = str(item.get("comparison") or "").strip()
                val = _finite_float_or_none(item.get("value"))
                unit = _sanitize_blind_token(item.get("unit"))
                if not metric or not comp or val is None:
                    continue
                key = (metric, comp, round(val, 6), unit)
                if key in seen_tc:
                    continue
                seen_tc.add(key)
                rec = {"metric": metric, "comparison": comp, "value": round(val, 6)}
                if unit:
                    rec["unit"] = unit
                task_conditions.append(rec)
            task_conditions.sort(key=lambda r: (r["metric"], r["comparison"], r["value"]))

        raw_tp = evaluation_contract.get("timing_policy")
        if isinstance(raw_tp, Mapping):
            if isinstance(raw_tp.get("allow_pause"), bool):
                timing_policy["allow_pause"] = bool(raw_tp["allow_pause"])
            for k in ("min_rate", "max_rate", "max_pause_s", "duration_min_s", "duration_max_s"):
                fv = _finite_float_or_none(raw_tp.get(k))
                if fv is not None:
                    timing_policy[k] = round(fv, 6)

    eff_pc = phase_contract
    if not isinstance(eff_pc, Mapping) and isinstance(native_contract, Mapping):
        cand_pc = native_contract.get("phase_interaction_contract")
        if isinstance(cand_pc, Mapping):
            eff_pc = cand_pc
    breakpoints: set[float] = set()
    if isinstance(eff_pc, Mapping) and isinstance(eff_pc.get("entities"), Mapping):
        for plist in eff_pc["entities"].values():
            if not isinstance(plist, Sequence) or isinstance(plist, (str, bytes)):
                continue
            for ph in plist:
                if not isinstance(ph, Mapping):
                    continue
                ts = ph.get("reference_times_s")
                if isinstance(ts, Sequence) and len(ts) >= 2:
                    t0 = _finite_float_or_none(ts[0])
                    t1 = _finite_float_or_none(ts[1])
                    if t0 is not None:
                        breakpoints.add(round(t0, 6))
                    if t1 is not None:
                        breakpoints.add(round(t1, 6))

    out: dict[str, Any] = {}
    if entity_tolerances:
        out["entity_tolerances"] = entity_tolerances
    if passive_joint_tolerances:
        out["passive_joint_tolerances"] = passive_joint_tolerances
    if task_conditions:
        out["task_conditions"] = task_conditions
    if physical_limits:
        out["physical_limits"] = physical_limits
    if timing_policy:
        out["timing_policy"] = timing_policy
    if breakpoints:
        out["phase_breakpoints_s"] = sorted(breakpoints)
    return out


def build_contact_physics_summary(
    model: mujoco.MjModel | None,
    chains: Sequence[Mapping[str, Any]] = (),
    bound_objects: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Extract solver physics options, anonymous per-chain collision geom IDs, and object contact params."""
    if model is None:
        return {}

    solver: dict[str, Any] = {
        "cone": int(model.opt.cone),
        "integrator": int(model.opt.integrator),
        "timestep_s": round(float(model.opt.timestep), 6),
        "iterations": int(model.opt.iterations),
        "tolerance": float(model.opt.tolerance),
        "impratio": round(float(model.opt.impratio), 6),
        "gravity_m_s2": _round_finite_list(model.opt.gravity[:3]),
    }

    chain_geoms: dict[str, dict[str, Any]] = {}
    for ch in chains:
        if not isinstance(ch, Mapping):
            continue
        cid = str(ch.get("chain_id") or "").strip()
        if not cid:
            continue
        ebid = int(ch.get("endpoint_body_id", -1))
        end_gids = _active_collision_geoms_for_body(model, ebid)
        raw_gids = ch.get("geom_ids") or ()
        coll_gids = [
            int(g)
            for g in raw_gids
            if 0 <= int(g) < int(model.ngeom)
            and (int(model.geom_contype[int(g)]) != 0 or int(model.geom_conaffinity[int(g)]) != 0)
        ]
        if not coll_gids and end_gids:
            coll_gids = list(end_gids)
        entry: dict[str, Any] = {
            "endpoint_body_id": ebid,
            "endpoint_geom_ids": end_gids,
            "collision_geom_ids": coll_gids,
        }
        rep_gid = end_gids[0] if end_gids else (coll_gids[0] if coll_gids else -1)
        if rep_gid >= 0:
            entry["contact"] = _extract_geom_contact_params(model, rep_gid)
        chain_geoms[cid] = entry

    objects_phys: dict[str, dict[str, Any]] = {}
    for obj in bound_objects:
        if not isinstance(obj, Mapping) or "id" not in obj:
            continue
        oid = str(obj["id"]).strip()
        if not oid:
            continue
        raw_bids = obj.get("body_ids")
        if raw_bids is None:
            continue
        bids = sorted({int(b) for b in raw_bids if 0 <= int(b) < int(model.nbody)})
        if not bids:
            continue
        mass_kg = sum(float(model.body_mass[b]) for b in bids)
        explicit_root = obj.get("body_id")
        if isinstance(explicit_root, int) and not isinstance(explicit_root, bool) and 0 <= explicit_root < int(model.nbody):
            root_b = explicit_root
        else:
            root_b = bids[0]
        inertia = _round_finite_list(model.body_inertia[root_b, :3], digits=8)
        coll_gids: list[int] = []
        for b in bids:
            coll_gids.extend(_active_collision_geoms_for_body(model, b))
        obj_entry: dict[str, Any] = {
            "body_ids": bids,
            "mass_kg": round(mass_kg, 6),
            "inertia_diag": inertia,
            "collision_geom_count": len(coll_gids),
        }
        if coll_gids:
            obj_entry["contact"] = _extract_geom_contact_params(model, coll_gids[0])
        objects_phys[oid] = obj_entry

    return {
        "solver": solver,
        "chain_geoms": chain_geoms,
        "objects": objects_phys,
    }


def build_scene_hand_physics_cards(
    model: mujoco.MjModel | None,
    scene: Any = None,
    *,
    dt_s: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """SSOT builder for ``hand_chains`` and ``physics_card`` shared by Production and Research Eval."""
    eff_dt = _finite_float_or_none(dt_s)
    if eff_dt is None and scene is not None:
        eff_dt = _finite_float_or_none(getattr(scene, "dt", None))
    if eff_dt is None and model is not None:
        eff_dt = _finite_float_or_none(getattr(getattr(model, "opt", None), "timestep", None))
    hand_chains: list[dict[str, Any]] = []
    physics_card: dict[str, Any] = {"dt_s": eff_dt}
    if model is None:
        return hand_chains, physics_card

    from workbench._meta_cards import build_chain_kinematics_summary
    from workbench.kin_api import discover_active_chains

    b_hands = getattr(getattr(scene, "b", None), "hands", None) if scene is not None else None
    meta_hands: list[dict[str, Any]] = []
    if isinstance(b_hands, (list, tuple)):
        for bh in b_hands:
            if isinstance(bh, Mapping):
                meta_hands.append(dict(bh))
    chains = discover_active_chains(model, {"hands": meta_hands} if meta_hands else None)
    by_side: dict[str, list[str]] = {}
    for ch in chains:
        side = str(ch.get("side") or "unknown")
        by_side.setdefault(side, []).append(str(ch.get("chain_id") or ch.get("name") or ""))
    for bh in meta_hands:
        side = str(bh.get("side") or "")
        if not side:
            continue
        qadr = bh.get("qadr")
        hand_chains.append({
            "side": side,
            "n_joints": int(len(qadr)) if qadr is not None else None,
            "chain_ids": by_side.get(side, []),
        })
    if not hand_chains and by_side:
        for side, cids in sorted(by_side.items()):
            hand_chains.append({"side": side, "n_joints": None, "chain_ids": cids})

    aids = {str(ch["chain_id"]): [int(a) for a in ch["actuator_ids"] if int(a) >= 0] for ch in chains}
    chain_kin = build_chain_kinematics_summary(model, chains)
    bound_objects = getattr(getattr(scene, "b", None), "objects", ()) or ()
    contact_phys = build_contact_physics_summary(model, chains, bound_objects)
    chain_geoms = contact_phys.get("chain_geoms") or {}
    for hand in hand_chains:
        hand["actuator_ids"] = {cid: aids[cid] for cid in hand["chain_ids"] if cid in aids}
        hand["kinematics"] = {cid: chain_kin[cid] for cid in hand["chain_ids"] if cid in chain_kin}
        if chain_geoms:
            hand["chain_geoms"] = {cid: chain_geoms[cid] for cid in hand["chain_ids"] if cid in chain_geoms}

    physics_card.update(
        hand_order=[str(h["side"]) for h in meta_hands if h.get("side")],
        nu=int(model.nu),
        integrator=int(model.opt.integrator),
        impratio=float(model.opt.impratio),
        object_mass_kg={
            str(o["id"]): sum(float(model.body_mass[b]) for b in sorted({int(x) for x in o["body_ids"]}))
            for o in bound_objects
            if isinstance(o, Mapping) and "id" in o and o.get("body_ids") is not None
        },
        kinematics_frame="root_local",
    )
    if contact_phys:
        physics_card["contact_physics"] = {
            "solver": contact_phys.get("solver") or {},
            "objects": contact_phys.get("objects") or {},
        }
    # Surface compiled passive scalar mechanisms (hinge/slide) on Turn 0 so cold-start solvers
    # immediately route articulated assemblies to 1-DoF mechanism primitives instead of 6D lift.
    monitored_map = getattr(getattr(scene, "b", None), "monitored", None) if scene is not None else None
    if isinstance(monitored_map, Mapping) and monitored_map:
        hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
        pm_rows: list[dict[str, Any]] = []
        for jname, jid_raw in sorted(monitored_map.items(), key=lambda kv: str(kv[0])):
            jid = int(jid_raw)
            if not (0 <= jid < int(model.njnt)):
                continue
            child_bid = int(model.jnt_bodyid[jid])
            dof = int(model.jnt_dofadr[jid])
            is_h = int(model.jnt_type[jid]) == hinge_t
            stiff = float(model.jnt_stiffness[jid])
            damp = float(model.dof_damping[dof])
            fric = float(model.dof_frictionloss[dof])
            j_margin = max(0.0, float(model.jnt_margin[jid]))
            raw_rng = _round_finite_list(model.jnt_range[jid, :2]) if bool(model.jnt_limited[jid]) else None
            phys_rng = None
            if raw_rng is not None and len(raw_rng) == 2:
                lo_r, hi_r = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                if j_margin > 0.0 and (hi_r - lo_r) > 2.0 * j_margin:
                    phys_rng = [round(lo_r + j_margin, 6), round(hi_r - j_margin, 6)]
                else:
                    phys_rng = list(raw_rng)
            prov_map = {}
            if scene is not None and isinstance(getattr(scene, "config", None), Mapping):
                model_cfg = scene.config.get("model")
                if isinstance(model_cfg, Mapping) and isinstance(model_cfg.get("passive_joint_dynamics_provenance"), Mapping):
                    prov_map = model_cfg["passive_joint_dynamics_provenance"]
            j_prov = prov_map.get(jname) if isinstance(prov_map, Mapping) else None
            if isinstance(j_prov, Mapping) and j_prov.get("calibration_status"):
                cal_label = str(j_prov["calibration_status"])
            else:
                cal_label = "unmeasured" if (stiff == 0.0 and damp == 0.0 and fric == 0.0) else "compiled"
            pm_row = {
                "joint_id": jid,
                "joint_name": _sanitize_blind_token(jname),
                "joint_type": "hinge" if is_h else "slide",
                "unit": "rad" if is_h else "m",
                "body_id": child_bid,
                "body_name": _sanitize_blind_token(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, child_bid) or f"body_{child_bid}"),
                "range": raw_rng,
                "physical_range": phys_rng,
                "limit_margin": round(j_margin, 6),
                "stiffness": round(stiff, 6),
                "damping": round(damp, 6),
                "frictionloss": round(fric, 6),
                "passive_dynamics_calibration": cal_label,
            }
            if isinstance(j_prov, Mapping) and j_prov.get("basis"):
                pm_row["passive_dynamics_basis"] = str(j_prov["basis"])
            pm_rows.append(pm_row)
        if pm_rows:
            physics_card["passive_mechanisms"] = pm_rows
    return hand_chains, physics_card


def build_source_trust_summary(
    provenance_doc: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build SSOT 3-tier ``source_trust`` block strictly from ``resolve_hand_reference_provenance`` output.

    - Track-1 Optical Mocap (``hand_3d_gt_available=True``): ``hand_prior="mocap_gt"`` (zero behavior change).
    - Track-2/3 Estimated (``hand_3d_gt_available=False``): ``hand_prior="monocular_weak_prior"`` with explicit
      blind-word-sanitized guidance anchoring placement & posture on Real RGB + physics contact balance.
    """
    prov = provenance_doc if isinstance(provenance_doc, Mapping) else {}
    raw_gt = prov.get("hand_3d_gt_available")
    hand_gt = True if raw_gt is None else bool(raw_gt)
    raw_prov = _sanitize_blind_token(prov.get("provenance") or ("optical_mocap" if hand_gt else "monocular_rgb_estimated"))
    raw_src = _sanitize_blind_token(prov.get("source") or "default_optical_mocap")

    if hand_gt:
        return {
            "scene_geometry": "frozen_verified",
            "object_track": "target_anchor",
            "hand_prior": "mocap_gt",
            "hand_3d_gt_available": True,
            "provenance": raw_prov or "optical_mocap",
            "provenance_source": raw_src or "default_optical_mocap",
        }
    return {
        "scene_geometry": "frozen_verified",
        "object_track": "target_anchor",
        "hand_prior": "monocular_weak_prior",
        "hand_3d_gt_available": False,
        "provenance": raw_prov or "monocular_rgb_estimated",
        "provenance_source": raw_src or "estimated",
        "guidance": _sanitize_blind_token(
            "Scene geometry/worktop are frozen_verified and object_track is target_anchor; "
            "3D hand_prior is monocular/estimated (weak prior) — anchor contact placement & whole-hand "
            "posture on Real RGB + physics contact balance rather than chasing Stage-3 hand drift."
        ),
    }


def format_opening_checkup_lines(opening_summary: Mapping[str, Any]) -> list[str]:
    """Pure deterministic 3-line Turn-0 checkup formatted strictly from existing ``opening_summary`` fields.

    Zero secondary physics/simulation computation; shared SSOT across Production Pass-2 and Research Lab A/B.
    """
    if not isinstance(opening_summary, Mapping):
        return []

    st = opening_summary.get("source_trust") if isinstance(opening_summary.get("source_trust"), Mapping) else {}
    ep = opening_summary.get("evidence_preflight") if isinstance(opening_summary.get("evidence_preflight"), Mapping) else {}
    hand_prior = _sanitize_blind_token(st.get("hand_prior") or "mocap_gt")
    scene_geo = _sanitize_blind_token(st.get("scene_geometry") or "frozen_verified")
    obj_anchor = _sanitize_blind_token(st.get("object_track") or "target_anchor")
    mod_parts: list[str] = []
    if ep.get("modality"):
        mod_parts.append(f"modality={_sanitize_blind_token(ep['modality'])}")
    if ep.get("evidence_tier"):
        mod_parts.append(f"tier={_sanitize_blind_token(ep['evidence_tier'])}")
    mod_suffix = f" ({', '.join(mod_parts)})" if mod_parts else ""
    prior_note = (
        " [trust Real RGB + physics balance over Stage-3 hand drift]"
        if st.get("hand_3d_gt_available") is False
        else ""
    )
    line1 = (
        f"1) Source & Trust: scene={scene_geo}, object_track={obj_anchor}, "
        f"hand_prior={hand_prior}{mod_suffix}{prior_note}"
    )

    objs = [str(o) for o in (opening_summary.get("objects") or ()) if str(o).strip()]
    pc = opening_summary.get("physics_card") if isinstance(opening_summary.get("physics_card"), Mapping) else {}
    pms = pc.get("passive_mechanisms") if isinstance(pc.get("passive_mechanisms"), Sequence) else ()
    pm_tags: list[str] = []
    for pm in pms:
        if isinstance(pm, Mapping):
            jn = _sanitize_blind_token(pm.get("joint_name") or pm.get("joint_id") or "joint")
            jt = _sanitize_blind_token(pm.get("joint_type") or "joint")
            pm_tags.append(f"{jn}:{jt}")
    if not pm_tags:
        ac = opening_summary.get("acceptance_contract") if isinstance(opening_summary.get("acceptance_contract"), Mapping) else {}
        pj_tols = ac.get("passive_joint_tolerances") if isinstance(ac.get("passive_joint_tolerances"), Mapping) else {}
        pm_tags = [_sanitize_blind_token(k) for k in sorted(pj_tols.keys())]
    mech_str = f"passive_joints=[{', '.join(pm_tags)}]" if pm_tags else "passive_joints=none(rigid)"

    hcs = opening_summary.get("hand_chains") if isinstance(opening_summary.get("hand_chains"), Sequence) else ()
    hand_strs: list[str] = []
    for hc in hcs:
        if isinstance(hc, Mapping) and hc.get("side"):
            cids = [str(c) for c in (hc.get("chain_ids") or ()) if str(c).strip()]
            hand_strs.append(f"{hc['side']}({len(cids)}ch)")
    hand_summary = ", ".join(hand_strs) if hand_strs else "none"
    line2 = (
        f"2) Scene & Kinematics: objects=[{', '.join(objs)}], "
        f"{mech_str}, hands=[{hand_summary}]"
    )

    be = opening_summary.get("baseline_eval") if isinstance(opening_summary.get("baseline_eval"), Mapping) else None
    tc = opening_summary.get("task_clock") if isinstance(opening_summary.get("task_clock"), Mapping) else {}
    win_raw = tc.get("short_window_s")
    win_str = (
        f"[{float(win_raw[0]):.2f}..{float(win_raw[1]):.2f}s]"
        if isinstance(win_raw, (list, tuple)) and len(win_raw) == 2
        else (
            f"[{float(tc.get('start_reference_s') or 0.0):.2f}..{float(tc.get('task_end_reference_s') or 0.0):.2f}s]"
            if tc.get("task_end_reference_s") is not None
            else "window=unknown"
        )
    )
    if be is not None:
        qual = be.get("qualified")
        bref = be.get("batch_ref")
        ff = be.get("first_failure") if isinstance(be.get("first_failure"), Mapping) else {}
        if qual is True:
            b_state = f"qualified=true (reuse via ctx.load_batch({bref!r}))" if bref else "qualified=true"
        else:
            ft = ff.get("reference_time_s")
            fk = _sanitize_blind_token(ff.get("kind") or ff.get("reason") or "failed")
            ft_s = f"@t={float(ft):.3f}s" if _finite_float_or_none(ft) is not None else ""
            b_state = (
                f"qualified=false first_failure={fk}{ft_s} (reuse via ctx.load_batch({bref!r}))"
                if bref
                else f"qualified=false first_failure={fk}{ft_s}"
            )
    else:
        skip_r = opening_summary.get("baseline_skipped_reason")
        b_state = f"pending ({_sanitize_blind_token(skip_r)})" if skip_r else "pending (run ctx.eval_native([ctx.base()]))"
    line3 = f"3) Baseline Status: {win_str} -> {b_state}"
    return [line1, line2, line3]


__all__ = [
    "build_acceptance_contract_summary",
    "build_contact_physics_summary",
    "build_scene_hand_physics_cards",
    "build_source_trust_summary",
    "extract_compact_phases",
    "format_opening_checkup_lines",
]
