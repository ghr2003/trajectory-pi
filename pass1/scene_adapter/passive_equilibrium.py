"""First-principles passive-joint minimum dry-friction lower bound from stationary gravity equilibrium.

Why this module exists (root-cause physics):
- Layer-A auto-discovery leaves passive joint dynamics unmeasured (``frictionloss=0, damping=0``).
- When a passive slide or hinge rests inside its free travel range (not resting on a hard stop
  and not supported by table/sibling contact) under a non-zero tangential gravity component
  (e.g. a tilted drawer slide with ``|qfrc_bias| = 0.013 N`` or a cantilevered crank with
  ``|qfrc_bias| = 0.58 mN*m``), zero Coulomb friction causes immediate unhanded gravity drift
  before any hand approaches.
- Conversely, hinged lids seated against a hard stop (laptops) or resting on a support surface
  have their gravity bias balanced by ``qfrc_constraint`` and need NO added friction.

Design guarantees (red-team audited):
1. **Single SSOT invoked before final ``scene.xml`` write** in both ``compile_scene_model`` and
   ``geometry_preflight`` — guaranteeing ``scene.xml``, ``scene.mjb``, ``cached_native_model``,
   ``calibrate_initial_state``, and downstream ``Scene`` stay bitwise synchronized.
2. **Exact net unbalanced generalized force** (subtracts hard-stop and contact support):
   ``tau_unbal = (qfrc_bias - qfrc_passive) - qfrc_constraint`` after settling the parent base
   with the passive joint locked so free-base drop impacts or unstable tipping bases cannot
   corrupt the passive joint equilibrium estimate.
3. **No circular mobility self-certification**: computes an explicit hand-actuable upper cap
   from compiled child lever arm ``L_max`` and deployment force budget ``F_budget``, and passes
   that explicit ``probe_effort`` to ``audit_passive_joint_mobility`` (never ``probe_effort=None``).
   If required static friction exceeds the hand-actuable cap, fails closed cleanly instead of
   either silently clamping or gluing the joint shut.
4. **Honest provenance**: never mutates upstream Stage-1 ``MECHANISM_SPEC.json`` and never labels
   an equilibrium lower bound as ``"compiled"`` / hardware-measured — always tags
   ``"equilibrium_lower_bound_unmeasured_true_friction"``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .mobility_check import audit_passive_joint_mobility


PASSIVE_EQUILIBRIUM_SCHEMA = "pass1.passive_joint_equilibrium_audit.v1"
EQUILIBRIUM_PROVENANCE_TAG = "equilibrium_lower_bound_unmeasured_true_friction"


@dataclass(frozen=True)
class PassiveEquilibriumConfig:
    """Publicly auditable configuration for stationary gravity-equilibrium friction lower bounds."""

    enabled: bool = True
    # Safety factor above exact net unbalanced gravity generalized force to absorb implicitfast
    # complementarity micro-slip and minor parent settle tilt (verified via full free settle).
    safety_factor: float = 1.25
    # Maximum fraction of deployed single-hand preview force budget allowed to be consumed by
    # passive dry friction (leaves >= 75% hand force margin to overcome gravity + accelerate).
    hand_force_cap_fraction: float = 0.25
    # Fallback hand force budget (N) when deployment omits coupling_policy.preview.max_force_n.
    default_hand_force_budget_n: float = 25.0
    # Quiet-phase motion speed floors for selecting stationary reference samples.
    quiet_vel_tol_rad_s: float = 0.02
    quiet_vel_tol_m_s: float = 0.005
    min_quiet_duration_s: float = 0.20
    # Free-settle probe durations (s). 0.40s allows parent + resting payloads to settle before
    # measuring steady-state locked joint holding force over the second half of the settle window.
    parent_settle_s: float = 0.40
    drift_probe_s: float = 0.50
    verify_settle_s: float = 1.00
    # Maximum allowed parent-base translation (m) and rotation (rad) drift during settle before
    # judging parent base unstable (prevents masking tipping/unbalanced parent bases with joint friction).
    max_parent_settle_drift_m: float = 0.020
    max_parent_settle_rot_rad: float = 0.100
    # Minimum drift threshold fallback when initial_calibration omits joint/slide bounds.
    default_hinge_drift_trigger_rad: float = 0.020
    default_slide_drift_trigger_m: float = 0.005

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_passive_equilibrium_config(document: Mapping[str, Any] | None) -> PassiveEquilibriumConfig:
    """Parse optional ``physics.passive_joint_equilibrium`` overrides from the scene document."""
    doc = document if isinstance(document, Mapping) else {}
    phys = doc.get("physics") if isinstance(doc.get("physics"), Mapping) else {}
    raw = phys.get("passive_joint_equilibrium")
    if raw is None:
        return PassiveEquilibriumConfig()
    if raw is False:
        return PassiveEquilibriumConfig(enabled=False)
    if raw is True:
        return PassiveEquilibriumConfig(enabled=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"physics.passive_joint_equilibrium must be bool or object, got {type(raw).__name__}")
    base = PassiveEquilibriumConfig().to_dict()
    for k, v in raw.items():
        if k not in base:
            raise ValueError(f"Unknown passive_joint_equilibrium option: {k!r}")
        base[k] = v
    cfg = PassiveEquilibriumConfig(**base)
    if cfg.safety_factor < 1.0 or not math.isfinite(cfg.safety_factor):
        raise ValueError(f"passive_joint_equilibrium.safety_factor must be >= 1.0, got {cfg.safety_factor!r}")
    if not (0.0 < cfg.hand_force_cap_fraction <= 1.0):
        raise ValueError(f"hand_force_cap_fraction must be in (0, 1], got {cfg.hand_force_cap_fraction!r}")
    return cfg


def _discover_unhanded_quiet_indices(
    *,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    parent_entity: str,
    q_ref: np.ndarray,
    time_s: np.ndarray,
    is_hinge: bool,
    cfg: PassiveEquilibriumConfig,
) -> list[int]:
    """Extract frame indices where parent entity has NO hand contact and passive joint is stationary.

    Reads strictly from ``document['authoring_state']['spec']['semantic_spec']['entities']``
    (or preflight ``products['entity_phases']``), NEVER from ``products['phase_interaction_contract']``,
    so ``assemble()`` and ``convert()`` always compute identical quiet windows.
    """
    n = len(q_ref)
    if n == 0 or len(time_s) != n:
        return [0] if n > 0 else []

    frames = np.asarray(products.get("frames") if products.get("frames") is not None else np.arange(n), dtype=np.int64)
    # Build boolean mask of frames with NO declared hand contact on parent_entity.
    no_hand = np.ones(n, dtype=bool)
    phases_src = None
    auth = document.get("authoring_state") if isinstance(document.get("authoring_state"), Mapping) else {}
    spec = auth.get("spec") if isinstance(auth.get("spec"), Mapping) else {}
    sem = spec.get("semantic_spec") if isinstance(spec.get("semantic_spec"), Mapping) else {}
    sem_ents = sem.get("entities") if isinstance(sem.get("entities"), Mapping) else {}
    if parent_entity in sem_ents and isinstance(sem_ents[parent_entity], Mapping):
        phases_src = sem_ents[parent_entity].get("phases")
    if phases_src is None:
        ep = products.get("entity_phases")
        if isinstance(ep, Mapping) and parent_entity in ep:
            phases_src = ep[parent_entity].get("phases") if isinstance(ep[parent_entity], Mapping) else ep[parent_entity]

    if isinstance(phases_src, Sequence) and phases_src:
        no_hand[:] = False
        for ph in phases_src:
            if not isinstance(ph, Mapping):
                continue
            # Production semantic_spec schema uses `hand_interactions` and `source_frames: [s, e]`.
            inter = ph.get("hand_interactions")
            if inter is None:
                inter = []
            has_hand = False
            for row in inter:
                if isinstance(row, Mapping):
                    h = row.get("hand") or row.get("actor")
                    if h:
                        has_hand = True
                        break
                elif isinstance(row, str) and row:
                    has_hand = True
                    break
            if has_hand or bool(ph.get("ballistic", False)):
                continue
            sf = ph.get("source_frames")
            if isinstance(sf, Sequence) and len(sf) == 2:
                mask = (frames >= int(sf[0])) & (frames <= int(sf[1]))
                no_hand |= mask
            elif ph.get("start_time_s") is not None and ph.get("end_time_s") is not None:
                mask = (time_s >= float(ph["start_time_s"]) - 1e-6) & (time_s <= float(ph["end_time_s"]) + 1e-6)
                no_hand |= mask

    # Also check passive joint velocity is below quiet threshold.
    vel_tol = cfg.quiet_vel_tol_rad_s if is_hinge else cfg.quiet_vel_tol_m_s
    if n >= 2:
        dt = np.maximum(np.diff(time_s), 1e-6)
        dq = np.abs(np.diff(q_ref)) / dt
        vel = np.empty(n, dtype=np.float64)
        vel[0] = dq[0]
        vel[-1] = dq[-1]
        if n > 2:
            vel[1:-1] = np.maximum(dq[:-1], dq[1:])
        quiet = no_hand & (vel <= vel_tol)
    else:
        quiet = no_hand.copy()

    # Keep contiguous runs lasting >= min_quiet_duration_s (always keep frame 0 if quiet[0]).
    selected: list[int] = []
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and quiet[j + 1]:
            j += 1
        dur = float(time_s[j] - time_s[i])
        if dur >= cfg.min_quiet_duration_s or (i == 0 and (j - i + 1) >= 2):
            # Sample start, midpoint, and end of quiet run (bounded evaluation count).
            pts = sorted({i, (i + j) // 2, j})
            selected.extend(pts)
        i = j + 1

    if not selected and bool(no_hand[0]):
        selected = [0]

    # When parent_entity rests in the environment at reset (t=0), unconditionally include frame 0
    # in quiet_indices so slight monocular frame-0 velocity jitter never causes calibrate_initial_state
    # to skip frame-0 gravity-equilibrium friction calibration and collapse an open lid/arm at t=0.
    doc_ents = document.get("entities") if isinstance(document.get("entities"), Mapping) else {}
    ent_cfg = doc_ents.get(parent_entity) if isinstance(doc_ents.get(parent_entity), Mapping) else {}
    init_sup = ent_cfg.get("initial_support") if isinstance(ent_cfg.get("initial_support"), Mapping) else {}
    if str(init_sup.get("mode") or "").strip().lower() == "environment":
        if 0 not in selected:
            selected = [0, *selected]
    return sorted(set(selected))[:8]


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic rotation angle (rad) between two unit quaternions [w, x, y, z]."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    dot = min(1.0, abs(float(np.dot(a / na, b / nb))))
    return float(2.0 * math.acos(dot))


def _park_non_object_mocap_and_robot_bodies(model: mujoco.MjModel, data: mujoco.MjData, object_root_bids: set[int]) -> None:
    """Move all mocap/robot-hand bodies uniformly upward (matching mobility_check.py) so weld constraints stay strain-free."""
    park_z_base = max(10.0, 20.0 * float(model.stat.extent)) if math.isfinite(float(model.stat.extent)) else 10.0
    parked_mocap_z: dict[int, float] = {}
    park_slot = 0
    free_t = int(mujoco.mjtJoint.mjJNT_FREE)
    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) != free_t:
            continue
        bid = int(model.jnt_bodyid[j])
        if bid in object_root_bids:
            continue
        qadr = int(model.jnt_qposadr[j])
        dz = park_z_base + float(park_slot) * 2.0
        data.qpos[qadr + 2] += dz
        for eq_i in range(int(model.neq)):
            eq_ot = int(model.eq_objtype[eq_i])
            if eq_ot == int(mujoco.mjtObj.mjOBJ_BODY):
                b1 = int(model.eq_obj1id[eq_i])
                b2 = int(model.eq_obj2id[eq_i])
            elif eq_ot == int(mujoco.mjtObj.mjOBJ_SITE):
                s1 = int(model.eq_obj1id[eq_i])
                s2 = int(model.eq_obj2id[eq_i])
                b1 = int(model.site_bodyid[s1]) if 0 <= s1 < int(model.nsite) else -1
                b2 = int(model.site_bodyid[s2]) if 0 <= s2 < int(model.nsite) else -1
            else:
                continue
            if b1 == bid and 0 < b2 < int(model.nbody) and int(model.body_mocapid[b2]) >= 0:
                parked_mocap_z[int(model.body_mocapid[b2])] = dz
            elif b2 == bid and 0 < b1 < int(model.nbody) and int(model.body_mocapid[b1]) >= 0:
                parked_mocap_z[int(model.body_mocapid[b1])] = dz
        # Also match site_position_6dof actuators (mjTRN_SITE linking hand site -> mocap refsite)
        # so wrist position drivers park with zero strain alongside their free hand body (P2-B8).
        site_trn = int(mujoco.mjtTrn.mjTRN_SITE)
        for act_i in range(int(model.nu)):
            if int(model.actuator_trntype[act_i]) != site_trn:
                continue
            s1 = int(model.actuator_trnid[act_i, 0])
            s2 = int(model.actuator_trnid[act_i, 1])
            b1 = int(model.site_bodyid[s1]) if 0 <= s1 < int(model.nsite) else -1
            b2 = int(model.site_bodyid[s2]) if 0 <= s2 < int(model.nsite) else -1
            if b1 == bid and 0 < b2 < int(model.nbody) and int(model.body_mocapid[b2]) >= 0:
                parked_mocap_z[int(model.body_mocapid[b2])] = dz
            elif b2 == bid and 0 < b1 < int(model.nbody) and int(model.body_mocapid[b1]) >= 0:
                parked_mocap_z[int(model.body_mocapid[b1])] = dz
        park_slot += 1

    for bid in range(1, int(model.nbody)):
        mid = int(model.body_mocapid[bid])
        if mid >= 0 and bid not in object_root_bids and mid not in parked_mocap_z:
            parked_mocap_z[mid] = park_z_base + float(park_slot) * 2.0
            park_slot += 1

    if int(model.nmocap) > 0:
        mujoco.mj_forward(model, data)
        for bid in range(1, int(model.nbody)):
            mid = int(model.body_mocapid[bid])
            if mid >= 0:
                mp = np.asarray(data.xpos[bid], dtype=np.float64).copy()
                if mid in parked_mocap_z:
                    mp[2] += parked_mocap_z[mid]
                data.mocap_pos[mid] = mp
                data.mocap_quat[mid] = data.xquat[bid]
    if int(model.nu) > 0:
        data.ctrl[:] = 0.0


def _compute_child_lever_arm_m(model: mujoco.MjModel, data: mujoco.MjData, jid: int, child_bid: int) -> float:
    """Compute maximum physical lever arm from hinge axis to child collision/body geometry (m)."""
    if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
        return 1.0
    anchor = np.asarray(data.xanchor[jid], dtype=np.float64)
    axis = np.asarray(data.xaxis[jid], dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-15)

    max_r = 0.0
    # Inspect all collision geoms attached to child_bid (and descendants).
    desc: set[int] = set()
    for b in range(int(model.nbody)):
        cur = b
        while cur > 0:
            if cur == child_bid:
                desc.add(b)
                break
            cur = int(model.body_parentid[cur])

    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) not in desc:
            continue
        if not (int(model.geom_contype[gid]) or int(model.geom_conaffinity[gid])):
            continue
        if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            v0 = int(model.mesh_vertadr[mid])
            vn = int(model.mesh_vertnum[mid])
            verts_local = model.mesh_vert[v0 : v0 + vn]
            rmat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
            pts_w = verts_local @ rmat.T + gpos[None, :]
            rel = pts_w - anchor[None, :]
            perp = rel - np.outer(rel @ axis, axis)
            r_g = float(np.max(np.linalg.norm(perp, axis=1))) if len(perp) else 0.0
            max_r = max(max_r, r_g)
        else:
            gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
            rel = gpos - anchor
            perp = rel - float(np.dot(rel, axis)) * axis
            r_g = float(np.linalg.norm(perp)) + float(model.geom_rbound[gid])
            max_r = max(max_r, r_g)

    if max_r <= 1e-6:
        # Fallback to CoM distance from axis.
        com = np.asarray(data.xipos[child_bid], dtype=np.float64)
        rel = com - anchor
        perp = rel - float(np.dot(rel, axis)) * axis
        max_r = max(float(np.linalg.norm(perp)), 0.01)
    return float(max_r)


def compute_passive_joint_explicit_probe_effort(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    jid: int,
    child_bid: int,
    *,
    force_budget_n: float,
    lever_arm_m: float | None = None,
) -> tuple[float, float]:
    """SSOT single-hand explicit mobility probe effort shared by Stage-3 passive_equilibrium and Stage-F verifier.

    Returns ``(explicit_probe_effort, resolved_lever_arm_m)``.
    """
    is_hinge = int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE)
    if lever_arm_m is not None and math.isfinite(float(lever_arm_m)) and float(lever_arm_m) > 0.0:
        eff_lever = float(lever_arm_m) if is_hinge else 1.0
    else:
        eff_lever = _compute_child_lever_arm_m(model, data, jid, child_bid) if is_hinge else 1.0
    return float(force_budget_n) * float(eff_lever) * 0.5, float(eff_lever)


def resolve_hand_force_budget_n(
    document: Mapping[str, Any] | None,
    cfg: PassiveEquilibriumConfig | None = None,
) -> tuple[float, str]:
    """Public SSOT wrapper resolving single-hand preview force budget from scene document or DEPLOYMENT.json."""
    if isinstance(document, Mapping):
        # Support both flattened scene document and nested DEPLOYMENT.json (backend.scene_adapter.*).
        backend = document.get("backend") if isinstance(document.get("backend"), Mapping) else document
        sa = backend.get("scene_adapter") if isinstance(backend.get("scene_adapter"), Mapping) else backend
        cfg_src = (
            document
            if isinstance(document.get("physics"), Mapping)
            else (sa if isinstance(sa.get("physics"), Mapping) else backend)
        )
        eff_cfg = cfg if cfg is not None else resolve_passive_equilibrium_config(cfg_src)
        if "reference_config" not in document:
            if isinstance(sa.get("reference_config"), Mapping):
                return _resolve_hand_force_budget_n({"reference_config": sa["reference_config"]}, eff_cfg)
            if isinstance(backend.get("reference_config"), Mapping):
                return _resolve_hand_force_budget_n({"reference_config": backend["reference_config"]}, eff_cfg)
        return _resolve_hand_force_budget_n(document, eff_cfg)
    eff_cfg = cfg if cfg is not None else resolve_passive_equilibrium_config({})
    return float(eff_cfg.default_hand_force_budget_n), "default_single_hand_preview_budget_25N"


def _resolve_hand_force_budget_n(document: Mapping[str, Any], cfg: PassiveEquilibriumConfig) -> tuple[float, str]:
    # Production scene documents place coupling_policy under reference_config.coupling_policy.
    ref_cfg = document.get("reference_config") if isinstance(document.get("reference_config"), Mapping) else {}
    rc_cp = ref_cfg.get("coupling_policy") if isinstance(ref_cfg.get("coupling_policy"), Mapping) else {}
    rc_prev = rc_cp.get("preview") if isinstance(rc_cp.get("preview"), Mapping) else {}
    if rc_prev.get("max_force_n") is not None:
        val = float(rc_prev["max_force_n"])
        if math.isfinite(val) and val > 0.0:
            return val, "reference_config.coupling_policy.preview.max_force_n"
    cp = document.get("coupling_policy") if isinstance(document.get("coupling_policy"), Mapping) else {}
    prev = cp.get("preview") if isinstance(cp.get("preview"), Mapping) else {}
    if prev.get("max_force_n") is not None:
        val = float(prev["max_force_n"])
        if math.isfinite(val) and val > 0.0:
            return val, "coupling_policy.preview.max_force_n"
    dep = document.get("deployment") if isinstance(document.get("deployment"), Mapping) else {}
    if isinstance(dep.get("coupling_policy"), Mapping):
        dp = dep["coupling_policy"].get("preview")
        if isinstance(dp, Mapping) and dp.get("max_force_n") is not None:
            val = float(dp["max_force_n"])
            if math.isfinite(val) and val > 0.0:
                return val, "deployment.coupling_policy.preview.max_force_n"
    return float(cfg.default_hand_force_budget_n), "default_single_hand_preview_budget_25N"


def _set_scene_frame_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    mapping: Mapping[str, Any],
    frame_idx: int,
    object_root_bids: set[int],
    pj_qadrs: Sequence[int],
    pj_positions_row: np.ndarray | None,
) -> None:
    mujoco.mj_resetData(model, data)
    fit = products["fit"]
    fit_ids = list(map(str, fit["object_ids"]))
    for entity, spec in document["entities"].items():
        if mapping[entity]["kind"] != "free":
            continue
        bid = int(model.body(mapping[entity]["body_name"]).id)
        jid = int(model.body_jntadr[bid])
        if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        pose = np.asarray(fit["T_world_object"][fit_ids.index(spec["asset_id"]), frame_idx], dtype=np.float64)
        qadr = int(model.jnt_qposadr[jid])
        data.qpos[qadr : qadr + 3] = pose[:3, 3]
        quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).reshape(9))
        data.qpos[qadr + 3 : qadr + 7] = quat
    if pj_positions_row is not None and len(pj_qadrs) == len(pj_positions_row):
        for qadr, qv in zip(pj_qadrs, pj_positions_row):
            if int(qadr) >= 0:
                data.qpos[int(qadr)] = float(qv)
    _park_non_object_mocap_and_robot_bodies(model, data, object_root_bids)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def calibrate_passive_joint_equilibrium_xml(
    tree: ET.Element,
    model_folder: Path,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    mapping: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute & install first-principles passive joint minimum dry-friction bounds directly on ``tree``.

    Must be invoked BEFORE writing the final ``scene.xml`` and compiling the final ``MjModel``
    so XML, MJB, initial calibration, and downstream runtime share the exact same model.
    """
    cfg = resolve_passive_equilibrium_config(document)
    if not cfg.enabled:
        return {"schema": PASSIVE_EQUILIBRIUM_SCHEMA, "enabled": False, "joints": {}, "provenance": {}}

    # Locate candidate passive joints in XML (rgb_part_joint_* with hinge/slide and frictionloss == 0).
    xml_joints: dict[str, ET.Element] = {}
    for el in tree.iter("joint"):
        jname = str(el.get("name") or "")
        jtype = str(el.get("type") or "")
        if jname.startswith("rgb_part_joint_") and jtype in ("hinge", "slide"):
            xml_joints[jname] = el

    if not xml_joints:
        return {"schema": PASSIVE_EQUILIBRIUM_SCHEMA, "enabled": True, "joints": {}, "provenance": {}}

    # Write temporary draft XML inside model_folder (so relative assets/ paths resolve identically),
    # compile temporary MjModel, and ALWAYS remove the temp file in finally.
    with tempfile.NamedTemporaryFile(
        prefix=".passive_eq_draft_",
        suffix=".xml",
        dir=str(model_folder),
        delete=False,
    ) as tmp_fh:
        draft_xml = Path(tmp_fh.name)

    try:
        ET.ElementTree(tree).write(draft_xml, encoding="unicode")
        model = mujoco.MjModel.from_xml_path(str(draft_xml))
    finally:
        draft_xml.unlink(missing_ok=True)

    # Resolve authoritative top-level reference passive joint arrays from `products`.
    p_names = [str(x) for x in (products.get("passive_joint_names") or ())]
    p_pos = (
        np.asarray(products["passive_joint_positions"], dtype=np.float64)
        if products.get("passive_joint_positions") is not None
        else None
    )
    time_s = np.asarray(products.get("time_s") if products.get("time_s") is not None else np.arange(len(products.get("frames") or ())) / 30.0, dtype=np.float64)

    pj_qadrs: list[int] = []
    if p_names:
        for jn in p_names:
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
            pj_qadrs.append(int(model.jnt_qposadr[jid]) if jid >= 0 else -1)

    object_root_bids: set[int] = set()
    body_to_entity: dict[int, str] = {}
    for entity, row in mapping.items():
        if row.get("kind") == "robot":
            continue
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(row["body_name"])))
        if bid >= 0:
            object_root_bids.add(bid)
            body_to_entity[bid] = str(entity)

    cal_cfg = document.get("initial_calibration") if isinstance(document.get("initial_calibration"), Mapping) else {}
    hinge_trigger = min(
        float(cal_cfg.get("max_joint_correction_rad", cfg.default_hinge_drift_trigger_rad)) * 0.5,
        cfg.default_hinge_drift_trigger_rad,
    )
    slide_trigger = min(
        float(cal_cfg.get("max_slide_correction_m", cfg.default_slide_drift_trigger_m)) * 0.5,
        cfg.default_slide_drift_trigger_m,
    )
    hinge_cal_limit = float(cal_cfg.get("max_joint_correction_rad", 0.05))
    slide_cal_limit = float(cal_cfg.get("max_slide_correction_m", 0.01))

    force_budget_n, force_budget_basis = _resolve_hand_force_budget_n(document, cfg)
    phys_doc = document.get("physics") if isinstance(document.get("physics"), Mapping) else {}
    raw_fric = phys_doc.get("friction")
    mu_rigid = float(raw_fric[0]) if isinstance(raw_fric, Sequence) and len(raw_fric) >= 1 else 0.45

    dt = max(float(model.opt.timestep), 1e-6)
    n_parent_settle = max(1, int(round(cfg.parent_settle_s / dt)))
    n_probe = max(1, int(round(cfg.drift_probe_s / dt)))
    n_verify = max(1, int(round(cfg.verify_settle_s / dt)))

    results: dict[str, dict[str, Any]] = {}
    provenance: dict[str, dict[str, Any]] = {}

    for jname, jel in xml_joints.items():
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname))
        if jid < 0:
            continue
        dof = int(model.jnt_dofadr[jid])
        qadr = int(model.jnt_qposadr[jid])
        child_bid = int(model.jnt_bodyid[jid])
        parent_bid = int(model.body_parentid[child_bid])
        parent_entity = body_to_entity.get(parent_bid, "")
        is_hinge = int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        jtype_str = "hinge" if is_hinge else "slide"
        unit = "N*m" if is_hinge else "N"
        cur_floss = float(model.dof_frictionloss[dof])
        cur_damp = float(model.dof_damping[dof])
        cur_stiff = float(model.jnt_stiffness[jid])

        # Respect any already explicitly declared non-zero passive dynamics.
        if cur_floss > 0.0 or cur_stiff > 0.0:
            results[jname] = {
                "status": "skipped_declared_nonzero",
                "joint_type": jtype_str,
                "existing_frictionloss": cur_floss,
                "existing_damping": cur_damp,
                "existing_stiffness": cur_stiff,
            }
            provenance[jname] = {
                "calibration_status": "declared",
                "frictionloss": cur_floss,
                "damping": cur_damp,
                "stiffness": cur_stiff,
            }
            continue

        if p_pos is not None and jname in p_names and len(p_pos) > 0:
            col = p_names.index(jname)
            q_ref = np.asarray(p_pos[:, col], dtype=np.float64)
            quiet_indices = _discover_unhanded_quiet_indices(
                document=document,
                products=products,
                parent_entity=parent_entity,
                q_ref=q_ref,
                time_s=time_s,
                is_hinge=is_hinge,
                cfg=cfg,
            )
        else:
            q_ref = np.array([float(model.qpos0[qadr])], dtype=np.float64)
            quiet_indices = [0]

        if not quiet_indices:
            results[jname] = {"status": "skipped_no_unhanded_quiet_window", "joint_type": jtype_str}
            provenance[jname] = {"calibration_status": "unmeasured", "frictionloss": 0.0}
            continue

        drift_trigger = hinge_trigger if is_hinge else slide_trigger
        cal_limit = hinge_cal_limit if is_hinge else slide_cal_limit

        max_unbal = 0.0
        max_drift_zero_floss = 0.0
        drifting_frames: list[dict[str, Any]] = []
        stable_parent_frames_checked = 0
        skipped_unstable_parent_frames = 0
        lever_arm_m = 0.0 if is_hinge else 1.0
        data = mujoco.MjData(model)

        for fi in quiet_indices:
            row = p_pos[fi] if (p_pos is not None and fi < len(p_pos)) else None
            _set_scene_frame_state(
                model, data,
                document=document, products=products, mapping=mapping,
                frame_idx=fi, object_root_bids=object_root_bids,
                pj_qadrs=pj_qadrs, pj_positions_row=row,
            )
            lever_arm_m = max(lever_arm_m, _compute_child_lever_arm_m(model, data, jid, child_bid)) if is_hinge else 1.0

            # Step 1: Settle parent base (and any resting sibling payloads) with passive joint
            # PHYSICALLY locked (high temporary frictionloss so cantilevered child torque transfers
            # honestly to parent base!). Sample the steady-state constraint holding multiplier
            # |efc_force[mjCNSTR_FRICTION_DOF == dof]| over the second half of the locked settle
            # window (after t=0 drop transients decay) to capture both self-gravity and resting
            # payload static loads without being inflated by initial drop impact spikes.
            p_pos0 = np.asarray(data.xpos[parent_bid], dtype=np.float64).copy()
            p_quat0 = np.asarray(data.xquat[parent_bid], dtype=np.float64).copy()
            q_lock = float(data.qpos[qadr])
            lock_solref = np.array([max(2.0 * dt, 0.004), 1.0], dtype=np.float64)
            lock_solimp = np.array([0.99, 0.999, 0.001, 0.5, 2.0], dtype=np.float64)
            orig_fl = float(model.dof_frictionloss[dof])
            orig_sr = model.dof_solref[dof].copy()
            orig_si = model.dof_solimp[dof].copy()
            model.dof_frictionloss[dof] = 1e6
            model.dof_solref[dof] = lock_solref
            model.dof_solimp[dof] = lock_solimp
            fric_dof_type = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
            lock_holds: list[float] = []
            half_settle = n_parent_settle // 2
            try:
                for step_i in range(n_parent_settle):
                    mujoco.mj_step(model, data)
                    if step_i >= half_settle:
                        nefc = int(data.nefc)
                        hold_val = 0.0
                        if nefc > 0:
                            efc_types = data.efc_type[:nefc]
                            efc_ids = data.efc_id[:nefc]
                            match = (efc_types == fric_dof_type) & (efc_ids == dof)
                            if np.any(match):
                                hold_val = float(np.max(np.abs(data.efc_force[:nefc][match])))
                        lock_holds.append(hold_val)
            finally:
                model.dof_frictionloss[dof] = orig_fl
                model.dof_solref[dof] = orig_sr
                model.dof_solimp[dof] = orig_si
            steady_lock_hold = float(np.median(lock_holds)) if lock_holds else 0.0
            data.qpos[qadr] = q_lock
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            p_pos_settled = np.asarray(data.xpos[parent_bid], dtype=np.float64).copy()
            p_quat_settled = np.asarray(data.xquat[parent_bid], dtype=np.float64).copy()
            parent_drift_lock = float(np.linalg.norm(p_pos_settled - p_pos0))
            parent_rot_lock = _quat_angle_rad(p_quat_settled, p_quat0)
            if parent_drift_lock > cfg.max_parent_settle_drift_m or parent_rot_lock > cfg.max_parent_settle_rot_rad:
                # Unstable / tipping parent base — do NOT mask base instability with joint friction.
                skipped_unstable_parent_frames += 1
                continue

            # Step 2: Measure exact net unbalanced generalized force (subtracting limit & contact support).
            tau_unbal_start = float(
                (data.qfrc_bias[dof] - data.qfrc_passive[dof]) - data.qfrc_constraint[dof]
            )

            # Step 3: Release passive joint at frictionloss=0 and observe real unhanded drift.
            for _ in range(n_probe):
                mujoco.mj_step(model, data)
            q_end = float(data.qpos[qadr])
            drift = abs(q_end - q_lock)
            p_drift_after = float(np.linalg.norm(np.asarray(data.xpos[parent_bid], dtype=np.float64) - p_pos_settled))
            p_rot_after = _quat_angle_rad(np.asarray(data.xquat[parent_bid], dtype=np.float64), p_quat_settled)
            if p_drift_after > cfg.max_parent_settle_drift_m or p_rot_after > cfg.max_parent_settle_rot_rad:
                skipped_unstable_parent_frames += 1
                continue
            stable_parent_frames_checked += 1

            max_drift_zero_floss = max(max_drift_zero_floss, drift)
            if drift > drift_trigger:
                # Also sample net unbalanced force at slightly drifted pose in case tilt changed slightly.
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                tau_unbal_end = float(
                    (data.qfrc_bias[dof] - data.qfrc_passive[dof]) - data.qfrc_constraint[dof]
                )
                tau_eff = max(abs(tau_unbal_start), abs(tau_unbal_end), steady_lock_hold)
                if tau_eff > 1e-9:
                    max_unbal = max(max_unbal, tau_eff)
                    drifting_frames.append({
                        "frame_index": int(fi),
                        "time_s": float(time_s[fi]) if fi < len(time_s) else 0.0,
                        "q_lock": q_lock,
                        "zero_floss_drift": float(drift),
                        "tau_unbalanced_start": tau_unbal_start,
                        "tau_unbalanced_end": tau_unbal_end,
                        "steady_lock_hold": steady_lock_hold,
                        "tau_eff": tau_eff,
                        "parent_settle_drift_m": parent_drift_lock,
                    })

        if not drifting_frames or max_unbal <= 1e-9:
            status_lbl = (
                "skipped_unstable_parent_base"
                if (stable_parent_frames_checked == 0 and skipped_unstable_parent_frames > 0)
                else "naturally_stable_no_friction_needed"
            )
            results[jname] = {
                "status": status_lbl,
                "joint_type": jtype_str,
                "unit": unit,
                "quiet_frames_checked": quiet_indices,
                "stable_parent_frames_checked": int(stable_parent_frames_checked),
                "skipped_unstable_parent_frames": int(skipped_unstable_parent_frames),
                "max_zero_floss_drift": float(max_drift_zero_floss),
                "drift_trigger": float(drift_trigger),
                "installed_frictionloss": 0.0,
            }
            provenance[jname] = {
                "calibration_status": "unmeasured",
                "frictionloss": 0.0,
                "equilibrium_check": status_lbl,
            }
            continue

        # Compute physical necessary lower bound and first-principles hand-actuable upper cap.
        req_floss = float(cfg.safety_factor) * float(max_unbal)
        child_mass = float(model.body_mass[child_bid])
        hand_cap_effort = float(cfg.hand_force_cap_fraction) * float(force_budget_n) * float(lever_arm_m)
        if is_hinge:
            eff_cap = hand_cap_effort
            cap_basis = f"{cfg.hand_force_cap_fraction} * {force_budget_basis}({force_budget_n:.2f}N) * L_max({lever_arm_m:.4f}m)"
        else:
            rail_cap = mu_rigid * child_mass * 9.81
            eff_cap = min(hand_cap_effort, rail_cap)
            cap_basis = f"min({cfg.hand_force_cap_fraction}*{force_budget_n:.2f}N, mu_rigid({mu_rigid})*m({child_mass:.4f}kg)*g)"

        if req_floss > eff_cap:
            raise ValueError(
                f"Passive joint {jname!r} ({jtype_str}) stationary gravity equilibrium requires "
                f"frictionloss={req_floss:.6f} {unit}, exceeding hand-actuable cap={eff_cap:.6f} {unit} "
                f"({cap_basis}); refusing to glue joint shut — supply explicit support or calibrated dynamics."
            )

        # Apply candidate frictionloss + stiff timestep-derived friction solver parameters
        # (MuJoCo minimum stable timeconst = 2 * timestep, high dry-friction impedance [0.99, 0.999])
        # so Coulomb static friction does not creep under sustained gravity bias, then run dual
        # empirical verification:
        # (1) Explicit hand-budget mobility sweep (NO circular probe_effort=None!),
        # (2) Full verify_settle_s unhanded free-settle convergence check.
        fric_solref = np.array([max(2.0 * dt, 0.004), 1.0], dtype=np.float64)
        fric_solimp = np.array([0.99, 0.999, 0.001, 0.5, 2.0], dtype=np.float64)
        saved_floss = float(model.dof_frictionloss[dof])
        saved_solref = model.dof_solref[dof].copy()
        saved_solimp = model.dof_solimp[dof].copy()
        model.dof_frictionloss[dof] = req_floss
        model.dof_solref[dof] = fric_solref
        model.dof_solimp[dof] = fric_solimp
        try:
            # Explicit probe effort derived from single-hand budget (never auto-scaled to huge frictionloss).
            explicit_probe_effort, _ = compute_passive_joint_explicit_probe_effort(
                model,
                data,
                jid,
                child_bid,
                force_budget_n=force_budget_n,
                lever_arm_m=lever_arm_m,
            )
            # Reset to frame 0 for mobility audit.
            row0 = p_pos[0] if (p_pos is not None and len(p_pos) > 0) else None
            _set_scene_frame_state(
                model, data,
                document=document, products=products, mapping=mapping,
                frame_idx=0, object_root_bids=object_root_bids,
                pj_qadrs=pj_qadrs, pj_positions_row=row0,
            )
            mob = audit_passive_joint_mobility(
                model,
                jname,
                qpos_init=data.qpos,
                probe_effort=explicit_probe_effort,
            )
            if not bool(mob.get("ok", False)):
                raise ValueError(
                    f"Passive joint {jname!r} failed explicit hand-budget mobility verification "
                    f"(probe_effort={explicit_probe_effort:.4f} {unit}, coverage={mob.get('coverage_fraction')}) "
                    f"at equilibrium frictionloss={req_floss:.6f} {unit}"
                )

            # Verify 1.0 s unhanded free settle on BOTH the worst zero-floss drifting frame AND
            # the maximum static load frame (catches empty-drawer vs payload-loaded quiet frames).
            worst_drift_fi = int(max(drifting_frames, key=lambda r: r["zero_floss_drift"])["frame_index"])
            worst_load_fi = int(max(drifting_frames, key=lambda r: r["tau_eff"])["frame_index"])
            verify_frames = list(dict.fromkeys([worst_drift_fi, worst_load_fi]))
            verified_drift = 0.0
            for v_fi in verify_frames:
                row_w = p_pos[v_fi] if (p_pos is not None and v_fi < len(p_pos)) else None
                _set_scene_frame_state(
                    model, data,
                    document=document, products=products, mapping=mapping,
                    frame_idx=v_fi, object_root_bids=object_root_bids,
                    pj_qadrs=pj_qadrs, pj_positions_row=row_w,
                )
                q_lock_v = float(data.qpos[qadr])
                # Lock the passive joint during parent/payload settling (matching Step 1) so
                # dropping payloads settle onto the shelf/drawer at q_lock_v without either
                # deflecting the joint prior to snap-back (false penetration bounce) or dumping
                # the payload off an undersized joint before n_verify (false PASS).
                model.dof_frictionloss[dof] = 1e6
                try:
                    for _ in range(n_parent_settle):
                        mujoco.mj_step(model, data)
                finally:
                    model.dof_frictionloss[dof] = req_floss
                data.qpos[qadr] = q_lock_v
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                p_pos_v0 = np.asarray(data.xpos[parent_bid], dtype=np.float64).copy()
                p_quat_v0 = np.asarray(data.xquat[parent_bid], dtype=np.float64).copy()
                for _ in range(n_verify):
                    mujoco.mj_step(model, data)
                v_drift = abs(float(data.qpos[qadr]) - q_lock_v)
                verified_drift = max(verified_drift, v_drift)
                p_drift_v = float(np.linalg.norm(np.asarray(data.xpos[parent_bid], dtype=np.float64) - p_pos_v0))
                p_rot_v = _quat_angle_rad(np.asarray(data.xquat[parent_bid], dtype=np.float64), p_quat_v0)
                if p_drift_v > cfg.max_parent_settle_drift_m or p_rot_v > cfg.max_parent_settle_rot_rad:
                    raise ValueError(
                        f"Passive joint {jname!r} parent base tipped/drifted during {cfg.verify_settle_s}s verification "
                        f"at frame {v_fi} (drift={p_drift_v:.4f}m, rot={p_rot_v:.4f}rad)"
                    )
                if v_drift > cal_limit:
                    raise ValueError(
                        f"Passive joint {jname!r} still drifted {v_drift:.6f} > cal_limit={cal_limit:.6f} "
                        f"after {cfg.verify_settle_s}s settle at frame {v_fi} with frictionloss={req_floss:.6f} {unit}"
                    )
        finally:
            model.dof_frictionloss[dof] = saved_floss
            model.dof_solref[dof] = saved_solref
            model.dof_solimp[dof] = saved_solimp

        # Verification passed: write frictionloss + solreffriction + solimpfriction directly to XML joint element.
        jel.set("frictionloss", f"{req_floss:.9g}")
        jel.set("solreffriction", " ".join(f"{float(v):.9g}" for v in fric_solref))
        jel.set("solimpfriction", " ".join(f"{float(v):.9g}" for v in fric_solimp))
        entry = {
            "status": "calibrated_equilibrium_lower_bound",
            "calibration_status": EQUILIBRIUM_PROVENANCE_TAG,
            "joint_type": jtype_str,
            "unit": unit,
            "child_mass_kg": child_mass,
            "child_lever_arm_m": float(lever_arm_m),
            "max_unbalanced_gravity_load": float(max_unbal),
            "safety_factor": float(cfg.safety_factor),
            "installed_frictionloss": float(req_floss),
            "installed_solreffriction": fric_solref.tolist(),
            "installed_solimpfriction": fric_solimp.tolist(),
            "hand_actuable_cap": float(eff_cap),
            "hand_cap_basis": cap_basis,
            "explicit_mobility_probe_effort": float(explicit_probe_effort),
            "mobility_coverage_fraction": float(mob.get("coverage_fraction", 0.0)),
            "zero_floss_max_drift": float(max_drift_zero_floss),
            "post_install_1s_drift": float(verified_drift),
            "drifting_frames": drifting_frames,
        }
        results[jname] = entry
        provenance[jname] = {
            "calibration_status": EQUILIBRIUM_PROVENANCE_TAG,
            "frictionloss": float(req_floss),
            "unit": unit,
            "max_unbalanced_gravity_load": float(max_unbal),
            "safety_factor": float(cfg.safety_factor),
            "hand_actuable_cap": float(eff_cap),
            "basis": "stationary_unhanded_gravity_equilibrium_lower_bound",
        }

    return {
        "schema": PASSIVE_EQUILIBRIUM_SCHEMA,
        "enabled": True,
        "config": cfg.to_dict(),
        "force_budget_n": float(force_budget_n),
        "force_budget_basis": force_budget_basis,
        "joints": results,
        "provenance": provenance,
    }


__all__ = [
    "EQUILIBRIUM_PROVENANCE_TAG",
    "PASSIVE_EQUILIBRIUM_SCHEMA",
    "PassiveEquilibriumConfig",
    "calibrate_passive_joint_equilibrium_xml",
    "resolve_passive_equilibrium_config",
]
