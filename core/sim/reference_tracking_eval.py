"""Reference-tracking evaluation and execution annotation for Core (CUDA with clean CPU fallback)."""
from __future__ import annotations

import copy
import gzip
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from core.sim.common import digest, load_clip, read_json, sha256, write_json

SCHEMA = "bimanual.reference_tracking.v1"
DEFAULT_STATIONARY_POSITION_TOLERANCE_M = 0.012
DEFAULT_STATIONARY_ROTATION_TOLERANCE_RAD = 0.18


def resolve_device(device: str | None = None) -> str:
    import torch

    if device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    dev_str = str(device)
    if dev_str.split(":", 1)[0] == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return dev_str


def _pos(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be a positive finite number")
    return float(value)


def _stationary_mask(contract, entity, clock, torch):
    mask = torch.zeros_like(clock, dtype=torch.bool)
    if not isinstance(contract, dict) or entity not in contract.get("entities", {}):
        return mask
    phases = contract["entities"][entity]
    for index, phase in enumerate(phases):
        if not phase.get("stationary"):
            continue
        lo, hi = phase["reference_times_s"]
        active = (clock >= lo) & ((clock <= hi) if index == len(phases) - 1 else (clock < hi))
        mask |= active
    return mask


def _entity_pose_limits(tolerance, is_stationary, clock, torch):
    dyn_p = float(tolerance["position_tolerance_m"])
    dyn_r = float(tolerance["rotation_tolerance_rad"])
    stat_p = float(tolerance.get("stationary_position_tolerance_m", min(dyn_p, DEFAULT_STATIONARY_POSITION_TOLERANCE_M)))
    stat_r = float(tolerance.get("stationary_rotation_tolerance_rad", min(dyn_r, DEFAULT_STATIONARY_ROTATION_TOLERANCE_RAD)))
    p_limit = torch.where(is_stationary, clock.new_tensor(stat_p), clock.new_tensor(dyn_p))
    r_limit = torch.where(is_stationary, clock.new_tensor(stat_r), clock.new_tensor(dyn_r))
    return p_limit, r_limit


def validate(config):
    cfg = read_json(config) if isinstance(config, (str, Path)) else config
    allowed = {
        "schema", "entities", "contact_relations", "contact_basis", "source_basis",
        "progress_resolution_s", "error_resolution", "ranking", "integration_measure",
        "target_clip_ref", "semantic_observers", "repair_predicates",
        "coupling_relations", "enforce_coupling_modes", "phase_interaction_contract",
        "passive_joints",
    }
    if not isinstance(cfg, dict) or cfg.get("schema") != SCHEMA or set(cfg) - allowed:
        raise ValueError("Expected " + SCHEMA)
    from library.phase_interactions import PHASE_SCHEMA

    phase = cfg.get("phase_interaction_contract")
    if not isinstance(phase, dict) or phase.get("schema") != PHASE_SCHEMA:
        raise ValueError("Canonical phase_interaction_contract is required")
    if not cfg.get("source_basis") or not isinstance(cfg.get("entities"), dict) or not cfg["entities"]:
        raise ValueError("Declare reference objects, tracking precision and source_basis")
    required_entity_keys = {"position_tolerance_m", "rotation_tolerance_rad"}
    optional_entity_keys = {"stationary_position_tolerance_m", "stationary_rotation_tolerance_rad"}
    for name, row in cfg["entities"].items():
        if not isinstance(row, dict) or not (required_entity_keys <= set(row) <= required_entity_keys | optional_entity_keys):
            raise ValueError("Each object needs position_tolerance_m and rotation_tolerance_rad")
        for key, val in row.items():
            _pos(val, f"{name}:{key}")
        if row["rotation_tolerance_rad"] >= math.pi:
            raise ValueError("Rotation precision must distinguish an overturned object")
        if row.get("stationary_position_tolerance_m", 0.0) > row["position_tolerance_m"]:
            raise ValueError(f"{name}:stationary_position_tolerance_m cannot exceed position_tolerance_m")
        if row.get("stationary_rotation_tolerance_rad", 0.0) > row["rotation_tolerance_rad"]:
            raise ValueError(f"{name}:stationary_rotation_tolerance_rad cannot exceed rotation_tolerance_rad")
    for key in ("progress_resolution_s", "error_resolution"):
        _pos(cfg.get(key), key)
    if type(cfg.get("enforce_coupling_modes", False)) is not bool:
        raise ValueError("enforce_coupling_modes must be a boolean")
    if cfg.get("integration_measure", "actual") not in ("actual", "reference"):
        raise ValueError("Unknown tracking integration measure")
    if not isinstance(cfg.get("contact_relations"), list) or not cfg.get("contact_basis"):
        raise ValueError("Declare contact_relations (possibly empty) and explain contact_basis")
    from core.sim.contact_tracking import validate_relations

    validate_relations(cfg["contact_relations"])
    passive_cfg = cfg.get("passive_joints")
    if passive_cfg is not None:
        if not isinstance(passive_cfg, dict):
            raise ValueError("passive_joints must be a mapping of {joint_name: {tolerance, enforce?}}")
        for jname, jrow in passive_cfg.items():
            if not isinstance(jname, str) or not jname.strip():
                raise ValueError("passive_joints keys must be non-empty joint names")
            if not isinstance(jrow, dict) or not ({"tolerance"} <= set(jrow) <= {"tolerance", "enforce"}):
                raise ValueError(f"passive_joints[{jname!r}] requires 'tolerance' and optional 'enforce'")
            _pos(jrow["tolerance"], f"passive_joints:{jname}:tolerance")
            if "enforce" in jrow and type(jrow["enforce"]) is not bool:
                raise ValueError(f"passive_joints:{jname}:enforce must be a boolean")
    return cfg


def prepare(clip, config, start_reference_s, *, scene):
    cfg = validate(config)
    if cfg.get("target_clip_ref"):
        record = cfg["target_clip_ref"]
        clip = Path(record["path"])
        if sha256(clip / "clip.json") != record["sha256"]:
            raise ValueError("Frozen target clip changed")
    meta, _ = load_clip(clip)
    if set(cfg["entities"]) != set(meta["objects"]):
        raise ValueError("Track every dynamic reference entity")
    contract, values = scene.coupling_contract, scene.coupling_arrays
    if contract["clip"]["sha256"] != sha256(Path(clip) / "clip.json"):
        raise ValueError("Coupling clip mismatch")
    if any(
        r["hand"] not in contract["hands"] or r["intervals_s"][-1][-1] > values["reference_time_s"][-1]
        for r in cfg.get("coupling_relations", [])
    ):
        raise ValueError("Coupling contact region or interval differs from the published scene")
    from core.sim.contact_tracking import bind
    from core.sim.object_contacts import bind_object_contact_pairs
    from library.coupling_modes import PRIVILEGED_REHEARSAL_PROVENANCE, REHEARSAL_MODE_PRIVILEGED

    bindings = [
        dict(
            id=r["id"],
            slot=contract["hands"].index(r["hand"]) * len(contract["entities"]) + contract["entities"].index(r["entity"]),
            region=contract["region_names"].index(r["region"]),
            threshold=contract["policy"]["evaluation"]["contact_force_n"],
        )
        for r in cfg.get("coupling_relations", [])
    ]
    spec = dict(
        schema="bimanual.reference_tracking_spec.v1",
        config=cfg,
        config_sha256=digest(cfg),
        trajectory_sha256=meta["trajectory_sha256"],
        clip_sha256=sha256(Path(clip) / "clip.json"),
        evaluator_sha256=sha256(__file__),
        start_reference_s=float(start_reference_s),
        reference_window_s=[float(values["reference_time_s"][0]), float(values["reference_time_s"][-1])],
        reference_sample_count=len(values["reference_time_s"]),
        entities={n: dict(status="available") for n in contract["entities"]},
        capture_entities=contract["capture_entities"],
        coupling_contract=scene.config["coupling_contract"],
        reference_source="frozen world-frame poses with independent phase load and support requirements",
        scope="local qualified prefix only",
        control_effect="observation only; no object assistance",
        contact_bindings=bind(scene.m, scene.owners, cfg["contact_relations"]),
        coupling_bindings=bindings,
    )
    phase = cfg["phase_interaction_contract"]
    if phase != contract["phase_interaction_contract"] or set(phase["entities"]) != set(cfg["entities"]):
        raise ValueError("Tracking phases differ from the published physical contract")
    spec["phase_gap_bindings"] = scene.phase_gap_bindings
    spec["phase_hands"] = list(contract["hands"])
    spec["phase_evaluation"] = contract["policy"]["evaluation"]
    spec["object_contact_pairs"] = bind_object_contact_pairs(scene)
    dynamics = scene.config["model"]["repair_dynamics"]
    spec["rest_speed_sustain_s"] = _pos(dynamics["onset"]["sustain_s"], "sustain_s")
    spec["native_timestep_s"] = _pos(float(scene.m.opt.timestep), "native_timestep_s")
    spec["rehearsal_mode"] = contract.get("rehearsal_mode", REHEARSAL_MODE_PRIVILEGED)
    spec["coupling_arrays_provenance"] = contract.get("coupling_arrays_provenance", PRIVILEGED_REHEARSAL_PROVENANCE)
    spec["unmeasured_channels"] = list(contract.get("unmeasured_channels") or ())
    if isinstance(contract.get("channel_measurement_status"), dict):
        spec["channel_measurement_status"] = copy.deepcopy(contract["channel_measurement_status"])
    reference_layers = (
        (scene.config.get("reference_layers") if isinstance(getattr(scene, "config", None), dict) else None)
        or getattr(scene, "reference_layers", None)
        or contract.get("reference_layers")
    )
    if isinstance(reference_layers, dict):
        spec["reference_layers"] = copy.deepcopy(reference_layers)
    passive_cfg = cfg.get("passive_joints")
    if passive_cfg:
        from core.sim.passive_joints import build_passive_joint_kinematics

        monitored = getattr(scene.b, "monitored", {}) or {}
        contract_pnames = list(contract.get("passive_joint_names") or ())
        if "reference_passive_qpos" not in values:
            raise ValueError("passive_joints tracking requires reference_passive_qpos in coupling contract")
        cap_map = contract.get("capture_entities") or getattr(scene, "capture_entities", None) or {}
        passive_bindings = []
        for jname, jrow in passive_cfg.items():
            if jname not in monitored:
                raise ValueError(f"Declared passive joint {jname!r} is not in scene.b.monitored")
            if jname not in contract_pnames:
                raise ValueError(f"Declared passive joint {jname!r} missing from coupling passive_joint_names")
            jid = int(monitored[jname])
            kin = build_passive_joint_kinematics(scene.m, jid, cap_map)
            passive_bindings.append(
                dict(
                    kin,
                    name=jname,
                    slot=int(contract_pnames.index(jname)),
                    tolerance=float(jrow["tolerance"]),
                    enforce=bool(jrow.get("enforce", True)),
                )
            )
        spec["passive_joint_bindings"] = passive_bindings
    return spec


def reference_track(spec, name, device=None):
    import torch
    from library.coupling_modes import load_contract

    dev = resolve_device(device)
    contract, values = load_contract(spec["coupling_contract"])
    index = list(contract["capture_entities"]).index(name)
    return (
        torch.as_tensor(values["reference_time_s"], device=dev, dtype=torch.float64),
        torch.as_tensor(values["reference_body_pose"][:, index], device=dev, dtype=torch.float64),
    )


def quaternion_multiply(a, b):
    import torch

    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv)), -1)


def conjugate(q):
    import torch

    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def rotate(q, v):
    import torch

    pure = torch.cat((torch.zeros_like(v[..., :1]), v), -1)
    return quaternion_multiply(quaternion_multiply(q, pure), conjugate(q))[..., 1:]


def local_pose(p, q, fp, fq):
    return rotate(conjugate(fq), p - fp), quaternion_multiply(conjugate(fq), q)


def matrix_quaternion(R):
    import torch as t

    r00, r01, r02 = R[..., 0, :].unbind(-1)
    r10, r11, r12 = R[..., 1, :].unbind(-1)
    r20, r21, r22 = R[..., 2, :].unbind(-1)
    mag = t.sqrt(t.clamp(t.stack((1 + r00 + r11 + r22, 1 + r00 - r11 - r22, 1 - r00 + r11 - r22, 1 - r00 - r11 + r22), -1), min=0))
    c = t.stack(
        (
            t.stack((mag[..., 0].square(), r21 - r12, r02 - r20, r10 - r01), -1),
            t.stack((r21 - r12, mag[..., 1].square(), r10 + r01, r02 + r20), -1),
            t.stack((r02 - r20, r10 + r01, mag[..., 2].square(), r12 + r21), -1),
            t.stack((r10 - r01, r20 + r02, r21 + r12, mag[..., 3].square()), -1),
        ),
        -2,
    ) / (2 * mag.clamp_min(0.1)[..., None])
    index = mag.argmax(-1)
    q = c.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    return q / t.linalg.vector_norm(q, dim=-1, keepdim=True)


def poses_from_matrices(matrices, *, device=None):
    import torch

    dev = resolve_device(device)
    x = torch.as_tensor(matrices, device=dev, dtype=torch.float64)
    return torch.cat((x[..., :3, 3], matrix_quaternion(x[..., :3, :3])), -1)


def quaternion_slerp(qa, qb, u):
    import torch

    dot = (qa * qb).sum(-1, keepdim=True)
    qb = torch.where(dot < 0, -qb, qb)
    dot = dot.abs().clamp(0, 1)
    angle = torch.acos(dot)
    den = torch.sin(angle).clamp_min(1e-15)
    w = u[..., None]
    curved = (torch.sin((1 - w) * angle) * qa + torch.sin(w * angle) * qb) / den
    q = torch.where(dot > 0.9995, qa + w * (qb - qa), curved)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-15)


def interpolate(poses, times, clock):
    import torch

    right = torch.searchsorted(times, clock.contiguous(), right=True).clamp(1, len(times) - 1)
    left = right - 1
    u = ((clock - times[left]) / (times[right] - times[left])).clamp(0, 1)
    a, b = poses[left], poses[right]
    p = a[..., :3] + u[..., None] * (b[..., :3] - a[..., :3])
    return p, quaternion_slerp(a[..., 3:], b[..., 3:], u)


def recovered_speed_excursions(bad, recovered, actual_time, sustain_s, *, preceded=None):
    import torch as t

    steps = t.arange(bad.shape[1], device=bad.device).expand_as(bad)
    prior_valid = t.where(~bad, steps, -1).cummax(1).values
    following_valid = t.where(~bad, steps, bad.shape[1]).flip((1,)).cummin(1).values.flip((1,))
    start = actual_time.gather(1, (prior_valid + 1).clamp_max(bad.shape[1] - 1))
    next_index = following_valid.clamp_max(bad.shape[1] - 1)
    end = actual_time.gather(1, next_index)
    roundoff = t.finfo(actual_time.dtype).eps * (end.abs() + start.abs() + sustain_s)
    filtered = bad & (following_valid < bad.shape[1]) & recovered.gather(1, next_index) & (end - start + roundoff < sustain_s)
    if preceded is not None:
        filtered &= (prior_valid >= 0) & preceded.gather(1, prior_valid.clamp_min(0))
    return filtered


def _sample_limits(torch, clock, valid_steps):
    count, frames = clock.shape
    steps = (
        torch.full((count,), frames - 1, device=clock.device, dtype=torch.long)
        if valid_steps is None
        else torch.as_tensor(valid_steps, device=clock.device)
    )
    if (
        steps.shape != (count,)
        or steps.is_floating_point()
        or steps.is_complex()
        or steps.dtype == torch.bool
        or (valid_steps is not None and not bool(((steps >= 1) & (steps < frames)).all()))
    ):
        raise ValueError("Invalid candidate-local forecast lengths")
    indices = torch.arange(frames, device=clock.device)[None, :]
    return steps.long(), indices <= steps[:, None]


def _interp_scalar_track(values_1d, times, clock):
    import torch

    right = torch.searchsorted(times, clock.contiguous(), right=True).clamp(1, len(times) - 1)
    left = right - 1
    denom = (times[right] - times[left]).clamp_min(torch.finfo(clock.dtype).eps)
    u = ((clock - times[left]) / denom).clamp(0, 1)
    return values_1d[left] + u * (values_1d[right] - values_1d[left])


def _evaluate(
    actual,
    spec,
    reference_times,
    contact_loads,
    *,
    device,
    coupling_observation=None,
    actual_times=None,
    valid_steps=None,
    passive_joint_actual=None,
):
    import torch

    x = torch.as_tensor(actual, device=device, dtype=torch.float64)
    clock = torch.as_tensor(reference_times, device=device, dtype=torch.float64)
    if x.ndim != 4 or x.shape[2:] != (len(spec["capture_entities"]), 7) or clock.shape != x.shape[:2] or x.shape[1] < 2:
        raise ValueError("Expected poses [candidate,time,entity,7] and post-step reference times [candidate,time]")
    cfg = spec["config"]
    B, T = x.shape[:2]
    steps, within = _sample_limits(torch, clock, valid_steps)
    phase = cfg["phase_interaction_contract"]
    if coupling_observation is None:
        raise ValueError("Phase tracking requires dense native contact observations")
    measure = cfg.get("integration_measure", "actual")
    if measure == "reference":
        intervals = torch.where(within[:, 1:], clock.diff(dim=1).clamp_min(0), 0.0)
        weights = torch.zeros_like(clock)
        weights[:, :-1] += intervals / 2
        weights[:, 1:] += intervals / 2
    else:
        weights = within.to(clock.dtype)
        weights[:, 0] = 0.5
        weights.scatter_(1, steps[:, None], 0.5)
    denominator = weights.sum(1)

    def mean(value):
        return torch.where(weights > 0.0, value * weights, 0.0).sum(1) / denominator.clamp_min(1e-20)

    def peak(value):
        return torch.where(within, value, 0.0).amax(1)

    def endpoint(value):
        return value.gather(1, steps[:, None])[:, 0]

    def known_window(value):
        return (value | ~within).all(1)

    from library.coupling_modes import load_contract

    _, reference = load_contract(spec["coupling_contract"])
    times = torch.as_tensor(reference["reference_time_s"], device=device, dtype=x.dtype)
    target = torch.as_tensor(reference["reference_body_pose"], device=device, dtype=x.dtype)
    positions, rotations, linear_errors, angular_errors = [], [], [], []
    timeline = (
        torch.arange(T, device=device, dtype=x.dtype) * spec["native_timestep_s"]
        if actual_times is None
        else torch.as_tensor(actual_times, device=device, dtype=x.dtype)
    )
    timeline = timeline.expand_as(clock)
    dt = timeline.diff(dim=1).clamp_min(torch.finfo(x.dtype).eps)
    observed_linear = torch.as_tensor(coupling_observation["linear"], device=device, dtype=x.dtype)
    observed_angular = torch.as_tensor(coupling_observation["angular"], device=device, dtype=x.dtype)
    for name in spec["entities"]:
        slot = list(spec["capture_entities"]).index(name)
        current = x[:, :, slot]
        translation, quaternion = interpolate(target[:, slot], times, clock)
        relative = quaternion_multiply(conjugate(quaternion), current[..., 3:])
        positions.append(torch.linalg.vector_norm(current[..., :3] - translation, dim=-1))
        rotations.append(2 * torch.atan2(torch.linalg.vector_norm(relative[..., 1:], dim=-1), relative[..., 0].abs()))
        expected_v = translation.diff(dim=1) / dt[..., None]
        spin = quaternion_multiply(quaternion[:, 1:], conjugate(quaternion[:, :-1]))
        spin = torch.where(spin[..., :1] < 0, -spin, spin)
        length = torch.linalg.vector_norm(spin[..., 1:], dim=-1, keepdim=True)
        radians = 2 * torch.atan2(length, spin[..., :1])
        expected_w = spin[..., 1:] * (radians / length.clamp_min(torch.finfo(x.dtype).eps)) / dt[..., None]
        for collection, observed, expected in (
            (linear_errors, observed_linear, expected_v),
            (angular_errors, observed_angular, expected_w),
        ):
            error = torch.linalg.vector_norm(observed[:, 1:, slot] - expected, dim=-1)
            collection.append(torch.cat((error[:, :1], error), dim=1))
    position, rotation = torch.stack(positions, -1), torch.stack(rotations, -1)
    known = (
        known_window(torch.isfinite(clock))
        & ((clock.diff(dim=1) >= -1e-10) | ~within[:, 1:]).all(1)
        & (clock[:, 0] >= times[0] - 1e-10)
        & (endpoint(clock) <= times[-1] + 1e-10)
        & ((clock[:, 0] - spec["start_reference_s"]).abs() < 1e-8)
        & (denominator > 0)
    )
    quaternion_norm = torch.linalg.vector_norm(x[..., 3:], dim=-1)
    known &= known_window((torch.isfinite(x).all(-1) & ((quaternion_norm - 1).abs() < 1e-3)).all(2))
    native_known = torch.as_tensor(coupling_observation["unknown"], device=device) == 0
    rows = [
        dict(schema="reference_tracking.observation.v1", backend=str(x.device), entities={}, spec_sha256=digest(spec), config_sha256=spec["config_sha256"])
        for _ in range(B)
    ]
    worst = torch.zeros((B, T), device=device, dtype=x.dtype)
    entity_values = {}
    dense_position = torch.full((B, T, len(spec["entities"])), float("nan"), device=device, dtype=x.dtype)
    dense_rotation = dense_position.clone()
    entity_known = torch.zeros((B, T, len(spec["entities"])), device=device, dtype=torch.bool)
    condition_ids, condition_values, condition_thresholds, condition_ok, condition_known = [], [], [], [], []
    for ei, (name, track) in enumerate(spec["entities"].items()):
        if track["status"] != "available":
            known[:] = False
            for row in rows:
                row["entities"][name] = dict(status=track["status"])
            for metric, threshold_key in (("position_error", "position_tolerance_m"), ("rotation_error", "rotation_tolerance_rad")):
                condition_ids.append(f"object:{name}:{metric}")
                condition_values.append(torch.full((B, T), float("nan"), device=device, dtype=x.dtype))
                condition_thresholds.append(float(cfg["entities"][name][threshold_key]))
                condition_ok.append(torch.zeros((B, T), device=device, dtype=torch.bool))
                condition_known.append(torch.zeros((B, T), device=device, dtype=torch.bool))
            continue
        a = x[:, :, list(spec["capture_entities"]).index(name)]
        norm = torch.linalg.vector_norm(a[..., 3:], dim=-1)
        known &= known_window(torch.isfinite(a).all(-1) & ((norm - 1).abs() < 1e-3))
        ep = position[:, :, ei]
        er = rotation[:, :, ei]
        dense_position[:, :, ei] = ep
        dense_rotation[:, :, ei] = er
        entity_known[:, :, ei] = torch.isfinite(a).all(-1) & ((norm - 1).abs() < 1e-3) & torch.isfinite(ep) & torch.isfinite(er)
        tolerance = cfg["entities"][name]
        is_stat = _stationary_mask(phase, name, clock, torch)
        pos_limit, rot_limit = _entity_pose_limits(tolerance, is_stat, clock, torch)
        for metric, value, threshold in (("position_error", ep, pos_limit), ("rotation_error", er, rot_limit)):
            condition_ids.append(f"object:{name}:{metric}")
            condition_values.append(value)
            condition_thresholds.append(threshold)
            condition_ok.append(value <= threshold)
            condition_known.append(entity_known[:, :, ei])
        ratio = torch.maximum(ep / pos_limit, er / rot_limit)
        worst = torch.maximum(worst, ratio)
        entity_values[name] = dict(
            position_rms_m=mean(ep.square()).sqrt(),
            position_peak_m=peak(ep),
            position_end_m=endpoint(ep),
            rotation_rms_rad=mean(er.square()).sqrt(),
            rotation_peak_rad=peak(er),
            rotation_end_rad=endpoint(er),
        )
    mode_ok = torch.ones_like(clock, dtype=torch.bool)
    relation_values = {}
    if spec.get("coupling_bindings"):
        loads = None if coupling_observation is None else torch.as_tensor(coupling_observation["regions"], device=device, dtype=x.dtype)
        for relation in spec["coupling_bindings"]:
            load = torch.full_like(clock, float("nan")) if loads is None else loads[:, :, relation["slot"], relation["region"]]
            condition_ids.append("surface:" + relation["id"] + ":load")
            condition_values.append(load)
            threshold = relation["threshold"]
            condition_thresholds.append(threshold)
            condition_ok.append(load >= threshold)
            condition_known.append(native_known & torch.isfinite(load))
    bindings = spec.get("contact_bindings", [])
    if bindings:
        if contact_loads is None:
            raise ValueError("Contact relations require dense surface-load observations")
        loads = torch.as_tensor(contact_loads, device=device, dtype=x.dtype)
        if loads.shape != (B, T, len(bindings), 4):
            raise ValueError("Wrong contact observation shape")
        from core.sim.contact_tracking import activation_mask

        for i, rel in enumerate(bindings):
            a = loads[:, :, i]
            invalid = ~torch.isfinite(a).all(-1) | (a < 0).any(-1)
            a = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
            active = activation_mask(rel, clock, a)
            unknown = (a[:, :, 3] > 0) | invalid
            good = a[:, :, 0] >= rel["min_load_n"]
            violated = active & ~good
            condition_ids.append("surface:" + rel["id"] + ":load")
            condition_values.append(a[:, :, 0])
            condition_thresholds.append(float(rel["min_load_n"]))
            condition_ok.append(~violated)
            condition_known.append(~unknown)
            if rel["enforce"]:
                mode_ok &= ~violated & ~unknown
                known &= known_window(~unknown)

            def fraction(values):
                return (values & within).sum(1).to(x.dtype) / (steps + 1)

            relation_values[rel["id"]] = dict(
                active_fraction=fraction(active),
                supported_fraction=fraction(good),
                violation_fraction=fraction(violated),
                unknown_fraction=fraction(unknown),
                peak_surface_load_n=peak(a[:, :, 0]),
                peak_digit_load_n=peak(a[:, :, 1]),
                peak_hand_load_n=peak(a[:, :, 2]),
            )

    from library.phase_interactions import qualify

    observation = {name: torch.as_tensor(coupling_observation[name], device=device) for name in ("pair", "regions", "unknown")}
    policy = spec["phase_evaluation"]
    phase_ok, facts = qualify(
        phase,
        spec["phase_hands"],
        list(spec["entities"]),
        spec["capture_entities"],
        clock,
        timeline.expand_as(clock),
        observation,
        threshold=policy["contact_force_n"],
        grace=policy["contact_transition_grace_s"],
        sustain=spec["rest_speed_sustain_s"],
        within=within,
    )
    mode_ok &= phase_ok
    active = [within for _ in condition_ids]
    for name, force, comparison, ok, observed, core in facts:
        condition_ids.append(name)
        condition_values.append(force.to(x.dtype))
        condition_thresholds.append(0.0 if comparison == "le" else policy["contact_force_n"])
        condition_ok.append(ok)
        condition_known.append(observed)
        active.append(core)
    passive_bindings = spec.get("passive_joint_bindings") or []
    passive_values = {}
    if passive_bindings:
        ref_pq = torch.as_tensor(reference["reference_passive_qpos"], device=device, dtype=x.dtype)
        pq_act = (
            None
            if passive_joint_actual is None
            else torch.as_tensor(passive_joint_actual, device=device, dtype=x.dtype)
        )
        if pq_act is not None and pq_act.shape != (B, T, len(passive_bindings)):
            raise ValueError(
                f"Expected passive_joint_actual shape {(B, T, len(passive_bindings))}, got {tuple(pq_act.shape)}"
            )
        for pi, pb in enumerate(passive_bindings):
            jname = pb["name"]
            tol_val = float(pb["tolerance"])
            ref_q = _interp_scalar_track(ref_pq[:, int(pb["slot"])], times, clock)
            if pq_act is None:
                err_q = torch.full((B, T), float("nan"), device=device, dtype=x.dtype)
                obs_q = torch.zeros((B, T), device=device, dtype=torch.bool)
                ok_q = torch.zeros((B, T), device=device, dtype=torch.bool)
            else:
                q_cur = pq_act[:, :, pi]
                err_q = (q_cur - ref_q).abs()
                obs_q = torch.isfinite(q_cur) & torch.isfinite(err_q)
                ok_q = obs_q & (err_q <= tol_val)
            cid = f"joint:{jname}:position_error"
            condition_ids.append(cid)
            condition_values.append(err_q)
            condition_thresholds.append(tol_val)
            condition_ok.append(ok_q)
            condition_known.append(obs_q)
            active.append(within)
            if pb.get("enforce", True):
                mode_ok &= (~within) | ok_q
                known &= known_window(obs_q)
                worst = torch.maximum(worst, torch.where(obs_q & within, err_q / tol_val, 0.0))
            passive_values[jname] = dict(
                known=known_window(obs_q),
                error_rms=mean(torch.where(obs_q, err_q.square(), 0.0)).sqrt(),
                error_peak=peak(torch.where(obs_q, err_q, 0.0)),
                error_end=endpoint(torch.where(obs_q, err_q, 0.0)),
                unit=pb["unit"],
                tolerance=tol_val,
                enforced=bool(pb.get("enforce", True)),
            )
    phase_metadata = dict(condition_active=torch.stack(active, -1))
    good = (worst <= 1) & mode_ok & known[:, None]
    prefix = (good | ~within).to(torch.int32).cumprod(1).bool() & within
    indices = torch.arange(T, device=device)[None, :].expand(B, -1)
    last = torch.where(prefix, indices, 0).max(1).values
    first_bad = torch.where(~good & within, indices, T).min(1).values
    end = clock.gather(1, last[:, None])[:, 0]
    values = dict(
        qualified_progress_s=(end - clock[:, 0]).clamp_min(0),
        qualified_reference_end_s=end,
        planned_reference_start_s=clock[:, 0],
        planned_reference_end_s=endpoint(clock),
        worst_error_ratio=peak(worst),
        mean_error_ratio=mean(worst),
        first_deviation_local_step=first_bad,
        first_deviation_reference_s=clock.gather(1, first_bad.clamp_max(T - 1)[:, None])[:, 0],
    )
    exported = {k: v.detach().cpu().tolist() for k, v in values.items()}
    entities = {n: {k: v.detach().cpu().tolist() for k, v in vals.items()} for n, vals in entity_values.items()}
    relations = {n: {k: v.detach().cpu().tolist() for k, v in vals.items()} for n, vals in relation_values.items()}
    known_cpu = known.cpu().tolist()
    observed_steps = (steps + 1).cpu().tolist()
    for i, row in enumerate(rows):
        row.update(
            status="available" if known_cpu[i] else "unavailable",
            observed_steps=observed_steps[i],
            integration_measure=measure,
            metrics={k: v[i] for k, v in exported.items()} if known_cpu[i] else {},
            contact_relations={n: {k: v[i] for k, v in vals.items()} for n, vals in relations.items()},
        )
        row["entities"].update(
            {
                n: (dict(status="available", **{k: v[i] for k, v in vals.items()}) if known_cpu[i] else dict(status="unavailable"))
                for n, vals in entities.items()
            }
        )
        if passive_values:
            row["passive_joints"] = {
                jn: (
                    dict(
                        status="available",
                        error_rms=float(pvals["error_rms"][i].item()),
                        error_peak=float(pvals["error_peak"][i].item()),
                        error_end=float(pvals["error_end"][i].item()),
                        unit=pvals["unit"],
                        tolerance=pvals["tolerance"],
                        enforced=pvals["enforced"],
                    )
                    if bool(pvals["known"][i].item())
                    else dict(status="unavailable", unit=pvals["unit"], tolerance=pvals["tolerance"], enforced=pvals["enforced"])
                )
                for jn, pvals in passive_values.items()
            }
        if row["metrics"].get("first_deviation_local_step") == T:
            row["metrics"]["first_deviation_local_step"] = None
            row["metrics"]["first_deviation_reference_s"] = None
        if not known_cpu[i]:
            row["reason"] = "Missing, nonfinite, incomplete or mismatched reference/contact observation"
            row["contact_relations"] = {}

    semantic_observers = cfg.get("semantic_observers", [])
    if semantic_observers:
        raise ValueError("semantic_observers require full semantic tracking evaluator")
    required_surface = {"surface:" + row["id"] + ":load" for row in bindings if row["enforce"]}
    required_passive = {"joint:" + row["name"] + ":position_error" for row in passive_bindings if row.get("enforce", True)}
    return rows, dict(
        **phase_metadata,
        semantic_metric_names=np.asarray([]),
        semantic_values=torch.empty((B, T, 0), device=device),
        semantic_known=torch.empty((B, T, 0), device=device, dtype=torch.bool),
        reference_times_s=clock,
        qualified_prefix=prefix,
        qualification_mask=good & within,
        tracking_error_ratio=worst,
        contact_mode_ok=mode_ok,
        entity_position_error_m=dense_position,
        entity_rotation_error_rad=dense_rotation,
        entity_linear_velocity_error_m_s=torch.stack(linear_errors, -1),
        entity_angular_velocity_error_rad_s=torch.stack(angular_errors, -1),
        per_entity_known=entity_known,
        condition_ids=np.asarray(condition_ids),
        condition_enforced=np.asarray(
            [
                ":contact:" not in name
                if name.startswith("phase:")
                else (
                    name in required_passive
                    if name.startswith("joint:")
                    else (not name.startswith("surface:") or name in required_surface)
                )
                for name in condition_ids
            ],
            dtype=bool,
        ),
        condition_values=torch.stack(condition_values, -1) if condition_values else torch.empty((B, T, 0), device=device),
        condition_thresholds=(
            torch.stack(
                [
                    th.to(device=device, dtype=x.dtype).expand(B, T)
                    if torch.is_tensor(th)
                    else torch.full((B, T), float(th), device=device, dtype=x.dtype)
                    for th in condition_thresholds
                ],
                -1,
            )
            if condition_thresholds
            else torch.empty((B, T, 0), device=device, dtype=x.dtype)
        ),
        condition_ok=torch.stack(condition_ok, -1) if condition_ok else torch.ones((B, T, 0), device=device, dtype=torch.bool),
        condition_known=torch.stack(condition_known, -1) if condition_known else torch.ones((B, T, 0), device=device, dtype=torch.bool),
    )


def evaluate(
    actual,
    spec,
    reference_times,
    contact_loads=None,
    *,
    device=None,
    coupling_observation=None,
    actual_times=None,
    valid_steps=None,
    passive_joint_actual=None,
):
    dev = resolve_device(device)
    return _evaluate(
        actual,
        spec,
        reference_times,
        contact_loads,
        device=dev,
        coupling_observation=coupling_observation,
        actual_times=actual_times,
        valid_steps=valid_steps,
        passive_joint_actual=passive_joint_actual,
    )


def _is_grasp_or_load_condition_id(cid) -> bool:
    s = str(cid or "").lower()
    if "load_group" in s or ":grasp_" in s or "_grasp:" in s:
        return True
    tokens = [tok for part in s.split(":") for tok in part.split("_") if tok]
    if "grasp" in tokens:
        return True
    if "load" in tokens and "unsupported" not in tokens and "release" not in tokens:
        return True
    return False


def _extract_batch_scalar_signals(arrays, valid_steps):
    import torch as t

    raw_clock = arrays.get("reference_times_s")
    if raw_clock is None:
        return None
    clock = t.as_tensor(raw_clock)
    if clock.ndim != 2:
        return None
    B, T = int(clock.shape[0]), int(clock.shape[1])
    if B == 0:
        return []
    device = clock.device
    _, within = _sample_limits(t, clock, valid_steps)
    indices = t.arange(T, device=device)[None, :].expand(B, -1)

    raw_cids = arrays.get("condition_ids")
    cids = [str(c) for c in (raw_cids.tolist() if hasattr(raw_cids, "tolist") else (raw_cids or ()))]
    raw_cond_ok = arrays.get("condition_ok")
    raw_cond_known = arrays.get("condition_known")
    raw_cond_act = arrays.get("condition_active")
    raw_enf = arrays.get("condition_enforced")
    C = len(cids)
    if raw_cond_ok is not None and T > 0 and C > 0:
        cond_ok = t.as_tensor(raw_cond_ok, device=device, dtype=t.bool)
        cond_known = t.as_tensor(raw_cond_known, device=device, dtype=t.bool) if raw_cond_known is not None else None
        cond_act = t.as_tensor(raw_cond_act, device=device, dtype=t.bool) if raw_cond_act is not None else None
        enf = np.asarray(raw_enf, dtype=bool) if raw_enf is not None else np.ones(C, dtype=bool)
        grasp_cols = [
            ci for ci in range(min(C, int(cond_ok.shape[-1])))
            if bool(enf[ci]) and _is_grasp_or_load_condition_id(cids[ci])
        ]
        if grasp_cols:
            col_idx = t.as_tensor(grasp_cols, device=device, dtype=t.long)
            g_ok = cond_ok[:, :, col_idx]
            g_known = cond_known[:, :, col_idx] if cond_known is not None else t.ones_like(g_ok)
            g_act = cond_act[:, :, col_idx] if cond_act is not None else t.ones_like(g_ok)
            g_bad = (g_known & g_act & (~g_ok)).any(dim=-1) & within
            g_step = t.where(g_bad, indices, T).min(dim=1).values
            g_time = clock.gather(1, g_step.clamp_max(T - 1)[:, None])[:, 0]
            g_step_cpu = g_step.detach().cpu().tolist()
            g_time_cpu = g_time.detach().cpu().tolist()
            grasp_has_cond = True
        else:
            g_step_cpu, g_time_cpu, grasp_has_cond = [T] * B, [float("nan")] * B, True
    else:
        g_step_cpu, g_time_cpu, grasp_has_cond = [T] * B, [float("nan")] * B, False

    raw_ter = arrays.get("tracking_error_ratio")
    raw_qp = arrays.get("qualified_prefix")
    if raw_ter is not None and T > 0:
        ter = t.as_tensor(raw_ter, device=device)
        if raw_qp is not None:
            qp = t.as_tensor(raw_qp, device=device, dtype=t.bool)
            end_idx = t.where(qp & within, indices, 0).max(dim=1).values
        else:
            end_idx = t.where(within, indices, 0).max(dim=1).values
        end_err_cpu = ter.gather(1, end_idx[:, None])[:, 0].detach().cpu().tolist()
    else:
        end_err_cpu = [float("nan")] * B

    raw_qm = arrays.get("qualification_mask")
    if raw_qm is not None and T > 0:
        qm = t.as_tensor(raw_qm, device=device, dtype=t.bool)
        f_bad = (~qm) & within
        f_step = t.where(f_bad, indices, T).min(dim=1).values
        f_time = clock.gather(1, f_step.clamp_max(T - 1)[:, None])[:, 0]
        f_step_cpu = f_step.detach().cpu().tolist()
        f_time_cpu = f_time.detach().cpu().tolist()
    else:
        f_step_cpu, f_time_cpu = [T] * B, [float("nan")] * B

    out = []
    for i in range(B):
        if not grasp_has_cond:
            gf_s, gf_known = None, False
        elif int(g_step_cpu[i]) < T:
            v = float(g_time_cpu[i])
            gf_s, gf_known = (v, True) if math.isfinite(v) else (None, False)
        else:
            gf_s, gf_known = None, True
        ee_v = float(end_err_cpu[i])
        end_pose_err = ee_v if math.isfinite(ee_v) else None
        if int(f_step_cpu[i]) < T:
            fv = float(f_time_cpu[i])
            first_fail = fv if math.isfinite(fv) else None
        else:
            first_fail = None
        out.append(
            dict(
                first_grasp_failure_s=gf_s,
                first_grasp_failure_known=bool(gf_known),
                end_pose_error_ratio=end_pose_err,
                first_failure_s=first_fail,
            )
        )
    return out


def save_batch(
    root,
    filename,
    names,
    actual,
    spec,
    reference_times,
    contact_loads=None,
    *,
    device=None,
    actual_times=None,
    coupling_observation=None,
    contact_witness_gaps_m=None,
    search_scope=None,
    video_cost=None,
    valid_steps=None,
    surface_gaps=None,
    object_pair_gaps=None,
    support_up_force_n=None,
    hand_support_load_n=None,
    hand_names=None,
    hand_self_contact_n=None,
    grasp_opposition_ratio=None,
    hand_object_normal_n=None,
    passive_joint_actual=None,
    write_npz=True,
    in_memory_out=None,
    _eval_fn=None,
):
    del search_scope, video_cost, surface_gaps, object_pair_gaps
    dev = resolve_device(device)
    eval_fn = evaluate if _eval_fn is None else _eval_fn
    eval_kwargs = dict(
        device=dev,
        coupling_observation=coupling_observation,
        actual_times=actual_times,
        valid_steps=valid_steps,
    )
    if passive_joint_actual is not None:
        eval_kwargs["passive_joint_actual"] = passive_joint_actual
    summaries, arrays = eval_fn(
        actual,
        spec,
        reference_times,
        contact_loads,
        **eval_kwargs,
    )
    scalar_signals = _extract_batch_scalar_signals(arrays, valid_steps)
    if scalar_signals is not None and len(scalar_signals) == len(summaries):
        for summary, sig in zip(summaries, scalar_signals):
            summary.setdefault("metrics", {}).update(sig)

    if actual_times is not None:
        import torch as t

        clock = arrays["reference_times_s"]
        actual_clock = t.as_tensor(actual_times, device=clock.device, dtype=clock.dtype).expand_as(clock)
        arrays["actual_times_s"] = actual_clock
        q = t.as_tensor(actual, device=clock.device, dtype=clock.dtype)[..., 3:]
        relative = quaternion_multiply(q[:, 1:], conjugate(q[:, :-1]))
        angle = 2 * t.atan2(t.linalg.vector_norm(relative[..., 1:], dim=-1), relative[..., 0].abs())
        duration = actual_clock.diff(dim=1)[..., None]
        speed = t.where(duration > 0, angle / duration, t.nan)
        arrays["estimated_angular_velocity_world_rad_s"] = t.cat((t.full_like(speed[:, :1], t.nan), speed), dim=1)

    def host(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    need_payload = bool(write_npz) or (in_memory_out is not None)
    payload = None
    if need_payload:
        payload = dict(
            poses_xyz_wxyz=host(actual),
            **{k: host(v) for k, v in arrays.items()},
            candidates=np.asarray(names),
            entities=np.asarray(list(spec["capture_entities"])),
            tracked_entities=np.asarray(list(spec["entities"])),
        )
        if valid_steps is not None:
            payload["valid_steps"] = host(valid_steps)
        if contact_loads is not None:
            payload["contact_loads"] = host(contact_loads)
            payload["contact_relation_ids"] = np.asarray([row["id"] for row in spec.get("contact_bindings", [])])
        if contact_witness_gaps_m is not None:
            payload["contact_witness_gaps_m"] = host(contact_witness_gaps_m)
        if coupling_observation is not None:
            payload["coupling_hands"] = np.asarray(spec["phase_hands"])
            for key, value in coupling_observation.items():
                payload["coupling_" + key] = host(value)
        if support_up_force_n is not None:
            payload["support_up_force_n"] = np.asarray(host(support_up_force_n), dtype=np.float32)
        if hand_support_load_n is not None:
            payload["hand_support_load_n"] = np.asarray(host(hand_support_load_n), dtype=np.float32)
            if hand_names is not None:
                payload["hand_names"] = np.asarray(list(hand_names))
        if hand_self_contact_n is not None:
            payload["hand_self_contact_n"] = np.asarray(host(hand_self_contact_n), dtype=np.float32)
            if hand_names is not None and "hand_names" not in payload:
                payload["hand_names"] = np.asarray(list(hand_names))
        if grasp_opposition_ratio is not None:
            payload["grasp_opposition_ratio"] = np.asarray(host(grasp_opposition_ratio), dtype=np.float32)
        if hand_object_normal_n is not None:
            payload["hand_object_normal_n"] = np.asarray(host(hand_object_normal_n), dtype=np.float32)

    path = (Path(root) / filename) if (root is not None and filename is not None) else None
    if write_npz:
        if path is None:
            raise ValueError("save_batch(write_npz=True) requires root and filename")
        with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in payload.items():
                with archive.open(key + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, value, allow_pickle=False)
        binding = dict(
            path=filename,
            sha256=sha256(path),
            spec_sha256=digest(spec),
            sampling="every native step including initial state",
        )
    else:
        binding = dict(
            path=None,
            sha256=None,
            spec_sha256=digest(spec),
            sampling="every native step including initial state",
            in_memory=True,
        )
    if in_memory_out is not None:
        in_memory_out["arrays"] = payload
        in_memory_out["path"] = str(path) if (write_npz and path is not None) else None
        in_memory_out["sha256"] = binding["sha256"]
        in_memory_out["names"] = list(names)
    return {name: dict(summaries[i], trace=dict(binding, row=i)) for i, name in enumerate(names)}


def execution_contract(forecast_dir, branch, steps):
    del branch, steps
    root = Path(forecast_dir)
    root = root if (root / "OBJECT_PROGRESS.json").is_file() else root.parent
    path = root / "OBJECT_PROGRESS.json"
    if not path.is_file():
        return None
    spec = read_json(path)
    if spec.get("schema") != "bimanual.reference_tracking_spec.v1":
        return None
    if sha256(path) != read_json(root / "RESULT.json")["object_progress"]["sha256"]:
        raise ValueError("Changed reference tracking specification")
    return spec


def native_observation(trace, spec):
    from core.sim.contact_tracking import native_coupling
    from library.coupling_modes import load_contract

    contract, _ = load_contract(spec["coupling_contract"])
    return native_coupling(trace, contract)


def annotate_execution(root, spec, *, trace_name="trace.jsonl.gz", device=None):
    """Measure the actual saved prefix with the same observer; CUDA with clean CPU fallback."""
    import torch
    from core.sim.contact_tracking import _native_loads

    root = Path(root)
    dev = resolve_device(device)
    trace_path = root / trace_name
    raw_bytes = trace_path.read_bytes()
    text = gzip.decompress(raw_bytes).decode("utf-8") if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes.decode("utf-8")
    trace = [json.loads(line) for line in text.splitlines() if line]
    if not trace:
        raise ValueError(f"Empty native trace: {trace_path}")
    poses = poses_from_matrices(
        [[s["observation"]["coupling_states"][e]["root_pose"] for e in spec["capture_entities"]] for s in trace],
        device=dev,
    )[None]
    loads = _native_loads(trace, spec["contact_bindings"], device=dev) if spec.get("contact_bindings") else None
    passive_bindings = spec.get("passive_joint_bindings") or []
    passive_actual = None
    if passive_bindings:
        from core.sim.passive_joints import extract_passive_joint_state

        prev_qs: list[float | None] = [None] * len(passive_bindings)
        p_rows = []
        for s in trace:
            obs_s = s.get("observation")
            row_vals = []
            for bi, pb in enumerate(passive_bindings):
                qv, _ = extract_passive_joint_state(obs_s, pb, prev_q=prev_qs[bi])
                if math.isfinite(qv):
                    prev_qs[bi] = qv
                row_vals.append(qv)
            p_rows.append(row_vals)
        passive_actual = torch.as_tensor([p_rows], device=dev, dtype=torch.float64)
    summary = save_batch(
        root,
        "REFERENCE_TRACE.npz",
        ["actual_prefix"],
        poses,
        spec,
        [[s["reference_time_s"] for s in trace]],
        loads,
        device=dev,
        actual_times=torch.as_tensor([[s["observation"]["time_s"] for s in trace]], device=dev, dtype=torch.float64),
        coupling_observation=native_observation(trace, spec),
        passive_joint_actual=passive_actual,
    )["actual_prefix"]
    summary.update(
        prefix_fully_qualified=summary.get("status") == "available" and summary.get("metrics", {}).get("first_deviation_local_step") is None,
        actual_start_s=trace[0]["observation"]["time_s"],
        actual_end_s=trace[-1]["observation"]["time_s"],
        qualification_scope="This executed prefix only; reference clock is inherited, not a semantic stage or whole-task success",
    )
    write_json(root / "REFERENCE_TRACKING.json", summary)
    return summary
