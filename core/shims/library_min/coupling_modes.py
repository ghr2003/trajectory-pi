"""Minimal coupling contract loading and order-preserving distance helpers."""
import math
from pathlib import Path
import mujoco
import numpy as np
from .common import arrays, read_json, resolve, sha256

MODE_NAMES = ("ENV_REST", "RIGID_CO_MOVING", "IN_HAND_MANIPULATION", "BALLISTIC_FLIGHT", "SURFACE_INTERACTION")
REGIONS = ("thumb", "index", "middle", "ring", "pinky", "palm")
SCHEMA = "reference_bundle.coupling.v1"
REHEARSAL_MODE_PRIVILEGED = "privileged_rehearsal"
REHEARSAL_MODE_GEOMETRIC_INIT = "geometric_init_v1"
REHEARSAL_MODES = (REHEARSAL_MODE_PRIVILEGED, REHEARSAL_MODE_GEOMETRIC_INIT)
GEOMETRIC_INIT_PROVENANCE = "declared_geometric_init_not_measured"
PRIVILEGED_REHEARSAL_PROVENANCE = "privileged_rehearsal_measured"
GEOMETRIC_INIT_UNMEASURED_CHANNELS = ("contact_forces", "dynamic_tracking", "liftoff_feasibility", "release_stability", "unaided_rollout")
_GEOMETRIC_INIT_FORBIDDEN_ARRAYS = ("actual_wrist_root_pose", "actual_body_pose", "q_actual", "assistance_force", "assistance_torque", "actuated")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(record, base=Path(".")):
    path = resolve(base, record["path"])
    require(sha256(path) == record["sha256"], "Coupling artifact changed")
    return path


def load_contract(record, *, model_hash=None):
    path = checked(record)
    r = read_json(path)
    require(r["schema"] == SCHEMA and r["status"] == "complete", "Complete coupling rehearsal required")
    mode = r.get("rehearsal_mode", REHEARSAL_MODE_PRIVILEGED)
    require(mode in REHEARSAL_MODES, f"Invalid coupling rehearsal_mode: {mode!r}")
    if mode == REHEARSAL_MODE_GEOMETRIC_INIT:
        require(r.get("reference_fidelity_verified") is not True and r.get("unaided_execution_verified") is False
                and r.get("coupling_arrays_provenance") == GEOMETRIC_INIT_PROVENANCE, "Invalid geometric_init_v1 contract")
        smap, unm = r.get("channel_measurement_status"), r.get("unmeasured_channels")
        require(isinstance(smap, dict) and isinstance(unm, list) and all(smap.get(c) == "unknown" and c in unm for c in GEOMETRIC_INIT_UNMEASURED_CHANNELS), "Missing geometric_init_v1 unmeasured channels")
    if model_hash is not None:
        require(r["compiled_model_sha256"] == model_hash, "Coupling model identity differs")
    vals = arrays(checked(r["arrays"], path.parent))
    times = vals["reference_time_s"]
    n, h, c = len(r["entities"]), len(r["hands"]), len(r["capture_entities"])
    require(times.ndim == 1 and len(times) >= 2 and np.all(np.diff(times) > 0), "Coupling reference clock invalid")
    require(vals["mode"].shape == (len(times), n) and np.isin(vals["mode"], np.arange(5)).all(), "Coupling mode shape invalid")
    require(vals["frame_owner"].shape == (len(times), n) and np.all((vals["frame_owner"] >= -1) & (vals["frame_owner"] < c)), "Coupling frame owner invalid")
    require(vals["working_contact"].shape == (len(times), h, n, len(REGIONS)), "Coupling contact set invalid")
    if "near_region_weight" in vals:
        near = vals["near_region_weight"]
        require(near.shape == vals["working_contact"].shape and np.isfinite(near).all() and np.all((near >= 0) & (near <= 1)), "Invalid rehearsal geometry weights")
    require(vals["reference_body_pose"].shape == (len(times), c, 7) and np.isfinite(vals["reference_body_pose"]).all(), "Coupling target poses invalid")
    passive_names = r.get("passive_joint_names")
    if passive_names is not None or "reference_passive_qpos" in vals:
        require(
            isinstance(passive_names, list)
            and all(isinstance(name, str) and bool(name.strip()) for name in passive_names)
            and len(passive_names) == len(set(passive_names)),
            "Coupling passive_joint_names must be a list of unique non-empty joint names",
        )
        if passive_names:
            require("reference_passive_qpos" in vals, "Coupling reference_passive_qpos missing for passive_joint_names")
            pq = vals["reference_passive_qpos"]
            require(
                pq.shape == (len(times), len(passive_names)) and np.isfinite(pq).all(),
                "Coupling reference_passive_qpos shape or finiteness invalid",
            )
        elif "reference_passive_qpos" in vals:
            pq = vals["reference_passive_qpos"]
            require(pq.shape == (len(times), 0), "Coupling reference_passive_qpos must be empty when passive_joint_names is empty")
    require(r["mode_names"] == list(MODE_NAMES) and r["region_names"] == list(REGIONS), "Coupling semantic order changed")
    if mode == REHEARSAL_MODE_GEOMETRIC_INIT:
        require(not any(k in vals for k in _GEOMETRIC_INIT_FORBIDDEN_ARRAYS), "geometric_init_v1 must not contain assisted arrays")
    return r, vals


_GJK_OFFSETS = (np.array([1.1e-7, 1.3e-7, 1.7e-7]), np.array([-1.9e-7, 1.3e-7, -1.1e-7]))


def ordered_geom_distance(model, data, ga, gb, distmax, fromto=None):
    ga, gb = int(ga), int(gb)
    swap = int(model.geom_type[ga]) > int(model.geom_type[gb])
    g0, g1 = (gb, ga) if swap else (ga, gb)

    def _call(buf):
        d = float(mujoco.mj_geomDistance(model, data, g0, g1, distmax, buf))
        if swap and buf is not None:
            buf[:3], buf[3:] = buf[3:].copy(), buf[:3].copy()
        return d

    dist = _call(fromto)
    chk = fromto if (fromto is not None or dist != 0.0) else np.empty(6, dtype=np.float64)
    if fromto is None and dist == 0.0:
        dist = _call(chk)
    if chk is not None and math.isfinite(dist) and dist < distmax - 1e-9:
        if abs(float(np.linalg.norm(chk[3:] - chk[:3])) - abs(dist)) > max(1e-4, 1e-2 * abs(dist)):
            saved = data.geom_xpos[gb].copy()
            pb = np.empty(6, dtype=np.float64)
            try:
                for off in _GJK_OFFSETS:
                    data.geom_xpos[gb] = saved + off
                    pb.fill(np.nan)
                    dt = _call(pb)
                    if math.isfinite(dt) and (dt >= distmax - 1e-9 or abs(float(np.linalg.norm(pb[3:] - pb[:3])) - abs(dt)) <= max(1e-4, 1e-2 * abs(dt))):
                        if dt < distmax - 1e-9:
                            pb[3:] -= off
                        if fromto is not None:
                            fromto[:] = pb
                        return dt
            finally:
                data.geom_xpos[gb] = saved
    return dist


def surface_normal_from_fd(model, data, ga, gb, *, eps=5e-4):
    ga, gb = int(ga), int(gb)
    saved, grad, cutoff = data.geom_xpos[ga].copy(), np.zeros(3, dtype=float), max(0.02, 10.0 * eps)
    try:
        for ax in range(3):
            data.geom_xpos[ga] = saved
            data.geom_xpos[ga, ax] = saved[ax] + eps
            dp = ordered_geom_distance(model, data, ga, gb, cutoff, None)
            data.geom_xpos[ga] = saved
            data.geom_xpos[ga, ax] = saved[ax] - eps
            dm = ordered_geom_distance(model, data, ga, gb, cutoff, None)
            if not (np.isfinite(dp) and np.isfinite(dm)):
                return np.zeros(3, dtype=float)
            grad[ax] = (dp - dm) / (2.0 * eps)
    finally:
        data.geom_xpos[ga] = saved
    mag = float(np.linalg.norm(grad))
    return grad / mag if mag > 1e-6 else np.zeros(3, dtype=float)
