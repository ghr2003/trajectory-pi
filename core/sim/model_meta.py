"""Pure static MuJoCo model index (no dynamic execution state)."""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


def extract_model_meta(
    model: mujoco.MjModel,
    *,
    binding: Any = None,
    embodiment: Any = None,
) -> dict[str, Any]:
    """Build a pure static index of bodies, geoms, regions, joints, actuators, kp, and ctrlrange."""
    body_ids = {
        (model.body(i).name or f"body_{i}"): int(i)
        for i in range(model.nbody)
    }
    geom_ids = {
        (model.geom(i).name or f"geom_{i}"): int(i)
        for i in range(model.ngeom)
    }
    joint_ids = {
        (model.joint(i).name or f"joint_{i}"): int(i)
        for i in range(model.njnt)
    }
    actuator_ids = {
        (model.actuator(i).name or f"actuator_{i}"): int(i)
        for i in range(model.nu)
    }

    kp: dict[str, float] = {}
    ctrlrange: dict[str, list[float] | None] = {}
    for name, aid in actuator_ids.items():
        kp[name] = float(model.actuator_gainprm[aid, 0])
        if bool(model.actuator_ctrllimited[aid]):
            lo, hi = model.actuator_ctrlrange[aid]
            ctrlrange[name] = [float(lo), float(hi)]
        else:
            ctrlrange[name] = None

    regions: dict[str, dict[str, Any]] = {}
    if embodiment is None:
        try:
            from scene_adapter.embodiment import RobotEmbodimentSpec
            embodiment = RobotEmbodimentSpec.sharpa_wave()
        except Exception:
            embodiment = None

    if embodiment is not None:
        try:
            resolved = embodiment.resolve_surfaces(model)
        except ValueError:
            resolved = {}
        for (side, region), spec in resolved.items():
            regions[f"{side}:{region}"] = {
                "hand": side,
                "region": region,
                "body_id": int(spec["body_id"]),
                "geom_ids": [int(g) for g in spec["geom_ids"]],
                "primary_geom_ids": [int(g) for g in spec["primary_geom_ids"]],
                "pad_geom_ids": [int(g) for g in spec["pad_geom_ids"]],
            }

    meta: dict[str, Any] = {
        "body_ids": body_ids,
        "geom_ids": geom_ids,
        "regions": regions,
        "joint_ids": joint_ids,
        "actuator_ids": actuator_ids,
        "kp": kp,
        "ctrlrange": ctrlrange,
        "dt_s": float(model.opt.timestep),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
    }

    if binding is not None:
        meta["hands"] = [
            {
                "side": h["side"],
                "body_id": int(h["body_id"]),
                "body_ids": sorted(int(b) for b in h["body_ids"]),
                "joint_ids": [int(j) for j in h["jids"]],
                "actuator_ids": [int(a) for a in h["aids"]],
                "wrist_actuator_ids": [int(a) for a in h["wrist_aids"]],
                "joint_names": list(h["joint_names"]),
                "actuator_names": list(h["actuator_names"]),
                "kp": np.asarray(model.actuator_gainprm[h["aids"], 0], dtype=np.float64).tolist(),
                "ctrlrange": np.asarray(model.actuator_ctrlrange[h["aids"]], dtype=np.float64).tolist(),
                "lower": np.asarray(h["lower"], dtype=np.float64).tolist(),
                "upper": np.asarray(h["upper"], dtype=np.float64).tolist(),
            }
            for h in binding.hands
        ]
        meta["objects"] = [
            {
                "id": o["id"],
                "body_id": int(o["body_id"]),
                "body_ids": sorted(int(b) for b in o["body_ids"]),
            }
            for o in binding.objects
        ]

    return meta
