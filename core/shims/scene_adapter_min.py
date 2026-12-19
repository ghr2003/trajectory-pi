"""Fallback scene_adapter shim used ONLY when pass1/ is not loaded."""
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


def collision_geom_ids(model, body, names, side):
    explicit = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
    ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body and (model.geom_contype[g] or model.geom_conaffinity[g] or g in explicit)]
    if not names:
        return ids
    by_name = {model.geom(g).name: g for g in ids}
    if any(n not in by_name and f"{side}__{n}" not in by_name for n in names):
        raise ValueError("Missing configured collision geometry on " + model.body(body).name)
    return [by_name[n] if n in by_name else by_name[f"{side}__{n}"] for n in names]


@dataclass(frozen=True)
class RobotEmbodimentSpec:
    hands: dict
    wrist_time_constant_s: float
    wrist_damping_ratio: float
    wrist_solimp: tuple
    wrist_drive: dict | None = None
    physics_contact_profile: str | None = None

    @classmethod
    def from_dict(cls, value):
        req = {"hands", "wrist_time_constant_s", "wrist_damping_ratio", "wrist_solimp"}
        if not (req <= set(value) <= (req | {"wrist_drive", "physics_contact_profile"})):
            raise ValueError("RobotEmbodimentSpec has missing or unknown fields")
        hands = copy.deepcopy(value["hands"])
        for side, hand in hands.items():
            for region, surf in hand["contact_surfaces"].items():
                if set(surf) - {"body", "collision_geom_names", "pad_mesh_names", "shell_mesh_names", "collision_links", "pad_collision_geom_names"}:
                    raise ValueError(f"{side}/{region}: unknown surface fields")
        return cls(hands, float(value["wrist_time_constant_s"]), float(value["wrist_damping_ratio"]),
                   tuple(np.asarray(value["wrist_solimp"], dtype=float)), copy.deepcopy(value.get("wrist_drive")), value.get("physics_contact_profile"))

    @classmethod
    def sharpa_wave(cls, *, physics_contact_profile="baseline_v1"):
        p = Path(__file__).resolve().parents[2] / "pass1" / "scene_adapter" / "sharpa_embodiment.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}")
        raw = json.loads(p.read_text())
        if str(physics_contact_profile or "baseline_v1").strip() == "sharpa_area_contact_v1":
            raw["physics_contact_profile"] = "sharpa_area_contact_v1"
            for side, hand in raw["hands"].items():
                for d in ("thumb", "index", "middle", "ring", "pinky"):
                    hand["contact_surfaces"][d]["pad_collision_geom_names"] = [f"{side}_{d}_pad_{i}" for i in range(4)]
        return cls.from_dict(raw)

    def to_dict(self):
        out = dict(hands=copy.deepcopy(self.hands), wrist_time_constant_s=self.wrist_time_constant_s, wrist_damping_ratio=self.wrist_damping_ratio, wrist_solimp=list(self.wrist_solimp))
        if self.wrist_drive is not None:
            out["wrist_drive"] = copy.deepcopy(self.wrist_drive)
        if self.physics_contact_profile is not None:
            out["physics_contact_profile"] = self.physics_contact_profile
        return out

    def resolve_surfaces(self, model):
        import mujoco
        result = {}
        for side, hand in self.hands.items():
            root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand["root_body"])
            if root < 0:
                continue

            def _resolve(link, *, geom_names=None):
                body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link["body"])
                if body < 0:
                    raise ValueError(f"Missing configured contact body {side}/{link['body']}")
                anc = body
                while anc > 0 and anc != root:
                    anc = int(model.body_parentid[anc])
                if anc != root:
                    raise ValueError("Contact surface is outside its configured hand")
                ids = collision_geom_ids(model, body, link["collision_geom_names"] if geom_names is None else geom_names, side)
                if not ids:
                    raise ValueError(f"Missing configured collision surface {side}/{link['body']}")
                return dict(body_id=body, geom_ids=ids)

            for region, surf in hand["contact_surfaces"].items():
                backing = _resolve(surf)
                pad_names = surf.get("pad_collision_geom_names")
                if pad_names:
                    pads = _resolve(surf, geom_names=pad_names)["geom_ids"]
                    primary = list(dict.fromkeys([*backing["geom_ids"], *pads]))
                else:
                    pads = backing["geom_ids"] if surf["pad_mesh_names"] and region != "palm" else []
                    primary = backing["geom_ids"]
                links = {seg: _resolve(lk) for seg, lk in surf.get("collision_links", {}).items()}
                ids = sorted({*primary, *(g for lk in links.values() for g in lk["geom_ids"])})
                result[(side, region)] = dict(body_id=backing["body_id"], geom_ids=ids, primary_geom_ids=primary,
                                              backing_geom_ids=backing["geom_ids"], pad_geom_ids=pads, links=links, spec=copy.deepcopy(surf))
        if not result:
            raise ValueError("No configured robot hand exists in the compiled scene")
        return result
def validate_working_parts(entity, parts, *, matches_model, expected=()):
    if not isinstance(parts, list) or not parts or any(not isinstance(p, dict) or not str(p.get("part", "")).strip() for p in parts):
        raise ValueError(f"Model fidelity review: {entity}: identify its working or load-bearing parts")
