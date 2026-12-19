"""Versioned Sharpa Wave area-contact elastomer profile (`sharpa_area_contact_v1`).

All geometry and compliance values are derived from verifiable sources:
- Official Sharpa Wave STL bounding envelopes (world/DP frame):
  - `elastomer_HB1_TH.STL`: x in [11.18, 30.86] mm (19.67 mm),
    y in [-6.26, +7.81] mm (14.07 mm), z in [-8.13, +8.13] mm (16.27 mm).
  - `elastomer_HB1_4F.STL`: x in [7.22, 27.15] mm (19.93 mm),
    y in [-4.75, +6.85] mm (11.60 mm), z in [-6.83, +6.83] mm (13.67 mm).
  (Left DP palmar face is +Y; right DP palmar face is -Y; +X is distal, Z is lateral.)
- `2x2` zero-DoF patch geometry: `r_patch = 2.0 mm`, capsule half-length `h_patch = 1.0 mm`
  along DP +X, longitudinal offsets `±4.0 mm` around elastomer X-midpoint, lateral offsets
  `±4.0 mm` (thumb) / `±3.2 mm` (4F) around Z=0, palmar tangent flush to STL palmar face.
- Recessed rigid backing core depth: `dwidth = 2.5 mm` directly from `DEPLOYMENT.json`
  elastomer compliance impedance `solimp[2] = 0.0025 m` (`r_backing = r_0 - dwidth`).
- Compatibility: `condim=6` on patches, `multiccd=disable` (MuJoCo 4.0.1 / 3.3.7 /
  `mujoco_warp 0.0.2` parity); friction/rolling coefficients carry `measured: False`.
"""
from __future__ import annotations

import copy
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

PHYSICS_CONTACT_PROFILES = ("baseline_v1", "sharpa_area_contact_v1", "sharpa_se_pyrua_r49.v1")
DEFAULT_PHYSICS_CONTACT_PROFILE = "baseline_v1"

# Derived directly from DEPLOYMENT.json elastomer solimp[2] = dwidth = 0.0025 m.
ELASTOMER_DWIDTH_M = 0.0025
PATCH_CAPSULE_RADIUS_M = 0.0020
PATCH_CAPSULE_HALF_LEN_M = 0.0010

# Derived from official Sharpa Wave elastomer STL envelopes (in DP local frame).
SHARPA_ELASTOMER_ENVELOPES_M: dict[str, dict[str, Any]] = {
    "thumb": {
        "stl": "elastomer_HB1_TH.STL",
        "x_mid_m": 0.5 * (0.01118 + 0.03086),   # 0.02102 m
        "palmar_abs_y_m": 0.00781,              # +0.00781 (left) / -0.00781 (right)
        "dx_offset_m": 0.0040,                  # ±4.0 mm longitudinal
        "dz_offset_m": 0.0040,                  # ±4.0 mm lateral (outer edge ±6.0 mm <= 8.13 mm)
    },
    "4F": {
        "stl": "elastomer_HB1_4F.STL",
        "x_mid_m": 0.5 * (0.00722 + 0.02715),   # 0.017185 m
        "palmar_abs_y_m": 0.00685,              # +0.00685 (left) / -0.00685 (right)
        "dx_offset_m": 0.0040,                  # ±4.0 mm longitudinal
        "dz_offset_m": 0.0032,                  # ±3.2 mm lateral (outer edge ±5.2 mm <= 6.83 mm)
    },
}

# Friction / rolling coefficients are uncalibrated engineering priors until hardware dynamometry.
SHARPA_AREA_CONTACT_PROVENANCE: dict[str, Any] = {
    "profile": "sharpa_area_contact_v1",
    "backing_recess_dwidth_m": ELASTOMER_DWIDTH_M,
    "backing_recess_source": "DEPLOYMENT.json surface_materials.robot_elastomer_pad impedance[2] (solimp dwidth = 0.0025 m)",
    "patch_radius_m": PATCH_CAPSULE_RADIUS_M,
    "patch_half_length_m": PATCH_CAPSULE_HALF_LEN_M,
    "patch_layout": "2x2",
    "patch_envelopes": SHARPA_ELASTOMER_ENVELOPES_M,
    "condim": 6,
    "multiccd": "disable",
    "friction_measured": False,
    "measured": False,
}

_FINGER_DIGITS = ("thumb", "index", "middle", "ring", "pinky")


def normalize_physics_contact_profile(profile: str | None) -> str:
    value = DEFAULT_PHYSICS_CONTACT_PROFILE if profile is None else str(profile).strip()
    if value not in PHYSICS_CONTACT_PROFILES:
        raise ValueError(f"Unsupported physics_contact_profile: {profile!r}; expected one of {PHYSICS_CONTACT_PROFILES}")
    return value


def ensure_multiccd_disabled(assembled_mujoco: ET.Element) -> None:
    """Ensure <option><flag multiccd="disable"/></option> for 4.0.1 / 3.3.7 / mujoco_warp parity."""
    option = assembled_mujoco.find("option")
    if option is None:
        option = ET.SubElement(assembled_mujoco, "option")
    flag = option.find("flag")
    if flag is None:
        flag = ET.SubElement(option, "flag")
    flag.set("multiccd", "disable")


def _patch_centers_for_digit(side: str, digit: str) -> list[tuple[float, float, float]]:
    env = SHARPA_ELASTOMER_ENVELOPES_M["thumb" if digit == "thumb" else "4F"]
    palmar_sign = 1.0 if side == "left" else -1.0
    y_center = palmar_sign * (env["palmar_abs_y_m"] - PATCH_CAPSULE_RADIUS_M)
    x_mid = env["x_mid_m"]
    dx, dz = env["dx_offset_m"], env["dz_offset_m"]
    return [
        (x_mid + sx * dx, y_center, sz * dz)
        for sx in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]


def apply_sharpa_area_contact_to_tree(
    root: ET.Element,
    side: str,
    configured_hand: dict[str, Any],
    fmt,
    *,
    dwidth_m: float = ELASTOMER_DWIDTH_M,
) -> list[str]:
    """Mutate one hand XML subtree for `sharpa_area_contact_v1` and register pad geom names.

    1. Retains the single `{side}_{digit}_fingertip_collision` geom in `collision_geom_names`
       and recesses its capsule radius by `dwidth_m` (`r_backing = r_0 - dwidth_m`) as the
       anti-penetration backing core.
    2. Appends 4 zero-DoF `2x2` elastomer capsules (`{side}_{digit}_pad_{0..3}`) directly under
       each distal phalanx body, inscribed inside the official STL envelope with palmar tangent flush.
    3. Records `pad_collision_geom_names` on each finger surface in `configured_hand`.
    """
    bodies_by_name = {b.get("name"): b for b in root.iter("body") if b.get("name")}
    added_pad_names: list[str] = []

    for digit in _FINGER_DIGITS:
        surface = configured_hand["contact_surfaces"][digit]
        dp_body = bodies_by_name.get(surface["body"])
        if dp_body is None:
            raise ValueError(f"Missing DP body {surface['body']!r} for {side}/{digit}")
        backing_names = list(surface["collision_geom_names"])
        if len(backing_names) != 1:
            raise ValueError(f"{side}/{digit} expects exactly 1 backing capsule, got {backing_names}")
        backing_name = backing_names[0]
        backing_geom = next(
            (g for g in dp_body.findall("geom") if g.get("name") == backing_name),
            None,
        )
        if backing_geom is None:
            raise ValueError(f"Missing backing geom {backing_name!r} under {surface['body']!r}")
        size_vals = np.fromstring(backing_geom.get("size", ""), sep=" ")
        if len(size_vals) < 2:
            raise ValueError(f"Expected capsule size (radius half_len) on {backing_name!r}")
        r_0, h_0 = float(size_vals[0]), float(size_vals[1])
        r_backing = r_0 - float(dwidth_m)
        if r_backing <= 0.001:
            raise ValueError(f"Backing radius underflow for {backing_name!r}: {r_0} - {dwidth_m}")
        backing_geom.set("size", fmt([r_backing, h_0]))

        # Align capsule local Z with DP +X (longitudinal finger axis): quat=(w,x,y,z)=1/sqrt(2)*(1,0,1,0).
        patch_quat = "0.7071067811865476 0 0.7071067811865476 0"
        pad_names: list[str] = []
        for idx, (px, py, pz) in enumerate(_patch_centers_for_digit(side, digit)):
            pname = f"{side}_{digit}_pad_{idx}"
            pad_names.append(pname)
            added_pad_names.append(pname)
            ET.SubElement(
                dp_body,
                "geom",
                {
                    "name": pname,
                    "type": "capsule",
                    "size": fmt([PATCH_CAPSULE_RADIUS_M, PATCH_CAPSULE_HALF_LEN_M]),
                    "pos": fmt([px, py, pz]),
                    "quat": patch_quat,
                    "group": "3",
                    "rgba": "0.15 0.75 0.35 0.65",
                    "condim": "6",
                },
            )
        surface["pad_collision_geom_names"] = pad_names

    return added_pad_names


def enforce_area_patch_condim6(root: ET.Element, pad_geom_names: list[str]) -> None:
    """Ensure 2x2 elastomer patch geoms keep condim=6 after surface material assignment."""
    target = set(pad_geom_names)
    if not target:
        return
    for geom in root.iter("geom"):
        if geom.get("name") in target:
            geom.set("condim", "6")


def register_area_pad_names(configured_hand: dict[str, Any], side: str) -> None:
    """Register canonical 2x2 pad collision geom names on one configured hand dict."""
    for digit in _FINGER_DIGITS:
        surface = configured_hand["contact_surfaces"][digit]
        surface["pad_collision_geom_names"] = [f"{side}_{digit}_pad_{i}" for i in range(4)]


def build_area_contact_embodiment(
    base_dict: dict[str, Any],
    *,
    profile: str = "sharpa_area_contact_v1",
) -> dict[str, Any]:
    """Return a copy of sharpa_embodiment configured for ``profile``."""
    norm = normalize_physics_contact_profile(profile)
    out = copy.deepcopy(base_dict)
    out["physics_contact_profile"] = norm
    if norm == "sharpa_area_contact_v1":
        for side, hand in out["hands"].items():
            register_area_pad_names(hand, side)
    elif norm == "sharpa_se_pyrua_r49.v1":
        for hand in out["hands"].values():
            for digit in _FINGER_DIGITS:
                hand["contact_surfaces"][digit].pop("pad_collision_geom_names", None)
    return out
