"""Pure-MuJoCo Dual FR3 + Sharpa Wave SE kinematics, D405 wrist camera collision, and continuous IK.

Aligned with ``20261117_bd425236_hands-r49/twin.xml`` & ``r2sbench/scene.py``:
- Single-start continuous damped least squares (DLS) IK from ``prev_arm_q`` (no random multi-start).
- Wrist D405 collision envelope: ``WRIST_CAMERA_HALF = (0.025, 0.025, 0.016) m``,
  ``WRIST_CAMERA_BACK = 0.0115 m`` behind lens along camera ``+Z``.
- Zero hardcoded local/remote paths; resolves external twin XML via explicit argument or
  ``SPLINE_FR3_TWIN_XML`` / ``SPLINE_HARDWARE_ASSETS_ROOT``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

HARDWARE_ASSETS_ROOT_ENV = "SPLINE_HARDWARE_ASSETS_ROOT"
FR3_TWIN_XML_ENV = "SPLINE_FR3_TWIN_XML"

# Measured D405 camera + mount collision envelope (r2sbench/scene.py & 20261117_bd425236_hands-r49/twin.xml)
WRIST_CAMERA_HALF: tuple[float, float, float] = (0.025, 0.025, 0.016)
WRIST_CAMERA_BACK: float = 0.0115

# Single-start DLS tolerances & solver parameters (pyrua/src/pyrua/codebox/kin.py:18-19, 139-165)
POS_TOL_M: float = 0.0008
ROT_TOL_RAD: float = 0.012
MAX_JOINT_STEP_RAD: float = 0.25
DEFAULT_IK_STEPS: int = 80
DEFAULT_IK_DAMPING: float = 1e-2
DEFAULT_NULLSPACE_GAIN: float = 0.02
DEFAULT_LIMIT_EPS_RAD: float = 1e-9
DEFAULT_STEP_CONVERGENCE_RAD: float = 1e-7
# Start-pose table clearance slack when immutable initial state already rests near/below table
# (pyrua/src/pyrua/codebox/box.py:37 TABLE_START_SLACK = 0.001)
TABLE_START_SLACK_M: float = 0.001
# FR3 URDF joint speed limits (rad/s) from fr3_duo_with_sharpa_wave.toml [speed]
FR3_URDF_JOINT_VEL_RAD_S: tuple[float, ...] = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)

# Link collision bounding capsules derived from 20261117_bd425236_hands-r49/twin.xml FR3 link collision STLs
_FR3_LINK_CAPSULES: tuple[tuple[tuple[float, float, float], tuple[float, float]], ...] = (
    ((0.0, 0.02, -0.06), (0.045, 0.06)),
    ((0.0, -0.16, 0.0), (0.045, 0.09)),
    ((0.06, 0.02, 0.04), (0.042, 0.05)),
    ((-0.06, 0.12, 0.01), (0.042, 0.06)),
    ((0.0, 0.0, -0.14), (0.038, 0.08)),
    ((0.05, 0.0, -0.02), (0.035, 0.04)),
    ((0.0, 0.0, 0.055), (0.035, 0.04)),
)
_FR3_LINK_SPECS: tuple[tuple[tuple[float, float, float], tuple[float, float, float, float] | None, tuple[float, float]], ...] = (
    ((0.0, 0.0, 0.333), None, (-2.90074, 2.90074)),
    ((0.0, 0.0, 0.0), (0.707107, -0.707107, 0.0, 0.0), (-1.83609, 1.83609)),
    ((0.0, -0.316, 0.0), (0.707107, 0.707107, 0.0, 0.0), (-2.90074, 2.90074)),
    ((0.0825, 0.0, 0.0), (0.707107, 0.707107, 0.0, 0.0), (-3.07702, -0.116937)),
    ((-0.0825, 0.384, 0.0), (0.707107, -0.707107, 0.0, 0.0), (-2.8763, 2.8763)),
    ((0.0, 0.0, 0.0), (0.707107, 0.707107, 0.0, 0.0), (0.439823, 4.62163)),
    ((0.088, 0.0, 0.0), (0.707107, 0.707107, 0.0, 0.0), (-3.05083, 3.05083)),
)
_ARM_BASE_SPECS: dict[str, dict[str, Any]] = {
    "left": {
        "base_pos": (0.0369, 0.05018, 0.050885),
        "base_quat": (0.865807, -0.436878, 0.0222879, -0.242939),
        "cam_pos": (-0.068301, -0.00807308, 0.0220348),
        "cam_quat": (0.00451666, 0.720218, 0.693689, 0.0078606),
        "mount_pos": (-0.00386, 0.00119, 0.00073),
        "mount_quat": (0.00453782, -0.000349063, -0.00462509, 0.999979),
        "nominal_q": (0.006308, -0.153923, 0.42651, -2.162527, -0.036526, 2.339202, 1.584656),
    },
    "right": {
        "base_pos": (0.0346187, -0.0505474, 0.0510909),
        "base_quat": (0.8671, 0.433989, 0.0169587, 0.243934),
        "cam_pos": (-0.0692342, -0.00722845, 0.0191607),
        "cam_quat": (0.00303833, 0.71287, 0.701262, 0.00619379),
        "mount_pos": (-0.00365, 0.00363, 0.00179),
        "mount_quat": (0.0194586, -0.00558453, -0.0122162, 0.99972),
        "nominal_q": (-0.005704, -0.11567, -0.490305, -2.214241, -0.060665, 2.622773, -1.452353),
    },
}
_DEFAULT_PALM_CANDIDATES: dict[str, tuple[str, ...]] = {
    "left": ("hl_left_hand_C_MC", "left_hand_C_MC", "left_fr3v2_link8"),
    "right": ("hr_right_hand_C_MC", "right_hand_C_MC", "right_fr3v2_link8"),
}


def resolve_fr3_twin_xml_path(
    xml_path: str | Path | None = None,
    *,
    assets_root: str | Path | None = None,
) -> Path:
    """Resolve external FR3+Sharpa twin XML from argument or ``SPLINE_FR3_TWIN_XML`` / ``SPLINE_HARDWARE_ASSETS_ROOT``."""
    if xml_path is not None and str(xml_path).strip():
        p = Path(xml_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Twin XML file does not exist: {p}")
        return p
    env_xml = os.environ.get(FR3_TWIN_XML_ENV, "").strip()
    if env_xml:
        p = Path(env_xml).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{FR3_TWIN_XML_ENV}={env_xml!r} does not exist")
        return p
    raw_root = str(assets_root).strip() if assets_root is not None else os.environ.get(HARDWARE_ASSETS_ROOT_ENV, "").strip()
    if raw_root:
        root = Path(raw_root).expanduser().resolve()
        for rel in (Path("fr3_hand_twin/twin.xml"), Path("20261117_bd425236_hands-r49/twin.xml"), Path("twin.xml")):
            cand = root / rel
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"No FR3 twin XML found under {root}")
    raise FileNotFoundError(
        f"No FR3 twin XML configured; pass xml_path/assets_root or set {FR3_TWIN_XML_ENV} / {HARDWARE_ASSETS_ROOT_ENV}"
    )


def _fmt(vals: Iterable[float]) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def build_parametric_fr3_twin_xml(*, table_z_m: float | None = None) -> str:
    """Build exact-kinematics dual FR3 + Sharpa mount + D405 MJCF from ``20261117_bd425236_hands-r49/twin.xml``."""
    root = ET.Element("mujoco", {"model": "fr3_duo_sharpa_parametric"})
    ET.SubElement(root, "compiler", {"angle": "radian", "inertiafromgeom": "true"})
    ET.SubElement(root, "option", {"timestep": "0.004", "integrator": "implicitfast", "cone": "elliptic"})
    wb = ET.SubElement(root, "worldbody")
    mount = ET.SubElement(ET.SubElement(wb, "body", {"name": "base"}), "body", {"name": "mount_link"})

    for side in ("left", "right"):
        cfg = _ARM_BASE_SPECS[side]
        arm_base = ET.SubElement(mount, "body", {
            "name": f"{side}_base",
            "pos": _fmt(cfg["base_pos"]),
            "quat": _fmt(cfg["base_quat"]),
        })
        cur = ET.SubElement(arm_base, "body", {"name": f"{side}_fr3v2_link0"})
        ET.SubElement(cur, "geom", {"name": f"{side}_fr3v2_link0_col", "type": "capsule", "size": "0.055 0.06", "pos": "0 0 0.06", "group": "3"})
        for idx, (pos, quat, rng) in enumerate(_FR3_LINK_SPECS, 1):
            attrs = {"name": f"{side}_fr3v2_link{idx}", "pos": _fmt(pos)}
            if quat is not None:
                attrs["quat"] = _fmt(quat)
            cur = ET.SubElement(cur, "body", attrs)
            ET.SubElement(cur, "joint", {
                "name": f"{side}_fr3v2_joint{idx}",
                "type": "hinge",
                "axis": "0 0 1",
                "range": _fmt(rng),
            })
            c_pos, c_size = _FR3_LINK_CAPSULES[idx - 1]
            ET.SubElement(cur, "geom", {
                "name": f"{side}_fr3v2_link{idx}_col",
                "type": "capsule",
                "size": _fmt(c_size),
                "pos": _fmt(c_pos),
                "group": "3",
            })
        link8 = ET.SubElement(cur, "body", {"name": f"{side}_fr3v2_link8", "pos": "0 0 0.107"})
        ET.SubElement(link8, "camera", {
            "name": f"wrist_{side}",
            "pos": _fmt(cfg["cam_pos"]),
            "quat": _fmt(cfg["cam_quat"]),
        })
        _attach_wrist_camera_geom(link8, f"wrist_{side}", cfg["cam_pos"], cfg["cam_quat"])
        palm = ET.SubElement(link8, "body", {
            "name": f"h{side[0]}_{side}_hand_C_MC",
            "pos": _fmt(cfg["mount_pos"]),
            "quat": _fmt(cfg["mount_quat"]),
        })
        # Enclosing bounding box of Sharpa hand_C_MC palm mesh in 20261117_bd425236_hands-r49/twin.xml
        ET.SubElement(palm, "geom", {
            "name": f"{side}_hand_palm_col",
            "type": "box",
            "size": "0.035 0.018 0.055",
            "pos": "0 0 0.07",
            "group": "3",
        })

    # Calibrated 20261117_bd425236_hands-r49/twin.xml table pose & table_top half-thickness 0.015 m
    tbl_z = -0.216517 if table_z_m is None else float(table_z_m) - 0.015
    t_body = ET.SubElement(wb, "body", {
        "name": "table",
        "pos": _fmt((0.869621, 0.0336671, tbl_z)),
        "quat": "0.718219 0.000620134 0.00172669 0.695815",
    })
    ET.SubElement(t_body, "geom", {"name": "table_top", "type": "box", "size": "0.7 0.3525 0.015", "group": "4"})
    contact = ET.SubElement(root, "contact")
    for side in ("left", "right"):
        chain = [f"{side}_fr3v2_link{i}" for i in range(9)] + [f"h{side[0]}_{side}_hand_C_MC"]
        for a, b in zip(chain[:-1], chain[1:]):
            ET.SubElement(contact, "exclude", {"body1": a, "body2": b})
        for a, b in ((f"{side}_fr3v2_link5", f"{side}_fr3v2_link7"), (f"{side}_fr3v2_link7", f"h{side[0]}_{side}_hand_C_MC")):
            ET.SubElement(contact, "exclude", {"body1": a, "body2": b})
    return ET.tostring(root, encoding="unicode")


def _attach_wrist_camera_geom(body: ET.Element, cam_name: str, cam_pos: Sequence[float], cam_quat: Sequence[float]) -> None:
    rot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, np.asarray(cam_quat, dtype=np.float64))
    mid = np.asarray(cam_pos, dtype=np.float64) + rot.reshape(3, 3) @ np.array([0.0, 0.0, WRIST_CAMERA_BACK])
    ET.SubElement(body, "geom", {
        "name": f"{cam_name}_camera_body",
        "type": "box",
        "pos": _fmt(mid),
        "quat": _fmt(cam_quat),
        "size": _fmt(WRIST_CAMERA_HALF),
        "mass": "0",
        "group": "3",
        "rgba": "0.2 0.2 0.22 1",
    })


def _ensure_wrist_cameras_spec(spec: mujoco.MjSpec) -> None:
    existing = {g.name for g in spec.geoms if g.name}
    for body in spec.bodies:
        for cam in body.cameras:
            if cam.name in ("wrist_left", "wrist_right") and f"{cam.name}_camera_body" not in existing:
                rot = np.empty(9, dtype=np.float64)
                quat = np.asarray(cam.quat, dtype=np.float64)
                mujoco.mju_quat2Mat(rot, quat)
                mid = np.asarray(cam.pos, dtype=np.float64) + rot.reshape(3, 3) @ np.array([0.0, 0.0, WRIST_CAMERA_BACK])
                body.add_geom(
                    name=f"{cam.name}_camera_body",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=mid.tolist(),
                    quat=quat.tolist(),
                    size=list(WRIST_CAMERA_HALF),
                    mass=0.0,
                    group=3,
                )
                existing.add(f"{cam.name}_camera_body")


def _rot_err_vec_and_angle(cur_R: np.ndarray, tgt_R: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute world-frame rotation error vector and geodesic angle (rad) from ``cur_R`` to ``tgt_R``."""
    delta_R = np.ascontiguousarray(tgt_R @ cur_R.T, dtype=np.float64)
    q_err = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_err, delta_R.reshape(9))
    if q_err[0] < 0.0:
        q_err = -q_err
    vel = np.empty(3, dtype=np.float64)
    mujoco.mju_quat2Vel(vel, q_err, 1.0)
    angle = float(2.0 * np.arccos(np.clip(abs(q_err[0]), 0.0, 1.0)))
    return vel, angle


def _geom_lowest_z(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> float:
    gtype = int(model.geom_type[gid])
    pos = data.geom_xpos[gid]
    R = data.geom_xmat[gid].reshape(3, 3)
    size = model.geom_size[gid]
    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        if num == 0:
            return float("inf")
        verts = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
        return float((pos[2] + verts @ R[2, :]).min())
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(pos[2] - size[0])
    if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(pos[2] - abs(R[2, 2]) * size[1] - size[0])
    if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(pos[2] - abs(R[2, 2]) * size[1] - size[0] * np.sqrt(max(0.0, 1.0 - float(R[2, 2]) ** 2)))
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        return float(pos[2] - (abs(R[2, 0]) * size[0] + abs(R[2, 1]) * size[1] + abs(R[2, 2]) * size[2]))
    return float(pos[2] - float(model.geom_rbound[gid]))


def _geom_to_obstacle_clearance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gid: int,
    obs: Mapping[str, Any],
) -> float:
    """Conservative signed distance between link geom ``gid`` and an external obstacle dict."""
    g_pos = data.geom_xpos[gid]
    g_rad = float(model.geom_rbound[gid]) if model.geom_rbound[gid] > 0 else float(np.linalg.norm(model.geom_size[gid]))
    otype = str(obs.get("type", "sphere")).lower()
    o_pos = np.asarray(obs.get("pos", obs.get("center", (0.0, 0.0, 0.0))), dtype=np.float64)
    if otype == "sphere":
        if "radius" in obs:
            o_rad = float(obs["radius"])
        elif obs.get("size") is not None:
            o_rad = float(obs["size"][0])
        else:
            raise ValueError(f"Sphere obstacle missing explicit radius/size: {obs!r}")
        return float(np.linalg.norm(g_pos - o_pos) - g_rad - o_rad)
    if otype == "box":
        raw_half = obs.get("size", obs.get("half_extents"))
        if raw_half is None:
            raise ValueError(f"Box obstacle missing explicit size/half_extents: {obs!r}")
        half = np.asarray(raw_half, dtype=np.float64)
        if "quat" in obs:
            R = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R, np.asarray(obs["quat"], dtype=np.float64))
            local = R.reshape(3, 3).T @ (g_pos - o_pos)
        else:
            local = g_pos - o_pos
        q = np.abs(local) - half
        outside = float(np.linalg.norm(np.maximum(q, 0.0)))
        inside = float(min(max(q[0], q[1], q[2]), 0.0))
        return float(outside + inside - g_rad)
    raw_sz = obs.get("size", obs.get("radius"))
    if raw_sz is None:
        raise ValueError(f"Obstacle missing explicit size/radius: {obs!r}")
    o_rad = float(np.linalg.norm(raw_sz))
    return float(np.linalg.norm(g_pos - o_pos) - g_rad - o_rad)


class DualArmKinematics:
    """Single-configuration continuous DLS kinematics & clearance verifier for Dual FR3 + Sharpa + D405."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        table_geom_name: str = "table_top",
        default_table_z_m: float | None = None,
        min_clearance_m: float = 0.0,
        reconfigure_jump_rad: float | None = None,
    ) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.table_geom_name = table_geom_name
        self.default_table_z_m = default_table_z_m
        self.min_clearance_m = float(min_clearance_m)
        if reconfigure_jump_rad is not None:
            rjr = float(reconfigure_jump_rad)
            if not np.isfinite(rjr) or rjr <= 0.0:
                raise ValueError(f"reconfigure_jump_rad must be finite > 0, got {reconfigure_jump_rad!r}")
            self.reconfigure_jump_rad: float | None = rjr
        else:
            self.reconfigure_jump_rad = None

        self.jid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(model.njnt)}
        self.arm_joints: dict[str, tuple[str, ...]] = {}
        self.arm_jids: dict[str, np.ndarray] = {}
        self.arm_qadr: dict[str, np.ndarray] = {}
        self.arm_dofs: dict[str, np.ndarray] = {}
        self.arm_lo: dict[str, np.ndarray] = {}
        self.arm_hi: dict[str, np.ndarray] = {}
        self.palm_body_id: dict[str, int] = {}
        self.link0_body_id: dict[str, int] = {}
        self.side_bodies: dict[str, set[int]] = {}
        self.side_geoms: dict[str, list[int]] = {}
        self.wrist_camera_geoms: dict[str, set[int]] = {}
        self._frozen_finger_bodies: set[int] = set()
        self._table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, table_geom_name)
        self._table_body_id = int(model.geom_bodyid[self._table_gid]) if self._table_gid >= 0 else -1

        for side in ("left", "right"):
            jnames = tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8))
            if not all(n in self.jid for n in jnames):
                continue
            self.arm_joints[side] = jnames
            jids = [self.jid[n] for n in jnames]
            for jname, j in zip(jnames, jids):
                if not model.jnt_limited[j]:
                    raise ValueError(f"FR3 joint {jname!r} must declare finite joint limits (jnt_limited=True)")
            self.arm_jids[side] = np.array(jids, dtype=int)
            self.arm_qadr[side] = np.array([int(model.jnt_qposadr[j]) for j in jids], dtype=int)
            self.arm_dofs[side] = np.array([int(model.jnt_dofadr[j]) for j in jids], dtype=int)
            self.arm_lo[side] = np.array([float(model.jnt_range[j, 0]) for j in jids], dtype=np.float64)
            self.arm_hi[side] = np.array([float(model.jnt_range[j, 1]) for j in jids], dtype=np.float64)
            pid = next((mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, c) for c in _DEFAULT_PALM_CANDIDATES[side]
                        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, c) >= 0), -1)
            if pid < 0:
                raise ValueError(f"Palm body not found for side {side!r}")
            self.palm_body_id[side] = int(pid)
            l0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_fr3v2_link0")
            if l0 >= 0:
                self.link0_body_id[side] = int(l0)
            root_b = int(model.jnt_bodyid[jids[0]])
            sub = {root_b}
            frozen_fingers: set[int] = set()
            for b in range(root_b + 1, model.nbody):
                parent = int(model.body_parentid[b])
                # Stop arm+palm traversal at palm_body_id: DualArmKinematics solves the 7-DOF arm
                # to the palm pose while articulated finger joints remain frozen at qpos0; checking
                # frozen outstretched finger descendants against table_top creates false collisions
                # whenever real curled fingers tilt downward over the table (handled by scene physics).
                if parent == pid or parent in frozen_fingers:
                    frozen_fingers.add(b)
                elif parent in sub:
                    sub.add(b)
            self.side_bodies[side] = sub
            self._frozen_finger_bodies.update(frozen_fingers)
            self.side_geoms[side] = [
                g for g in range(model.ngeom)
                if int(model.geom_bodyid[g]) in sub and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)
            ]
            cam_gname = f"wrist_{side}_camera_body"
            self.wrist_camera_geoms[side] = {
                g for g in self.side_geoms[side]
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") == cam_gname
            }

        self._body_ancestors: dict[int, set[int]] = {}
        for b in range(model.nbody):
            anc = {b}
            cur = b
            while cur > 0:
                cur = int(model.body_parentid[cur])
                anc.add(cur)
            self._body_ancestors[b] = anc

        self.d.qpos[:] = model.qpos0
        for s in self.arm_joints:
            self.d.qpos[self.arm_qadr[s]] = self._nominal_q(s)
        mujoco.mj_kinematics(self.m, self.d)
        self._home_palm_pos = {s: self.d.xpos[pid].copy() for s, pid in self.palm_body_id.items()}
        self._home_palm_R = {s: self.d.xmat[pid].reshape(3, 3).copy() for s, pid in self.palm_body_id.items()}

    @classmethod
    def from_xml_path(
        cls,
        xml_path: str | Path | None = None,
        *,
        assets_root: str | Path | None = None,
        **kwargs: Any,
    ) -> "DualArmKinematics":
        resolved = resolve_fr3_twin_xml_path(xml_path, assets_root=assets_root)
        spec = mujoco.MjSpec.from_file(str(resolved))
        _ensure_wrist_cameras_spec(spec)
        return cls(spec.compile(), **kwargs)

    @classmethod
    def from_xml_string(cls, xml_str: str, **kwargs: Any) -> "DualArmKinematics":
        spec = mujoco.MjSpec.from_string(xml_str)
        _ensure_wrist_cameras_spec(spec)
        return cls(spec.compile(), **kwargs)

    @classmethod
    def from_default(cls, *, table_z_m: float | None = None, **kwargs: Any) -> "DualArmKinematics":
        return load_dual_arm_kinematics(table_z_m=table_z_m, **kwargs)

    def _table_top_z(self) -> float | None:
        if self._table_gid < 0:
            return self.default_table_z_m
        R = self.d.geom_xmat[self._table_gid].reshape(3, 3)
        return float(self.d.geom_xpos[self._table_gid, 2] + abs(R[2, 2]) * self.m.geom_size[self._table_gid, 2])

    def _nominal_q(self, side: str) -> np.ndarray:
        return np.clip(np.asarray(_ARM_BASE_SPECS[side]["nominal_q"], dtype=np.float64), self.arm_lo[side], self.arm_hi[side])

    def table_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(p_tbl, R_tbl)`` on the table surface (``+Z`` up, ``+X`` left->right arm base)."""
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if "left" in self.link0_body_id and "right" in self.link0_body_id:
            diff = self.d.xpos[self.link0_body_id["right"]] - self.d.xpos[self.link0_body_id["left"]]
            diff[2] = 0.0
            norm = float(np.linalg.norm(diff))
            x_axis = diff / norm if norm > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            x_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-12)
        R_tbl = np.column_stack([x_axis, y_axis, z_axis])

        if self._table_gid >= 0:
            R_g = self.d.geom_xmat[self._table_gid].reshape(3, 3)
            top_z = float(self.d.geom_xpos[self._table_gid, 2] + abs(R_g[2, 2]) * self.m.geom_size[self._table_gid, 2])
            p_tbl = np.array([float(self.d.geom_xpos[self._table_gid, 0]), float(self.d.geom_xpos[self._table_gid, 1]), top_z], dtype=np.float64)
        else:
            if self.default_table_z_m is None:
                raise ValueError("table_top geom missing and default_table_z_m not provided")
            if self._home_palm_pos:
                xy = np.mean(list(self._home_palm_pos.values()), axis=0)[:2]
            elif self.link0_body_id:
                xy = np.mean([self.d.xpos[bid] for bid in self.link0_body_id.values()], axis=0)[:2]
            else:
                raise ValueError("Neither table_top geom nor arm bodies present to anchor table_frame")
            p_tbl = np.array([float(xy[0]), float(xy[1]), float(self.default_table_z_m)], dtype=np.float64)
        return p_tbl, R_tbl

    def workspace_origin(self) -> tuple[np.ndarray, np.ndarray]:
        """Workspace origin derived directly from calibrated ``HOME`` FK midpoint projected onto ``table_top``."""
        p_tbl, R_tbl = self.table_frame()
        if self._home_palm_pos:
            p_ws = np.mean(list(self._home_palm_pos.values()), axis=0).astype(np.float64)
        else:
            p_ws = p_tbl.copy()
        p_ws[2] = p_tbl[2]
        if self._table_gid >= 0:
            R_g = self.d.geom_xmat[self._table_gid].reshape(3, 3)
            c_g = self.d.geom_xpos[self._table_gid]
            half_xy = np.asarray(self.m.geom_size[self._table_gid][:2], dtype=np.float64)
            local = R_g.T @ (p_ws - c_g)
            local[0] = float(np.clip(local[0], -half_xy[0], half_xy[0]))
            local[1] = float(np.clip(local[1], -half_xy[1], half_xy[1]))
            p_ws = c_g + R_g @ local
            p_ws[2] = p_tbl[2]
        return p_ws, R_tbl

    def _resolve_scene_origin(self, scene_origin: Any) -> tuple[np.ndarray, np.ndarray]:
        p_ws, R_tbl = self.workspace_origin()
        if scene_origin is None:
            return p_ws, R_tbl
        if isinstance(scene_origin, (tuple, list)) and len(scene_origin) == 2 and np.ndim(scene_origin[0]) == 1:
            p0 = np.asarray(scene_origin[0], dtype=np.float64)
            ori = np.asarray(scene_origin[1], dtype=np.float64)
            if ori.shape == (3, 3):
                return p0, ori
            if ori.shape == (4,):
                R_flat = np.empty(9, dtype=np.float64)
                mujoco.mju_quat2Mat(R_flat, ori / max(float(np.linalg.norm(ori)), 1e-12))
                return p0, R_flat.reshape(3, 3)
        p0 = np.asarray(scene_origin, dtype=np.float64)
        if p0.shape != (3,):
            raise ValueError(f"scene_origin must be 3-vector or (pos3, R_or_quat), got {scene_origin!r}")
        return p0, R_tbl

    def scene_to_twin_pose(
        self,
        pos: np.ndarray | Sequence[float],
        quat: np.ndarray | Sequence[float] | None = None,
        *,
        scene_origin: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map a pose in the table-centered scene frame into the FR3 twin world frame."""
        p0, R0 = self._resolve_scene_origin(scene_origin)
        p_twin = p0 + R0 @ np.asarray(pos, dtype=np.float64)
        if quat is None:
            R_twin = R0
        else:
            q_in = np.asarray(quat, dtype=np.float64)
            q_in = q_in / max(float(np.linalg.norm(q_in)), 1e-12)
            R_flat = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_flat, q_in)
            R_twin = R0 @ R_flat.reshape(3, 3)
        q_out = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_out, np.ascontiguousarray(R_twin.reshape(9)))
        return p_twin, q_out

    def twin_to_scene_pose(
        self,
        pos: np.ndarray | Sequence[float],
        quat: np.ndarray | Sequence[float] | None = None,
        *,
        scene_origin: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse of ``scene_to_twin_pose``: map FR3 twin world pose into the scene table frame."""
        p0, R0 = self._resolve_scene_origin(scene_origin)
        p_scene = R0.T @ (np.asarray(pos, dtype=np.float64) - p0)
        if quat is None:
            R_scene = np.eye(3, dtype=np.float64)
        else:
            q_in = np.asarray(quat, dtype=np.float64)
            q_in = q_in / max(float(np.linalg.norm(q_in)), 1e-12)
            R_flat = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_flat, q_in)
            R_scene = R0.T @ R_flat.reshape(3, 3)
        q_out = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_out, np.ascontiguousarray(R_scene.reshape(9)))
        return p_scene, q_out

    def _arm_body_jacobian(self, side: str, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Fast exact 3x7 position + 3x7 rotation Jacobian using ``mj_kinematics`` axes/anchors."""
        jids = self.arm_jids[side]
        anc = self.d.xanchor[jids]
        axes = self.d.xaxis[jids]
        p_body = self.d.xpos[body_id]
        jp = np.cross(axes, p_body - anc).T
        jr = axes.T.copy()
        ancestors = self._body_ancestors.get(body_id)
        if ancestors is not None and body_id != self.palm_body_id[side]:
            for idx, jid in enumerate(jids):
                if int(self.m.jnt_bodyid[jid]) not in ancestors:
                    jp[:, idx] = 0.0
                    jr[:, idx] = 0.0
        return jp, jr

    def _evaluate_clearance(
        self,
        side: str,
        *,
        scene_obstacles: Iterable[Mapping[str, Any]] | None,
        ref_table_z: float | None,
        include_wrist_camera: bool = True,
        override_table_z: bool = False,
    ) -> tuple[float, tuple[str, str] | None, int | None, np.ndarray]:
        min_clearance_m = float("inf")
        clearance_pair: tuple[str, str] | None = None
        worst_gid: int | None = None
        sep_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        side_set = self.side_bodies[side]
        skip_geoms = set() if include_wrist_camera else self.wrist_camera_geoms.get(side, set())
        check_geoms = [gid for gid in self.side_geoms[side] if gid not in skip_geoms]

        for ci in range(int(self.d.ncon)):
            c = self.d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in skip_geoms or g2 in skip_geoms:
                continue
            if override_table_z and self._table_gid >= 0 and (g1 == self._table_gid or g2 == self._table_gid):
                continue
            b1, b2 = int(self.m.geom_bodyid[g1]), int(self.m.geom_bodyid[g2])
            if b1 in self._frozen_finger_bodies or b2 in self._frozen_finger_bodies:
                continue
            if not (b1 in side_set or b2 in side_set):
                continue
            if float(c.dist) < min_clearance_m:
                min_clearance_m = float(c.dist)
                n1 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
                n2 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
                clearance_pair = (n1, n2)
                worst_gid = g1 if b1 in side_set else g2
                normal = np.asarray(c.frame[:3], dtype=np.float64)
                sep_dir = (-normal if b1 in side_set else normal)
                if np.linalg.norm(sep_dir) < 1e-6:
                    sep_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if ref_table_z is not None:
            for gid in check_geoms:
                clr = _geom_lowest_z(self.m, self.d, gid) - ref_table_z
                if clr < min_clearance_m:
                    min_clearance_m = float(clr)
                    gname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                    clearance_pair = (gname, self.table_geom_name)
                    worst_gid = gid
                    sep_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if scene_obstacles is not None:
            for idx_obs, obs in enumerate(scene_obstacles):
                oname = str(obs.get("name") or f"obstacle_{idx_obs}")
                o_pos = np.asarray(obs.get("pos", obs.get("center", (0.0, 0.0, 0.0))), dtype=np.float64)
                for gid in check_geoms:
                    clr = _geom_to_obstacle_clearance(self.m, self.d, gid, obs)
                    if clr < min_clearance_m:
                        min_clearance_m = float(clr)
                        gname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                        clearance_pair = (gname, oname)
                        worst_gid = gid
                        delta = self.d.geom_xpos[gid] - o_pos
                        nrm = float(np.linalg.norm(delta))
                        sep_dir = (delta / nrm) if nrm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        return min_clearance_m, clearance_pair, worst_gid, sep_dir

    def _backoff_collision_free(
        self,
        side: str,
        arm_q: np.ndarray,
        *,
        steps: int,
        damping: float,
        scene_obstacles: Iterable[Mapping[str, Any]] | None,
        ref_table_z: float | None,
        include_wrist_camera: bool = True,
        override_table_z: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Back off colliding ``arm_q`` via link Jacobian projection and bisection toward ``HOME``."""
        lo, hi = self.arm_lo[side], self.arm_hi[side]
        qadr = self.arm_qadr[side]
        palm_id = self.palm_body_id[side]
        q_nom = self._nominal_q(side)
        x = arm_q.copy()

        def eval_at(q_vec: np.ndarray) -> tuple[float, int | None, np.ndarray]:
            self.d.qpos[qadr] = q_vec
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_collision(self.m, self.d)
            clr, _, w_gid, s_dir = self._evaluate_clearance(
                side,
                scene_obstacles=scene_obstacles,
                ref_table_z=ref_table_z,
                include_wrist_camera=include_wrist_camera,
                override_table_z=override_table_z,
            )
            return clr, w_gid, s_dir

        for _ in range(steps):
            clr, worst_gid, sep_dir = eval_at(x)
            if clr >= self.min_clearance_m:
                break
            bid = int(self.m.geom_bodyid[worst_gid]) if worst_gid is not None else palm_id
            jp, _ = self._arm_body_jacobian(side, bid)
            deficit = max(self.min_clearance_m - clr, 0.0)
            dv = sep_dir * deficit
            dq = jp.T @ np.linalg.solve(jp @ jp.T + damping * np.eye(3), dv)
            null_proj = np.eye(7) - np.linalg.pinv(jp) @ jp
            dq = dq + DEFAULT_NULLSPACE_GAIN * (null_proj @ (q_nom - x))
            step_max = float(np.max(np.abs(dq)))
            if step_max < DEFAULT_STEP_CONVERGENCE_RAD:
                break
            if step_max > MAX_JOINT_STEP_RAD:
                dq *= MAX_JOINT_STEP_RAD / step_max
            x = np.clip(x + dq, lo, hi)

        clr_after, _, _ = eval_at(x)
        if clr_after < self.min_clearance_m:
            clr_nom, _, _ = eval_at(q_nom)
            if clr_nom >= self.min_clearance_m:
                a_lo, a_hi = 0.0, 1.0
                for _ in range(20):
                    a_mid = 0.5 * (a_lo + a_hi)
                    cand = np.clip((1.0 - a_mid) * x + a_mid * q_nom, lo, hi)
                    if eval_at(cand)[0] >= self.min_clearance_m:
                        a_hi = a_mid
                    else:
                        a_lo = a_mid
                x = np.clip((1.0 - a_hi) * x + a_hi * q_nom, lo, hi)

        self.d.qpos[qadr] = x
        mujoco.mj_kinematics(self.m, self.d)
        pos = self.d.xpos[palm_id].copy()
        quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(self.d.xmat[palm_id]))
        return x, pos, quat

    def arm_reachability(
        self,
        side: str,
        wrist_pos: np.ndarray | Sequence[float],
        wrist_quat: np.ndarray | Sequence[float],
        prev_arm_q: np.ndarray | Sequence[float] | None = None,
        *,
        scene_obstacles: Iterable[Mapping[str, Any]] | None = None,
        table_z: float | None = None,
        dt_s: float | None = None,
        reconfigure_jump_rad: float | None = None,
        steps: int = DEFAULT_IK_STEPS,
        damping: float = DEFAULT_IK_DAMPING,
        pos_tol_m: float = POS_TOL_M,
        rot_tol_rad: float = ROT_TOL_RAD,
        include_wrist_camera: bool = True,
    ) -> dict[str, Any]:
        """Solve continuous single-start DLS IK for ``side`` and audit clearance & limits."""
        if side not in self.arm_joints:
            raise ValueError(f"Unknown or unconfigured arm side {side!r}; available: {sorted(self.arm_joints)}")
        tgt_pos = np.asarray(wrist_pos, dtype=np.float64)
        tgt_quat = np.asarray(wrist_quat, dtype=np.float64)
        if tgt_pos.shape != (3,) or not np.isfinite(tgt_pos).all():
            raise ValueError(f"wrist_pos must be 3 finite floats, got {wrist_pos!r}")
        if tgt_quat.shape != (4,) or not np.isfinite(tgt_quat).all() or np.linalg.norm(tgt_quat) < 1e-9:
            raise ValueError(f"wrist_quat must be 4 finite non-zero floats (wxyz), got {wrist_quat!r}")
        tgt_quat = tgt_quat / np.linalg.norm(tgt_quat)
        tgt_R_flat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(tgt_R_flat, tgt_quat)
        tgt_R = tgt_R_flat.reshape(3, 3)

        lo, hi = self.arm_lo[side], self.arm_hi[side]
        qadr = self.arm_qadr[side]
        palm_id = self.palm_body_id[side]

        if prev_arm_q is not None:
            q_prev = np.asarray(prev_arm_q, dtype=np.float64)
            if q_prev.shape != (7,) or not np.isfinite(q_prev).all():
                raise ValueError(f"prev_arm_q must have shape (7,), got {q_prev.shape}")
            q_start = np.clip(q_prev, lo, hi)
        else:
            q_prev = None
            q_start = self._nominal_q(side)

        self.d.qpos[:] = self.m.qpos0
        for other_side in self.arm_joints:
            if other_side != side:
                self.d.qpos[self.arm_qadr[other_side]] = self._nominal_q(other_side)

        def _solve_dls_from(seed_q: np.ndarray) -> tuple[np.ndarray, float, float, float]:
            x = seed_q.copy()
            best_loc = (x.copy(), float("inf"), float("inf"), float("inf"))
            for _ in range(steps):
                self.d.qpos[qadr] = x
                mujoco.mj_kinematics(self.m, self.d)
                cur_p = self.d.xpos[palm_id].copy()
                cur_R = self.d.xmat[palm_id].reshape(3, 3).copy()
                dp = tgt_pos - cur_p
                dr, rot_err = _rot_err_vec_and_angle(cur_R, tgt_R)
                pos_err = float(np.linalg.norm(dp))
                e = np.concatenate([dp / POS_TOL_M, dr / ROT_TOL_RAD])
                score = float(e @ e)
                if score < best_loc[1]:
                    best_loc = (x.copy(), score, pos_err, rot_err)
                if pos_err <= POS_TOL_M and rot_err <= ROT_TOL_RAD:
                    break
                jp, jr = self._arm_body_jacobian(side, palm_id)
                J = np.vstack([jp / POS_TOL_M, jr / ROT_TOL_RAD])
                grad = J.T @ e
                free = ~(((x <= lo + DEFAULT_LIMIT_EPS_RAD) & (grad < 0.0)) | ((x >= hi - DEFAULT_LIMIT_EPS_RAD) & (grad > 0.0)))
                if not free.any():
                    break
                Jf = J[:, free]
                step = np.zeros(7, dtype=np.float64)
                step[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + damping * np.eye(6), e)
                null_proj = np.eye(int(free.sum())) - np.linalg.pinv(Jf) @ Jf
                step[free] += DEFAULT_NULLSPACE_GAIN * (null_proj @ (seed_q[free] - x[free]))
                big = float(np.max(np.abs(step)))
                if big > MAX_JOINT_STEP_RAD:
                    step *= MAX_JOINT_STEP_RAD / big
                if big < DEFAULT_STEP_CONVERGENCE_RAD:
                    break
                x = np.clip(x + step, lo, hi)
            return best_loc

        best = _solve_dls_from(q_start)

        arm_q, _, pos_err_m, rot_err_rad = best
        self.d.qpos[qadr] = arm_q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)

        cur_pos = self.d.xpos[palm_id].copy()
        cur_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(cur_quat, np.ascontiguousarray(self.d.xmat[palm_id]))

        override_tbl = table_z is not None
        ref_table_z = self._table_top_z() if not override_tbl else float(table_z)
        min_clearance_m, clearance_pair, _, _ = self._evaluate_clearance(
            side,
            scene_obstacles=scene_obstacles,
            ref_table_z=ref_table_z,
            include_wrist_camera=include_wrist_camera,
            override_table_z=override_tbl,
        )
        wrist_camera_clearance_m: float | None = None
        if ref_table_z is not None and self.wrist_camera_geoms.get(side):
            wrist_camera_clearance_m = float(
                min(_geom_lowest_z(self.m, self.d, gid) - ref_table_z for gid in self.wrist_camera_geoms[side])
            )

        joint_margin_rad = float(min((arm_q - lo).min(), (hi - arm_q).min()))
        pose_ok = pos_err_m <= pos_tol_m and rot_err_rad <= rot_tol_rad
        clearance_ok = min_clearance_m >= self.min_clearance_m if np.isfinite(min_clearance_m) else True
        if not clearance_ok:
            arm_q, cur_pos, cur_quat = self._backoff_collision_free(
                side,
                arm_q,
                steps=steps,
                damping=damping,
                scene_obstacles=scene_obstacles,
                ref_table_z=ref_table_z,
                include_wrist_camera=include_wrist_camera,
                override_table_z=override_tbl,
            )
            joint_margin_rad = float(min((arm_q - lo).min(), (hi - arm_q).min()))

        eff_jump = reconfigure_jump_rad if reconfigure_jump_rad is not None else self.reconfigure_jump_rad
        if eff_jump is not None:
            eff_jump_f = float(eff_jump)
            if not np.isfinite(eff_jump_f) or eff_jump_f <= 0.0:
                raise ValueError(f"reconfigure_jump_rad must be finite > 0, got {eff_jump!r}")
            jump_flag = bool(q_prev is not None and float(np.max(np.abs(arm_q - q_prev))) > eff_jump_f)
        elif dt_s is not None:
            dt_f = float(dt_s)
            if not np.isfinite(dt_f) or dt_f <= 0.0:
                raise ValueError(f"dt_s must be finite > 0, got {dt_s!r}")
            max_dq = np.asarray(FR3_URDF_JOINT_VEL_RAD_S, dtype=np.float64) * dt_f
            jump_flag = bool(q_prev is not None and np.any(np.abs(arm_q - q_prev) > max_dq))
        else:
            jump_flag = False
        needs_reconfigure = bool(jump_flag or not pose_ok or not clearance_ok)
        reachable = bool(pose_ok and joint_margin_rad >= -DEFAULT_LIMIT_EPS_RAD and clearance_ok)

        out: dict[str, Any] = {
            "reachable": reachable,
            "needs_reconfigure": needs_reconfigure,
            "arm_q": arm_q,
            "nearest_reachable_pose": {
                "pos_m": cur_pos.tolist(),
                "quat_wxyz": cur_quat.tolist(),
            },
            "min_clearance_m": float(min_clearance_m),
            "clearance_pair": clearance_pair,
            "joint_margin_rad": float(joint_margin_rad),
            "pos_err_m": float(pos_err_m),
            "rot_err_rad": float(rot_err_rad),
            "pose_ok": bool(pose_ok),
            "clearance_ok": bool(clearance_ok),
            "include_wrist_camera": bool(include_wrist_camera),
        }
        if wrist_camera_clearance_m is not None:
            out["wrist_camera_clearance_m"] = float(wrist_camera_clearance_m)
        return out


def load_dual_arm_kinematics(
    xml_path: str | Path | None = None,
    *,
    assets_root: str | Path | None = None,
    table_z_m: float | None = None,
    min_clearance_m: float = 0.0,
) -> DualArmKinematics:
    """Load ``DualArmKinematics`` from external FR3 twin XML if configured, else parametric FR3+D405 twin."""
    try:
        return DualArmKinematics.from_xml_path(
            xml_path,
            assets_root=assets_root,
            default_table_z_m=table_z_m,
            min_clearance_m=min_clearance_m,
        )
    except FileNotFoundError:
        if xml_path is not None or assets_root is not None:
            raise
        return DualArmKinematics.from_xml_string(
            build_parametric_fr3_twin_xml(table_z_m=table_z_m),
            default_table_z_m=table_z_m,
            min_clearance_m=min_clearance_m,
        )


_SUPPORT_GEOM_CANDIDATES: tuple[str, ...] = (
    "table_top",
    "rgb_source_support",
    "support_plane",
    "worktop",
    "ground",
    "floor",
)


def _mat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot, dtype=np.float64).reshape(9))
    return q


def _support_geom_top_z(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> float:
    gtype = int(model.geom_type[gid])
    z_pos = float(data.geom_xpos[gid, 2])
    rot = data.geom_xmat[gid].reshape(3, 3)
    sz = model.geom_size[gid]
    if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
        return z_pos
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        return float(z_pos + abs(rot[2, 0]) * sz[0] + abs(rot[2, 1]) * sz[1] + abs(rot[2, 2]) * sz[2])
    if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(z_pos + abs(rot[2, 2]) * sz[1] + sz[0] * np.sqrt(max(0.0, 1.0 - float(rot[2, 2]) ** 2)))
    if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(z_pos + abs(rot[2, 2]) * sz[1] + sz[0])
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(z_pos + sz[0])
    return float(z_pos + float(model.geom_rbound[gid]))


def find_scene_support_z(model: mujoco.MjModel, data: mujoco.MjData | None = None) -> float | None:
    """Return top surface Z of the scene support plane/tabletop geom, or ``None`` if absent."""
    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
    for name in _SUPPORT_GEOM_CANDIDATES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            return _support_geom_top_z(model, data, int(gid))
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) == 0 and int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            return _support_geom_top_z(model, data, gid)
    return None


def resolve_scene_twin_alignment(
    arm_kin: DualArmKinematics | Any | None,
    hand_sides: Sequence[str],
    ref_wrists: np.ndarray,
    *,
    static_table_z_m: float | None = None,
    same_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Canonical ``scene_origin=(p0, R_map)`` resolver mapping scene coordinates into FR3 twin frame.

    Decides strictly from explicit structural state:
    - ``same_frame=True`` -> ``None`` (inputs already live in the twin world frame).
    - ``static_table_z_m is None`` -> ``None`` (tabletop elevation unmeasured; never fabricated).
    - When both ``left`` and ``right`` hands are present in ``ref_wrists``, aligns the horizontal
      left->right baseline vector in the scene onto ``arm_kin.table_frame()`` ``+X`` (SE(2) yaw
      alignment preserving ``+Z`` up), falling back to ``R_tbl`` for single-hand/degenerate inputs.
    - Maps median scene wrist XY at ``static_table_z_m`` onto ``arm_kin.workspace_origin()``.
    """
    if same_frame or arm_kin is None or static_table_z_m is None:
        return None
    for attr in ("scene_to_twin_pose", "twin_to_scene_pose", "workspace_origin", "table_frame"):
        if not callable(getattr(arm_kin, attr, None)):
            return None

    arr = np.asarray(ref_wrists, dtype=np.float64)
    wrists_4d: np.ndarray | None = None
    if arr.ndim == 2 and arr.shape[1] == 3:
        pts = arr
    else:
        if arr.ndim == 3:
            arr = arr[:, None, :, :]
        if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2:] != (4, 4):
            return None
        wrists_4d = arr
        pts = arr[:, :, :3, 3].reshape(-1, 3)

    finite_mask = np.isfinite(pts).all(axis=1)
    if not np.any(finite_mask):
        return None
    pts_valid = pts[finite_mask]
    med_x = float(np.median(pts_valid[:, 0]))
    med_y = float(np.median(pts_valid[:, 1]))

    _, R_tbl = arm_kin.table_frame()
    R_tbl = np.asarray(R_tbl, dtype=np.float64)
    R_map = R_tbl
    sides_norm = [str(s).strip().lower() for s in hand_sides]
    if wrists_4d is not None and "left" in sides_norm and "right" in sides_norm:
        li = sides_norm.index("left")
        ri = sides_norm.index("right")
        if li < wrists_4d.shape[1] and ri < wrists_4d.shape[1]:
            p_l = wrists_4d[:, li, :3, 3]
            p_r = wrists_4d[:, ri, :3, 3]
            ok_lr = np.isfinite(p_l).all(axis=1) & np.isfinite(p_r).all(axis=1)
            if np.any(ok_lr):
                v_lr = np.median(p_r[ok_lr] - p_l[ok_lr], axis=0)
                v_lr[2] = 0.0
                v_norm = float(np.linalg.norm(v_lr))
                if v_norm > 1e-6:
                    x_sc = v_lr / v_norm
                    z_sc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    y_sc = np.cross(z_sc, x_sc)
                    y_sc = y_sc / max(float(np.linalg.norm(y_sc)), 1e-12)
                    R_sc = np.column_stack([x_sc, y_sc, z_sc])
                    R_map = R_tbl @ R_sc.T

    p_ws, _ = arm_kin.workspace_origin()
    scene_center = np.array([med_x, med_y, float(static_table_z_m)], dtype=np.float64)
    p0_twin = np.asarray(p_ws, dtype=np.float64) - R_map @ scene_center
    return p0_twin, R_map


def check_arm_reachability_in_scene(
    arm_kin: DualArmKinematics | Any | None,
    side: str,
    wrist_pose_or_pos: Any,
    wrist_quat_wxyz: Any = None,
    *,
    prev_arm_q: np.ndarray | None = None,
    scene_origin: tuple[np.ndarray, np.ndarray] | None = None,
    table_z_m: float | None = None,
    include_wrist_camera: bool = True,
) -> dict[str, Any] | None:
    """Query ``DualArmKinematics.arm_reachability`` accepting 4x4 matrix or ``(pos3, quat_wxyz)``."""
    if arm_kin is None or side not in getattr(arm_kin, "arm_joints", {}):
        return None
    if wrist_quat_wxyz is None:
        if isinstance(wrist_pose_or_pos, (tuple, list)) and len(wrist_pose_or_pos) == 2 and np.ndim(wrist_pose_or_pos[0]) == 1:
            pos = np.asarray(wrist_pose_or_pos[0], dtype=np.float64)
            quat_wxyz = np.asarray(wrist_pose_or_pos[1], dtype=np.float64)
        else:
            w = np.asarray(wrist_pose_or_pos, dtype=np.float64)
            if w.shape != (4, 4):
                raise ValueError(f"Expected 4x4 wrist pose or (pos3, quat_wxyz), got shape {w.shape}")
            pos = w[:3, 3]
            quat_wxyz = _mat_to_quat_wxyz(w[:3, :3])
    else:
        pos = np.asarray(wrist_pose_or_pos, dtype=np.float64)
        quat_wxyz = np.asarray(wrist_quat_wxyz, dtype=np.float64)

    if (
        scene_origin is not None
        and callable(getattr(arm_kin, "scene_to_twin_pose", None))
        and callable(getattr(arm_kin, "twin_to_scene_pose", None))
    ):
        pos_twin, quat_twin = arm_kin.scene_to_twin_pose(pos, quat_wxyz, scene_origin=scene_origin)
        res = dict(
            arm_kin.arm_reachability(
                side,
                pos_twin,
                quat_twin,
                prev_arm_q=prev_arm_q,
                table_z=None,
                include_wrist_camera=include_wrist_camera,
            )
        )
        nrp = res.get("nearest_reachable_pose")
        if isinstance(nrp, Mapping):
            pos_sc, quat_sc = arm_kin.twin_to_scene_pose(
                np.asarray(nrp["pos_m"], dtype=np.float64),
                np.asarray(nrp["quat_wxyz"], dtype=np.float64),
                scene_origin=scene_origin,
            )
            res["nearest_reachable_pose"] = {
                "pos_m": np.asarray(pos_sc, dtype=np.float64).tolist(),
                "quat_wxyz": np.asarray(quat_sc, dtype=np.float64).tolist(),
            }
        return res
    return dict(
        arm_kin.arm_reachability(
            side,
            pos,
            quat_wxyz,
            prev_arm_q=prev_arm_q,
            table_z=table_z_m,
            include_wrist_camera=include_wrist_camera,
        )
    )
