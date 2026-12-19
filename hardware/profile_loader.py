"""Versioned hardware profile loader and XML/MjSpec twin injector."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from .arm_hand_kinematics import HARDWARE_ASSETS_ROOT_ENV

CANONICAL_PROFILE_ID = "sharpa_se_pyrua_r49.v1"
HARDWARE_PROFILES: tuple[str, ...] = ("baseline_v1", CANONICAL_PROFILE_ID)
DEFAULT_HARDWARE_PROFILE = "baseline_v1"
FINGER_DIGITS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

SHARPA_ASSETS_ROOT_ENV = "SPLINE_SHARPA_ASSETS_ROOT"
ELASTOMER_STL_FILES: dict[str, str] = {"thumb": "elastomer_HB1_TH.STL", "4F": "elastomer_HB1_4F.STL"}
ELASTOMER_MESH_NAMES: dict[str, str] = {"thumb": "elastomer_HB1_TH_col", "4F": "elastomer_HB1_4F_col"}
ELASTOMER_DEFAULT_QUAT = (0.5, 0.5, -0.5, 0.5)
# MuJoCo documented mj_defaultGeom critically-damped reference defaults (C reference constants).
_MJ_DEFAULT_SOLIMP: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
_MJ_DEFAULT_SOLREF: tuple[float, float] = (0.02, 1.0)
ELASTOMER_SOLREF: tuple[float, float] = _MJ_DEFAULT_SOLREF
ELASTOMER_SOLIMP: tuple[float, float, float, float, float] = _MJ_DEFAULT_SOLIMP

_PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
_PROFILE_FILES = {CANONICAL_PROFILE_ID: _PROFILES_DIR / "sharpa_se_pyrua_r49_v1.json"}
_PROFILE_ALIASES = {"sharpa_se_pyrua_r49.v1": CANONICAL_PROFILE_ID, "sharpa_se_pyrua_r49_v1": CANONICAL_PROFILE_ID}
_REPO_ROOT = Path(__file__).resolve().parent.parent
# Geometric DP frame classification predicates (cos(60 deg) axis sign, 2 mm distal CAD offset, 0.1 mm palmar asymmetry).
_DP_COS_ALIGNMENT_MIN = 0.5
_DISTAL_CENTROID_EPS_M = 2e-3
_PALMAR_ASYMMETRY_EPS_M = 1e-4


@dataclass(frozen=True)
class InjectionReport:
    profile_id: str
    sides_applied: tuple[str, ...]
    joints_updated: int
    actuators_updated: int
    elastomer_collision_fixed: int
    elastomer_visual_fixed: int
    solver_defaults_applied: bool


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def normalize_hardware_profile(profile_id: str | None) -> str:
    if profile_id is None:
        return DEFAULT_HARDWARE_PROFILE
    key = str(profile_id).strip()
    if key in _PROFILE_ALIASES:
        return _PROFILE_ALIASES[key]
    if key in HARDWARE_PROFILES:
        return key
    raise ValueError(f"Unsupported hardware_profile: {profile_id!r}. Supported: {HARDWARE_PROFILES}")


def load_hardware_profile(profile_id: str = CANONICAL_PROFILE_ID) -> dict:
    norm = normalize_hardware_profile(profile_id)
    if norm == "baseline_v1":
        return {"profile_id": "baseline_v1", "schema": "spline.hardware_profile.baseline.v1"}
    with _PROFILE_FILES[norm].open("r", encoding="utf-8") as fh:
        return json.load(fh)


def hardware_profile_sha256(profile_id: str = CANONICAL_PROFILE_ID) -> str:
    """Return authoritative SHA-256 digest of the versioned hardware profile specification."""
    norm = normalize_hardware_profile(profile_id)
    if norm == "baseline_v1":
        return hashlib.sha256(b"baseline_v1").hexdigest()
    return hashlib.sha256(_PROFILE_FILES[norm].read_bytes()).hexdigest()


def _profile_elastomer_contact(profile: dict) -> tuple[tuple[float, float], tuple[float, float, float, float, float]]:
    el = profile.get("elastomer") or {}
    sr = el.get("solref", ELASTOMER_SOLREF)
    si = el.get("solimp", ELASTOMER_SOLIMP)
    return (float(sr[0]), float(sr[1])), (float(si[0]), float(si[1]), float(si[2]), float(si[3]), float(si[4]))


def get_hand_profile(profile: dict, side: str) -> dict:
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    hands = profile.get("hands") or {}
    if side not in hands:
        raise KeyError(f"Profile {profile.get('profile_id')!r} missing hands[{side!r}]")
    return hands[side]


def compute_mit_ctrl_targets(
    q_ref: np.ndarray,
    dq_ref: np.ndarray,
    kp: np.ndarray,
    kv: np.ndarray,
    ctrlrange: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """R49 MIT feedforward law: ctrl = q_ref + (kv / kp) * dq_ref, clipped to ctrlrange."""
    q_arr = np.asarray(q_ref, dtype=np.float64)
    dq_arr = np.asarray(dq_ref, dtype=np.float64)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kv_arr = np.asarray(kv, dtype=np.float64)
    safe_kp = np.where(kp_arr > 0.0, kp_arr, 1.0)
    ctrl = q_arr + np.where(kp_arr > 0.0, (kv_arr / safe_kp) * dq_arr, 0.0)
    if ctrlrange is not None:
        lo, hi = np.asarray(ctrlrange[0], dtype=np.float64), np.asarray(ctrlrange[1], dtype=np.float64)
        ctrl = np.clip(ctrl, lo, hi)
    return ctrl


mit_position_ctrl_targets = compute_mit_ctrl_targets


def resolve_sharpa_elastomer_stl_paths(assets_root: str | Path | None = None) -> dict[str, Path]:
    """Fail-closed resolver for elastomer_HB1_TH.STL and elastomer_HB1_4F.STL."""
    candidates: list[Path] = []
    for raw in (
        assets_root,
        os.environ.get(SHARPA_ASSETS_ROOT_ENV),
        os.environ.get(HARDWARE_ASSETS_ROOT_ENV),
    ):
        if raw:
            p = Path(raw).expanduser()
            candidates.extend((p, p / "sharpa_wave" / "assets", p / "sharpa" / "assets", p / "assets"))
    pkg_dir = Path(__file__).resolve().parent / "assets" / "sharpa"
    candidates.extend((
        pkg_dir,
        _REPO_ROOT / "assets" / "sharpa",
        _REPO_ROOT / "pass1" / "assets" / "sharpa",
    ))

    tried: list[str] = []
    for cand in candidates:
        tried.append(str(cand))
        if not cand.is_dir():
            continue
        found: dict[str, Path] = {}
        for key, fname in ELASTOMER_STL_FILES.items():
            hits = [cand / fname, cand / "meshes" / fname]
            match = next((h.resolve() for h in hits if h.is_file()), None)
            if match is not None:
                found[key] = match
        if len(found) == len(ELASTOMER_STL_FILES):
            return found

    raise FileNotFoundError(
        "Missing required Sharpa elastomer STL assets "
        f"({list(ELASTOMER_STL_FILES.values())}). Tried: {tried}. "
        f"Pass sharpa_assets_root or set {SHARPA_ASSETS_ROOT_ENV}."
    )


def _read_stl_vertices(stl_path: Path | None = None, stl_bytes: bytes | None = None) -> np.ndarray | None:
    if stl_bytes is None:
        if stl_path is None or not Path(stl_path).is_file():
            return None
        stl_bytes = Path(stl_path).read_bytes()
    if len(stl_bytes) >= 84:
        tri_count = struct.unpack("<I", stl_bytes[80:84])[0]
        if 84 + tri_count * 50 == len(stl_bytes) and tri_count > 0:
            buf = np.frombuffer(stl_bytes, dtype="<u1", offset=84, count=tri_count * 50).reshape(tri_count, 50)
            verts = buf[:, 12:48].view("<f4").reshape(tri_count * 3, 3).astype(np.float64)
            return verts
    try:
        text = stl_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return None
    pts = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(pts, dtype=np.float64) if pts else None


def _quat_to_mat(q: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    if n <= 0.0:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=np.float64)


def _quat_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _parse_vec(raw: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not raw:
        return tuple(float(v) for v in default)
    vals = [float(x) for x in raw.strip().split()]
    return tuple(vals) if len(vals) == len(default) else tuple(float(v) for v in default)


def _choose_elastomer_pose(
    *,
    side: str,
    digit: str,
    col_verts: np.ndarray | None,
    vis_pos: tuple[float, float, float] | None,
    vis_quat: tuple[float, float, float, float] | None,
    vis_is_mesh: bool,
    vis_verts: np.ndarray | None,
    old_col_pos: tuple[float, float, float] | None,
    old_col_quat: tuple[float, float, float, float] | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Resolve & verify DP-local (pos, quat) for R49/+Y or Menagerie/-Y elastomer meshes."""
    if col_verts is None or len(col_verts) == 0:
        raise ValueError(
            f"Elastomer collision STL vertices unavailable for {side}_{digit}; cannot verify DP orientation (fail-closed)"
        )
    col_pos = tuple(vis_pos) if (vis_is_mesh and vis_pos is not None) else (0.0, 0.0, 0.0)
    col_mean_y = float(col_verts[:, 1].mean())

    # Infer expected DP palmar Y sign (+1 for left/R49 right, -1 for Menagerie right).
    palmar_sign: int | None = None
    if vis_verts is not None and len(vis_verts) > 0 and vis_quat is not None:
        v_dp = vis_verts @ _quat_to_mat(vis_quat).T + np.asarray(vis_pos or (0.0, 0.0, 0.0))
        if abs(float(v_dp[:, 1].mean())) > _PALMAR_ASYMMETRY_EPS_M:
            palmar_sign = 1 if float(v_dp[:, 1].mean()) > 0.0 else -1
    if palmar_sign is None and vis_quat is not None:
        r_vis = _quat_to_mat(vis_quat)
        if r_vis[1, 2] < -_DP_COS_ALIGNMENT_MIN:
            palmar_sign = 1
        elif r_vis[1, 2] > _DP_COS_ALIGNMENT_MIN:
            palmar_sign = -1
    if palmar_sign is None and old_col_pos is not None and abs(old_col_pos[1]) > _PALMAR_ASYMMETRY_EPS_M:
        palmar_sign = 1 if old_col_pos[1] > 0.0 else -1
    if palmar_sign is None and old_col_quat is not None:
        r_old = _quat_to_mat(old_col_quat)
        if r_old[1, 2] > _DP_COS_ALIGNMENT_MIN:
            palmar_sign = -1
        elif r_old[1, 2] < -_DP_COS_ALIGNMENT_MIN:
            palmar_sign = 1

    if vis_is_mesh and vis_quat is not None:
        r_vis = _quat_to_mat(vis_quat)
        if abs(col_mean_y) > _DISTAL_CENTROID_EPS_M and abs(float(r_vis[0, 1])) < _DP_COS_ALIGNMENT_MIN:
            ps = 1 if palmar_sign is None else palmar_sign
            col_quat = ELASTOMER_DEFAULT_QUAT if ps > 0 else (-0.5, 0.5, -0.5, -0.5)
            if col_mean_y > 0.0:
                col_quat = _quat_mul(col_quat, (0.0, 0.0, 0.0, 1.0))
        else:
            col_quat = tuple(float(v) for v in vis_quat)
            if abs(col_mean_y) > _DISTAL_CENTROID_EPS_M:
                if vis_verts is not None and len(vis_verts) > 0 and abs(float(vis_verts[:, 1].mean())) > _DISTAL_CENTROID_EPS_M:
                    same_distal = (float(vis_verts[:, 1].mean()) * col_mean_y) > 0.0
                    if not same_distal:
                        col_quat = _quat_mul(col_quat, (0.0, 0.0, 0.0, 1.0))
                elif float((r_vis @ np.array([0.0, col_mean_y, 0.0]))[0]) < 0.0:
                    col_quat = _quat_mul(col_quat, (0.0, 0.0, 0.0, 1.0))
    else:
        ps = 1 if palmar_sign is None else palmar_sign
        if col_mean_y <= 0.0:
            col_quat = ELASTOMER_DEFAULT_QUAT if ps > 0 else (-0.5, 0.5, -0.5, -0.5)
        else:
            col_quat = (0.5, 0.5, 0.5, -0.5) if ps > 0 else (-0.5, 0.5, 0.5, 0.5)

    if abs(col_mean_y) > _DISTAL_CENTROID_EPS_M or col_pos[0] > 0.0:
        v_dp = col_verts @ _quat_to_mat(col_quat).T + np.asarray(col_pos, dtype=np.float64)
        mean_x = float(v_dp[:, 0].mean())
        mean_y = float(v_dp[:, 1].mean())
        if mean_x <= 0.0:
            raise ValueError(
                f"Elastomer collision mesh on {side}_{digit} failed DP +X distal check: mean_x={mean_x:.5f} <= 0"
            )
        if palmar_sign is not None and abs(mean_y) > _PALMAR_ASYMMETRY_EPS_M and (mean_y * palmar_sign) <= 0.0:
            raise ValueError(
                f"Elastomer collision mesh on {side}_{digit} failed palmar Y check: "
                f"mean_y={mean_y:.5f}, expected sign={palmar_sign:+d}"
            )
    return col_pos, col_quat


def _collect_default_geom_rules(root: ET.Element) -> dict[str, dict[str, str]]:
    """Collect inherited <default><geom .../></default> attributes by class name."""
    rules: dict[str, dict[str, str]] = {"": {}}

    def walk(default_el: ET.Element, parent_attrs: dict[str, str]) -> None:
        cls = default_el.get("class") or ""
        merged = dict(parent_attrs)
        geom_def = default_el.find("geom")
        if geom_def is not None:
            merged.update(geom_def.attrib)
        rules[cls] = merged
        for sub in default_el.findall("default"):
            walk(sub, merged)

    for top in root.findall("./default"):
        walk(top, {})
    return rules


def _resolve_geom_attrs(
    geom: ET.Element, body_childclass: str, default_rules: dict[str, dict[str, str]]
) -> tuple[str, dict[str, str]]:
    eff_class = geom.get("class") or body_childclass or ""
    merged = dict(default_rules.get("", {}))
    if eff_class and eff_class in default_rules:
        merged.update(default_rules[eff_class])
    merged.update(geom.attrib)
    return eff_class, merged


def _is_visual_geom(geom: ET.Element, body_childclass: str, default_rules: dict[str, dict[str, str]]) -> bool:
    eff_class, eff = _resolve_geom_attrs(geom, body_childclass, default_rules)
    if eff_class == "visual" or eff_class.endswith("__visual"):
        return True
    return eff.get("contype") == "0" and eff.get("conaffinity") == "0"


def _clean_xml_defaults(root: ET.Element) -> None:
    """P0-3 & P0-4: strip inheritrange/dampratio from <default> actuators and actuatorfrcrange from <default> joints."""
    for d_root in root.findall("./default"):
        for act_def in (*d_root.iter("position"), *d_root.iter("general")):
            act_def.attrib.pop("inheritrange", None)
            act_def.attrib.pop("dampratio", None)
        for jnt_def in d_root.iter("joint"):
            jnt_def.attrib.pop("actuatorfrcrange", None)
            jnt_def.attrib.pop("actuatorfrclimited", None)


def _match_joint(joint_name: str, side: str, logical_names: list[str]) -> int | None:
    for idx, logical in enumerate(logical_names):
        if joint_name in (logical, f"{side}_{logical}", f"{side}__{logical}", f"{side}__{side}_{logical}"):
            return idx
    return None


def _match_dp_body(body_name: str | None, side: str) -> str | None:
    if not body_name:
        return None
    for digit in FINGER_DIGITS:
        if body_name in (f"{side}_{digit}_DP", f"{side}__{side}_{digit}_DP", f"{side}__{digit}_DP"):
            return digit
    return None


def _is_elastomer_col_candidate(gname: str, gmesh: str, side: str, digit: str) -> bool:
    return (
        gname.endswith(f"{side}_{digit}_elastomer")
        or f"{side}_{digit}_fingertip_collision" in gname
        or gmesh in (ELASTOMER_MESH_NAMES["thumb"], ELASTOMER_MESH_NAMES["4F"])
        or (gmesh.startswith("elastomer_HB1") and "visual" not in gname)
    )


def _is_elastomer_visual_candidate(gname: str, gmesh: str) -> bool:
    return gname.endswith("_elastomer_visual") or "elastomer" in gmesh or "elastomer" in gname


def _ensure_elastomer_default_xml(
    root: ET.Element,
    solref: tuple[float, float] = ELASTOMER_SOLREF,
    solimp: tuple[float, float, float, float, float] = ELASTOMER_SOLIMP,
) -> None:
    default_root = root.find("default")
    if default_root is None:
        default_root = ET.Element("default")
        root.insert(0, default_root)
    el_def = next((d for d in default_root.findall("default") if d.get("class") == "elastomer_geom"), None)
    if el_def is None:
        el_def = ET.SubElement(default_root, "default", {"class": "elastomer_geom"})
    el_geom = el_def.find("geom")
    if el_geom is None:
        el_geom = ET.SubElement(el_def, "geom")
    el_geom.set("solref", _fmt(solref))
    el_geom.set("solimp", _fmt(solimp))


def _resolve_mesh_file_xml(mesh_el: ET.Element | None, root: ET.Element, base_dir: Path | None) -> Path | None:
    if mesh_el is None or not mesh_el.get("file"):
        return None
    raw = Path(mesh_el.get("file"))
    if raw.is_absolute():
        return raw if raw.is_file() else None
    comp = root.find("compiler")
    meshdir = (comp.get("meshdir") or comp.get("assetdir") or "") if comp is not None else ""
    bases = [b for b in (base_dir, Path.cwd()) if b is not None]
    for b in bases:
        for cand in ((b / meshdir / raw) if meshdir else (b / raw), b / raw):
            if cand.is_file():
                return cand
    return None


def apply_solver_defaults_to_tree(
    tree: ET.ElementTree | ET.Element,
    profile: dict | None = None,
    *,
    profile_id: str | None = None,
) -> ET.Element:
    root = tree.getroot() if isinstance(tree, ET.ElementTree) else tree
    prof = profile or load_hardware_profile(profile_id or CANONICAL_PROFILE_ID)
    sd = prof.get("solver_defaults")
    if not isinstance(sd, dict):
        raise ValueError(f"Profile {prof.get('profile_id')!r} missing required solver_defaults")
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("integrator", str(sd["integrator"]))
    opt.set("cone", str(sd["cone"]))
    opt.set("impratio", _fmt([sd["impratio"]]))
    opt.set("noslip_iterations", str(int(sd["noslip_iterations"])))
    flag = opt.find("flag")
    if flag is None:
        flag = ET.SubElement(opt, "flag")
    flag.set("multiccd", str(sd["multiccd"]))
    return root


def apply_solver_defaults_to_spec(
    spec,
    profile: dict | None = None,
    *,
    profile_id: str | None = None,
) -> None:
    import mujoco

    prof = profile or load_hardware_profile(profile_id or CANONICAL_PROFILE_ID)
    sd = prof.get("solver_defaults")
    if not isinstance(sd, dict):
        raise ValueError(f"Profile {prof.get('profile_id')!r} missing required solver_defaults")
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = float(sd["impratio"])
    spec.option.noslip_iterations = int(sd["noslip_iterations"])
    if hasattr(mujoco.mjtEnableBit, "mjENBL_MULTICCD"):
        spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    if hasattr(mujoco.mjtDisableBit, "mjDSBL_MULTICCD"):
        spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)


def apply_hardware_profile_to_tree(
    tree: ET.ElementTree | ET.Element,
    profile_id: str = CANONICAL_PROFILE_ID,
    *,
    sides: tuple[str, ...] | list[str] = ("left", "right"),
    assets_root: str | Path | None = None,
    base_dir: str | Path | None = None,
    apply_solver_defaults: bool = True,
) -> InjectionReport:
    norm = normalize_hardware_profile(profile_id)
    root = tree.getroot() if isinstance(tree, ET.ElementTree) else tree
    if norm == "baseline_v1":
        return InjectionReport("baseline_v1", (), 0, 0, 0, 0, False)

    profile = load_hardware_profile(norm)
    el_solref, el_solimp = _profile_elastomer_contact(profile)
    side_tuple = tuple(sides)
    _clean_xml_defaults(root)
    if apply_solver_defaults:
        apply_solver_defaults_to_tree(root, profile)
    _ensure_elastomer_default_xml(root, solref=el_solref, solimp=el_solimp)

    asset_sec = root.find("asset")
    if asset_sec is None:
        asset_sec = ET.SubElement(root, "asset")
    meshes_by_name = {m.get("name"): m for m in asset_sec.findall("mesh") if m.get("name")}
    stl_cache: dict[str, Path] | None = None
    col_verts_cache: dict[str, np.ndarray | None] = {}

    def ensure_stl_meshes() -> dict[str, Path]:
        nonlocal stl_cache
        if stl_cache is None:
            stl_cache = resolve_sharpa_elastomer_stl_paths(assets_root)
        for key, mesh_name in ELASTOMER_MESH_NAMES.items():
            if mesh_name not in meshes_by_name:
                m_el = ET.SubElement(asset_sec, "mesh", {"name": mesh_name, "file": str(stl_cache[key])})
                meshes_by_name[mesh_name] = m_el
        return stl_cache

    def get_mesh_verts(mesh_name: str, fallback_key: str | None = None) -> np.ndarray | None:
        if mesh_name in col_verts_cache:
            return col_verts_cache[mesh_name]
        path = _resolve_mesh_file_xml(meshes_by_name.get(mesh_name), root, Path(base_dir) if base_dir else None)
        if path is None and fallback_key is not None:
            try:
                path = resolve_sharpa_elastomer_stl_paths(assets_root).get(fallback_key)
            except FileNotFoundError:
                path = None
        col_verts_cache[mesh_name] = _read_stl_vertices(path) if path is not None else None
        return col_verts_cache[mesh_name]

    default_rules = _collect_default_geom_rules(root)
    joints_by_name = {j.get("name"): j for j in root.iter("joint") if j.get("name")}
    actuators_by_joint = {a.get("joint"): a for a in root.findall("./actuator/*") if a.get("joint")}
    solref_str = _fmt(el_solref)
    solimp_str = _fmt(el_solimp)

    total_joints = total_acts = total_vis = total_col = 0
    sides_applied: list[str] = []

    def iter_bodies_with_cc(el: ET.Element, parent_cc: str = ""):
        for b in el.findall("body"):
            cc = b.get("childclass") or parent_cc
            yield b, cc
            yield from iter_bodies_with_cc(b, cc)

    wb = root.find("worldbody")
    body_list = list(iter_bodies_with_cc(wb)) if wb is not None else [(b, b.get("childclass") or "") for b in root.iter("body")]

    for side in side_tuple:
        hand = get_hand_profile(profile, side)
        lnames = list(hand["joints"])
        s_joints = s_acts = s_vis = s_col = 0

        for jname, j_el in joints_by_name.items():
            idx = _match_joint(jname, side, lnames)
            if idx is None:
                continue
            q_min, q_max = float(hand["min_position"][idx]), float(hand["max_position"][idx])
            fr = float(hand["forcerange_abs"][idx])
            j_el.set("range", _fmt([q_min, q_max]))
            j_el.set("armature", _fmt([hand["armature"][idx]]))
            j_el.set("frictionloss", _fmt([hand["frictionloss"][idx]]))
            j_el.set("damping", _fmt([hand["damping"][idx]]))
            j_el.set("actuatorfrclimited", "true")
            j_el.set("actuatorfrcrange", _fmt([-fr, fr]))
            s_joints += 1

            a_el = actuators_by_joint.get(jname)
            if a_el is not None:
                kp, kv = float(hand["kp"][idx]), float(hand["kv"][idx])
                a_el.attrib.pop("dampratio", None)
                a_el.attrib.pop("inheritrange", None)
                a_el.set("ctrllimited", "true")
                a_el.set("ctrlrange", _fmt([q_min, q_max]))
                a_el.set("forcelimited", "true")
                a_el.set("forcerange", _fmt([-fr, fr]))
                if a_el.tag == "general":
                    a_el.set("biastype", "affine")
                    a_el.set("gainprm", _fmt([kp, 0, 0]))
                    a_el.set("biasprm", _fmt([0, -kp, -kv]))
                else:
                    a_el.set("kp", _fmt([kp]))
                    a_el.set("kv", _fmt([kv]))
                s_acts += 1

        for body, body_cc in body_list:
            digit = _match_dp_body(body.get("name"), side)
            if digit is None:
                continue
            vis_el_geom = None
            for g in body.findall("geom"):
                gname, gmesh = g.get("name") or "", g.get("mesh") or ""
                if _is_visual_geom(g, body_cc, default_rules) and _is_elastomer_visual_candidate(gname, gmesh):
                    vis_el_geom = g
                    if "solref" in g.attrib:
                        del g.attrib["solref"]
                        s_vis += 1
                    if g.get("class") == "elastomer_geom":
                        del g.attrib["class"]

            stl_key = "thumb" if digit == "thumb" else "4F"
            target_mesh = ELASTOMER_MESH_NAMES[stl_key]
            for g in body.findall("geom"):
                gname, gmesh = g.get("name") or "", g.get("mesh") or ""
                if _is_visual_geom(g, body_cc, default_rules):
                    continue
                if not _is_elastomer_col_candidate(gname, gmesh, side, digit):
                    continue

                vis_is_mesh = False
                vis_pos = vis_quat = vis_verts = None
                if vis_el_geom is not None:
                    vmesh = vis_el_geom.get("mesh") or ""
                    vis_is_mesh = bool(vmesh) and vis_el_geom.get("type", "mesh") == "mesh"
                    vis_pos = _parse_vec(vis_el_geom.get("pos"), (0.0, 0.0, 0.0)) if vis_el_geom.get("pos") else None
                    vis_quat = _parse_vec(vis_el_geom.get("quat"), ELASTOMER_DEFAULT_QUAT) if vis_el_geom.get("quat") else None
                    if vmesh:
                        vis_verts = get_mesh_verts(vmesh)

                old_col_pos = _parse_vec(g.get("pos"), (0.0, 0.0, 0.0)) if g.get("pos") else None
                old_col_quat = _parse_vec(g.get("quat"), ELASTOMER_DEFAULT_QUAT) if g.get("quat") else None

                needs_stl_swap = g.get("type", "mesh" if g.get("mesh") else "sphere") != "mesh" or gmesh not in meshes_by_name
                if needs_stl_swap:
                    ensure_stl_meshes()
                    g.set("type", "mesh")
                    g.set("mesh", target_mesh)
                    g.attrib.pop("size", None)
                    gmesh = target_mesh

                col_verts = get_mesh_verts(gmesh, fallback_key=stl_key)
                if needs_stl_swap or vis_el_geom is not None:
                    col_pos, col_quat = _choose_elastomer_pose(
                        side=side,
                        digit=digit,
                        col_verts=col_verts,
                        vis_pos=vis_pos,
                        vis_quat=vis_quat,
                        vis_is_mesh=vis_is_mesh,
                        vis_verts=vis_verts,
                        old_col_pos=old_col_pos,
                        old_col_quat=old_col_quat,
                    )
                    if any(abs(v) > 1e-12 for v in col_pos):
                        g.set("pos", _fmt(col_pos))
                    else:
                        g.attrib.pop("pos", None)
                    g.set("quat", _fmt(col_quat))

                g.set("class", "elastomer_geom")
                g.set("solref", solref_str)
                g.set("solimp", solimp_str)
                s_col += 1

        if s_joints > 0 or s_vis > 0 or s_col > 0:
            sides_applied.append(side)
        total_joints += s_joints
        total_acts += s_acts
        total_vis += s_vis
        total_col += s_col

    return InjectionReport(
        profile_id=norm,
        sides_applied=tuple(sides_applied),
        joints_updated=total_joints,
        actuators_updated=total_acts,
        elastomer_collision_fixed=total_col,
        elastomer_visual_fixed=total_vis,
        solver_defaults_applied=bool(apply_solver_defaults),
    )


def apply_hardware_profile_to_xml(
    xml_source: str | Path,
    profile_id: str = CANONICAL_PROFILE_ID,
    *,
    sides: tuple[str, ...] | list[str] = ("left", "right"),
    assets_root: str | Path | None = None,
    out_path: str | Path | None = None,
    apply_solver_defaults: bool = True,
) -> tuple[str, InjectionReport]:
    is_xml_text = isinstance(xml_source, str) and "<" in xml_source
    norm = normalize_hardware_profile(profile_id)
    if norm == "baseline_v1":
        raw_text = xml_source if is_xml_text else Path(xml_source).read_text(encoding="utf-8")
        rep = InjectionReport("baseline_v1", (), 0, 0, 0, 0, False)
        if out_path is not None:
            Path(out_path).write_text(raw_text, encoding="utf-8")
        return raw_text, rep

    if is_xml_text:
        root = ET.fromstring(xml_source)
        tree = ET.ElementTree(root)
        base_dir = None
    else:
        src = Path(xml_source)
        tree = ET.parse(src)
        base_dir = src.parent
    report = apply_hardware_profile_to_tree(
        tree,
        profile_id=norm,
        sides=sides,
        assets_root=assets_root,
        base_dir=base_dir,
        apply_solver_defaults=apply_solver_defaults,
    )
    ET.indent(tree)
    xml_out = ET.tostring(tree.getroot(), encoding="unicode")
    if out_path is not None:
        Path(out_path).write_text(xml_out, encoding="utf-8")
    return xml_out, report


def _iter_spec_defaults(spec) -> list:
    seen = {id(spec.default): spec.default}
    for seq in (spec.joints, spec.actuators, spec.geoms):
        for item in seq:
            d = item.classname
            if d is not None:
                seen[id(d)] = d
    return list(seen.values())


def _is_visual_spec_geom(g) -> bool:
    cls_name = g.classname.name if g.classname is not None else ""
    if cls_name == "visual" or cls_name.endswith("__visual"):
        return True
    return int(g.contype) == 0 and int(g.conaffinity) == 0


def apply_hardware_profile_to_spec(
    spec,
    profile_id: str = CANONICAL_PROFILE_ID,
    *,
    sides: tuple[str, ...] | list[str] = ("left", "right"),
    assets_root: str | Path | None = None,
    base_dir: str | Path | None = None,
    apply_solver_defaults: bool = True,
) -> InjectionReport:
    """Apply canonical R49 parameters symmetrically onto an already-parsed MjSpec."""
    import mujoco

    norm = normalize_hardware_profile(profile_id)
    if norm == "baseline_v1":
        return InjectionReport("baseline_v1", (), 0, 0, 0, 0, False)

    profile = load_hardware_profile(norm)
    el_solref, el_solimp = _profile_elastomer_contact(profile)
    side_tuple = tuple(sides)
    if apply_solver_defaults:
        apply_solver_defaults_to_spec(spec, profile)

    lim_false = getattr(mujoco.mjtLimited, "mjLIMITED_FALSE", 0)
    lim_true = getattr(mujoco.mjtLimited, "mjLIMITED_TRUE", 1)
    for d in _iter_spec_defaults(spec):
        d.actuator.inheritrange = 0.0
        d.joint.actfrclimited = lim_false
        d.joint.actfrcrange = [0.0, 0.0]

    el_def = spec.find_default("elastomer_geom") or spec.add_default("elastomer_geom", spec.default)
    el_def.geom.solref = list(el_solref)
    el_def.geom.solimp = list(el_solimp)

    meshes_by_name = {m.name: m for m in spec.meshes if m.name}
    stl_cache: dict[str, Path] | None = None
    verts_cache: dict[str, np.ndarray | None] = {}

    def ensure_stl_meshes() -> dict[str, Path]:
        nonlocal stl_cache
        if stl_cache is None:
            stl_cache = resolve_sharpa_elastomer_stl_paths(assets_root)
        for key, mesh_name in ELASTOMER_MESH_NAMES.items():
            if mesh_name not in meshes_by_name:
                m = spec.add_mesh()
                m.name = mesh_name
                m.file = str(stl_cache[key])
                meshes_by_name[mesh_name] = m
        return stl_cache

    def get_spec_mesh_verts(mesh_name: str, fallback_key: str | None = None) -> np.ndarray | None:
        if mesh_name in verts_cache:
            return verts_cache[mesh_name]
        m = meshes_by_name.get(mesh_name)
        verts = None
        if m is not None and m.file:
            raw_bytes = spec.assets.get(m.file) if hasattr(spec, "assets") and isinstance(spec.assets, dict) else None
            if raw_bytes is not None:
                verts = _read_stl_vertices(stl_bytes=raw_bytes)
            else:
                fpath = Path(m.file)
                if not fpath.is_absolute():
                    for root_dir in (base_dir, getattr(spec, "meshdir", None), Path.cwd()):
                        if root_dir:
                            cand = Path(root_dir) / fpath
                            if cand.is_file():
                                fpath = cand
                                break
                verts = _read_stl_vertices(fpath)
        if verts is None and fallback_key is not None:
            try:
                verts = _read_stl_vertices(resolve_sharpa_elastomer_stl_paths(assets_root).get(fallback_key))
            except FileNotFoundError:
                verts = None
        verts_cache[mesh_name] = verts
        return verts

    joints_by_name = {j.name: j for j in spec.joints if j.name}
    actuators_by_target = {a.target: a for a in spec.actuators if a.target}
    bodies_by_name = {b.name: b for b in spec.bodies if b.name}

    total_joints = total_acts = total_vis = total_col = 0
    sides_applied: list[str] = []

    for side in side_tuple:
        hand = get_hand_profile(profile, side)
        lnames = list(hand["joints"])
        s_joints = s_acts = s_vis = s_col = 0

        for jname, j in joints_by_name.items():
            idx = _match_joint(jname, side, lnames)
            if idx is None:
                continue
            q_min, q_max = float(hand["min_position"][idx]), float(hand["max_position"][idx])
            fr = float(hand["forcerange_abs"][idx])
            j.range = [q_min, q_max]
            j.armature = float(hand["armature"][idx])
            j.frictionloss = float(hand["frictionloss"][idx])
            d_val = float(hand["damping"][idx])
            j.damping = [d_val, 0.0, 0.0] if isinstance(j.damping, np.ndarray) else d_val
            j.actfrclimited = lim_true
            j.actfrcrange = [-fr, fr]
            s_joints += 1

            a = actuators_by_target.get(jname)
            if a is not None:
                kp, kv = float(hand["kp"][idx]), float(hand["kv"][idx])
                a.inheritrange = 0.0
                a.ctrllimited = lim_true
                a.ctrlrange = [q_min, q_max]
                a.forcelimited = lim_true
                a.forcerange = [-fr, fr]
                a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                a.gainprm[0] = kp
                a.biasprm[0] = 0.0
                a.biasprm[1] = -kp
                a.biasprm[2] = -kv
                s_acts += 1

        for bname, body in bodies_by_name.items():
            digit = _match_dp_body(bname, side)
            if digit is None:
                continue
            vis_el_geom = None
            for g in body.geoms:
                gname, gmesh = g.name or "", g.meshname or ""
                if _is_visual_spec_geom(g) and _is_elastomer_visual_candidate(gname, gmesh):
                    vis_el_geom = g
                    if tuple(round(float(x), 6) for x in g.solref[:2]) != _MJ_DEFAULT_SOLREF:
                        g.solref = list(_MJ_DEFAULT_SOLREF)
                        s_vis += 1

            stl_key = "thumb" if digit == "thumb" else "4F"
            target_mesh = ELASTOMER_MESH_NAMES[stl_key]
            for g in body.geoms:
                gname, gmesh = g.name or "", g.meshname or ""
                if _is_visual_spec_geom(g):
                    continue
                if not _is_elastomer_col_candidate(gname, gmesh, side, digit):
                    continue

                vis_is_mesh = False
                vis_pos = vis_quat = vis_verts = None
                if vis_el_geom is not None:
                    vmesh = vis_el_geom.meshname or ""
                    vis_is_mesh = bool(vmesh) and vis_el_geom.type in (
                        mujoco.mjtGeom.mjGEOM_MESH,
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                    )
                    vis_pos = tuple(float(v) for v in vis_el_geom.pos)
                    vis_quat = tuple(float(v) for v in vis_el_geom.quat)
                    if vmesh:
                        vis_verts = get_spec_mesh_verts(vmesh)

                old_col_pos = tuple(float(v) for v in g.pos)
                old_col_quat = tuple(float(v) for v in g.quat)
                needs_stl_swap = g.type != mujoco.mjtGeom.mjGEOM_MESH or gmesh not in meshes_by_name
                if needs_stl_swap:
                    ensure_stl_meshes()
                    g.type = mujoco.mjtGeom.mjGEOM_MESH
                    g.meshname = target_mesh
                    gmesh = target_mesh

                col_verts = get_spec_mesh_verts(gmesh, fallback_key=stl_key)
                if needs_stl_swap or vis_el_geom is not None:
                    col_pos, col_quat = _choose_elastomer_pose(
                        side=side,
                        digit=digit,
                        col_verts=col_verts,
                        vis_pos=vis_pos,
                        vis_quat=vis_quat,
                        vis_is_mesh=vis_is_mesh,
                        vis_verts=vis_verts,
                        old_col_pos=old_col_pos,
                        old_col_quat=old_col_quat,
                    )
                    g.pos = list(col_pos)
                    g.quat = list(col_quat)

                g.classname = el_def
                g.solref = list(el_solref)
                g.solimp = list(el_solimp)
                s_col += 1

        if s_joints > 0 or s_vis > 0 or s_col > 0:
            sides_applied.append(side)
        total_joints += s_joints
        total_acts += s_acts
        total_vis += s_vis
        total_col += s_col

    return InjectionReport(
        profile_id=norm,
        sides_applied=tuple(sides_applied),
        joints_updated=total_joints,
        actuators_updated=total_acts,
        elastomer_collision_fixed=total_col,
        elastomer_visual_fixed=total_vis,
        solver_defaults_applied=bool(apply_solver_defaults),
    )
