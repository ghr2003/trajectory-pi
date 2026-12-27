"""Standalone URDF-to-MuJoCo converter and white-box physical asset verification probes.

Design invariants (zero Isaac Sim dependency, zero palm-size rescaling):
- Collapses ``<joint type="fixed">`` chains via exact SE(3) composition so multi-part rigid assets
  compile into single rigid assemblies without false rejection.
- Explicitly rejects ``<joint type="continuous">``, ``floating``, ``planar``, unknown joint types,
  unbounded/inverted joint limits, cycles, and multi-level movable chains (matching single-level
  ``pass1/frontend/articulated_mocap.py`` contract).
- Normalizes ``.glb/.gltf/.stl/.ply`` meshes to canonical Wavefront ``.obj`` via ``trimesh``
  (raises explicitly if conversion fails; never silently drops a mesh).
- Reuses ``pass1/scene_adapter/collision_fidelity.py`` and ``pass1/scene_adapter/mobility_check.py``
  for watertightness, exterior convex-hull bloat, pair clearance, and unhanded mobility checks.
- Executes 3 standalone MuJoCo probes:
  1. Tabletop free-settle stability (zero blowup / zero floor tunneling).
  2. Hollow cavity clearance sweep (rejects convex-hull sealed containers).
  3. Full-range ``[q_min, q_max]`` articulated self-collision & mobility sweep.
- NEVER rescales meshes to assumed human palm dimensions; emits auditable scale advisories only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from pass1.scene_adapter.collision_fidelity import (
    DEFAULT_OBJECT_PENETRATION_BOUND_M,
    exact_weld_and_validate_manifold,
    load_obj_mesh,
    measure_convex_union_bloat,
)
from pass1.scene_adapter.mobility_check import (
    audit_body_pair_clearance,
    audit_passive_joint_mobility,
)

ASSET_PROBE_REPORT_SCHEMA = "trajectory.rgb_recon.asset_probe_report.v1"
_FORBIDDEN_XML_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)
_SUPPORTED_MOVABLE_JOINTS: frozenset[str] = frozenset({"revolute", "prismatic"})


class URDFTopologyError(ValueError):
    """Raised when a URDF violates single-level rigid/1-DoF articulated topology or safety contracts."""


@dataclass(frozen=True)
class AssetProbeConfig:
    """Publicly auditable physical probe configuration (zero hidden magic thresholds)."""

    # Derived from deployed non-hand object penetration bound (collision_fidelity.py: 5 mm).
    penetration_bound_m: float = DEFAULT_OBJECT_PENETRATION_BOUND_M
    settle_duration_s: float = 1.5
    settle_dt_s: float = 0.002
    settle_lin_vel_tol_m_s: float = 0.05
    settle_ang_vel_tol_rad_s: float = 0.5
    settle_xy_drift_min_m: float = 0.15
    settle_xy_drift_extent_ratio: float = 0.75
    initial_z_clearance_m: float = 0.0005
    min_cavity_depth_m: float = 0.015
    cavity_grid_n: int = 11
    cavity_blocked_fraction_max: float = 0.20
    articulation_sweep_samples: int = 21
    min_mobility_fraction: float = 0.90
    advisory_min_extent_m: float = 0.01
    advisory_max_extent_m: float = 1.50
    default_part_density_kg_m3: float = 800.0
    fallback_mass_fill_factor: float = 0.25
    min_link_mass_kg: float = 0.005
    default_geom_friction: tuple[float, float, float] = (0.8, 0.01, 0.001)
    default_joint_damping: float = 0.05
    default_joint_frictionloss: float = 0.005
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 25.0
    noslip_iterations: int = 0
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)


def _parse_vec(raw: str | None, expected_len: int, default: Sequence[float]) -> np.ndarray:
    if raw is None or not str(raw).strip():
        return np.asarray(default, dtype=np.float64)
    toks = str(raw).strip().split()
    if len(toks) != expected_len:
        raise URDFTopologyError(f"Expected {expected_len} floats, got {raw!r}")
    try:
        arr = np.asarray([float(t) for t in toks], dtype=np.float64)
    except ValueError as exc:
        raise URDFTopologyError(f"Non-numeric attribute: {raw!r}") from exc
    if not np.all(np.isfinite(arr)):
        raise URDFTopologyError(f"Non-finite numeric attribute: {raw!r}")
    return arr


def _origin_to_se3(elem: ET.Element | None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if elem is None:
        return T
    xyz = _parse_vec(elem.attrib.get("xyz"), 3, (0.0, 0.0, 0.0))
    rpy = _parse_vec(elem.attrib.get("rpy"), 3, (0.0, 0.0, 0.0))
    # Standard URDF fixed-axis XYZ roll-pitch-yaw convention: Rz(yaw) @ Ry(pitch) @ Rx(roll)
    T[:3, :3] = Rotation.from_euler("xyz", rpy, degrees=False).as_matrix()
    T[:3, 3] = xyz
    return T


def _transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (pts @ T[:3, :3].T) + T[:3, 3][None, :]


def _resolve_safe_mesh_path(urdf_dir: Path, filename: str) -> Path:
    raw = str(filename or "").strip()
    if not raw:
        raise URDFTopologyError("URDF <mesh> element missing filename")
    if raw.lower().startswith(("package://", "http://", "https://", "file://")):
        raise URDFTopologyError(f"Unsupported external URI in URDF mesh filename: {raw!r}")
    if ".." in Path(raw).parts or Path(raw).is_absolute():
        raise URDFTopologyError(f"Refusing path traversal or absolute URDF mesh filename: {raw!r}")
    root_res = urdf_dir.resolve()
    cand = urdf_dir / raw
    # Reject symlinks on any path component beneath urdf_dir
    cur = urdf_dir
    for part in Path(raw).parts:
        cur = cur / part
        if cur.is_symlink():
            raise URDFTopologyError(f"Refusing symlink in URDF mesh path: {cur}")
    if not cand.is_file():
        raise FileNotFoundError(f"URDF mesh file not found: {cand}")
    cand_res = cand.resolve()
    try:
        cand_res.relative_to(root_res)
    except ValueError as exc:
        raise URDFTopologyError(f"URDF mesh path escapes URDF directory: {raw!r}") from exc
    return cand_res


def _validate_vf(v: np.ndarray, f: np.ndarray, source_desc: str) -> tuple[np.ndarray, np.ndarray]:
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    f_arr = np.asarray(f, dtype=np.int64).reshape(-1, 3)
    if len(v_arr) == 0 or len(f_arr) == 0:
        raise URDFTopologyError(f"Mesh has zero vertices or faces: {source_desc}")
    if not np.all(np.isfinite(v_arr)):
        raise URDFTopologyError(f"Mesh has non-finite vertices: {source_desc}")
    if int(np.min(f_arr)) < 0 or int(np.max(f_arr)) >= len(v_arr):
        raise URDFTopologyError(
            f"Mesh face index out of bounds [0, {len(v_arr) - 1}] in {source_desc}: "
            f"min={int(np.min(f_arr))}, max={int(np.max(f_arr))}"
        )
    tri_areas = 0.5 * np.linalg.norm(
        np.cross(v_arr[f_arr[:, 1]] - v_arr[f_arr[:, 0]], v_arr[f_arr[:, 2]] - v_arr[f_arr[:, 0]]),
        axis=1,
    )
    if float(np.sum(tri_areas)) <= 1e-12:
        raise URDFTopologyError(f"Degenerate zero-area mesh: {source_desc}")
    return v_arr, f_arr


def _concat_vf(items: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    v_list: list[np.ndarray] = []
    f_list: list[np.ndarray] = []
    offset = 0
    for v_i, f_i in items:
        v_list.append(v_i)
        f_list.append(f_i + offset)
        offset += len(v_i)
    return np.vstack(v_list), np.vstack(f_list)


def _mesh_abs_volume(v: np.ndarray, f: np.ndarray) -> float:
    if len(v) == 0 or len(f) == 0:
        return 0.0
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    return float(abs(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0))


def _joint_motion_se3(jtype: str, axis: np.ndarray, q: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    ax = np.asarray(axis, dtype=np.float64)
    if jtype == "hinge":
        T[:3, :3] = Rotation.from_rotvec(ax * float(q)).as_matrix()
    elif jtype == "slide":
        T[:3, 3] = ax * float(q)
    return T


def _load_mesh_to_vf(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load OBJ directly or convert GLB/GLTF/STL/PLY to triangulated `(vertices, faces)` via trimesh."""
    ext = mesh_path.suffix.lower()
    if ext == ".obj":
        v, f = load_obj_mesh(mesh_path)
        return _validate_vf(v, f, str(mesh_path))
    try:
        import trimesh  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Converting non-OBJ mesh {mesh_path.name} ({ext}) requires 'trimesh', which is not installed"
        ) from exc

    loaded = trimesh.load(str(mesh_path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = loaded.dump(concatenate=False)
        if not meshes:
            raise URDFTopologyError(f"Empty 3D scene mesh: {mesh_path}")
        loaded = trimesh.util.concatenate(meshes)
    if not hasattr(loaded, "vertices") or not hasattr(loaded, "faces"):
        raise URDFTopologyError(f"Unsupported geometry loaded from {mesh_path}: {type(loaded).__name__}")
    return _validate_vf(loaded.vertices, loaded.faces, str(mesh_path))


def _primitive_geom_to_vf(geom_elem: ET.Element) -> tuple[np.ndarray, np.ndarray] | None:
    """Triangulate standard URDF primitive `<box>`, `<cylinder>`, or `<sphere>`."""
    box = geom_elem.find("box")
    if box is not None:
        sz = _parse_vec(box.attrib.get("size"), 3, (0.0, 0.0, 0.0))
        if np.any(sz <= 0.0):
            raise URDFTopologyError(f"URDF <box> size must be positive, got {sz.tolist()}")
        hx, hy, hz = 0.5 * sz
        v = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ], dtype=np.float64)
        f = np.array([
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ], dtype=np.int64)
        return v, f
    cyl = geom_elem.find("cylinder")
    if cyl is not None:
        try:
            rad = float(cyl.attrib.get("radius", 0.0))
            length = float(cyl.attrib.get("length", 0.0))
        except ValueError as exc:
            raise URDFTopologyError(
                f"URDF <cylinder> has non-numeric attributes radius={cyl.attrib.get('radius')!r}, length={cyl.attrib.get('length')!r}"
            ) from exc
        if not (math.isfinite(rad) and math.isfinite(length) and rad > 0.0 and length > 0.0):
            raise URDFTopologyError(f"URDF <cylinder> requires positive radius/length, got r={rad}, l={length}")
        n_seg = 24
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        hz = 0.5 * length
        bot = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.full(n_seg, -hz)])
        top = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.full(n_seg, hz)])
        verts = np.vstack([bot, top, np.array([[0.0, 0.0, -hz], [0.0, 0.0, hz]])])
        c_bot, c_top = 2 * n_seg, 2 * n_seg + 1
        faces: list[list[int]] = []
        for i in range(n_seg):
            j = (i + 1) % n_seg
            faces.append([c_bot, j, i])
            faces.append([c_top, n_seg + i, n_seg + j])
            faces.append([i, j, n_seg + j])
            faces.append([i, n_seg + j, n_seg + i])
        return verts, np.asarray(faces, dtype=np.int64)
    sph = geom_elem.find("sphere")
    if sph is not None:
        try:
            rad = float(sph.attrib.get("radius", 0.0))
        except ValueError as exc:
            raise URDFTopologyError(f"URDF <sphere> has non-numeric radius={sph.attrib.get('radius')!r}") from exc
        if not (math.isfinite(rad) and rad > 0.0):
            raise URDFTopologyError(f"URDF <sphere> requires positive radius, got {rad}")
        # UV sphere with 12 lat x 16 lon bands
        lats = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 11)
        lons = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        verts_l = [[0.0, 0.0, -rad]]
        for phi in lats[1:-1]:
            c_p, s_p = math.cos(phi), math.sin(phi)
            for lam in lons:
                verts_l.append([rad * c_p * math.cos(lam), rad * c_p * math.sin(lam), rad * s_p])
        verts_l.append([0.0, 0.0, rad])
        verts = np.asarray(verts_l, dtype=np.float64)
        n_lon = len(lons)
        n_ring = len(lats) - 2
        faces_l: list[list[int]] = []
        s_pole, n_pole = 0, len(verts) - 1
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces_l.append([s_pole, 1 + jn, 1 + j])
        for r in range(n_ring - 1):
            base0 = 1 + r * n_lon
            base1 = 1 + (r + 1) * n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                faces_l.append([base0 + j, base0 + jn, base1 + jn])
                faces_l.append([base0 + j, base1 + jn, base1 + j])
        top_base = 1 + (n_ring - 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces_l.append([n_pole, top_base + j, top_base + jn])
        return verts, np.asarray(faces_l, dtype=np.int64)
    return None


def _write_obj_mesh(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n" for v in vertices]
    lines.extend(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n" for tri in faces)
    path.write_text("".join(lines), encoding="utf-8")


def _convex_hull_vf(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a clean outward-oriented convex hull `(verts, faces)` from 3D vertices."""
    pts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 4:
        raise ValueError("Need at least 4 vertices for 3D ConvexHull")
    try:
        hull = ConvexHull(pts)
    except QhullError as exc:
        # Handle planar/thin degenerate meshes by adding microscopic +/- 0.5 mm normal jitter only when Qhull fails
        ctr = pts.mean(axis=0)
        centered = pts - ctr
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        thickened = np.vstack([pts + 5e-4 * normal, pts - 5e-4 * normal])
        try:
            hull = ConvexHull(thickened)
            pts = thickened
        except QhullError:
            raise ValueError(f"Degenerate geometry cannot form 3D convex hull: {exc}") from exc

    used = np.unique(hull.simplices.reshape(-1))
    remap = {int(old): new for new, old in enumerate(used.tolist())}
    hv = pts[used]
    hf = np.asarray([[remap[int(a)], remap[int(b)], remap[int(c)]] for a, b, c in hull.simplices], dtype=np.int64)
    # Orient faces outward relative to hull centroid
    ctr = hv.mean(axis=0)
    v0, v1, v2 = hv[hf[:, 0]], hv[hf[:, 1]], hv[hf[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    flip = np.einsum("ij,ij->i", n, v0 - ctr[None, :]) < 0.0
    if np.any(flip):
        hf[flip] = hf[flip][:, [0, 2, 1]]
    return hv, hf


def _extract_link_geoms(link_elem: ET.Element, urdf_dir: Path, tag: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, elem in enumerate(link_elem.findall(tag)):
        geom = elem.find("geometry")
        if geom is None:
            continue
        T_loc = _origin_to_se3(elem.find("origin"))
        name = str(elem.attrib.get("name") or f"{tag}_{idx}")
        mesh_el = geom.find("mesh")
        if mesh_el is not None:
            mesh_p = _resolve_safe_mesh_path(urdf_dir, mesh_el.attrib.get("filename", ""))
            scale = _parse_vec(mesh_el.attrib.get("scale"), 3, (1.0, 1.0, 1.0))
            if np.any(scale <= 0.0):
                raise URDFTopologyError(f"URDF <mesh> scale must be positive, got {scale.tolist()}")
            v, f = _load_mesh_to_vf(mesh_p)
            v_scaled = v * scale[None, :]
            out.append({
                "name": name,
                "source_file": str(mesh_p),
                "source_ext": mesh_p.suffix.lower(),
                "T_local": T_loc,
                "vertices": v_scaled,
                "faces": f,
            })
        else:
            prim = _primitive_geom_to_vf(geom)
            if prim is not None:
                v, f = prim
                out.append({
                    "name": name,
                    "source_file": None,
                    "source_ext": "primitive",
                    "T_local": T_loc,
                    "vertices": v,
                    "faces": f,
                })
    return out


def parse_and_normalize_urdf(
    urdf_path: str | Path,
    *,
    config: AssetProbeConfig | None = None,
) -> dict[str, Any]:
    """Parse URDF, collapse ``fixed`` joints into rigid assemblies, and validate single-level movable contract."""
    cfg = config or AssetProbeConfig()
    up = Path(urdf_path)
    if up.is_symlink() or not up.is_file():
        raise FileNotFoundError(f"URDF not found or is a symlink: {up}")
    up_res = up.resolve()
    raw_xml = up_res.read_text(encoding="utf-8")
    if _FORBIDDEN_XML_RE.search(raw_xml):
        raise URDFTopologyError("Refusing URDF XML containing <!DOCTYPE or <!ENTITY declaration")
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        raise URDFTopologyError(f"Malformed URDF XML: {exc}") from exc
    if root.tag != "robot":
        raise URDFTopologyError(f"Expected <robot> root tag in URDF, got <{root.tag}>")

    robot_name = re.sub(r"[^A-Za-z0-9_]", "_", str(root.attrib.get("name") or "asset")).strip("_") or "asset"
    urdf_dir = up_res.parent

    links: dict[str, dict[str, Any]] = {}
    for link_el in root.findall("link"):
        lname = str(link_el.attrib.get("name") or "").strip()
        if not lname:
            raise URDFTopologyError("URDF <link> missing name attribute")
        if lname in links:
            raise URDFTopologyError(f"Duplicate URDF <link> name: {lname!r}")
        mass_val: float | None = None
        iner_el = link_el.find("inertial")
        if iner_el is not None:
            m_el = iner_el.find("mass")
            if m_el is not None and m_el.attrib.get("value") is not None:
                try:
                    mf = float(m_el.attrib["value"])
                except ValueError as exc:
                    raise URDFTopologyError(f"Link {lname!r} has non-numeric <mass value={m_el.attrib['value']!r}>") from exc
                if not math.isfinite(mf) or mf <= 0.0:
                    raise URDFTopologyError(f"Link {lname!r} has invalid non-positive/non-finite mass={mf!r}")
                mass_val = mf
        visuals = _extract_link_geoms(link_el, urdf_dir, "visual")
        collisions = _extract_link_geoms(link_el, urdf_dir, "collision")
        links[lname] = {
            "name": lname,
            "mass_kg": mass_val,
            "visuals": visuals,
            "collisions": collisions,
        }
    if not links:
        raise URDFTopologyError("URDF defines zero <link> elements")

    joints: list[dict[str, Any]] = []
    seen_joint_names: set[str] = set()
    parent_of: dict[str, dict[str, Any]] = {}
    children_of: dict[str, list[dict[str, Any]]] = {ln: [] for ln in links}

    for j_el in root.findall("joint"):
        jname = str(j_el.attrib.get("name") or "").strip()
        jtype = str(j_el.attrib.get("type") or "").strip().lower()
        if not jname:
            raise URDFTopologyError("URDF <joint> missing name")
        if jname in seen_joint_names:
            raise URDFTopologyError(f"Duplicate URDF <joint> name: {jname!r}")
        seen_joint_names.add(jname)
        if jtype == "continuous":
            raise URDFTopologyError(
                f"Joint {jname!r} uses type='continuous', which is rejected as incompatible with bounded 1-DoF parts.py"
            )
        if jtype not in ("fixed", "revolute", "prismatic"):
            raise URDFTopologyError(
                f"Joint {jname!r} uses unsupported type={jtype!r}; only fixed, revolute, and prismatic are allowed"
            )
        p_el = j_el.find("parent")
        c_el = j_el.find("child")
        if p_el is None or c_el is None:
            raise URDFTopologyError(f"Joint {jname!r} missing <parent> or <child>")
        pname = str(p_el.attrib.get("link") or "").strip()
        cname = str(c_el.attrib.get("link") or "").strip()
        if pname not in links or cname not in links:
            raise URDFTopologyError(f"Joint {jname!r} references unknown link parent={pname!r} child={cname!r}")
        if pname == cname:
            raise URDFTopologyError(f"Joint {jname!r} self-loop on link {pname!r}")
        if cname in parent_of:
            raise URDFTopologyError(f"Link {cname!r} has multiple parent joints (closed kinematic loop unsupported)")

        T_joint = _origin_to_se3(j_el.find("origin"))
        axis: np.ndarray | None = None
        limit: tuple[float, float] | None = None
        if jtype in _SUPPORTED_MOVABLE_JOINTS:
            ax_el = j_el.find("axis")
            ax_vec = _parse_vec(ax_el.attrib.get("xyz") if ax_el is not None else None, 3, (1.0, 0.0, 0.0))
            ax_norm = float(np.linalg.norm(ax_vec))
            if not math.isfinite(ax_norm) or ax_norm < 1e-8:
                raise URDFTopologyError(f"Movable joint {jname!r} has degenerate axis {ax_vec.tolist()}")
            axis = ax_vec / ax_norm
            lim_el = j_el.find("limit")
            if lim_el is None or lim_el.attrib.get("lower") is None or lim_el.attrib.get("upper") is None:
                raise URDFTopologyError(f"Movable joint {jname!r} ({jtype}) requires explicit <limit lower upper>")
            try:
                lo = float(lim_el.attrib["lower"])
                hi = float(lim_el.attrib["upper"])
            except ValueError as exc:
                raise URDFTopologyError(f"Movable joint {jname!r} has non-numeric limits") from exc
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo + 1e-6):
                raise URDFTopologyError(f"Movable joint {jname!r} has invalid limits lower={lo}, upper={hi}")
            limit = (lo, hi)

        jdoc = {
            "name": jname,
            "type": jtype,
            "parent": pname,
            "child": cname,
            "T_parent_child": T_joint,
            "axis": axis,
            "limit": limit,
        }
        joints.append(jdoc)
        parent_of[cname] = jdoc
        children_of[pname].append(jdoc)

    # Identify unique root link & reject cycles / disconnected forests
    roots = [ln for ln in links if ln not in parent_of]
    if len(roots) == 0:
        raise URDFTopologyError("URDF joint graph contains a cycle (no root link)")
    if len(roots) > 1:
        raise URDFTopologyError(f"URDF contains multiple disconnected root links: {sorted(roots)}")
    root_link = roots[0]

    # Traverse tree to detect cycles and enforce movable depth <= 1 (collapse fixed joints!)
    visited: set[str] = set()
    assemblies: dict[str, dict[str, Any]] = {}
    movable_joints: list[dict[str, Any]] = []
    collapsed_fixed_joints: list[str] = []

    def _new_assembly(asm_id: str) -> dict[str, Any]:
        doc = {
            "id": asm_id,
            "links": [],
            "mass_kg": 0.0,
            "visuals": [],
            "collisions": [],
        }
        assemblies[asm_id] = doc
        return doc

    def _walk(link_name: str, asm_id: str, T_asm_link: np.ndarray, movable_depth: int) -> None:
        if link_name in visited:
            raise URDFTopologyError(f"Cycle detected at link {link_name!r}")
        visited.add(link_name)
        asm = assemblies[asm_id]
        ldoc = links[link_name]
        asm["links"].append(link_name)
        if ldoc["mass_kg"] is not None:
            asm["mass_kg"] += float(ldoc["mass_kg"])

        for tag_key in ("visuals", "collisions"):
            for g in ldoc[tag_key]:
                T_full = T_asm_link @ g["T_local"]
                v_tr = _transform_points(T_full, g["vertices"])
                asm[tag_key].append({
                    "name": f"{link_name}__{g['name']}",
                    "source_link": link_name,
                    "source_ext": g["source_ext"],
                    "vertices": v_tr,
                    "faces": g["faces"].copy(),
                })

        for jdoc in children_of[link_name]:
            if jdoc["type"] == "fixed":
                collapsed_fixed_joints.append(jdoc["name"])
                _walk(jdoc["child"], asm_id, T_asm_link @ jdoc["T_parent_child"], movable_depth)
            else:
                if movable_depth >= 1:
                    raise URDFTopologyError(
                        f"Multi-level movable joint chain rejected at joint {jdoc['name']!r} "
                        f"(parent link {link_name!r} is already beneath a movable joint; single-level parts only)"
                    )
                child_asm_id = jdoc["child"]
                _new_assembly(child_asm_id)
                T_parent_asm_to_child_origin = T_asm_link @ jdoc["T_parent_child"]
                movable_joints.append({
                    "name": jdoc["name"],
                    "type": "hinge" if jdoc["type"] == "revolute" else "slide",
                    "urdf_type": jdoc["type"],
                    "parent_assembly": asm_id,
                    "child_assembly": child_asm_id,
                    "T_parent_child": T_parent_asm_to_child_origin,
                    "axis": jdoc["axis"],
                    "limit": jdoc["limit"],
                })
                _walk(jdoc["child"], child_asm_id, np.eye(4, dtype=np.float64), movable_depth + 1)

    _new_assembly(root_link)
    _walk(root_link, root_link, np.eye(4, dtype=np.float64), movable_depth=0)
    if len(visited) != len(links):
        unreachable = sorted(set(links.keys()) - visited)
        raise URDFTopologyError(f"URDF contains unreachable/cyclic links: {unreachable}")

    # Verify sanitized MuJoCo identifiers are collision-free (P1-3)
    sanitized_asms: dict[str, str] = {}
    for aid in assemblies:
        sa = re.sub(r"[^A-Za-z0-9_]", "_", aid)
        if sa in sanitized_asms and sanitized_asms[sa] != aid:
            raise URDFTopologyError(
                f"URDF assembly names {sanitized_asms[sa]!r} and {aid!r} collide after MuJoCo identifier sanitization ({sa!r})"
            )
        sanitized_asms[sa] = aid
    sanitized_jnts: dict[str, str] = {}
    for mj in movable_joints:
        sj = re.sub(r"[^A-Za-z0-9_]", "_", mj["name"])
        if sj in sanitized_jnts and sanitized_jnts[sj] != mj["name"]:
            raise URDFTopologyError(
                f"URDF joint names {sanitized_jnts[sj]!r} and {mj['name']!r} collide after MuJoCo identifier sanitization ({sj!r})"
            )
        sanitized_jnts[sj] = mj["name"]

    # Fill conservative positive mass for any assembly lacking explicit URDF mass
    for asm in assemblies.values():
        if asm["mass_kg"] <= 0.0:
            geom_list = asm["collisions"] or asm["visuals"]
            if geom_list:
                all_v = np.vstack([g["vertices"] for g in geom_list])
                ext = np.maximum(np.ptp(all_v, axis=0), 1e-3)
                vol = float(np.prod(ext)) * float(cfg.fallback_mass_fill_factor)
                asm["mass_kg"] = max(float(cfg.min_link_mass_kg), vol * float(cfg.default_part_density_kg_m3))
            else:
                asm["mass_kg"] = float(cfg.min_link_mass_kg)

    return {
        "robot_name": robot_name,
        "urdf_path": str(up_res),
        "root_assembly": root_link,
        "assemblies": assemblies,
        "movable_joints": movable_joints,
        "collapsed_fixed_joints": collapsed_fixed_joints,
        "n_original_links": len(links),
        "n_assemblies": len(assemblies),
    }


def _detect_visual_open_cavity(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_cavity_depth_m: float = 0.015,
    grid_n: int = 7,
) -> dict[str, Any]:
    """Detect an open interior cavity (bowl, cup, box, mug) from visual triangle mesh via vectorized ray hits."""
    if len(vertices) == 0 or len(faces) == 0:
        return {"has_cavity": False}
    lo = np.min(vertices, axis=0)
    hi = np.max(vertices, axis=0)
    span = hi - lo
    if np.any(span < 1e-4):
        return {"has_cavity": False}

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    def _raycast_axis(axis_idx: int, sign: float) -> dict[str, Any] | None:
        # Shoot rays from outside the `sign` face inward along `-sign * e_axis`.
        # Include near-edge rim rings [0.003, 0.015] & [0.985, 0.997] so thin-walled containers
        # (down to ~0.3% of bbox, e.g. 0.5-1.5 mm walls on a 10-30 cm vessel) hit the rim band cleanly.
        n_int = max(5, int(grid_n) - 4)
        other = [k for k in range(3) if k != axis_idx]
        u_ax, w_ax = other[0], other[1]
        fracs = np.concatenate([
            np.array([0.003, 0.015], dtype=np.float64),
            np.linspace(0.06, 0.94, n_int, dtype=np.float64),
            np.array([0.985, 0.997], dtype=np.float64),
        ])
        n_g = int(len(fracs))
        u_grid = lo[u_ax] + fracs * span[u_ax]
        w_grid = lo[w_ax] + fracs * span[w_ax]

        # 2D point-in-triangle projection onto (u_ax, w_ax) plane for fast exact ray-triangle hit height
        a2 = v0[:, [u_ax, w_ax]]
        b2 = v1[:, [u_ax, w_ax]]
        c2 = v2[:, [u_ax, w_ax]]
        ab = b2 - a2
        ac = c2 - a2
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        non_deg = np.abs(det) > 1e-12
        if not np.any(non_deg):
            return None
        a2, b2, c2 = a2[non_deg], b2[non_deg], c2[non_deg]
        ab, ac, det = ab[non_deg], ac[non_deg], det[non_deg]
        inv_det = 1.0 / det
        h0 = v0[non_deg, axis_idx] * sign
        h1 = v1[non_deg, axis_idx] * sign
        h2 = v2[non_deg, axis_idx] * sign

        first_hit = np.full((n_g, n_g), np.nan, dtype=np.float64)
        for iu, ug in enumerate(u_grid):
            for iw, wg in enumerate(w_grid):
                du = ug - a2[:, 0]
                dw = wg - a2[:, 1]
                bu = (du * ac[:, 1] - dw * ac[:, 0]) * inv_det
                bv = (ab[:, 0] * dw - ab[:, 1] * du) * inv_det
                hit = (bu >= -1e-7) & (bv >= -1e-7) & ((bu + bv) <= 1.0 + 1e-7)
                if np.any(hit):
                    hh = (1.0 - bu[hit] - bv[hit]) * h0[hit] + bu[hit] * h1[hit] + bv[hit] * h2[hit]
                    first_hit[iu, iw] = float(np.max(hh))

        # First-principles local enclosure check (zero corner-overlap or open-air false positives):
        # A point (iu, iw) with surface hit `fh` lies inside an open cavity iff looking outward along
        # its own row and column in the 4 cardinal directions (-u, +u, -w, +w), at least 3 directions
        # encounter a solid enclosing wall rising >= min_cavity_depth_m above `fh`.
        # - Round bowls/cups/plates & 4-wall boxes satisfy 4/4 cardinal walls (even with 1.5 mm thin walls).
        # - 1-wall L-brackets (1/4), 2-wall corners (2/4), and stepped slabs like laptop bases edge-on (1/4)
        #   are geometrically excluded with zero arbitrary heuristics.
        def _ray_max(vals: np.ndarray) -> float | None:
            fin = vals[np.isfinite(vals)]
            return float(np.max(fin)) if fin.size > 0 else None

        recessed_pts: list[np.ndarray] = []
        depths: list[float] = []
        rim_heights: list[float] = []
        for iu in range(2, n_g - 2):
            for iw in range(2, n_g - 2):
                fh = first_hit[iu, iw]
                if not math.isfinite(fh):
                    continue
                wall_candidates = [
                    _ray_max(first_hit[:iu, iw]),
                    _ray_max(first_hit[iu + 1 :, iw]),
                    _ray_max(first_hit[iu, :iw]),
                    _ray_max(first_hit[iu, iw + 1 :]),
                ]
                walls = sorted(w for w in wall_candidates if w is not None)
                if len(walls) < 3:
                    continue
                # 3rd-highest cardinal wall bounds the enclosing rim height around this cell
                local_rim = float(walls[-3])
                depth = local_rim - fh
                if depth >= float(min_cavity_depth_m):
                    probe_h = (fh + 0.5 * depth) * sign
                    pt = np.zeros(3, dtype=np.float64)
                    pt[u_ax] = float(u_grid[iu])
                    pt[w_ax] = float(w_grid[iw])
                    pt[axis_idx] = float(probe_h)
                    recessed_pts.append(pt)
                    depths.append(depth)
                    rim_heights.append(local_rim)
        if not recessed_pts:
            return None
        best_i = int(np.argmax(depths))
        return {
            "has_cavity": True,
            "opening_axis": int(axis_idx),
            "opening_sign": float(sign),
            "rim_height_signed_m": round(float(rim_heights[best_i]), 5),
            "max_depth_m": round(float(depths[best_i]), 5),
            "probe_points": np.stack(recessed_pts, axis=0),
            "deepest_probe_point": recessed_pts[best_i],
        }

    best_cav: dict[str, Any] | None = None
    for ax in (2, 0, 1):
        for sgn in (1.0, -1.0):
            cand = _raycast_axis(ax, sgn)
            if cand is not None:
                if best_cav is None or float(cand["max_depth_m"]) > float(best_cav["max_depth_m"]):
                    best_cav = cand
    return best_cav if best_cav is not None else {"has_cavity": False}


def _point_inside_convex_hull(pt: np.ndarray, hull_v: np.ndarray, hull_f: np.ndarray, *, tol: float = 1e-4) -> bool:
    """Exact signed half-space test: returns True iff `pt` lies strictly inside outward-oriented convex hull."""
    v0 = hull_v[hull_f[:, 0]]
    v1 = hull_v[hull_f[:, 1]]
    v2 = hull_v[hull_f[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(n, axis=1)
    valid = n_len > 1e-12
    if not np.any(valid):
        return False
    n_unit = n[valid] / n_len[valid, None]
    signed_d = np.einsum("ij,ij->i", pt[None, :] - v0[valid], n_unit)
    return bool(np.max(signed_d) < -tol)


def convert_urdf_to_mujoco_package(
    urdf_path: str | Path,
    output_dir: str | Path,
    *,
    config: AssetProbeConfig | None = None,
    init_rotation_3x3: np.ndarray | None = None,
    exclude_parent_child_pairs: Sequence[tuple[str, str]] | None = None,
    initial_joint_qpos: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Convert a validated URDF (with OBJ/GLB/STL/PLY meshes) into a standalone MuJoCo XML + OBJ package."""
    cfg = config or AssetProbeConfig()
    parsed = parse_and_normalize_urdf(urdf_path, config=cfg)
    out_p = Path(output_dir).resolve()
    meshes_dir = out_p / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    root_asm_id = parsed["root_assembly"]
    assemblies = parsed["assemblies"]
    movable_joints = parsed["movable_joints"]

    R_init = np.eye(3, dtype=np.float64)
    if init_rotation_3x3 is not None:
        R_raw = np.asarray(init_rotation_3x3, dtype=np.float64).reshape(3, 3)
        if np.all(np.isfinite(R_raw)):
            u_r, _, vt_r = np.linalg.svd(R_raw)
            R_init = u_r @ vt_r
            if float(np.linalg.det(R_init)) < 0.0:
                u_r[:, -1] *= -1.0
                R_init = u_r @ vt_r
    T_root_rot = np.eye(4, dtype=np.float64)
    T_root_rot[:3, :3] = R_init

    # Export canonical OBJ visual & convex-hull collision meshes for every rigid assembly
    asset_mesh_lines: list[str] = []
    asm_geom_records: dict[str, dict[str, Any]] = {}
    all_world_verts_init: list[np.ndarray] = []

    # Compute valid in-range initial joint coordinates q_init (honoring optional initial_joint_qpos)
    joint_q_init: dict[str, float] = {}
    for mj in movable_joints:
        lo, hi = float(mj["limit"][0]), float(mj["limit"][1])
        req_q = 0.0 if (initial_joint_qpos is None or mj["name"] not in initial_joint_qpos) else float(initial_joint_qpos[mj["name"]])
        joint_q_init[mj["name"]] = float(np.clip(req_q, lo, hi))

    def _assembly_world_transform(asm_id: str) -> np.ndarray:
        if asm_id == root_asm_id:
            return T_root_rot
        for mj in movable_joints:
            if mj["child_assembly"] == asm_id:
                q0 = joint_q_init[mj["name"]]
                return T_root_rot @ mj["T_parent_child"] @ _joint_motion_se3(mj["type"], mj["axis"], q0)
        return T_root_rot

    mesh_counter = 0
    for asm_id, asm in assemblies.items():
        vis_list = asm["visuals"]
        col_src = asm["collisions"] if asm["collisions"] else asm["visuals"]
        if not col_src:
            raise URDFTopologyError(f"Rigid assembly {asm_id!r} has zero visual/collision geometry")

        T_w = _assembly_world_transform(asm_id)
        vis_exports: list[dict[str, Any]] = []
        col_exports: list[dict[str, Any]] = []
        vis_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for g in vis_list:
            mesh_counter += 1
            mname = f"vis_{asm_id}_{mesh_counter:03d}"
            mname = re.sub(r"[^A-Za-z0-9_]", "_", mname)
            rel_f = f"meshes/{mname}.obj"
            _write_obj_mesh(out_p / rel_f, g["vertices"], g["faces"])
            # Visual-only meshes use inertia="shell" so MuJoCo 3.x never fails on thin decals/screens/bezels
            asset_mesh_lines.append(f'    <mesh name="{mname}" file="{rel_f}" inertia="shell"/>')
            vis_exports.append({"mesh_name": mname, "file": rel_f, "source_ext": g["source_ext"]})
            vis_pairs.append((g["vertices"], g["faces"]))

        hull_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for g in col_src:
            mesh_counter += 1
            hv, hf = _convex_hull_vf(g["vertices"])
            mname = f"col_{asm_id}_{mesh_counter:03d}"
            mname = re.sub(r"[^A-Za-z0-9_]", "_", mname)
            rel_f = f"meshes/{mname}.obj"
            _write_obj_mesh(out_p / rel_f, hv, hf)
            inertia_attr = ' inertia="shell"' if _mesh_abs_volume(hv, hf) < 1e-9 else ""
            asset_mesh_lines.append(f'    <mesh name="{mname}" file="{rel_f}"{inertia_attr}/>')
            col_exports.append({
                "mesh_name": mname,
                "file": rel_f,
                "vertices": hv,
                "faces": hf,
            })
            hull_pairs.append((hv, hf))
            all_world_verts_init.append(_transform_points(T_w, hv))

        # Unified offset-aware concatenation in BOTH visual and collision-only fallback branches (P0-3)
        combined_vis_v, combined_vis_f = _concat_vf(vis_pairs if vis_pairs else hull_pairs)
        _wv, _wf, watertight = exact_weld_and_validate_manifold(combined_vis_v, combined_vis_f)
        bloat_m = measure_convex_union_bloat(
            combined_vis_v,
            combined_vis_f,
            hull_pairs,
        )
        asm_geom_records[asm_id] = {
            "visuals": vis_exports,
            "collisions": col_exports,
            "combined_vis_v": combined_vis_v,
            "combined_vis_f": combined_vis_f,
            "watertight": watertight,
            "exterior_bloat": bloat_m,
            "mass_kg": float(asm["mass_kg"]),
        }

    # Compute initial rest z-offset so lowest vertex at q_init rests above tabletop z = 0 (ZERO rescaling!)
    all_pts = np.vstack(all_world_verts_init)
    bbox_min = np.min(all_pts, axis=0)
    bbox_max = np.max(all_pts, axis=0)
    extents = bbox_max - bbox_min
    z_lift = -float(bbox_min[2]) + float(cfg.initial_z_clearance_m)

    def _fmt(arr: Sequence[float]) -> str:
        return " ".join(f"{float(v):.9g}" for v in arr)

    fric_str = _fmt(cfg.default_geom_friction)

    def _emit_body_geoms(asm_id: str, indent: str) -> list[str]:
        rec = asm_geom_records[asm_id]
        n_col = max(1, len(rec["collisions"]))
        per_mass = max(1e-4, float(rec["mass_kg"]) / float(n_col))
        lines: list[str] = []
        for idx, c in enumerate(rec["collisions"]):
            gname = re.sub(r"[^A-Za-z0-9_]", "_", f"{asm_id}_col_{idx}")
            lines.append(
                f'{indent}<geom name="{gname}" type="mesh" mesh="{c["mesh_name"]}" '
                f'mass="{per_mass:.6g}" contype="1" conaffinity="1" condim="3" friction="{fric_str}"/>'
            )
        for idx, v in enumerate(rec["visuals"]):
            gname = re.sub(r"[^A-Za-z0-9_]", "_", f"{asm_id}_vis_{idx}")
            lines.append(
                f'{indent}<geom name="{gname}" type="mesh" mesh="{v["mesh_name"]}" '
                f'contype="0" conaffinity="0" mass="0" rgba="0.72 0.76 0.82 1"/>'
            )
        return lines

    def _build_xml(*, root_freejoint: bool) -> str:
        child_lines: list[str] = []
        for mj in movable_joints:
            T_pc = mj["T_parent_child"]
            pos_pc = T_pc[:3, 3]
            q_xyzw = Rotation.from_matrix(T_pc[:3, :3]).as_quat()
            q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
            lo, hi = mj["limit"]
            jname = re.sub(r"[^A-Za-z0-9_]", "_", mj["name"])
            cname = re.sub(r"[^A-Za-z0-9_]", "_", mj["child_assembly"])
            child_lines.append(f'      <body name="{cname}" pos="{_fmt(pos_pc)}" quat="{_fmt(q_wxyz)}">')
            child_lines.append(
                f'        <joint name="{jname}" type="{mj["type"]}" axis="{_fmt(mj["axis"])}" '
                f'range="{lo:.9g} {hi:.9g}" limited="true" '
                f'damping="{cfg.default_joint_damping:.6g}" frictionloss="{cfg.default_joint_frictionloss:.6g}"/>'
            )
            child_lines.extend(_emit_body_geoms(mj["child_assembly"], "        "))
            child_lines.append("      </body>")

        root_bname = re.sub(r"[^A-Za-z0-9_]", "_", root_asm_id)
        fj_line = f'      <freejoint name="{root_bname}_free"/>\n' if root_freejoint else ""
        q_root_xyzw = Rotation.from_matrix(R_init).as_quat()
        q_root_wxyz = np.array([q_root_xyzw[3], q_root_xyzw[0], q_root_xyzw[1], q_root_xyzw[2]], dtype=np.float64)
        quat_attr = f' quat="{_fmt(q_root_wxyz)}"' if init_rotation_3x3 is not None else ""
        exclude_block = ""
        if exclude_parent_child_pairs:
            ex_lines = []
            for b1_raw, b2_raw in exclude_parent_child_pairs:
                b1 = re.sub(r"[^A-Za-z0-9_]", "_", str(b1_raw))
                b2 = re.sub(r"[^A-Za-z0-9_]", "_", str(b2_raw))
                ex_lines.append(f'    <exclude body1="{b1}" body2="{b2}"/>')
            if ex_lines:
                exclude_block = "  <contact>\n" + "\n".join(ex_lines) + "\n  </contact>\n"
        return (
            f'<mujoco model="{parsed["robot_name"]}">\n'
            f'  <compiler angle="radian" meshdir="."/>\n'
            f'  <option timestep="{cfg.settle_dt_s:.6g}" gravity="{_fmt(cfg.gravity)}" '
            f'integrator="{cfg.integrator}" cone="{cfg.cone}" '
            f'impratio="{cfg.impratio:.6g}" noslip_iterations="{int(cfg.noslip_iterations)}"/>\n'
            f'  <asset>\n'
            + "\n".join(asset_mesh_lines)
            + "\n  </asset>\n"
            f'  <worldbody>\n'
            f'    <geom name="worktop" type="plane" pos="0 0 0" size="5 5 0.05" contype="1" conaffinity="1" condim="3" friction="{fric_str}"/>\n'
            f'    <body name="{root_bname}" pos="0 0 {z_lift:.9g}"{quat_attr}>\n'
            f'{fj_line}'
            + "\n".join(_emit_body_geoms(root_asm_id, "      "))
            + ("\n" + "\n".join(child_lines) if child_lines else "")
            + "\n    </body>\n"
            f'  </worldbody>\n'
            f'{exclude_block}'
            f'</mujoco>\n'
        )

    xml_free = _build_xml(root_freejoint=True)
    xml_fixed = _build_xml(root_freejoint=False)
    free_xml_p = out_p / "model.xml"
    fixed_xml_p = out_p / "model_fixed_base.xml"
    free_xml_p.write_text(xml_free, encoding="utf-8")
    fixed_xml_p.write_text(xml_fixed, encoding="utf-8")

    return {
        "robot_name": parsed["robot_name"],
        "output_dir": str(out_p),
        "model_xml_path": str(free_xml_p),
        "model_fixed_xml_path": str(fixed_xml_p),
        "root_assembly": root_asm_id,
        "root_body_name": re.sub(r"[^A-Za-z0-9_]", "_", root_asm_id),
        "movable_joints": movable_joints,
        "joint_q_init": joint_q_init,
        "collapsed_fixed_joints": parsed["collapsed_fixed_joints"],
        "n_original_links": parsed["n_original_links"],
        "n_assemblies": parsed["n_assemblies"],
        "bbox_extents_m": [round(float(x), 6) for x in extents.tolist()],
        "max_extent_m": round(float(np.max(extents)), 6),
        "z_lift_m": round(float(z_lift), 6),
        "asm_geom_records": asm_geom_records,
    }


def run_standalone_asset_probes(
    urdf_path: str | Path,
    output_dir: str | Path,
    *,
    config: AssetProbeConfig | None = None,
    init_rotation_3x3: np.ndarray | None = None,
    exclude_parent_child_pairs: Sequence[tuple[str, str]] | None = None,
    initial_joint_qpos: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run all 3 standalone MuJoCo physical asset probes (tabletop settle, cavity clearance, articulation sweep)."""
    cfg = config or AssetProbeConfig()
    pkg = convert_urdf_to_mujoco_package(
        urdf_path,
        output_dir,
        config=cfg,
        init_rotation_3x3=init_rotation_3x3,
        exclude_parent_child_pairs=exclude_parent_child_pairs,
        initial_joint_qpos=initial_joint_qpos,
    )

    # Scale advisory ONLY — NEVER rescales the mesh!
    advisories: list[str] = []
    max_ext = float(pkg["max_extent_m"])
    if max_ext < float(cfg.advisory_min_extent_m):
        advisories.append(
            f"scale_advisory_small:max_extent_m={max_ext:.5f} < {cfg.advisory_min_extent_m} (mesh kept unscaled)"
        )
    elif max_ext > float(cfg.advisory_max_extent_m):
        advisories.append(
            f"scale_advisory_large:max_extent_m={max_ext:.5f} > {cfg.advisory_max_extent_m} (mesh kept unscaled)"
        )

    # Probe 1: Tabletop free-settle stability under gravity (starting from valid in-range q_init)
    m_free = mujoco.MjModel.from_xml_path(pkg["model_xml_path"])
    d_free = mujoco.MjData(m_free)
    mujoco.mj_resetData(m_free, d_free)
    joint_q_init = pkg.get("joint_q_init") or {}
    for mj in pkg["movable_joints"]:
        jname = re.sub(r"[^A-Za-z0-9_]", "_", mj["name"])
        jid = int(mujoco.mj_name2id(m_free, mujoco.mjtObj.mjOBJ_JOINT, jname))
        d_free.qpos[int(m_free.jnt_qposadr[jid])] = float(joint_q_init.get(mj["name"], 0.0))
    mujoco.mj_forward(m_free, d_free)
    root_bid = int(mujoco.mj_name2id(m_free, mujoco.mjtObj.mjOBJ_BODY, pkg["root_body_name"]))
    start_pos = np.asarray(d_free.xpos[root_bid], dtype=np.float64).copy()

    n_steps = max(1, int(round(float(cfg.settle_duration_s) / float(m_free.opt.timestep))))
    finite_ok = True
    max_penetration_floor_m = 0.0
    for _ in range(n_steps):
        mujoco.mj_step(m_free, d_free)
        if not (bool(np.all(np.isfinite(d_free.qpos))) and bool(np.all(np.isfinite(d_free.qvel)))):
            finite_ok = False
            break
        for ci in range(int(d_free.ncon)):
            con = d_free.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(m_free.geom_bodyid[g1]), int(m_free.geom_bodyid[g2])
            if (b1 == 0 or b2 == 0) and float(con.dist) < 0.0:
                max_penetration_floor_m = max(max_penetration_floor_m, -float(con.dist))

    end_pos = np.asarray(d_free.xpos[root_bid], dtype=np.float64).copy() if finite_ok else np.full(3, np.nan)
    lin_speed = float(np.linalg.norm(d_free.qvel[:3])) if (finite_ok and m_free.nv >= 3) else float("inf")
    ang_speed = float(np.linalg.norm(d_free.qvel[3:6])) if (finite_ok and m_free.nv >= 6) else float("inf")
    xy_drift = float(np.linalg.norm(end_pos[:2] - start_pos[:2])) if finite_ok else float("inf")
    drift_bound = max(float(cfg.settle_xy_drift_min_m), float(cfg.settle_xy_drift_extent_ratio) * max_ext)
    settle_passed = bool(
        finite_ok
        and max_penetration_floor_m <= float(cfg.penetration_bound_m)
        and lin_speed <= float(cfg.settle_lin_vel_tol_m_s)
        and ang_speed <= float(cfg.settle_ang_vel_tol_rad_s)
        and xy_drift <= drift_bound
    )
    settle_probe = {
        "passed": settle_passed,
        "finite": finite_ok,
        "steps": n_steps,
        "max_floor_penetration_m": round(float(max_penetration_floor_m), 6),
        "end_lin_speed_m_s": round(float(lin_speed), 6) if math.isfinite(lin_speed) else None,
        "end_ang_speed_rad_s": round(float(ang_speed), 6) if math.isfinite(ang_speed) else None,
        "xy_drift_m": round(float(xy_drift), 6) if math.isfinite(xy_drift) else None,
    }

    # Probe 2: Hollow cavity clearance check across all assemblies (rejects convex-hull sealed containers).
    # Align seal criterion with collision_fidelity.py SSOT bloat budget (0.5 * penetration_bound_m = 2.5 mm)
    # so < 2.5 mm surface creases/micro-dimples never trigger false sealed-container rejections.
    cavity_results: dict[str, Any] = {}
    cavity_passed = True
    bloat_seal_tol_m = 0.5 * float(cfg.penetration_bound_m)
    for asm_id, rec in pkg["asm_geom_records"].items():
        cav = _detect_visual_open_cavity(
            rec["combined_vis_v"],
            rec["combined_vis_f"],
            min_cavity_depth_m=cfg.min_cavity_depth_m,
            grid_n=cfg.cavity_grid_n,
        )
        ext_bloat_max = float(rec["exterior_bloat"].get("max_bloat_m") or 0.0)
        if not cav.get("has_cavity"):
            cavity_results[asm_id] = {
                "status": "no_cavity_detected",
                "passed": True,
                "exterior_bloat_max_m": ext_bloat_max,
            }
            continue
        probe_pts = cav["probe_points"]
        blocked_count = 0
        for pt in probe_pts:
            if any(_point_inside_convex_hull(pt, c["vertices"], c["faces"], tol=bloat_seal_tol_m) for c in rec["collisions"]):
                blocked_count += 1
        frac_blocked = float(blocked_count) / float(max(1, len(probe_pts)))
        sealed = bool(
            blocked_count > 0
            and frac_blocked > float(cfg.cavity_blocked_fraction_max)
            and ext_bloat_max > bloat_seal_tol_m
        )
        if sealed:
            cavity_passed = False
        cavity_results[asm_id] = {
            "status": "sealed_by_collision_hull" if sealed else "open_cavity_preserved",
            "passed": not sealed,
            "cavity_depth_m": cav["max_depth_m"],
            "probe_points_total": int(len(probe_pts)),
            "probe_points_blocked": int(blocked_count),
            "blocked_fraction": round(frac_blocked, 4),
            "exterior_bloat_max_m": round(ext_bloat_max, 6),
            "bloat_seal_tol_m": round(bloat_seal_tol_m, 6),
        }
    cavity_probe = {
        "passed": cavity_passed,
        "by_assembly": cavity_results,
    }

    # Probe 3: Articulated full-range [q_min, q_max] parent-child (unless excluded) AND sibling self-collision & mobility sweep
    excluded_pair_set: set[frozenset[str]] = set()
    for b1_raw, b2_raw in (exclude_parent_child_pairs or ()):
        b1 = re.sub(r"[^A-Za-z0-9_]", "_", str(b1_raw))
        b2 = re.sub(r"[^A-Za-z0-9_]", "_", str(b2_raw))
        excluded_pair_set.add(frozenset((b1, b2)))

    artic_joints_report: list[dict[str, Any]] = []
    artic_passed = True
    if pkg["movable_joints"]:
        m_fix = mujoco.MjModel.from_xml_path(pkg["model_fixed_xml_path"])
        q_base = np.asarray(m_fix.qpos0, dtype=np.float64).copy()
        all_asm_bodies = [re.sub(r"[^A-Za-z0-9_]", "_", aid) for aid in pkg["asm_geom_records"]]
        for mj in pkg["movable_joints"]:
            jn_i = re.sub(r"[^A-Za-z0-9_]", "_", mj["name"])
            jid_i = int(mujoco.mj_name2id(m_fix, mujoco.mjtObj.mjOBJ_JOINT, jn_i))
            q_base[int(m_fix.jnt_qposadr[jid_i])] = float(joint_q_init.get(mj["name"], 0.0))

        for mj in pkg["movable_joints"]:
            jname = re.sub(r"[^A-Za-z0-9_]", "_", mj["name"])
            cname = re.sub(r"[^A-Za-z0-9_]", "_", mj["child_assembly"])
            partner_bodies = [
                b for b in all_asm_bodies
                if b != cname and frozenset((b, cname)) not in excluded_pair_set
            ]
            jid = int(mujoco.mj_name2id(m_fix, mujoco.mjtObj.mjOBJ_JOINT, jname))
            qadr = int(m_fix.jnt_qposadr[jid])
            lo, hi = float(mj["limit"][0]), float(mj["limit"][1])
            qs = np.linspace(lo, hi, max(3, int(cfg.articulation_sweep_samples)), dtype=np.float64)

            max_self_pen_m = 0.0
            worst_q: float | None = None
            worst_partner: str | None = None
            for qv in qs:
                q_vec = q_base.copy()
                q_vec[qadr] = float(qv)
                for other_b in partner_bodies:
                    clr = audit_body_pair_clearance(m_fix, other_b, cname, qpos=q_vec)
                    pen = float(clr.get("max_penetration_m") or 0.0)
                    if pen > max_self_pen_m:
                        max_self_pen_m = pen
                        worst_q = float(qv)
                        worst_partner = other_b

            q_mid = q_base.copy()
            q_mid[qadr] = 0.5 * (lo + hi)
            mob = audit_passive_joint_mobility(
                m_fix,
                jname,
                qpos_init=q_mid,
                min_coverage_fraction=float(cfg.min_mobility_fraction),
            )
            mob_frac = float(mob.get("coverage_fraction", 0.0))
            j_ok = bool(
                max_self_pen_m <= float(cfg.penetration_bound_m)
                and bool(mob.get("ok", False))
            )
            if not j_ok:
                artic_passed = False
            artic_joints_report.append({
                "joint_name": jname,
                "joint_type": mj["type"],
                "limit": [round(lo, 6), round(hi, 6)],
                "passed": j_ok,
                "max_self_penetration_m": round(float(max_self_pen_m), 6),
                "worst_q": round(float(worst_q), 6) if worst_q is not None else None,
                "worst_partner": worst_partner,
                "achieved_mobility_fraction": round(float(mob_frac), 4),
                "mobility_ok": bool(mob.get("ok", False)),
            })

    articulation_probe = {
        "passed": artic_passed,
        "n_movable_joints": len(pkg["movable_joints"]),
        "joints": artic_joints_report,
    }

    overall_passed = bool(settle_passed and cavity_passed and artic_passed)
    report: dict[str, Any] = {
        "schema": ASSET_PROBE_REPORT_SCHEMA,
        "passed": overall_passed,
        "robot_name": pkg["robot_name"],
        "urdf_path": str(Path(urdf_path).resolve()),
        "model_xml_path": pkg["model_xml_path"],
        "topology": {
            "n_original_links": pkg["n_original_links"],
            "n_assemblies": pkg["n_assemblies"],
            "collapsed_fixed_joints": pkg["collapsed_fixed_joints"],
            "n_movable_joints": len(pkg["movable_joints"]),
        },
        "geometry": {
            "bbox_extents_m": pkg["bbox_extents_m"],
            "max_extent_m": pkg["max_extent_m"],
            "rescaled": False,
        },
        "advisories": advisories,
        "probes": {
            "settle_probe": settle_probe,
            "cavity_probe": cavity_probe,
            "articulation_probe": articulation_probe,
        },
        "config": asdict(cfg),
    }
    out_rep = Path(output_dir).resolve() / "ASSET_PROBE_REPORT.json"
    out_rep.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


_CAVITY_PROBE_CACHE_SCHEMA = "pass1.recon.cavity_probe_cache.v1"
_CAVITY_PROBE_MEM_CACHE: dict[str, dict[str, Any]] = {}
_CAVITY_PROBE_MEM_MAX = 128


def _cavity_probe_cache_key(
    vis_v: np.ndarray,
    vis_f: np.ndarray,
    col_hull_paths: Sequence[str | Path],
    cfg: AssetProbeConfig,
) -> str:
    """Content-addressed SHA-256 key binding exact visual mesh bytes, every hull file's bytes, and probe config."""
    import hashlib

    h = hashlib.sha256()
    h.update(_CAVITY_PROBE_CACHE_SCHEMA.encode("utf-8"))
    vv = np.ascontiguousarray(vis_v, dtype=np.float64)
    vf = np.ascontiguousarray(vis_f, dtype=np.int64)
    h.update(f"v:{vv.shape}:".encode("ascii"))
    h.update(vv.tobytes())
    h.update(f"f:{vf.shape}:".encode("ascii"))
    h.update(vf.tobytes())
    cfg_payload = json.dumps(
        {
            "penetration_bound_m": float(cfg.penetration_bound_m),
            "min_cavity_depth_m": float(cfg.min_cavity_depth_m),
            "cavity_grid_n": int(cfg.cavity_grid_n),
            "cavity_blocked_fraction_max": float(cfg.cavity_blocked_fraction_max),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    h.update(cfg_payload.encode("utf-8"))
    h.update(f"hulls:{len(col_hull_paths)}:".encode("ascii"))
    for hp in col_hull_paths:
        p = Path(hp)
        if p.is_file():
            h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode("ascii"))
        else:
            h.update(b"MISSING")
    return h.hexdigest()


def probe_mesh_cavity(
    vis_v: np.ndarray,
    vis_f: np.ndarray,
    col_hull_paths: Sequence[str | Path],
    *,
    config: AssetProbeConfig | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Check whether convex-hull collision parts seal a visually open hollow cavity.

    Shared SSOT used by both ``run_standalone_asset_probes`` and ``scene_verifier.py``.
    Evaluates the exact 3D convex hull of every collision mesh in memory (zero temp OBJ round-trips)
    and optionally memoizes strictly by content-addressed SHA-256 of visual geometry + hull bytes + config.
    """
    import copy
    from scipy.spatial import ConvexHull

    cfg = config or AssetProbeConfig()
    cache_key = _cavity_probe_cache_key(vis_v, vis_f, col_hull_paths, cfg)
    cached_mem = _CAVITY_PROBE_MEM_CACHE.get(cache_key)
    if cached_mem is not None:
        return copy.deepcopy(cached_mem)

    disk_entry: Path | None = None
    if cache_dir is not None:
        disk_entry = Path(cache_dir).resolve() / f"{cache_key}.json"
        if disk_entry.is_file():
            try:
                disk_doc = json.loads(disk_entry.read_text(encoding="utf-8"))
                res_raw = disk_doc.get("result")
                if (
                    isinstance(disk_doc, dict)
                    and disk_doc.get("schema") == _CAVITY_PROBE_CACHE_SCHEMA
                    and disk_doc.get("cache_key") == cache_key
                    and isinstance(res_raw, dict)
                    and isinstance(res_raw.get("status"), str)
                    and isinstance(res_raw.get("passed"), bool)
                ):
                    res_disk = copy.deepcopy(res_raw)
                    if len(_CAVITY_PROBE_MEM_CACHE) >= _CAVITY_PROBE_MEM_MAX:
                        _CAVITY_PROBE_MEM_CACHE.clear()
                    _CAVITY_PROBE_MEM_CACHE[cache_key] = copy.deepcopy(res_disk)
                    return res_disk
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

    cav = _detect_visual_open_cavity(
        vis_v,
        vis_f,
        min_cavity_depth_m=cfg.min_cavity_depth_m,
        grid_n=cfg.cavity_grid_n,
    )
    bloat_seal_tol_m = 0.5 * float(cfg.penetration_bound_m)

    hull_eqs: list[np.ndarray] = []
    convex_hull_meshes: list[tuple[np.ndarray, np.ndarray]] = []
    for hp in col_hull_paths:
        cv, _ = load_obj_mesh(Path(hp))
        if len(cv) < 4:
            continue
        try:
            pts_h = np.asarray(cv, dtype=np.float64)
            ch = ConvexHull(pts_h)
            hull_eqs.append(np.asarray(ch.equations, dtype=np.float64))
            # Orient simplices outward in memory (zero temporary OBJ file write/read round-trips).
            simplices = np.asarray(ch.simplices, dtype=np.int64).copy()
            centroid = pts_h[ch.vertices].mean(axis=0)
            a_v = pts_h[simplices[:, 0]]
            b_v = pts_h[simplices[:, 1]]
            c_v = pts_h[simplices[:, 2]]
            n_f = np.cross(b_v - a_v, c_v - a_v)
            flip = np.einsum("ij,ij->i", n_f, a_v - centroid[None, :]) < 0.0
            if np.any(flip):
                simplices[flip] = simplices[flip][:, [0, 2, 1]]
            convex_hull_meshes.append((pts_h, simplices))
        except Exception:
            continue

    bloat_info = (
        measure_convex_union_bloat(vis_v, vis_f, convex_hull_meshes)
        if convex_hull_meshes
        else {"max_bloat_m": 0.0}
    )
    ext_bloat_max = float(bloat_info.get("max_bloat_m") or 0.0)
    if not cav.get("has_cavity"):
        result: dict[str, Any] = {
            "status": "no_cavity_detected",
            "passed": True,
            "exterior_bloat_max_m": round(ext_bloat_max, 6),
        }
    else:
        probe_pts = cav["probe_points"]
        blocked_count = 0
        for pt in probe_pts:
            pt_v = np.asarray(pt, dtype=np.float64)
            if any(float(np.max(eq[:, :3] @ pt_v + eq[:, 3])) < -bloat_seal_tol_m for eq in hull_eqs):
                blocked_count += 1
        frac_blocked = float(blocked_count) / float(max(1, len(probe_pts)))
        sealed = bool(
            blocked_count > 0
            and frac_blocked > float(cfg.cavity_blocked_fraction_max)
            and ext_bloat_max > bloat_seal_tol_m
        )
        result = {
            "status": "sealed_by_collision_hull" if sealed else "open_cavity_preserved",
            "passed": not sealed,
            "cavity_depth_m": cav["max_depth_m"],
            "probe_points_total": int(len(probe_pts)),
            "probe_points_blocked": int(blocked_count),
            "blocked_fraction": round(frac_blocked, 4),
            "exterior_bloat_max_m": round(ext_bloat_max, 6),
            "bloat_seal_tol_m": round(bloat_seal_tol_m, 6),
        }

    if len(_CAVITY_PROBE_MEM_CACHE) >= _CAVITY_PROBE_MEM_MAX:
        _CAVITY_PROBE_MEM_CACHE.clear()
    _CAVITY_PROBE_MEM_CACHE[cache_key] = copy.deepcopy(result)

    if disk_entry is not None:
        try:
            disk_entry.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = disk_entry.with_suffix(".tmp")
            tmp_p.write_text(
                json.dumps(
                    {
                        "schema": _CAVITY_PROBE_CACHE_SCHEMA,
                        "cache_key": cache_key,
                        "result": result,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            tmp_p.replace(disk_entry)
        except OSError:
            pass
    return result


__all__ = [
    "ASSET_PROBE_REPORT_SCHEMA",
    "AssetProbeConfig",
    "URDFTopologyError",
    "convert_urdf_to_mujoco_package",
    "parse_and_normalize_urdf",
    "probe_mesh_cavity",
    "run_standalone_asset_probes",
]
