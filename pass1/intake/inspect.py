"""Lightweight, zero-inference input capability inspector and pluggable RGB-D adapter registry."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".webm", ".m4v", ".mkv"})
DEPTH_SUFFIXES = frozenset({".png", ".npy", ".npz"})
MESH_SUFFIXES = frozenset({".obj", ".glb", ".stl", ".ply"})
CAPABILITIES_SCHEMA = "pass1.intake.input_capabilities.v1"


def _contains_bool(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def parse_valid_intrinsics_k(k_raw: Any) -> np.ndarray | None:
    """Validate a 3x3 pinhole intrinsics matrix K (non-bool finite floats, fx>0, fy>0, bottom row [0, 0, 1])."""
    if k_raw is None or _contains_bool(k_raw):
        return None
    try:
        arr = np.asarray(k_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return None
    if float(arr[0, 0]) <= 0.0 or float(arr[1, 1]) <= 0.0:
        return None
    if abs(float(arr[2, 0])) > 1e-6 or abs(float(arr[2, 1])) > 1e-6 or abs(float(arr[2, 2]) - 1.0) > 1e-3:
        return None
    return arr


def load_camera_intrinsics_from_source(
    source: str | Path | Mapping[str, Any] | None,
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Single SSOT camera intrinsics parser across intake inspection and Stage-A geometry.

    Accepts a JSON/YAML file path or Mapping. Returns ``(K_or_None, doc_dict, resolved_path_or_None)``.
    Never trusts file existence without actually validating finite positive ``fx`` and ``fy``.
    """
    if source is None:
        return None, {}, None
    resolved_path: str | None = None
    doc: Any = None
    if isinstance(source, Mapping):
        doc = dict(source)
    else:
        p = Path(source)
        if not p.is_file():
            return None, {}, None
        resolved_path = str(p.resolve())
        suf = p.suffix.lower()
        try:
            raw_txt = p.read_text(encoding="utf-8")
            if suf in (".yml", ".yaml"):
                try:
                    import yaml

                    doc = yaml.safe_load(raw_txt)
                except ImportError:
                    # Lightweight zero-dependency parser for flat/nested key: float calibration YAML (e.g. DexYCB intrinsics)
                    import re

                    parsed: dict[str, Any] = {}
                    cur_sec: str | None = None
                    for line in raw_txt.splitlines():
                        sec_m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*$", line)
                        if sec_m:
                            cur_sec = sec_m.group(1).lower()
                            continue
                        if cur_sec is not None and cur_sec not in ("color", "rgb"):
                            continue
                        m = re.match(r"^\s*(fx|fy|ppx|ppy|cx|cy|fps)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", line)
                        if m:
                            parsed[m.group(1)] = float(m.group(2))
                    doc = parsed if parsed else None
            else:
                doc = json.loads(raw_txt)
        except Exception:
            return None, {}, resolved_path
    if not isinstance(doc, Mapping):
        return None, {}, resolved_path

    # Form 1: Explicit 3x3 matrix under K / intrinsics / camera_matrix.matrix_3x3
    k_raw = doc.get("K")
    if k_raw is None:
        k_raw = doc.get("intrinsics")
    if k_raw is None and isinstance(doc.get("camera_matrix"), Mapping):
        k_raw = doc["camera_matrix"].get("matrix_3x3")
    K = parse_valid_intrinsics_k(k_raw)
    if K is not None:
        return K, dict(doc), resolved_path

    # Form 2: RealSense / DexYCB YAML dict: color: {fx, fy, ppx, ppy} or top-level {fx, fy, ppx|cx, ppy|cy}
    color_sub = doc.get("color") if isinstance(doc.get("color"), Mapping) else doc
    if isinstance(color_sub, Mapping) and "fx" in color_sub and "fy" in color_sub:
        raw_fx = color_sub["fx"]
        raw_fy = color_sub["fy"]
        ppx = color_sub.get("ppx", color_sub.get("cx"))
        ppy = color_sub.get("ppy", color_sub.get("cy"))
        if (
            ppx is not None
            and ppy is not None
            and not any(isinstance(v, bool) for v in (raw_fx, raw_fy, ppx, ppy))
        ):
            try:
                cand = np.array(
                    [
                        [float(raw_fx), 0.0, float(ppx)],
                        [0.0, float(raw_fy), float(ppy)],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                K = parse_valid_intrinsics_k(cand)
                if K is not None:
                    return K, dict(doc), resolved_path
            except (TypeError, ValueError):
                pass

    return None, dict(doc), resolved_path


def find_dexycb_intrinsics_source(capture_dir: Path) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Single SSOT locator for DexYCB RealSense intrinsics (never assumes ../meta.yml contains K)."""
    serial = capture_dir.name
    candidates: list[Path] = [
        capture_dir / "camera.json",
        capture_dir / "intrinsics.json",
        capture_dir / "intrinsics.yml",
        capture_dir.parent / "intrinsics.yml",
    ]
    for anc in [capture_dir, *capture_dir.parents[:4]]:
        candidates.append(anc / "calibration" / "intrinsics" / f"{serial}_640x480.yml")
    for cand in candidates:
        if cand.is_file():
            K, doc, res_p = load_camera_intrinsics_from_source(cand)
            if K is not None:
                return K, doc, res_p
    return None, {}, None


@dataclass(frozen=True)
class InputCapabilities:
    """Structured inventory of physical sensor channels and pre-supplied assets in an input."""

    input_path: str
    input_kind: str  # "mocap_clip_dir" | "rgbd_capture_dir" | "video_file" | "unknown"
    rgbd_adapter_name: str | None = None
    has_mocap_poses: bool = False
    has_mocap_hands: bool = False
    has_verified_meshes: bool = False
    has_partial_meshes: bool = False
    has_metric_depth: bool = False
    has_intrinsics_k: bool = False
    has_camera_extrinsics: bool = False
    has_rgb_video: bool = False
    has_rgb_frames: bool = False
    has_table_height_prior: bool = False
    supplied_mesh_entities: tuple[str, ...] = ()
    mocap_object_ids: tuple[str, ...] = ()
    mocap_hands: tuple[str, ...] = ()
    rgb_video_path: str | None = None
    depth_dir_or_file: str | None = None
    camera_meta_path: str | None = None
    frame_count_estimate: int | None = None
    depth_unit: str | None = None
    missing_for_rgbd: tuple[str, ...] = ()
    missing_for_mocap: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["schema"] = CAPABILITIES_SCHEMA
        return out


class RGBDCaptureAdapter(Protocol):
    """Pluggable protocol for future consumer RGB-D capture formats (Record3D, Stray Scanner, Vision Pro, etc.)."""

    name: str

    def matches(self, path: Path) -> bool:
        """Return True iff ``path`` matches this RGB-D capture layout."""

    def inspect_capture(self, path: Path) -> dict[str, Any]:
        """Return lightweight metadata dict: rgb_frames/video, depth_files, intrinsics_k, depth_unit, extrinsics."""


_RGBD_ADAPTERS: list[RGBDCaptureAdapter] = []


def register_rgbd_adapter(adapter: RGBDCaptureAdapter) -> None:
    """Register an optional RGB-D capture format adapter (deduplicated by adapter.name)."""
    global _RGBD_ADAPTERS
    _RGBD_ADAPTERS = [a for a in _RGBD_ADAPTERS if a.name != adapter.name]
    _RGBD_ADAPTERS.append(adapter)


def list_rgbd_adapters() -> list[str]:
    return [a.name for a in _RGBD_ADAPTERS]


class StandardRGBDDirAdapter:
    """Standard directory layout: ``rgb/`` (or ``video.mp4``) + ``depth/`` (or ``depth.npz``) + ``camera.json``."""

    name = "standard_rgbd_dir"

    def matches(self, path: Path) -> bool:
        if not path.is_dir():
            return False
        has_cam = (path / "camera.json").is_file() or (path / "intrinsics.json").is_file()
        has_depth = (path / "depth").is_dir() or (path / "depth.npz").is_file()
        has_rgb = (path / "rgb").is_dir() or (path / "color").is_dir() or any(
            (path / f"video{ext}").is_file() for ext in VIDEO_SUFFIXES
        )
        return bool(has_cam and has_depth and has_rgb)

    def inspect_capture(self, path: Path) -> dict[str, Any]:
        cam_file = (path / "camera.json") if (path / "camera.json").is_file() else (path / "intrinsics.json")
        K, cam_doc, resolved_cam = load_camera_intrinsics_from_source(cam_file)
        has_k = K is not None
        has_ext = any(k in cam_doc for k in ("T_world_camera", "extrinsics", "camera_poses"))
        depth_unit = str(cam_doc.get("depth_unit") or "mm").lower()

        rgb_dir = (path / "rgb") if (path / "rgb").is_dir() else ((path / "color") if (path / "color").is_dir() else None)
        rgb_video = next((path / f"video{ext}" for ext in VIDEO_SUFFIXES if (path / f"video{ext}").is_file()), None)
        rgb_frames = sorted(p for p in rgb_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if rgb_dir else []

        depth_dir = path / "depth"
        depth_npz = path / "depth.npz"
        if depth_dir.is_dir():
            depth_files = sorted(p for p in depth_dir.iterdir() if p.suffix.lower() in DEPTH_SUFFIXES)
            depth_loc = str(depth_dir)
            n_depth = len(depth_files)
        else:
            depth_loc = str(depth_npz)
            with np.load(depth_npz, allow_pickle=False) as z:
                key = "depth" if "depth" in z else next(iter(z.files), None)
                n_depth = int(z[key].shape[0]) if key is not None else 0

        return {
            "has_metric_depth": n_depth > 0,
            "has_intrinsics_k": has_k,
            "has_camera_extrinsics": has_ext,
            "has_rgb_video": rgb_video is not None,
            "has_rgb_frames": len(rgb_frames) > 0,
            "rgb_video_path": str(rgb_video) if rgb_video else None,
            "depth_dir_or_file": depth_loc,
            "camera_meta_path": str(cam_file),
            "frame_count_estimate": max(len(rgb_frames), n_depth) or None,
            "depth_unit": depth_unit,
            "fps": cam_doc.get("fps"),
        }


class DexYCBCaptureAdapter:
    """Native DexYCB per-camera sequence directory: ``color_*.jpg`` + ``aligned_depth_to_color_*.png``."""

    name = "dexycb_realsense_dir"

    def matches(self, path: Path) -> bool:
        if not path.is_dir():
            return False
        colors = list(path.glob("color_*.jpg"))
        depths = list(path.glob("aligned_depth_to_color_*.png"))
        return bool(colors and depths)

    def inspect_capture(self, path: Path) -> dict[str, Any]:
        colors = sorted(path.glob("color_*.jpg"))
        depths = sorted(path.glob("aligned_depth_to_color_*.png"))
        K, _cam_doc, cam_file_resolved = find_dexycb_intrinsics_source(path)
        has_k = K is not None
        return {
            "has_metric_depth": len(depths) > 0,
            "has_intrinsics_k": has_k,
            "has_camera_extrinsics": (path.parent / "meta.yml").is_file(),
            "has_rgb_video": False,
            "has_rgb_frames": len(colors) > 0,
            "rgb_video_path": None,
            "depth_dir_or_file": str(path),
            "camera_meta_path": cam_file_resolved,
            "frame_count_estimate": min(len(colors), len(depths)),
            "depth_unit": "mm",  # Intel RealSense D415 uint16 aligned_depth_to_color is in millimeters
        }


# Register built-in verified RGB-D adapters; future device formats (Record3D, Stray Scanner, Vision Pro) plug in via register_rgbd_adapter().
register_rgbd_adapter(StandardRGBDDirAdapter())
register_rgbd_adapter(DexYCBCaptureAdapter())


def _inspect_supplied_meshes(meshes: str | Path | Mapping[str, Any] | None) -> tuple[str, ...]:
    if meshes is None:
        return ()
    if isinstance(meshes, Mapping):
        return tuple(sorted(str(k) for k in meshes.keys()))
    p = Path(meshes).resolve()
    if p.is_file() and p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, Mapping):
            return tuple(sorted(str(k) for k in doc.keys()))
    if p.is_file() and p.suffix.lower() in MESH_SUFFIXES:
        return (p.stem,)
    if p.is_dir():
        return tuple(sorted(f.stem for f in p.iterdir() if f.is_file() and f.suffix.lower() in MESH_SUFFIXES))
    raise FileNotFoundError(f"Supplied mesh specification not found or unsupported: {meshes}")


def _inspect_mocap_clip_dir(clip_dir: Path, supplied_entities: Sequence[str]) -> InputCapabilities | None:
    clip_json = clip_dir / "clip.json"
    traj_npz = clip_dir / "trajectory.npz"
    if not (clip_json.is_file() and traj_npz.is_file()):
        return None
    meta = json.loads(clip_json.read_text(encoding="utf-8"))
    if not isinstance(meta, Mapping):
        return None
    obj_ids = tuple(str(o) for o in (meta.get("objects") or ()))
    hands = tuple(str(h) for h in (meta.get("hands") or ()))
    with np.load(traj_npz, allow_pickle=False) as z:
        keys = set(z.files)
        n_frames = int(z["timestamps"].shape[0]) if ("timestamps" in keys and z["timestamps"].ndim >= 1) else None
        pose_key = next((k for k in ("object_pose", "object_poses") if k in keys), None)
        hand_key = next((k for k in ("keypoints", "hand_keypoints", "left_keypoints", "right_keypoints", "joints") if k in keys), None)
        pose_arr = z[pose_key] if pose_key is not None else None
        hand_arr = z[hand_key] if hand_key is not None else None
        has_poses = (
            pose_arr is not None
            and pose_arr.ndim >= 3
            and int(pose_arr.shape[0]) > 0
            and int(pose_arr.size) > 0
            and len(obj_ids) > 0
            and (n_frames is None or n_frames > 0)
        )
        has_hands = (
            hand_arr is not None
            and hand_arr.ndim >= 3
            and int(hand_arr.shape[0]) > 0
            and int(hand_arr.size) > 0
            and len(hands) > 0
            and (n_frames is None or n_frames > 0)
        )

    def _resolve_existing_file(raw_path: Any) -> bool:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return False
        cand = Path(raw_path)
        if not cand.is_absolute():
            cand = (clip_dir / cand).resolve()
        return cand.is_file()

    mesh_dir = clip_dir / "meshes"
    inline_meshes = tuple(sorted(p.stem for p in mesh_dir.glob("*.obj") if p.is_file())) if mesh_dir.is_dir() else ()
    raw_assets = meta.get("object_assets")
    asset_ids_list: list[str] = []
    if isinstance(raw_assets, (list, tuple)):
        for row in raw_assets:
            if not isinstance(row, Mapping) or not row.get("id"):
                continue
            has_direct_mesh = _resolve_existing_file(row.get("mesh_path"))
            has_archive_mesh = (
                _resolve_existing_file(row.get("mesh_archive"))
                and isinstance(row.get("mesh_entry"), str)
                and bool(row["mesh_entry"].strip())
            )
            if has_direct_mesh or has_archive_mesh:
                asset_ids_list.append(str(row["id"]))
    raw_obj_meshes = meta.get("object_meshes")
    meta_mesh_ids: set[str] = set()
    if isinstance(raw_obj_meshes, Mapping):
        for k, v in raw_obj_meshes.items():
            if _resolve_existing_file(v):
                meta_mesh_ids.add(str(k))
    all_meshes = set(inline_meshes) | set(asset_ids_list) | meta_mesh_ids | set(supplied_entities)
    has_all_meshes = bool(obj_ids) and (set(obj_ids) <= all_meshes)
    has_partial_meshes = bool(all_meshes) and not has_all_meshes

    missing_mocap: list[str] = []
    if not has_poses:
        missing_mocap.append("object_poses")
    if not has_hands:
        missing_mocap.append("hand_keypoints")

    return InputCapabilities(
        input_path=str(clip_dir),
        input_kind="mocap_clip_dir",
        has_mocap_poses=has_poses,
        has_mocap_hands=has_hands,
        has_verified_meshes=has_all_meshes or bool(all_meshes),
        has_partial_meshes=has_partial_meshes,
        has_metric_depth=False,
        has_intrinsics_k=False,
        has_camera_extrinsics=False,
        has_rgb_video=False,
        has_rgb_frames=False,
        supplied_mesh_entities=tuple(sorted(all_meshes)),
        mocap_object_ids=obj_ids,
        mocap_hands=hands,
        frame_count_estimate=n_frames,
        missing_for_mocap=tuple(missing_mocap),
        missing_for_rgbd=("metric_depth", "intrinsics_k"),
        notes=("Canonical mocap clip detected (clip.json + trajectory.npz).",),
    )


def inspect_input(
    input_path: str | Path,
    *,
    meshes: str | Path | Mapping[str, Any] | None = None,
    camera_meta: str | Path | Mapping[str, Any] | None = None,
    support_height_m: float | None = None,
) -> InputCapabilities:
    """Inspect any video, RGB-D capture directory, or canonical mocap clip without heavy inference."""
    p = Path(input_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Intake input path does not exist: {p}")

    supplied_entities = _inspect_supplied_meshes(meshes)

    # 1. Check canonical mocap clip directory first (highest physical fidelity)
    if p.is_dir():
        mocap_caps = _inspect_mocap_clip_dir(p, supplied_entities)
        if mocap_caps is not None:
            return mocap_caps

        # 2. Check registered RGB-D capture adapters
        for adapter in _RGBD_ADAPTERS:
            if adapter.matches(p):
                info = adapter.inspect_capture(p)
                has_k = bool(info.get("has_intrinsics_k"))
                cam_meta_path = info.get("camera_meta_path")
                meta_out: dict[str, Any] = {}
                # Preserve base capture's depth_unit & fps before applying any K-only --camera override!
                if info.get("depth_unit") is not None:
                    meta_out["depth_unit"] = str(info["depth_unit"]).lower()
                if info.get("fps") is not None and not isinstance(info.get("fps"), bool):
                    try:
                        fps_v = float(info["fps"])
                        if np.isfinite(fps_v) and fps_v > 0.0:
                            meta_out["fps"] = fps_v
                    except (TypeError, ValueError):
                        pass
                # Explicit --camera override ALWAYS takes precedence when valid (even if directory has camera.json!)
                if camera_meta is not None:
                    ext_k, ext_doc, ext_p = load_camera_intrinsics_from_source(camera_meta)
                    if ext_k is not None:
                        has_k = True
                        cam_meta_path = ext_p  # None if dict override; K preserved in metadata below!
                        meta_out["camera_intrinsics_k"] = ext_k.tolist()
                        if ext_doc.get("fps") is not None and not isinstance(ext_doc.get("fps"), bool):
                            meta_out["fps"] = float(ext_doc["fps"])
                        if ext_doc.get("depth_unit") is not None:
                            meta_out["depth_unit"] = str(ext_doc["depth_unit"]).lower()
                missing_rgbd: list[str] = []
                if not info.get("has_metric_depth"):
                    missing_rgbd.append("metric_depth")
                if not has_k:
                    missing_rgbd.append("intrinsics_k")
                return InputCapabilities(
                    input_path=str(p),
                    input_kind="rgbd_capture_dir",
                    rgbd_adapter_name=adapter.name,
                    has_verified_meshes=bool(supplied_entities),
                    has_partial_meshes=bool(supplied_entities),
                    has_metric_depth=bool(info.get("has_metric_depth")),
                    has_intrinsics_k=has_k,
                    has_camera_extrinsics=bool(info.get("has_camera_extrinsics")),
                    has_rgb_video=bool(info.get("has_rgb_video")),
                    has_rgb_frames=bool(info.get("has_rgb_frames")),
                    has_table_height_prior=support_height_m is not None,
                    supplied_mesh_entities=supplied_entities,
                    rgb_video_path=info.get("rgb_video_path"),
                    depth_dir_or_file=info.get("depth_dir_or_file"),
                    camera_meta_path=cam_meta_path,
                    frame_count_estimate=info.get("frame_count_estimate"),
                    depth_unit=meta_out.get("depth_unit") or info.get("depth_unit"),
                    missing_for_rgbd=tuple(missing_rgbd),
                    missing_for_mocap=("clip.json", "trajectory.npz", "object_poses", "hand_keypoints"),
                    notes=(f"Matched RGB-D adapter {adapter.name!r}.",),
                    metadata=meta_out,
                )

        # 3. Check directory containing a single RGB video file or RGB frame sequence without depth
        videos = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_SUFFIXES)
        rgb_frames = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if len(videos) == 1 or rgb_frames:
            ext_k, ext_doc, ext_p = load_camera_intrinsics_from_source(camera_meta)
            has_k = ext_k is not None
            meta_out = {"camera_intrinsics_k": ext_k.tolist()} if ext_k is not None else {}
            return InputCapabilities(
                input_path=str(p),
                input_kind="video_file" if len(videos) == 1 else "rgb_frames_dir",
                has_verified_meshes=bool(supplied_entities),
                has_partial_meshes=bool(supplied_entities),
                has_intrinsics_k=has_k,
                has_rgb_video=len(videos) == 1,
                has_rgb_frames=bool(rgb_frames),
                has_table_height_prior=support_height_m is not None,
                supplied_mesh_entities=supplied_entities,
                rgb_video_path=str(videos[0]) if len(videos) == 1 else None,
                camera_meta_path=ext_p if has_k else None,
                frame_count_estimate=len(rgb_frames) if rgb_frames else None,
                missing_for_rgbd=("metric_depth",) if has_k else ("metric_depth", "intrinsics_k"),
                missing_for_mocap=("clip.json", "trajectory.npz", "object_poses", "hand_keypoints"),
                notes=("Monocular RGB input detected (no metric depth or mocap channels).",),
                metadata=meta_out,
            )

        return InputCapabilities(
            input_path=str(p),
            input_kind="unknown",
            supplied_mesh_entities=supplied_entities,
            missing_for_rgbd=("rgb", "metric_depth", "intrinsics_k"),
            missing_for_mocap=("clip.json", "trajectory.npz", "object_poses", "hand_keypoints"),
            notes=("Directory did not match mocap clip, RGB-D capture, or RGB video.",),
        )

    # 4. Single video file -> monocular RGB
    if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
        ext_k, ext_doc, ext_p = load_camera_intrinsics_from_source(camera_meta)
        has_k = ext_k is not None
        meta_out = {"camera_intrinsics_k": ext_k.tolist()} if ext_k is not None else {}
        return InputCapabilities(
            input_path=str(p),
            input_kind="video_file",
            has_verified_meshes=bool(supplied_entities),
            has_partial_meshes=bool(supplied_entities),
            has_intrinsics_k=has_k,
            has_rgb_video=True,
            has_table_height_prior=support_height_m is not None,
            supplied_mesh_entities=supplied_entities,
            rgb_video_path=str(p),
            camera_meta_path=ext_p if has_k else None,
            missing_for_rgbd=("metric_depth",) if has_k else ("metric_depth", "intrinsics_k"),
            missing_for_mocap=("clip.json", "trajectory.npz", "object_poses", "hand_keypoints"),
            notes=("Monocular RGB video file detected.",),
            metadata=meta_out,
        )

    return InputCapabilities(
        input_path=str(p),
        input_kind="unknown",
        supplied_mesh_entities=supplied_entities,
        missing_for_rgbd=("rgb", "metric_depth", "intrinsics_k"),
        missing_for_mocap=("clip.json", "trajectory.npz", "object_poses", "hand_keypoints"),
        notes=(f"Unsupported input file suffix {p.suffix!r}.",),
    )
