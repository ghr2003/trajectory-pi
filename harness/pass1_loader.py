"""Unified Pass-1 HandReferenceTrack loader (SPEC.md §5.1).

Emits `workbench.telemetry.HandReferenceTrack` with strict monotonic `times_s`
and SO(3) shortest-arc hemisphere-aligned `pose7_wxyz` quaternions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from workbench.telemetry import HandReferenceTrack


def normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.shape[-1] != 4:
        raise ValueError(f"Expected quaternion shape (..., 4), got {arr.shape}")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, arr / np.where(norms > 1e-12, norms, 1.0), np.array([1.0, 0.0, 0.0, 0.0]))
    return safe[0] if single else safe


def align_quat_hemisphere_wxyz(quats: np.ndarray) -> np.ndarray:
    """Enforce consecutive shortest-arc hemisphere continuity (dot(q[i-1], q[i]) >= 0)."""
    q = normalize_quat_wxyz(quats).copy()
    if q.shape[0] <= 1:
        return q
    for i in range(1, q.shape[0]):
        if float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] = -q[i]
    return q


def mat4_to_pos_quat_wxyz(mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(4, 4)` or `(N, 4, 4)` homogeneous transforms to `(pos, quat_wxyz)`."""
    arr = np.asarray(mats, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (N, 4, 4) transform array, got {arr.shape}")
    n = arr.shape[0]
    pos = arr[:, :3, 3].copy()
    quats = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        R = arr[i, :3, :3]
        tr = float(R[0, 0] + R[1, 1] + R[2, 2])
        if tr > 0.0:
            s = 2.0 * np.sqrt(tr + 1.0)
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
        quats[i] = [qw, qx, qy, qz]
    quats = align_quat_hemisphere_wxyz(quats)
    if single:
        return pos[0], quats[0]
    return pos, quats


def _build_track(
    side: str,
    times_s: Any,
    pose7_wxyz: Any,
    *,
    joints_rad: Any = None,
    actuator_ids: Any = None,
    joint_names: Any = (),
    source_priority: str = "reference",
) -> HandReferenceTrack:
    t_arr = np.asarray(times_s, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError(f"HandReferenceTrack[{side!r}].times_s must be non-empty 1D array, got {t_arr.shape}")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError(f"HandReferenceTrack[{side!r}].times_s contains non-finite values")
    if t_arr.size > 1 and not np.all(np.diff(t_arr) > 0.0):
        raise ValueError(f"HandReferenceTrack[{side!r}].times_s must be strictly increasing")

    p7 = np.asarray(pose7_wxyz, dtype=np.float64)
    if p7.shape != (t_arr.size, 7):
        raise ValueError(f"HandReferenceTrack[{side!r}].pose7_wxyz shape {p7.shape} != ({t_arr.size}, 7)")
    if not np.all(np.isfinite(p7)):
        raise ValueError(f"HandReferenceTrack[{side!r}].pose7_wxyz contains non-finite values")
    p7 = p7.copy()
    p7[:, 3:7] = align_quat_hemisphere_wxyz(p7[:, 3:7])

    j_arr = np.asarray(joints_rad, dtype=np.float64).copy() if joints_rad is not None else None
    if j_arr is not None and (j_arr.ndim != 2 or j_arr.shape[0] != t_arr.size):
        raise ValueError(f"HandReferenceTrack[{side!r}].joints_rad shape {j_arr.shape} incompatible with N={t_arr.size}")
    a_arr = np.asarray(actuator_ids, dtype=np.int32).copy() if actuator_ids is not None else None
    j_names = tuple(str(n) for n in (joint_names or ()))
    return HandReferenceTrack(
        hand_name=str(side),
        times_s=t_arr.copy(),
        pos_world_m=p7[:, :3].copy(),
        quat_wxyz=p7[:, 3:7].copy(),
        joints_rad=j_arr,
        joint_names=j_names,
        actuator_ids=a_arr,
        source_priority=str(source_priority or "reference"),
    )


def load_pass1_tracks_from_dict(payload: Mapping[str, Any]) -> dict[str, HandReferenceTrack]:
    """Build `dict[side, HandReferenceTrack]` from an in-memory or JSON dictionary."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload, got {type(payload).__name__}")
    raw_hands = payload.get("hands") if isinstance(payload.get("hands"), Mapping) else payload
    tracks: dict[str, HandReferenceTrack] = {}
    for side, item in raw_hands.items():
        if isinstance(item, HandReferenceTrack):
            tracks[str(side)] = item
            continue
        if not isinstance(item, Mapping):
            continue
        if "pose7_wxyz" in item:
            pose7 = item["pose7_wxyz"]
        elif "matrices" in item or "transforms" in item:
            mats = item.get("matrices") if "matrices" in item else item.get("transforms")
            pos, quat = mat4_to_pos_quat_wxyz(np.asarray(mats, dtype=np.float64))
            pose7 = np.column_stack((pos, quat))
        elif "pos" in item and "quat_wxyz" in item:
            pose7 = np.column_stack((np.asarray(item["pos"], dtype=np.float64), np.asarray(item["quat_wxyz"], dtype=np.float64)))
        else:
            continue
        t_src = item.get("times_s") if item.get("times_s") is not None else payload.get("times_s")
        tracks[str(side)] = _build_track(
            str(side),
            t_src,
            pose7,
            joints_rad=item.get("joints_rad"),
            actuator_ids=item.get("actuator_ids"),
            joint_names=item.get("joint_names") or (),
        )
    return tracks


def load_pass1_tracks_from_scene(scene: Any) -> dict[str, HandReferenceTrack]:
    """Extract `dict[side, HandReferenceTrack]` from a Pass-1 `Scene` or stub."""
    if scene is None:
        return {}
    explicit = getattr(scene, "pass1_hand_tracks", None)
    if isinstance(explicit, Mapping) and explicit:
        return load_pass1_tracks_from_dict(explicit)

    b = getattr(scene, "b", None)
    t_arr = getattr(scene, "t", None)
    roots = getattr(scene, "roots", None)
    q_arr = getattr(scene, "q", None)
    if b is None or t_arr is None or roots is None:
        return {}

    hands_meta = getattr(b, "hands", None) or ()
    aids_all = getattr(b, "aids", None)
    t_np = np.asarray(t_arr, dtype=np.float64)
    q_np = np.asarray(q_arr, dtype=np.float64) if q_arr is not None else None
    tracks: dict[str, HandReferenceTrack] = {}
    for hi, h in enumerate(hands_meta):
        if hi >= len(roots):
            break
        side = str(h["side"])
        root_sampler = roots[hi]
        raw_p = getattr(root_sampler, "p", root_sampler)
        mats = np.asarray(raw_p, dtype=np.float64)
        if mats.ndim == 3 and mats.shape[-2:] == (4, 4):
            pos, quat = mat4_to_pos_quat_wxyz(mats)
            pose7 = np.column_stack((pos, quat))
        elif mats.ndim == 2 and mats.shape[-1] == 7:
            pose7 = mats.copy()
        else:
            continue
        sl = h.get("slice")
        joints_rad = None
        act_ids = None
        if q_np is not None and sl is not None:
            joints_rad = np.asarray(q_np[:, sl], dtype=np.float64)
            if aids_all is not None:
                act_ids = np.asarray(aids_all[sl], dtype=np.int64)
        tracks[side] = _build_track(
            side,
            t_np,
            pose7,
            joints_rad=joints_rad,
            actuator_ids=act_ids,
            joint_names=h.get("joint_names") or (),
            source_priority="staged_reference",
        )
    return tracks


def load_video_tracks_from_scene(
    scene: Any,
    *,
    include_estimated: bool = False,
) -> dict[str, HandReferenceTrack]:
    """Extract raw video hand reference tracks (``scene.roots_video`` / ``scene.q_video``) when present.

    Strictly distinct from Stage-3 retarget reference tracks (``scene.roots`` / ``scene.q``);
    delegates to ``workbench.telemetry.extract_scene_video_hand_track`` and returns ``{}``
    rather than falling back to Stage-3 tracks or crashing on non-finite/malformed fields.

    SSOT provenance gate: when the scene originates from Track 2 (RGB-D) or Track 3 (monocular RGB)
    without optical motion-capture 3D hand ground truth (``hand_3d_gt_available=False``), returns ``{}``
    by default so downstream evaluators (``native_eval``, ``telemetry``, ``judge_evidence``, ``midrun_check``)
    never compute fake 3D millimeter wrist drift against noisy monocular/RGB-D hand estimates.
    """
    if scene is None:
        return {}
    prov = resolve_hand_reference_provenance(scene=scene)
    if not bool(prov["hand_3d_gt_available"]) and not bool(include_estimated):
        return {}

    b = getattr(scene, "b", None)
    t_arr = getattr(scene, "t", None)
    roots_v = getattr(scene, "roots_video", None)
    if b is None or t_arr is None or roots_v is None:
        return {}

    from workbench.telemetry import extract_scene_video_hand_track

    src_label = "raw_video_reference" if bool(prov["hand_3d_gt_available"]) else f"{prov['provenance']}_hand"
    hands_meta = getattr(b, "hands", None) or ()
    tracks: dict[str, HandReferenceTrack] = {}
    for hi, h in enumerate(hands_meta):
        if not isinstance(h, Mapping) or "side" not in h:
            continue
        side = str(h["side"])
        trk = extract_scene_video_hand_track(
            scene,
            hand_name=side,
            slot=hi,
            hand_entry=h,
            times_s=t_arr,
            source_priority=src_label,
        )
        if trk is not None:
            tracks[side] = trk
    return tracks


def load_pass1_tracks_from_path(path: Path | str) -> dict[str, HandReferenceTrack]:
    """Load `HandReferenceTrack` mapping from a persisted JSON or NPZ file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Pass-1 hand tracks file not found: {p}")
    if p.suffix.lower() == ".npz":
        tracks: dict[str, HandReferenceTrack] = {}
        with np.load(p, allow_pickle=False) as npz:
            sides_raw = npz["sides"].tolist() if "sides" in npz else []
            if not sides_raw:
                for key in npz.files:
                    if key.endswith("_pose7_wxyz"):
                        sides_raw.append(key[: -len("_pose7_wxyz")])
            for side in sides_raw:
                s = str(side)
                t_key = f"{s}_times_s" if f"{s}_times_s" in npz else "times_s"
                j_key = f"{s}_joints_rad"
                a_key = f"{s}_actuator_ids"
                jn_key = f"{s}_joint_names"
                tracks[s] = _build_track(
                    s,
                    npz[t_key],
                    npz[f"{s}_pose7_wxyz"],
                    joints_rad=npz[j_key] if j_key in npz else None,
                    actuator_ids=npz[a_key] if a_key in npz else None,
                    joint_names=npz[jn_key].tolist() if jn_key in npz else (),
                )
        return tracks

    doc = json.loads(p.read_text(encoding="utf-8"))
    return load_pass1_tracks_from_dict(doc)


HAND_REF_PROVENANCE_OPTICAL_MOCAP = "optical_mocap"
HAND_REF_PROVENANCE_RGBD_ESTIMATED = "rgbd_sensor_estimated"
HAND_REF_PROVENANCE_MONOCULAR_RGB_ESTIMATED = "monocular_rgb_estimated"
_KNOWN_HAND_REF_PROVENANCES = (
    HAND_REF_PROVENANCE_OPTICAL_MOCAP,
    HAND_REF_PROVENANCE_RGBD_ESTIMATED,
    HAND_REF_PROVENANCE_MONOCULAR_RGB_ESTIMATED,
)


def _normalize_hand_ref_provenance_token(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return None
        raw = raw.item() if raw.ndim == 0 else raw.reshape(-1)[0]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    tok = str(raw).strip().lower()
    if not tok:
        return None
    if tok in _KNOWN_HAND_REF_PROVENANCES:
        return tok
    if tok in ("monocular_rgb", "monocular_estimated", "monocular_rgb_frontend", "monocular_rgb_estimated_hand"):
        return HAND_REF_PROVENANCE_MONOCULAR_RGB_ESTIMATED
    if tok in ("rgbd", "metric_rgbd_sensor", "rgbd_frontend", "rgbd_sensor_estimated_hand"):
        return HAND_REF_PROVENANCE_RGBD_ESTIMATED
    if tok in ("mocap", "optical_mocap", "egodex", "oakink2_mocap", "mocap_frontend", "optional_mocap_frontend", "none_mocap"):
        return HAND_REF_PROVENANCE_OPTICAL_MOCAP
    return None


_SYSTEM_SYMLINK_ALIASES = frozenset({"/var", "/tmp", "/etc"})


def _has_unsafe_symlink_or_traversal(path: Path, *, allow_dotdot: bool = False) -> bool:
    if not allow_dotdot and ".." in path.parts:
        return True
    try:
        if path.is_symlink():
            return True
        for parent in path.parents:
            if str(parent) in _SYSTEM_SYMLINK_ALIASES:
                continue
            if parent.is_symlink():
                return True
    except OSError:
        return True
    return False


def _classify_manifest_hand_provenance(doc: Mapping[str, Any]) -> str | None:
    for key in ("hand_reference_provenance", "evidence_tier", "depth_source", "input_source_mode"):
        norm = _normalize_hand_ref_provenance_token(doc.get(key))
        if norm is not None:
            return norm
    rp = doc.get("recon_provenance")
    if isinstance(rp, Mapping):
        for key in ("track", "evidence_tier", "depth_source"):
            norm = _normalize_hand_ref_provenance_token(rp.get(key))
            if norm is not None:
                return norm
    return None


def _extract_frontend_manifest_path(doc: Mapping[str, Any]) -> str | None:
    """Extract linked FRONTEND_MANIFEST path from top-level or legacy config.json reference_layers."""
    candidates: list[Any] = [doc.get("frontend_manifest")]
    ref_layers = doc.get("reference_layers")
    if isinstance(ref_layers, Mapping):
        imm = ref_layers.get("immutable_original_demo_reference")
        if isinstance(imm, Mapping):
            candidates.append(imm.get("frontend_manifest"))
    for ref in candidates:
        raw = ref.get("path") if isinstance(ref, Mapping) else ref
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _resolve_linked_frontend_manifest_provenance(
    doc: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> str | None:
    fm_raw = _extract_frontend_manifest_path(doc)
    if not fm_raw:
        return None
    fmp_raw = Path(fm_raw)
    if ".." in fmp_raw.parts:
        return None
    if not fmp_raw.is_absolute():
        if base_dir is None:
            return None
        fmp_raw = base_dir / fmp_raw
    fm_doc = _read_json_dict_safe(fmp_raw)
    if fm_doc is None:
        return None
    return _classify_manifest_hand_provenance(fm_doc)


def _read_json_dict_safe(path: Path, *, allow_dotdot: bool = False) -> dict[str, Any] | None:
    if _has_unsafe_symlink_or_traversal(path, allow_dotdot=allow_dotdot):
        return None
    try:
        if path.is_file():
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        return None
    return None


def resolve_hand_reference_provenance(
    *,
    retarget: Mapping[str, Any] | None = None,
    scene: Any | None = None,
    manifest: Mapping[str, Any] | str | None = None,
    manifest_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    request_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Single SSOT resolver distinguishing optical mocap 3D hand GT from monocular/RGB-D hand estimates.

    Returns ``{"provenance": ..., "hand_3d_gt_available": bool, "source": ...}``.
    Never treats monocular RGB or RGB-D HaWoR estimates as ground-truth optical mocap;
    defaults to ``optical_mocap`` only when no non-mocap provenance is declared (legacy compatibility).
    """
    # 1. Explicit scalar/string on retarget.npz (self-describing across remote & local replay!)
    if isinstance(retarget, Mapping) and "hand_reference_provenance" in retarget:
        norm = _normalize_hand_ref_provenance_token(retarget.get("hand_reference_provenance"))
        if norm is not None:
            return {
                "provenance": norm,
                "hand_3d_gt_available": norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                "source": "retarget_npz",
            }

    # 2. Scene config (and legacy scene config reference_layers / ancestor fallback for pre-provenance bundles)
    scene_fallback_paths: list[Path] = []
    if scene is not None:
        scfg = getattr(scene, "config", None)
        if isinstance(scfg, Mapping):
            norm = _classify_manifest_hand_provenance(scfg)
            if norm is None and isinstance(scfg.get("model"), Mapping):
                norm = _classify_manifest_hand_provenance(scfg["model"])
            if norm is not None:
                return {
                    "provenance": norm,
                    "hand_3d_gt_available": norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                    "source": "scene_config",
                }
            linked_norm = _resolve_linked_frontend_manifest_provenance(
                scfg,
                base_dir=Path(config_path).parent if config_path else None,
            )
            if linked_norm is not None:
                return {
                    "provenance": linked_norm,
                    "hand_3d_gt_available": linked_norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                    "source": "scene_config_frontend_manifest",
                }
            # Extract scene model path for legacy ancestor manifest fallback
            m_cfg = scfg.get("model") if isinstance(scfg.get("model"), Mapping) else {}
            m_scene = m_cfg.get("scene")
            if isinstance(m_scene, str) and m_scene.strip():
                scene_fallback_paths.append(Path(m_scene))
        b_obj = getattr(scene, "b", None)
        for attr in ("path", "scene_path", "config_path", "clip_path"):
            val = getattr(scene, attr, None) or (getattr(b_obj, attr, None) if b_obj is not None else None)
            if isinstance(val, (str, Path)) and str(val).strip():
                scene_fallback_paths.append(Path(val))

    # 3. Direct manifest dict or explicit string token (plus linked frontend_manifest.path if readable & safe)
    if isinstance(manifest, str):
        norm = _normalize_hand_ref_provenance_token(manifest)
        if norm is not None:
            return {
                "provenance": norm,
                "hand_3d_gt_available": norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                "source": "explicit_manifest_token",
            }
    elif isinstance(manifest, Mapping):
        norm = _classify_manifest_hand_provenance(manifest)
        if norm is not None:
            return {
                "provenance": norm,
                "hand_3d_gt_available": norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                "source": "manifest_dict",
            }
        base_m = Path(manifest_dir) if manifest_dir is not None else (Path(config_path).parent if config_path else None)
        linked_norm = _resolve_linked_frontend_manifest_provenance(manifest, base_dir=base_m)
        if linked_norm is not None:
            return {
                "provenance": linked_norm,
                "hand_3d_gt_available": linked_norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                "source": "frontend_manifest",
            }

    # 4. Walk config / request / out_dir / legacy scene ancestors for provenance sidecars & manifests
    search_files: list[Path] = []
    for raw_p in (config_path, request_path, *scene_fallback_paths):
        if not raw_p:
            continue
        p = Path(raw_p)
        if _has_unsafe_symlink_or_traversal(p):
            continue
        if p.is_file():
            search_files.append(p)
            base_d = p.parent
        else:
            base_d = p
        for anc in (base_d, base_d.parent, base_d.parent.parent):
            search_files.extend([
                anc / "HAND_REFERENCE_PROVENANCE.json",
                anc / "INPUT_MANIFEST.json",
                anc / "scene" / "INPUT_MANIFEST.json",
                anc / "FRONTEND_MANIFEST.json",
            ])
    if out_dir:
        od = Path(out_dir)
        if not _has_unsafe_symlink_or_traversal(od):
            for anc in (od, od.parent, od.parent.parent):
                search_files.extend([
                    anc / "HAND_REFERENCE_PROVENANCE.json",
                    anc / "INPUT_MANIFEST.json",
                    anc / "scene" / "INPUT_MANIFEST.json",
                    anc / "FRONTEND_MANIFEST.json",
                ])

    seen_p: set[Path] = set()
    for cand in search_files:
        if _has_unsafe_symlink_or_traversal(cand):
            continue
        try:
            res = cand.resolve()
        except OSError:
            continue
        if res in seen_p:
            continue
        seen_p.add(res)
        doc = _read_json_dict_safe(cand)
        if doc is None:
            continue
        norm = _classify_manifest_hand_provenance(doc)
        if norm is not None:
            return {
                "provenance": norm,
                "hand_3d_gt_available": norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                "source": f"file:{res.name}",
            }
        linked_norm = _resolve_linked_frontend_manifest_provenance(doc, base_dir=cand.parent)
        if linked_norm is not None:
            return {
                "provenance": linked_norm,
                "hand_3d_gt_available": linked_norm == HAND_REF_PROVENANCE_OPTICAL_MOCAP,
                "source": "linked_frontend_manifest",
            }

    return {
        "provenance": HAND_REF_PROVENANCE_OPTICAL_MOCAP,
        "hand_3d_gt_available": True,
        "source": "default_optical_mocap",
    }


def _read_retarget_provenance_scalar_safe(ref_path: str | Path | None) -> dict[str, Any] | None:
    """Read only the tiny ``hand_reference_provenance`` scalar from a retarget ``.npz`` archive."""
    if not ref_path:
        return None
    p = Path(str(ref_path))
    if not p.is_file() or p.is_symlink() or p.suffix.lower() != ".npz":
        return None
    try:
        with np.load(p, allow_pickle=False) as npz:
            if "hand_reference_provenance" in npz.files:
                return {"hand_reference_provenance": np.array(npz["hand_reference_provenance"], copy=True)}
    except (OSError, ValueError, KeyError, EOFError):
        return None
    return None


def resolve_hand_reference_provenance_for_tools(
    tools: Any,
    *,
    scene: Any | None = None,
) -> dict[str, Any]:
    """Single SSOT provenance resolver shared identically by ``opening_baseline`` and ``python_bridge``.

    Extracts ``(config_path, ref_path)`` from ``tools._resolve_scene_sources()`` when available alongside
    ``tools._resolved_request_path``, ``tools.root``, and ``scene`` so Pass-2 prompt routing and
    show-evidence gate validation can never diverge on relocated/upgraded bundles or stubbed contexts.
    """
    cfg_p: str | None = None
    ref_p: str | None = None
    if tools is not None and callable(getattr(tools, "_resolve_scene_sources", None)):
        try:
            sources = tools._resolve_scene_sources()
            if isinstance(sources, (list, tuple)) and len(sources) >= 3:
                cfg_p = str(sources[1]) if sources[1] else None
                ref_p = str(sources[2]) if sources[2] else None
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
            pass
    retarget_prov = _read_retarget_provenance_scalar_safe(ref_p)
    return resolve_hand_reference_provenance(
        retarget=retarget_prov,
        config_path=cfg_p,
        request_path=getattr(tools, "_resolved_request_path", None) if tools is not None else None,
        out_dir=getattr(tools, "root", None) if tools is not None else None,
        scene=scene,
    )


__all__ = [
    "HAND_REF_PROVENANCE_MONOCULAR_RGB_ESTIMATED",
    "HAND_REF_PROVENANCE_OPTICAL_MOCAP",
    "HAND_REF_PROVENANCE_RGBD_ESTIMATED",
    "align_quat_hemisphere_wxyz",
    "load_pass1_tracks_from_dict",
    "load_pass1_tracks_from_path",
    "load_pass1_tracks_from_scene",
    "load_video_tracks_from_scene",
    "mat4_to_pos_quat_wxyz",
    "normalize_quat_wxyz",
    "resolve_hand_reference_provenance",
    "resolve_hand_reference_provenance_for_tools",
]
