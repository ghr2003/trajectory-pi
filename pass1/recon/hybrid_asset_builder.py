"""Topology-Aware Hybrid 3D Asset Builder & Single Deferred Stage-E CoACD Engine (R8 SSOT).

Separates programmatic CAD-like synthesis (VLM -> sandboxed Blender 4.5) from feed-forward
neural 3D reconstruction (Hunyuan3D-2.1 / TRELLIS.2) by geometric topology rather than running
every object blindly through neural 3D and discarding 80% afterwards:

  1. ``parametric_blender`` channel (CPU parallel): builds clean flat-bottom / hollow / symmetric
     watertight meshes directly from the best-frame RGB cutout + observed 3D depth PCA extents,
     skipping 6.9 GB neural weight loading when zero ``neural_3d`` objects exist.
  2. ``neural_3d`` channel (GPU on-demand batch): invoked ONLY when ``>= 1`` target requires
     organic / freeform / complex silhouette reconstruction (or when a ``parametric_blender``
     target fails runtime hygiene and falls back fail-closed to neural 3D, or when Stage-C
     visual audit explicitly requests ``escalate_to_neural_3d``).
  3. True CPU+GPU concurrency: when both channels are non-empty, ``parametric_blender`` and
     ``neural_3d`` execute concurrently in Stage C.
  4. Single deferred CoACD (``ensure_final_coacd_hulls``): Stage D (FoundationPose) and Stage E
     (HaWoR) consume visual meshes only; convex collision decomposition runs ONCE per finalized,
     post-global-scale mesh right before Stage F / Stage 3 (hitting R7.19 exact-convex fastpath
     or the shared CoACD cache).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import trimesh

from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    ReconPolicyConfig,
    resolve_physics_gate_params_from_deployment,
)
from pass1.recon.blender_mesh_editor import (
    BlenderMeshEditError,
    BlenderScriptSecurityError,
    audit_blender_script_ast,
    resolve_blender_bin,
    run_blender_mesh_edit,
)
from pass1.recon.contracts import (
    BuiltObjectAsset,
    DiscoveredObject,
    ObjectDiscoveryArtifact,
    SceneGeometryArtifact,
)
from pass1.recon.frame_selector import _assert_within_dir, _safe_filename_token, select_fallback_best_frame
from pass1.recon.scene_geometry import compute_observed_cloud_and_pca
from pass1.scene_adapter.authored_geometry import convex_volume_moments


def _unique_safe_dir_token(
    raw_key: str,
    used_tokens: set[str],
    *,
    prefix: str = "",
    reserved: Sequence[str] = (),
) -> str:
    """Collision-free single-segment directory/file token immune to path traversal and collisions."""
    reserved_set = set(reserved)
    raw = str(raw_key or "").strip()
    base = _safe_filename_token(raw)
    cand_base = f"{prefix}{base}" if prefix else base
    needs_disambig = (
        (raw != base)
        or (cand_base in reserved_set)
        or (cand_base in used_tokens)
    )
    if not needs_disambig:
        used_tokens.add(cand_base)
        return cand_base
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    cand = f"{cand_base}_{digest}"
    suffix = 1
    while cand in used_tokens or cand in reserved_set:
        cand = f"{cand_base}_{digest}_{suffix}"
        suffix += 1
    used_tokens.add(cand)
    return cand


def _validate_mesh_vertices_and_faces(mesh: trimesh.Trimesh, *, label: str) -> np.ndarray:
    """Assert mesh has >= 4 finite 3D vertices and >= 4 faces; return float64 vertices array."""
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{label}: expected trimesh.Trimesh, got {type(mesh).__name__}")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4 or len(faces) < 4:
        raise ValueError(f"{label}: degenerate mesh (verts={verts.shape}, faces={faces.shape})")
    if not bool(np.all(np.isfinite(verts))):
        raise ValueError(f"{label}: mesh contains non-finite (NaN/Inf) vertices")
    return verts


def _export_obj_atomic(mesh: trimesh.Trimesh, dst_obj: Path) -> None:
    """Atomically write an OBJ mesh via a temp ``.tmp.obj`` sibling and ``os.replace``."""
    dst_obj.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_obj.with_name(f".{dst_obj.stem}.tmp.obj")
    try:
        mesh.export(str(tmp_p), file_type="obj")
        os.replace(tmp_p, dst_obj)
    except Exception:
        try:
            if tmp_p.is_file():
                tmp_p.unlink()
        except OSError:
            pass
        raise


def normalize_mesh_to_obj(src_path: Path, dst_obj: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(src_path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    _validate_mesh_vertices_and_faces(mesh, label=f"normalize_mesh_to_obj({src_path})")
    _export_obj_atomic(mesh, dst_obj)
    return mesh


def fit_metric_scale_from_observed_cloud(
    mesh: trimesh.Trimesh,
    obs_pts_world: np.ndarray,
) -> tuple[trimesh.Trimesh, float, str]:
    """Scale & center a normalized generated mesh to match the trimmed metric extent of its observed 3D cloud."""
    m = mesh.copy()
    verts = _validate_mesh_vertices_and_faces(m, label="fit_metric_scale_from_observed_cloud")
    v_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    verts = verts - v_center[None, :]
    m_ext = np.sort(verts.max(axis=0) - verts.min(axis=0))
    m_diag = float(np.linalg.norm(m_ext))
    if not np.isfinite(m_diag) or m_diag < 1e-6:
        raise ValueError("Generated mesh has zero or non-finite extent")

    if len(obs_pts_world) < 30:
        m.vertices = verts
        return m, 1.0, "insufficient_depth_points_unscaled"

    lo = np.percentile(obs_pts_world, 5, axis=0)
    hi = np.percentile(obs_pts_world, 95, axis=0)
    obs_ext = np.maximum(hi - lo, 0.005)
    obs_span = float(np.max(obs_ext))
    mesh_span = float(np.max(m_ext))
    scale = float(np.clip(obs_span / max(mesh_span, 1e-6), 0.01, 5.0))
    m.vertices = verts * scale
    return m, scale, f"observed_3d_cloud_span_p5_p95(pts={len(obs_pts_world)},span={obs_span:.4f}m)"


def fit_metric_scale_from_pca_extents(
    mesh: trimesh.Trimesh,
    pca_extents_m: Sequence[float] | None,
) -> tuple[trimesh.Trimesh, float, str]:
    """Scale & center a normalized generated mesh using precomputed trimmed PCA principal extents."""
    m = mesh.copy()
    verts = _validate_mesh_vertices_and_faces(m, label="fit_metric_scale_from_pca_extents")
    v_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    verts = verts - v_center[None, :]
    m_ext = np.sort(verts.max(axis=0) - verts.min(axis=0))
    mesh_span = float(np.max(m_ext))
    if not np.isfinite(mesh_span) or mesh_span < 1e-6:
        raise ValueError("Generated mesh has zero or non-finite extent")
    if pca_extents_m is None or len(pca_extents_m) != 3:
        m.vertices = verts
        return m, 1.0, "missing_pca_extents_unscaled"
    obs_span = float(max(float(x) for x in pca_extents_m))
    if not np.isfinite(obs_span) or obs_span <= 1e-4:
        m.vertices = verts
        return m, 1.0, "invalid_pca_extents_unscaled"
    scale = float(np.clip(obs_span / max(mesh_span, 1e-6), 0.01, 5.0))
    m.vertices = verts * scale
    return m, scale, f"observed_3d_pca_span(span={obs_span:.4f}m)"


def estimate_mass_from_visual_mesh(
    mesh_path: str | Path,
    deployment: Mapping[str, Any] | None,
) -> float:
    """Zero-CoACD provisional visual-mesh mass estimate (overwritten post-Stage-E by exact hull volume)."""
    phys = resolve_physics_gate_params_from_deployment(deployment)
    lo, hi = float(phys.default_mass_clamp_kg[0]), float(phys.default_mass_clamp_kg[1])
    p = Path(mesh_path)
    if not p.is_file():
        return lo
    vol = 0.0
    try:
        m = trimesh.load(str(p), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        if isinstance(m, trimesh.Trimesh) and len(getattr(m, "vertices", ())) >= 4:
            if m.is_watertight:
                vol = abs(float(getattr(m, "volume", 0.0) or 0.0))
            if not (np.isfinite(vol) and vol > 1e-12):
                vol = abs(float(getattr(m.convex_hull, "volume", 0.0) or 0.0))
    except Exception:
        vol = 0.0
    if not (np.isfinite(vol) and vol > 1e-12):
        return lo
    return float(np.clip(vol * float(phys.default_density_kg_m3), lo, hi))


def compute_mass_from_coacd_hulls(
    hull_paths: Sequence[str | Path],
    deployment: Mapping[str, Any] | None,
) -> float:
    """Compute rigid/part mass from the exact sum of CoACD convex hull volumes (SSOT matching adapter.py)."""
    phys = resolve_physics_gate_params_from_deployment(deployment)
    lo, hi = float(phys.default_mass_clamp_kg[0]), float(phys.default_mass_clamp_kg[1])
    total_vol_m3 = 0.0
    for hp in hull_paths:
        p = Path(hp)
        if not p.is_file():
            continue
        vol_h = 0.0
        try:
            vol_h = float(convex_volume_moments(p)[0])
        except (ValueError, OSError):
            try:
                hm = trimesh.load(str(p), force="mesh", process=False)
                if isinstance(hm, trimesh.Trimesh) and len(getattr(hm, "vertices", ())) >= 4:
                    vol_h = abs(float(getattr(hm.convex_hull, "volume", 0.0) or 0.0))
            except Exception:
                vol_h = 0.0
        if np.isfinite(vol_h) and vol_h > 0.0:
            total_vol_m3 += vol_h
    if total_vol_m3 <= 1e-12:
        return lo
    raw_mass = total_vol_m3 * float(phys.default_density_kg_m3)
    return float(np.clip(raw_mass, lo, hi))


def run_coacd_ssot(
    mesh_obj: Path,
    out_dir: Path,
    deployment: Mapping[str, Any],
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    active_workers: int = 1,
    enable_fidelity_escalation: bool | None = None,
) -> list[str]:
    """Run convex decomposition via the repository's single SSOT CoACD cache engine (coacd_cache.py)."""
    from pass1.scene_adapter.coacd_cache import decompose_mesh_with_ssot_cache

    eff_workers = max(1, int(active_workers))
    eff_escalation = (
        bool(policy.stage_f_coacd_escalation_enabled)
        if enable_fidelity_escalation is None
        else bool(enable_fidelity_escalation)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, _ = decompose_mesh_with_ssot_cache(
        mesh_obj,
        out_dir,
        deployment,
        entity_id=mesh_obj.stem,
        enable_fidelity_escalation=eff_escalation,
        active_workers=eff_workers,
    )
    return [str(p.resolve()) for p in paths]


def generate_neural_meshes_batch(
    items: Sequence[tuple[Path, Path]],
    *,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig,
    work_dir: Path,
    batch_name: str = "mesh_gen_batch.json",
) -> str:
    """Invoke mesh_gen_worker ONCE in batch mode (single 6.9GB model load + quadric decimation)."""
    recon_cfg = deployment.get("recon") if isinstance(deployment.get("recon"), Mapping) else {}
    mesh_py = str(recon_cfg.get("mesh_gen_python") or "")
    backend = str(recon_cfg.get("mesh_gen_backend") or policy.rigid_mesh_backend or "hunyuan3d21").strip().lower()
    worker_script = Path(__file__).resolve().parent / "backends" / "mesh_gen_worker.py"

    if not items:
        return f"{backend}_generated"
    if not mesh_py or not Path(mesh_py).is_file():
        raise FileNotFoundError(
            f"3D mesh generator python not configured or missing: {mesh_py!r}. "
            "Supply pre-built CAD meshes (--meshes) or configure deployment['recon']['mesh_gen_python']."
        )

    batch_json = work_dir / batch_name
    payload = [{"image": str(img_p), "out_obj": str(out_p)} for img_p, out_p in items]
    for _, out_p in items:
        out_p.parent.mkdir(parents=True, exist_ok=True)
    batch_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cmd = [
        mesh_py,
        "-B",
        str(worker_script),
        "--batch-json",
        str(batch_json),
        "--backend",
        backend,
        "--max-faces",
        str(int(policy.mesh_gen_max_faces)),
    ]
    if recon_cfg.get("hy3d_src"):
        cmd.extend(["--hy3d-src", str(recon_cfg["hy3d_src"])])
    if recon_cfg.get("trellis_src"):
        cmd.extend(["--trellis-src", str(recon_cfg["trellis_src"])])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(600, 180 * len(items)))
    missing = [str(out_p) for _, out_p in items if not out_p.is_file()]
    if proc.returncode != 0 or missing:
        raise RuntimeError(
            f"mesh_gen_worker ({backend}) batch failed (exit {proc.returncode}, missing={missing}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return f"{backend}_generated"


def _scale_neural_object_and_parts(
    *,
    obj: DiscoveredObject,
    obj_dir: Path,
    safe_tok: str,
    part_toks: Mapping[str, str],
    raw_obj: Path,
    part_raw_paths: Mapping[tuple[str, str], Path],
    pts_world: np.ndarray,
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    policy: ReconPolicyConfig,
    mesh_source: str,
) -> BuiltObjectAsset:
    oid = obj.entity_id
    final_obj = _assert_within_dir(obj_dir / f"{safe_tok}.obj", obj_dir, label=f"final_obj({oid})")
    raw_mesh = trimesh.load(str(raw_obj), force="mesh", process=False)
    if isinstance(raw_mesh, trimesh.Scene):
        raw_mesh = trimesh.util.concatenate(list(raw_mesh.geometry.values()))
    mesh, scale_applied, scale_basis = fit_metric_scale_from_observed_cloud(raw_mesh, pts_world)
    _export_obj_atomic(mesh, final_obj)

    part_mesh_paths: dict[str, str] = {}
    if obj.kinematic_type == "articulated_1dof" and obj.part_cutout_rgba_paths:
        for pname in obj.part_cutout_rgba_paths.keys():
            p_raw = part_raw_paths.get((oid, pname))
            if p_raw is None or not p_raw.is_file():
                continue
            ptok = part_toks.get(pname) or _safe_filename_token(pname)
            p_fin = _assert_within_dir(
                obj_dir / f"{safe_tok}_{ptok}.obj", obj_dir, label=f"part_obj({oid}:{pname})"
            )
            pm = trimesh.load(str(p_raw), force="mesh", process=False)
            if isinstance(pm, trimesh.Scene):
                pm = trimesh.util.concatenate(list(pm.geometry.values()))
            with np.load(obj.part_mask_npz_paths[pname], allow_pickle=False) as pmz:
                pmasks = np.asarray(pmz["masks"], dtype=bool)
                pobs = np.asarray(pmz["observed_mask"], dtype=bool) if "observed_mask" in pmz else None
            rec_pf = (obj.part_best_frame_indices or {}).get(pname)
            if (
                isinstance(rec_pf, int)
                and not isinstance(rec_pf, bool)
                and 0 <= rec_pf < len(pmasks)
                and int(pmasks[rec_pf].sum()) > 0
            ):
                p_f = int(rec_pf)
            else:
                p_f, _ = select_fallback_best_frame(pmasks, pobs)
            p_w, _ = compute_observed_cloud_and_pca(
                depth_map=depth_maps[p_f],
                K=K,
                T_wc_frame=T_wc[p_f],
                mask=pmasks[p_f],
                policy=policy,
            )
            pm_scaled, _, _ = fit_metric_scale_from_observed_cloud(pm, p_w if len(p_w) else pts_world)
            _export_obj_atomic(pm_scaled, p_fin)
            part_mesh_paths[pname] = str(p_fin)

    return BuiltObjectAsset(
        entity_id=oid,
        mesh_path=str(final_obj),
        mesh_source=mesh_source,
        kinematic_type=obj.kinematic_type,
        coacd_hull_paths=[],
        scale_factor_applied=round(float(scale_applied), 5),
        metric_scale_basis=scale_basis,
        watertight=bool(mesh.is_watertight),
        bbox_extents_m=[round(float(x), 5) for x in (mesh.bounds[1] - mesh.bounds[0]).tolist()],
        part_mesh_paths=part_mesh_paths,
    )


def build_hybrid_stage_c_assets(
    *,
    scene_geom: SceneGeometryArtifact,
    discovery: ObjectDiscoveryArtifact,
    supplied_map: Mapping[str, Path],
    deployment: Mapping[str, Any],
    out_dir: Path,
    track: str,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    neural_batch_runner: Callable[..., str] | None = None,
) -> tuple[list[BuiltObjectAsset], dict[str, Any]]:
    """Build Stage-C visual meshes via topology-routed concurrent channels with zero premature CoACD."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    batch_fn = neural_batch_runner or generate_neural_meshes_batch

    K = np.asarray(scene_geom.K, dtype=np.float64)
    with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)

    # Precompute observed world points + PCA extents per object at its selected best frame.
    obs_pts_by_oid: dict[str, np.ndarray] = {}
    obs_pca_by_oid: dict[str, list[float] | None] = {}
    for obj in discovery.objects:
        oid = obj.entity_id
        with np.load(obj.mask_npz_path, allow_pickle=False) as mz:
            masks = np.asarray(mz["masks"], dtype=bool)
        f_best = int(obj.best_frame_idx)
        pts_w, pca_ext = compute_observed_cloud_and_pca(
            depth_map=depth_maps[f_best],
            K=K,
            T_wc_frame=T_wc[f_best],
            mask=masks[f_best],
            policy=policy,
        )
        obs_pts_by_oid[oid] = pts_w
        obs_pca_by_oid[oid] = pca_ext

    # Partition targets cleanly into CAD bypass / parametric_blender / neural_3d.
    blender_avail = resolve_blender_bin(blender_bin=blender_bin, deployment=deployment) is not None
    parametric_objs: list[DiscoveredObject] = []
    neural_objs: list[DiscoveredObject] = []
    routing_notes: dict[str, dict[str, Any]] = {}

    for obj in discovery.objects:
        oid = obj.entity_id
        if oid in supplied_map:
            routing_notes[oid] = {"channel": "supplied_cad", "reason": "supplied_cad_mesh_bypass"}
            continue
        if (
            str(track) != "mocap"
            and str(obj.geometry_route) == "parametric_blender"
            and isinstance(obj.parametric_bpy_script, str)
            and obj.parametric_bpy_script.strip()
        ):
            if not blender_avail:
                routing_notes[oid] = {
                    "channel": "neural_3d",
                    "requested_route": "parametric_blender",
                    "fallback_reason": "blender_unavailable",
                }
                neural_objs.append(obj)
                continue
            if obs_pca_by_oid.get(oid) is None:
                routing_notes[oid] = {
                    "channel": "neural_3d",
                    "requested_route": "parametric_blender",
                    "fallback_reason": "obs_3d_pca_unavailable_for_hygiene_anchor",
                }
                neural_objs.append(obj)
                continue
            try:
                audit_blender_script_ast(obj.parametric_bpy_script, mode="edit")
            except (BlenderScriptSecurityError, BlenderMeshEditError) as exc:
                routing_notes[oid] = {
                    "channel": "neural_3d",
                    "requested_route": "parametric_blender",
                    "fallback_reason": f"ast_rejected:{str(exc)[:180]}",
                }
                neural_objs.append(obj)
                continue
            routing_notes[oid] = {"channel": "parametric_blender", "obs_3d_pca_m": obs_pca_by_oid[oid]}
            parametric_objs.append(obj)
        else:
            routing_notes[oid] = {"channel": "neural_3d", "requested_route": str(obj.geometry_route)}
            neural_objs.append(obj)

    # Allocate collision-free, traversal-proof single-segment tokens & directories per entity and part.
    used_obj_tokens: set[str] = set()
    safe_tok_by_oid: dict[str, str] = {}
    obj_dir_by_oid: dict[str, Path] = {}
    part_toks_by_oid: dict[str, dict[str, str]] = {}
    for obj in discovery.objects:
        oid = obj.entity_id
        stok = _unique_safe_dir_token(oid, used_obj_tokens, reserved=("asset_audit",))
        odir = _assert_within_dir(out / stok, out, label=f"stage_c_obj_dir({oid})")
        odir.mkdir(parents=True, exist_ok=True)
        safe_tok_by_oid[oid] = stok
        obj_dir_by_oid[oid] = odir
        used_ptoks: set[str] = set()
        part_toks_by_oid[oid] = {
            pname: _unique_safe_dir_token(pname, used_ptoks)
            for pname in (obj.part_cutout_rgba_paths or {}).keys()
        }

    def _collect_neural_items(objs: Sequence[DiscoveredObject]) -> tuple[list[tuple[Path, Path]], dict[str, Path], dict[tuple[str, str], Path]]:
        items: list[tuple[Path, Path]] = []
        raw_by_oid: dict[str, Path] = {}
        part_raws: dict[tuple[str, str], Path] = {}
        for o in objs:
            oid_n = o.entity_id
            stok = safe_tok_by_oid[oid_n]
            odir = obj_dir_by_oid[oid_n]
            r_obj = _assert_within_dir(odir / f"{stok}_raw.obj", odir, label=f"raw_obj({oid_n})")
            raw_by_oid[oid_n] = r_obj
            items.append((Path(o.cutout_rgba_path), r_obj))
            if o.kinematic_type == "articulated_1dof" and o.part_cutout_rgba_paths:
                ptoks = part_toks_by_oid[oid_n]
                for pname, pcut in o.part_cutout_rgba_paths.items():
                    pr = _assert_within_dir(
                        odir / f"{stok}_{ptoks[pname]}_raw.obj",
                        odir,
                        label=f"part_raw_obj({oid_n}:{pname})",
                    )
                    part_raws[(oid_n, pname)] = pr
                    items.append((Path(pcut), pr))
        return items, raw_by_oid, part_raws

    def _run_parametric_one(o: DiscoveredObject) -> tuple[str, BuiltObjectAsset | None, str | None]:
        oid_p = o.entity_id
        stok = safe_tok_by_oid[oid_p]
        odir = obj_dir_by_oid[oid_p]
        fin_obj = _assert_within_dir(odir / f"{stok}.obj", odir, label=f"parametric_obj({oid_p})")
        ref_pca = obs_pca_by_oid[oid_p]
        try:
            res = run_blender_mesh_edit(
                in_obj=None,
                out_obj=fin_obj,
                bpy_script=str(o.parametric_bpy_script),
                deployment=deployment,
                policy=policy,
                blender_bin=blender_bin,
                mesh_source="parametric_blender_created",
                track=str(track),
                entity_id=stok,
                reference_extents_m=ref_pca,
                skip_coacd=True,
            )
            hyg = res["hygiene"]
            return (
                oid_p,
                BuiltObjectAsset(
                    entity_id=oid_p,
                    mesh_path=str(fin_obj),
                    mesh_source="parametric_blender_created",
                    kinematic_type=o.kinematic_type,
                    coacd_hull_paths=[],
                    scale_factor_applied=1.0,
                    metric_scale_basis=f"parametric_blender_from_rgb_pca(obs_pca={ref_pca})",
                    watertight=bool(hyg.get("is_strict_watertight_manifold")),
                    bbox_extents_m=[round(float(x), 5) for x in hyg["extents_m"]],
                    part_mesh_paths={},
                ),
                None,
            )
        except Exception as exc:
            return oid_p, None, f"parametric_blender_runtime_failed:{str(exc)[:240]}"

    def _run_parametric_channel() -> tuple[dict[str, BuiltObjectAsset], list[DiscoveredObject]]:
        ok_map: dict[str, BuiltObjectAsset] = {}
        failed_objs: list[DiscoveredObject] = []
        if not parametric_objs:
            return ok_map, failed_objs
        obj_by_oid = {o.entity_id: o for o in parametric_objs}
        if len(parametric_objs) == 1:
            oid_p, asset_p, err_p = _run_parametric_one(parametric_objs[0])
            if asset_p is not None:
                ok_map[oid_p] = asset_p
            else:
                routing_notes[oid_p]["runtime_fallback_reason"] = err_p
                routing_notes[oid_p]["channel"] = "neural_3d_fallback"
                failed_objs.append(obj_by_oid[oid_p])
            return ok_map, failed_objs

        max_w = min(len(parametric_objs), 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(_run_parametric_one, o) for o in parametric_objs]
            for fut in futs:
                oid_p, asset_p, err_p = fut.result()
                if asset_p is not None:
                    ok_map[oid_p] = asset_p
                else:
                    routing_notes[oid_p]["runtime_fallback_reason"] = err_p
                    routing_notes[oid_p]["channel"] = "neural_3d_fallback"
                    failed_objs.append(obj_by_oid[oid_p])
        return ok_map, failed_objs

    neural_items, neural_raw_by_oid, neural_part_raws = _collect_neural_items(neural_objs)

    def _run_neural_channel() -> str:
        if not neural_items:
            return ""
        return batch_fn(neural_items, deployment=deployment, policy=policy, work_dir=out)

    # Execute parametric_blender (CPU parallel) and neural_3d (GPU batch) CONCURRENTLY when both exist!
    parametric_ok: dict[str, BuiltObjectAsset] = {}
    parametric_failed: list[DiscoveredObject] = []
    neural_mesh_source = ""
    if parametric_objs and neural_items:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ch_pool:
            fut_p = ch_pool.submit(_run_parametric_channel)
            fut_n = ch_pool.submit(_run_neural_channel)
            parametric_ok, parametric_failed = fut_p.result()
            neural_mesh_source = fut_n.result()
    elif parametric_objs:
        parametric_ok, parametric_failed = _run_parametric_channel()
    elif neural_items:
        neural_mesh_source = _run_neural_channel()

    # Fail-closed neural fallback for any parametric targets that failed Blender runtime/hygiene checks.
    fallback_raw_by_oid: dict[str, Path] = {}
    fallback_part_raws: dict[tuple[str, str], Path] = {}
    fallback_mesh_source = ""
    if parametric_failed:
        fb_items, fallback_raw_by_oid, fallback_part_raws = _collect_neural_items(parametric_failed)
        fallback_mesh_source = batch_fn(
            fb_items,
            deployment=deployment,
            policy=policy,
            work_dir=out,
            batch_name="mesh_gen_fallback_batch.json",
        )

    # Assemble BuiltObjectAsset list in exact deterministic discovery.objects order.
    built: list[BuiltObjectAsset] = []
    for obj in discovery.objects:
        oid = obj.entity_id
        stok = safe_tok_by_oid[oid]
        obj_dir = obj_dir_by_oid[oid]
        if oid in supplied_map:
            final_obj = _assert_within_dir(obj_dir / f"{stok}.obj", obj_dir, label=f"cad_obj({oid})")
            mesh = normalize_mesh_to_obj(supplied_map[oid], final_obj)
            built.append(
                BuiltObjectAsset(
                    entity_id=oid,
                    mesh_path=str(final_obj),
                    mesh_source="supplied_cad_mesh",
                    kinematic_type=obj.kinematic_type,
                    coacd_hull_paths=[],
                    scale_factor_applied=1.0,
                    metric_scale_basis="supplied_cad_exact_metres",
                    watertight=bool(mesh.is_watertight),
                    bbox_extents_m=[round(float(x), 5) for x in (mesh.bounds[1] - mesh.bounds[0]).tolist()],
                    part_mesh_paths={},
                )
            )
        elif oid in parametric_ok:
            built.append(parametric_ok[oid])
        elif oid in fallback_raw_by_oid:
            built.append(
                _scale_neural_object_and_parts(
                    obj=obj,
                    obj_dir=obj_dir,
                    safe_tok=stok,
                    part_toks=part_toks_by_oid[oid],
                    raw_obj=fallback_raw_by_oid[oid],
                    part_raw_paths=fallback_part_raws,
                    pts_world=obs_pts_by_oid[oid],
                    depth_maps=depth_maps,
                    K=K,
                    T_wc=T_wc,
                    policy=policy,
                    mesh_source=fallback_mesh_source,
                )
            )
        else:
            built.append(
                _scale_neural_object_and_parts(
                    obj=obj,
                    obj_dir=obj_dir,
                    safe_tok=stok,
                    part_toks=part_toks_by_oid[oid],
                    raw_obj=neural_raw_by_oid[oid],
                    part_raw_paths=neural_part_raws,
                    pts_world=obs_pts_by_oid[oid],
                    depth_maps=depth_maps,
                    K=K,
                    T_wc=T_wc,
                    policy=policy,
                    mesh_source=neural_mesh_source,
                )
            )

    receipt = {
        "schema": "pass1.recon.hybrid_asset_build.v1",
        "neural_model_loaded": bool(neural_items or parametric_failed),
        "parametric_succeeded_count": len(parametric_ok),
        "parametric_fallback_count": len(parametric_failed),
        "neural_primary_count": len(neural_objs),
        "supplied_cad_count": sum(1 for o in discovery.objects if o.entity_id in supplied_map),
        "coacd_deferred_to_stage_e": True,
        "per_object_routing": routing_notes,
    }
    return built, receipt


def escalate_assets_to_neural_3d(
    *,
    escalate_entries: Sequence[dict[str, Any]],
    assets_dir: Path,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    neural_batch_runner: Callable[..., str] | None = None,
) -> dict[str, dict[str, Any]]:
    """On-demand single-batch neural 3D escalation for ``parametric_blender`` assets rejected by visual audit.

    Each entry in ``escalate_entries`` contains:
      ``{"entity_id", "cutout_path", "out_obj", "raw_obj", "obs_pts_world" (optional), "obs_pca_extents_m" (optional)}``.
    """
    if not escalate_entries:
        return {}
    batch_fn = neural_batch_runner or generate_neural_meshes_batch
    items = [(Path(e["cutout_path"]), Path(e["raw_obj"])) for e in escalate_entries]
    raw_src = batch_fn(
        items,
        deployment=deployment,
        policy=policy,
        work_dir=assets_dir,
        batch_name="mesh_gen_escalated_batch.json",
    )
    esc_source = raw_src.replace("_generated", "_escalated_from_rgb_audit") if raw_src.endswith("_generated") else f"{raw_src}_escalated_from_rgb_audit"

    results: dict[str, dict[str, Any]] = {}
    for entry in escalate_entries:
        eid = str(entry["entity_id"])
        raw_p = Path(entry["raw_obj"]).resolve()
        out_p = Path(entry["out_obj"]).resolve()
        try:
            raw_mesh = trimesh.load(str(raw_p), force="mesh", process=False)
            if isinstance(raw_mesh, trimesh.Scene):
                raw_mesh = trimesh.util.concatenate(list(raw_mesh.geometry.values()))
            obs_pts = entry.get("obs_pts_world")
            if obs_pts is not None and len(obs_pts) >= 30:
                mesh, scale_applied, scale_basis = fit_metric_scale_from_observed_cloud(raw_mesh, obs_pts)
            else:
                mesh, scale_applied, scale_basis = fit_metric_scale_from_pca_extents(
                    raw_mesh, entry.get("obs_pca_extents_m")
                )
            _export_obj_atomic(mesh, out_p)
            results[eid] = {
                "mesh_path": str(out_p),
                "mesh_source": esc_source,
                "scale_factor_applied": round(float(scale_applied), 5),
                "metric_scale_basis": f"escalated_neural_3d:{scale_basis}",
                "watertight": bool(mesh.is_watertight),
                "bbox_extents_m": [round(float(x), 5) for x in (mesh.bounds[1] - mesh.bounds[0]).tolist()],
            }
        except Exception as exc:
            results[eid] = {"error": f"escalated_mesh_postprocess_failed:{str(exc)[:240]}"}
    return results


def ensure_final_coacd_hulls(
    *,
    object_ids: Sequence[str],
    object_meshes_final: Mapping[str, str],
    orig_whole_mesh_paths: Mapping[str, str],
    articulated_parts_final: Mapping[str, Sequence[Mapping[str, Any]]],
    deployment: Mapping[str, Any],
    out_dir: Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, dict[str, list[str]]], dict[str, float]]:
    """Single authoritative post-Stage-E CoACD decomposition for ALL finalized visual meshes.

    Deduplicates identical resolved mesh paths (e.g., ``orig_whole == parent``), guarantees
    traversal-proof, collision-free per-job output directories under ``stage_e_final_coacd/``,
    runs SSOT CoACD ONCE in parallel, and computes exact hull-volume masses.
    """
    coacd_root = Path(out_dir).resolve() / "stage_e_final_coacd"
    coacd_root.mkdir(parents=True, exist_ok=True)

    # Deduplicate by resolved visual mesh path while preserving deterministic submission order
    # and guaranteeing collision-free, traversal-proof unique output directories per job.
    unique_jobs: list[tuple[Path, Path]] = []
    seen_paths: dict[Path, Path] = {}
    used_subdirs: set[str] = set()

    def _register(mesh_path_str: str, *, role_prefix: str, key_label: str) -> Path:
        mp = Path(mesh_path_str).resolve()
        if mp not in seen_paths:
            subdir_tok = _unique_safe_dir_token(key_label, used_subdirs, prefix=role_prefix)
            dst = _assert_within_dir(coacd_root / subdir_tok, coacd_root, label=f"coacd_dir({role_prefix}{key_label})")
            seen_paths[mp] = dst
            unique_jobs.append((mp, dst))
        return mp

    parent_keys: dict[str, Path] = {}
    orig_keys: dict[str, Path] = {}
    child_keys: dict[tuple[str, str], Path] = {}

    for oid in object_ids:
        parent_keys[oid] = _register(object_meshes_final[oid], role_prefix="p_", key_label=oid)
        orig_p = orig_whole_mesh_paths.get(oid)
        if orig_p and Path(orig_p).is_file():
            orig_keys[oid] = _register(orig_p, role_prefix="orig_", key_label=oid)
        else:
            orig_keys[oid] = parent_keys[oid]
        for pspec in articulated_parts_final.get(oid) or ():
            pid = str(pspec.get("id") or "part")
            mrec = pspec.get("mesh")
            if isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
                child_keys[(oid, pid)] = _register(
                    str(mrec["path"]),
                    role_prefix="c_",
                    key_label=f"{oid}::{pid}",
                )

    hulls_by_mesh: dict[Path, list[str]] = {}
    eff_escalate = bool(policy.stage_f_coacd_escalation_enabled)
    if len(unique_jobs) == 1:
        mp0, dst0 = unique_jobs[0]
        hulls_by_mesh[mp0] = run_coacd_ssot(
            mp0,
            dst0,
            deployment,
            policy=policy,
            active_workers=1,
            enable_fidelity_escalation=eff_escalate,
        )
    elif len(unique_jobs) > 1:
        max_w = min(len(unique_jobs), 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [
                (
                    mp,
                    pool.submit(
                        run_coacd_ssot,
                        mp,
                        dst,
                        deployment,
                        policy=policy,
                        active_workers=max_w,
                        enable_fidelity_escalation=eff_escalate,
                    ),
                )
                for mp, dst in unique_jobs
            ]
            for mp, fut in futs:
                hulls_by_mesh[mp] = fut.result()

    obj_hulls: dict[str, list[str]] = {}
    orig_hulls: dict[str, list[str]] = {}
    child_hulls: dict[str, dict[str, list[str]]] = {}
    obj_masses: dict[str, float] = {}

    for oid in object_ids:
        ph = list(hulls_by_mesh[parent_keys[oid]])
        obj_hulls[oid] = ph
        orig_hulls[oid] = list(hulls_by_mesh[orig_keys[oid]])
        obj_masses[oid] = compute_mass_from_coacd_hulls(ph, deployment)
        for pspec in articulated_parts_final.get(oid) or ():
            pid = str(pspec.get("id") or "part")
            ck = child_keys.get((oid, pid))
            if ck is not None and ck in hulls_by_mesh:
                ch = list(hulls_by_mesh[ck])
                child_hulls.setdefault(oid, {})[pid] = ch
                if isinstance(pspec.get("mechanism"), dict):
                    pspec["mechanism"]["mass_kg"] = compute_mass_from_coacd_hulls(ch, deployment)

    return obj_hulls, orig_hulls, child_hulls, obj_masses


__all__ = [
    "build_hybrid_stage_c_assets",
    "compute_mass_from_coacd_hulls",
    "compute_observed_cloud_and_pca",
    "ensure_final_coacd_hulls",
    "escalate_assets_to_neural_3d",
    "estimate_mass_from_visual_mesh",
    "fit_metric_scale_from_observed_cloud",
    "fit_metric_scale_from_pca_extents",
    "generate_neural_meshes_batch",
    "normalize_mesh_to_obj",
    "run_coacd_ssot",
]
