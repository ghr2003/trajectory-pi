"""Stage C thin facade: topology-aware hybrid 3D asset builder + visual audit coordination.

Delegates concurrent ``parametric_blender`` / ``neural_3d`` synthesis and single deferred
post-Stage-E CoACD decomposition to ``pass1/recon/hybrid_asset_builder.py`` (SSOT).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from pass1.intake.inspect import MESH_SUFFIXES
from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.intake.router import TrackDecision
from pass1.recon.asset_auditor import (
    apply_asset_audit_rebuilds,
    audit_assets_with_vlm,
    build_asset_audit_cards,
)
from pass1.recon.contracts import BuiltObjectAsset, ObjectDiscoveryArtifact, SceneGeometryArtifact
from pass1.recon.frame_selector import _sanitize_json_value
from pass1.recon.hybrid_asset_builder import (
    build_hybrid_stage_c_assets,
    compute_mass_from_coacd_hulls,
    ensure_final_coacd_hulls,
    estimate_mass_from_visual_mesh,
    fit_metric_scale_from_observed_cloud as _fit_metric_scale_from_observed_cloud,
    generate_neural_meshes_batch as _generate_meshes_batch,
    normalize_mesh_to_obj as _normalize_mesh_to_obj,
    run_coacd_ssot as _run_coacd_ssot,
)


def _resolve_supplied_mesh_map(
    supplied_meshes: str | Path | Mapping[str, Any] | None,
    object_ids: Sequence[str],
) -> dict[str, Path]:
    if supplied_meshes is None:
        return {}
    if isinstance(supplied_meshes, Mapping):
        return {str(k): Path(v).resolve() for k, v in supplied_meshes.items() if Path(v).is_file()}
    p = Path(supplied_meshes).resolve()
    if p.is_file() and p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, Mapping):
            return {str(k): Path(v).resolve() for k, v in doc.items() if Path(v).is_file()}
    if p.is_file() and p.suffix.lower() in MESH_SUFFIXES:
        return {object_ids[0]: p} if object_ids else {}
    if p.is_dir():
        out: dict[str, Path] = {}
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in MESH_SUFFIXES)
        by_stem = {f.stem: f for f in files}
        for oid in object_ids:
            if oid in by_stem:
                out[oid] = by_stem[oid]
        if not out and len(files) == 1 and len(object_ids) == 1:
            out[object_ids[0]] = files[0]
        return out
    return {}


def run_asset_builder_stage(
    *,
    scene_geom: SceneGeometryArtifact,
    discovery: ObjectDiscoveryArtifact,
    track_decision: TrackDecision,
    deployment: Mapping[str, Any],
    out_dir: str | Path,
    supplied_meshes: str | Path | Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    vlm_config: Mapping[str, Any] | None = None,
    vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    skip_inline_vlm: bool = False,
) -> list[BuiltObjectAsset]:
    """Build metric-scale watertight OBJ visual meshes via topology-routed hybrid channels (zero premature CoACD)."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    object_ids = [o.entity_id for o in discovery.objects]
    supplied_map = _resolve_supplied_mesh_map(supplied_meshes, object_ids)

    built, build_receipt = build_hybrid_stage_c_assets(
        scene_geom=scene_geom,
        discovery=discovery,
        supplied_map=supplied_map,
        deployment=deployment,
        out_dir=out,
        track=str(track_decision.track),
        policy=policy,
        blender_bin=blender_bin,
        neural_batch_runner=_generate_meshes_batch,
    )

    tmp_hr = out / ".HYBRID_ASSET_BUILD.json.tmp"
    tmp_hr.write_text(
        json.dumps(_sanitize_json_value(build_receipt), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    tmp_hr.replace(out / "HYBRID_ASSET_BUILD.json")

    built_payload = json.dumps([a.to_dict() for a in built], indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_pre = out / ".BUILT_ASSETS_PRE_AUDIT.json.tmp"
    tmp_pre.write_text(built_payload, encoding="utf-8")
    tmp_pre.replace(out / "BUILT_ASSETS_PRE_AUDIT.json")

    tmp_ba = out / ".BUILT_ASSETS.json.tmp"
    tmp_ba.write_text(built_payload, encoding="utf-8")
    tmp_ba.replace(out / "BUILT_ASSETS.json")

    audit_manifest = build_asset_audit_cards(
        scene_geom=scene_geom,
        discovery=discovery,
        assets=built,
        assets_dir=out,
        policy=policy,
    )
    if (
        bool(policy.asset_audit_vlm_enabled)
        and str(track_decision.track) != "mocap"
        and not skip_inline_vlm
        and bool(audit_manifest.get("targets"))
        and (vlm_runner is not None or vlm_config is not None)
    ):
        audit_res = audit_assets_with_vlm(
            audit_manifest,
            policy=policy,
            vlm_config=vlm_config,
            vlm_runner=vlm_runner,
        )
        built, _ = apply_asset_audit_rebuilds(
            assets_dir=out,
            assets=built,
            audit_doc=audit_res,
            manifest=audit_manifest,
            deployment=deployment,
            policy=policy,
            blender_bin=blender_bin,
            track=str(track_decision.track),
            scene_geom=scene_geom,
            discovery=discovery,
            neural_batch_runner=_generate_meshes_batch,
        )

    return built


__all__ = [
    "_fit_metric_scale_from_observed_cloud",
    "_generate_meshes_batch",
    "_normalize_mesh_to_obj",
    "_resolve_supplied_mesh_map",
    "_run_coacd_ssot",
    "compute_mass_from_coacd_hulls",
    "ensure_final_coacd_hulls",
    "estimate_mass_from_visual_mesh",
    "run_asset_builder_stage",
]
