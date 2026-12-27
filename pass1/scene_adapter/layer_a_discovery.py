"""Single-source-of-truth (SSOT) Layer-A mechanism & rigid-attachment discovery orchestrator.

Unifies the full Layer-A discovery pipeline shared by ``pass1.frontend.mocap_frontend`` and
``pass1.tools.geometry_preflight`` so both entrypoints ALWAYS produce identical observability
audits, 1-DoF articulated mechanisms, static rigid attachments, ambiguity filtering, and JSON
artifacts with zero duplicated orchestration logic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .auto_mechanism_discovery import (
    VALID_AMBIGUOUS_POLICIES,
    AutoMechanismDiscoveryConfig,
    discover_articulated_mechanisms,
    resolve_deployment_mass_priors,
)
from .rigid_attachment import RigidAttachmentConfig, discover_rigid_attachments
from .track_observability import (
    TrackObservabilityConfig,
    audit_track_observability,
    serialize_observability_audit,
)


def _write_json_canonical(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def run_layer_a_mechanism_discovery(
    *,
    object_ids: Sequence[str],
    shifted_obj_poses: np.ndarray,
    meshes_by_obj: Mapping[str, Any],
    timestamps: np.ndarray | None = None,
    z_table_m: float = 0.0,
    explicit_masses_kg: Mapping[str, float] | None = None,
    physics_cfg: Mapping[str, Any] | None = None,
    contact: np.ndarray | None = None,
    hand_keypoints_21: np.ndarray | None = None,
    object_valid: np.ndarray | None = None,
    ambiguous_mechanism_policy: str = "fail_closed",
    artifact_dir: Path | None = None,
    auto_config: AutoMechanismDiscoveryConfig | None = None,
    rigid_config: RigidAttachmentConfig | None = None,
    observability_config: TrackObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Run unified Layer-A discovery: track observability -> 1-DoF mechanisms -> rigid attachments.

    Strictly read-only with respect to ``shifted_obj_poses`` (never mutates source trajectories).
    When ``artifact_dir`` is provided, writes ``TRACK_OBSERVABILITY_AUDIT.json``,
    ``AUTO_MECHANISM_REPORT.json``, and ``MECHANISM_SPEC.json`` before enforcing
    ``ambiguous_mechanism_policy`` so diagnostics remain inspectable on fail-closed exits.
    """
    if ambiguous_mechanism_policy not in VALID_AMBIGUOUS_POLICIES:
        raise ValueError(
            f"Unsupported ambiguous_mechanism_policy={ambiguous_mechanism_policy!r}; "
            f"expected one of {VALID_AMBIGUOUS_POLICIES}"
        )

    oids = [str(o) for o in object_ids]
    poses_arr = np.asarray(shifted_obj_poses, dtype=np.float64)
    priors = resolve_deployment_mass_priors(physics_cfg if isinstance(physics_cfg, Mapping) else None)
    poses_map = {oid: poses_arr[:, oi] for oi, oid in enumerate(oids)}

    obs_audit = audit_track_observability(
        oids,
        poses_arr,
        object_valid=object_valid,
        timestamps=timestamps,
        config=observability_config,
    )
    auto_report = discover_articulated_mechanisms(
        poses_map,
        meshes_by_obj=meshes_by_obj,
        config=auto_config,
        explicit_masses_kg=explicit_masses_kg,
        density_kg_m3=priors["density_kg_m3"] if priors["default_mass_mode"] != "fixed" else None,
        mass_clamp_kg=priors["mass_clamp_kg"],
        fallback_mass_kg=priors["fallback_mass_kg"],
        timestamps=timestamps,
        contact=contact,
        hand_keypoints_21=hand_keypoints_21,
        object_valid=object_valid,
        object_order=oids,
        observability_audit=obs_audit,
        observability_config=observability_config,
    )

    claimed_1dof_children = [
        str(m["child_id"]) for m in auto_report["mechanism_spec"]["articulated_mechanisms"]
    ]
    claimed_1dof_parents = [
        str(m["parent_id"]) for m in auto_report["mechanism_spec"]["articulated_mechanisms"]
    ]
    rigid_attach_report = discover_rigid_attachments(
        oids,
        poses_arr,
        meshes_by_obj=meshes_by_obj,
        timestamps=timestamps,
        z_table_m=float(z_table_m),
        contact=contact,
        hand_keypoints_21=hand_keypoints_21,
        claimed_children=claimed_1dof_children,
        claimed_parents=claimed_1dof_parents,
        physics_cfg=physics_cfg,
        config=rigid_config,
        object_valid=object_valid,
        observability_audit=obs_audit,
        observability_config=observability_config,
    )

    auto_report["rigid_attachments"] = rigid_attach_report
    if rigid_attach_report["attachment_specs"]:
        auto_report["mechanism_spec"]["articulated_mechanisms"].extend(
            rigid_attach_report["attachment_specs"]
        )
        # Remove newly rigidly attached pairs from ambiguous_pairs so they are not double-flagged.
        attached_keys = {
            (str(r["parent_id"]), str(r["child_id"])) for r in rigid_attach_report["attachment_specs"]
        }
        auto_report["ambiguous_pairs"] = [
            p
            for p in auto_report["ambiguous_pairs"]
            if (str(p.get("parent_id")), str(p.get("child_id"))) not in attached_keys
            and (str(p.get("child_id")), str(p.get("parent_id"))) not in attached_keys
        ]
        if isinstance(auto_report.get("counts"), dict):
            auto_report["counts"]["ambiguous"] = int(len(auto_report["ambiguous_pairs"]))

    obs_audit_serializable = serialize_observability_audit(obs_audit)
    serializable_report = {k: v for k, v in auto_report.items() if k != "accepted_high_conf"}
    serializable_report["accepted_high_conf"] = [
        {k: v for k, v in r.items() if k != "fit"} for r in auto_report["accepted_high_conf"]
    ]

    artifact_paths: dict[str, Path] = {}
    if artifact_dir is not None:
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        obs_audit_path = out_dir / "TRACK_OBSERVABILITY_AUDIT.json"
        auto_report_path = out_dir / "AUTO_MECHANISM_REPORT.json"
        mech_spec_path = out_dir / "MECHANISM_SPEC.json"
        _write_json_canonical(obs_audit_path, obs_audit_serializable)
        _write_json_canonical(auto_report_path, serializable_report)
        _write_json_canonical(mech_spec_path, auto_report["mechanism_spec"])
        artifact_paths = {
            "track_observability_audit": obs_audit_path,
            "auto_mechanism_report": auto_report_path,
            "mechanism_spec": mech_spec_path,
        }

    ambiguous_pairs = list(auto_report["ambiguous_pairs"])
    if ambiguous_pairs and ambiguous_mechanism_policy == "fail_closed":
        pairs_lbl = [f"{p['parent_id']}->{p['child_id']}" for p in ambiguous_pairs]
        report_hint = str(artifact_paths["auto_mechanism_report"]) if "auto_mechanism_report" in artifact_paths else "AUTO_MECHANISM_REPORT.json"
        raise ValueError(
            f"Ambiguous articulated mechanism candidates {pairs_lbl} require adjudication "
            f"(ambiguous_mechanism_policy='fail_closed'); inspect {report_hint}"
        )

    return {
        "observability_audit": obs_audit,
        "observability_audit_serializable": obs_audit_serializable,
        "auto_report": auto_report,
        "rigid_attachments": rigid_attach_report,
        "mechanism_specs": list(auto_report["mechanism_spec"]["articulated_mechanisms"]),
        "ambiguous_pairs": ambiguous_pairs,
        "artifact_paths": artifact_paths,
    }


__all__ = ["run_layer_a_mechanism_discovery"]
