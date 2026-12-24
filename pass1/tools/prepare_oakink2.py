#!/usr/bin/env python3
"""OakInk2 articulated & rigid mechanism inspection and bundle preparation helper.

Provides deterministic, zero-whitelist discovery of 1-DoF articulated parent-child pairs
in OakInk2 sequences using ``pass1.scene_adapter.mechanism_fit`` and
``pass1.scene_adapter.mobility_check``, outputting clean manifests ready for both
Pass-2 production and isolated Research Lab benchmarking (strictly isolated from 14904).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pass1.scene_adapter.auto_mechanism_discovery import (  # noqa: E402
    AutoMechanismDiscoveryConfig,
    discover_articulated_mechanisms,
)
from pass1.scene_adapter.mechanism_fit import (  # noqa: E402
    DEFAULT_SE3_POS_SCALE_M,
    DEFAULT_SE3_ROT_SCALE_RAD,
    build_part_spec_from_fit,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_oakink2_sequence(pkl_path: str | Path) -> dict[str, Any]:
    """Load an OakInk2 ``anno_preview`` sequence pickle and return aligned per-object SE(3) tracks."""
    p = Path(pkl_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"OakInk2 sequence pickle not found: {p}")
    with p.open("rb") as fh:
        raw = pickle.load(fh)
    obj_list = [str(o) for o in (raw.get("obj_list") or ())]
    obj_transf = raw.get("obj_transf") or {}
    if not obj_list or not isinstance(obj_transf, Mapping):
        raise ValueError(f"OakInk2 sequence {p} missing obj_list or obj_transf")

    frame_sets = []
    for oid in obj_list:
        tr = obj_transf.get(oid)
        if isinstance(tr, Mapping) and tr:
            frame_sets.append(set(int(k) for k in tr.keys()))
    if not frame_sets:
        raise ValueError(f"No object transforms found in {p}")
    common_frames = sorted(set.intersection(*frame_sets))
    if len(common_frames) < 4:
        raise ValueError(f"Too few common object frames ({len(common_frames)}) in {p}")

    poses_by_obj: dict[str, np.ndarray] = {}
    for oid in obj_list:
        if oid not in obj_transf or not isinstance(obj_transf[oid], Mapping):
            raise ValueError(f"OakInk2 sequence {p} missing obj_transf entry for object {oid!r}")
        tr = obj_transf[oid]
        mats = np.stack([np.asarray(tr[f], dtype=np.float64).reshape(4, 4) for f in common_frames], axis=0)
        poses_by_obj[oid] = mats

    return {
        "source_path": str(p),
        "sequence_stem": p.stem,
        "frame_ids": np.asarray(common_frames, dtype=np.int64),
        "object_ids": obj_list,
        "poses_by_obj": poses_by_obj,
    }


def detect_articulated_pairs(
    poses_by_obj: Mapping[str, np.ndarray],
    *,
    meshes_by_obj: Mapping[str, Any] | None = None,
    max_hinge_rms_pos_m: float = 0.015,
    max_hinge_rms_rot_rad: float = 0.08,
    max_slide_rms_pos_m: float = 0.015,
    max_slide_rms_rot_rad: float = 0.08,
    min_hinge_rad: float = 0.15,
    min_slide_m: float = 0.02,
    pos_scale_m: float = DEFAULT_SE3_POS_SCALE_M,
    rot_scale_rad: float = DEFAULT_SE3_ROT_SCALE_RAD,
    sample_stride: int = 1,
) -> list[dict[str, Any]]:
    """Discover genuine 1-DoF passive hinge/slide parent-child pairs via the Layer-A SSOT.

    Delegates directly to ``pass1.scene_adapter.auto_mechanism_discovery.discover_articulated_mechanisms``
    (zero duplicated pairwise discovery logic). When ``meshes_by_obj`` is provided, all 4
    first-principles geometric gates (surface proximity, dual RMS+P99+MAX residuals, axis
    AABB locality, and mass provenance) are enforced; when omitted, SE(3)-only discovery
    enforces dual residuals and tree uniqueness.
    """
    cfg = AutoMechanismDiscoveryConfig(
        pos_scale_m=float(pos_scale_m),
        rot_scale_rad=float(rot_scale_rad),
        min_hinge_rad=float(min_hinge_rad),
        min_slide_m=float(min_slide_m),
        max_hinge_rms_pos_m=float(max_hinge_rms_pos_m),
        max_hinge_p99_pos_m=max(0.025, 2.0 * float(max_hinge_rms_pos_m)),
        max_hinge_max_pos_m=max(0.035, 2.5 * float(max_hinge_rms_pos_m)),
        max_hinge_rms_rot_rad=float(max_hinge_rms_rot_rad),
        max_hinge_p99_rot_rad=max(0.12, 2.0 * float(max_hinge_rms_rot_rad)),
        max_hinge_max_rot_rad=max(0.16, 2.5 * float(max_hinge_rms_rot_rad)),
        max_slide_rms_pos_m=float(max_slide_rms_pos_m),
        max_slide_p99_pos_m=max(0.025, 2.0 * float(max_slide_rms_pos_m)),
        max_slide_max_pos_m=max(0.035, 2.5 * float(max_slide_rms_pos_m)),
        max_slide_rms_rot_rad=float(max_slide_rms_rot_rad),
        max_slide_p99_rot_rad=max(0.12, 2.0 * float(max_slide_rms_rot_rad)),
        max_slide_max_rot_rad=max(0.16, 2.5 * float(max_slide_rms_rot_rad)),
        require_mesh_for_high_conf=bool(meshes_by_obj is not None),
    )
    report = discover_articulated_mechanisms(
        poses_by_obj,
        meshes_by_obj=meshes_by_obj,
        config=cfg,
        sample_stride=max(1, int(sample_stride)),
    )
    out: list[dict[str, Any]] = []
    for rec in sorted(report["accepted_high_conf"], key=lambda r: r["child_id"]):
        fit = rec["fit"]
        t0 = np.asarray(fit["T_parent_child_zero"], dtype=np.float64)
        kind = str(rec["joint_type"])
        if kind == "hinge":
            piv_p = t0[:3, :3] @ np.asarray(fit["pivot_child_m"], dtype=np.float64) + t0[:3, 3]
            lever_m = float(np.linalg.norm(piv_p))
        else:
            lever_m = float(np.linalg.norm(t0[:3, 3]))
        rep = fit["fit_report"]
        parent_err_m = float(rep["rms_pos_err_m"]) + lever_m * float(rep["rms_rot_err_rad"])
        out.append(
            {
                "parent_id": rec["parent_id"],
                "child_id": rec["child_id"],
                "joint_type": kind,
                "parent_lever_m": round(lever_m, 5),
                "parent_selection_err_m": round(parent_err_m, 6),
                "parent_world_motion": rec["parent_world_motion"],
                "child_world_motion": rec["child_world_motion"],
                "gates": rec["gates"],
                "fit": fit,
            }
        )
    return out


def export_oakink2_mechanism_manifest(
    pkl_path: str | Path,
    out_dir: str | Path,
    *,
    mesh_by_object: Mapping[str, str | Path] | None = None,
    mass_by_object_kg: Mapping[str, float] | None = None,
    sample_stride: int = 5,
) -> dict[str, Any]:
    """Inspect an OakInk2 sequence and write a deterministic mechanism + surface-benchmark manifest."""
    seq = load_oakink2_sequence(pkl_path)
    pairs = detect_articulated_pairs(
        seq["poses_by_obj"],
        meshes_by_obj=mesh_by_object,
        sample_stride=sample_stride,
    )
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    mech_records: list[dict[str, Any]] = []
    q_ref_arrays: dict[str, np.ndarray] = {}
    for idx, pair in enumerate(pairs):
        fit = pair["fit"]
        part_key = f"{pair['parent_id']}__{pair['child_id']}"
        q_ref_arrays[f"q_ref_{idx}"] = np.asarray(fit["q_ref"], dtype=np.float64)
        rec: dict[str, Any] = {
            "index": idx,
            "parent_id": pair["parent_id"],
            "child_id": pair["child_id"],
            "joint_type": pair["joint_type"],
            "axis_child": np.asarray(fit["axis_child"], dtype=np.float64).tolist(),
            "pivot_child_m": np.asarray(fit["pivot_child_m"], dtype=np.float64).tolist(),
            "observed_range": list(fit["observed_range"]),
            "T_parent_child_zero": np.asarray(fit["T_parent_child_zero"], dtype=np.float64).tolist(),
            "fit_report": dict(fit["fit_report"]),
            "parent_world_motion": pair["parent_world_motion"],
            "child_world_motion": pair["child_world_motion"],
            "q_ref_key": f"q_ref_{idx}",
        }
        if (
            mesh_by_object
            and pair["child_id"] in mesh_by_object
            and mass_by_object_kg
            and pair["child_id"] in mass_by_object_kg
        ):
            mesh_p = Path(mesh_by_object[pair["child_id"]]).resolve()
            mass_kg = float(mass_by_object_kg[pair["child_id"]])
            rec["part_spec"] = build_part_spec_from_fit(
                f"part_{idx}",
                fit,
                mesh_path=str(mesh_p),
                mesh_sha256=_sha256_file(mesh_p),
                mass_kg=mass_kg,
                source_basis=f"OakInk2 sequence {seq['sequence_stem']} relative SE(3) fit ({part_key})",
            )
        mech_records.append(rec)

    npz_path = out_root / "MECHANISM_QREF.npz"
    np.savez_compressed(npz_path, frame_ids=seq["frame_ids"], **q_ref_arrays)
    manifest = {
        "schema": "oakink2_mechanism_manifest.v1",
        "source_path": seq["source_path"],
        "sequence_stem": seq["sequence_stem"],
        "n_frames": int(len(seq["frame_ids"])),
        "object_ids": seq["object_ids"],
        "articulated_mechanisms": mech_records,
        "q_ref_npz": str(npz_path),
        "q_ref_npz_sha256": _sha256_file(npz_path),
        "isolation_tag": "oakink2_benchmark_non_14904",
    }
    manifest_path = out_root / "OAKINK2_MECHANISM_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and export OakInk2 articulated mechanism manifests.")
    parser.add_argument("--pkl", required=True, help="Path to OakInk2 anno_preview sequence .pkl")
    parser.add_argument("--out", required=True, help="Output directory for manifest and q_ref arrays")
    parser.add_argument("--stride", type=int, default=5, help="Detection subsample stride before full-rate refit")
    args = parser.parse_args(argv)
    doc = export_oakink2_mechanism_manifest(args.pkl, args.out, sample_stride=args.stride)
    print(json.dumps({k: v for k, v in doc.items() if k != "articulated_mechanisms"}, indent=2))
    print(f"Detected {len(doc['articulated_mechanisms'])} articulated mechanism(s).")
    for m in doc["articulated_mechanisms"]:
        print(
            f"  [{m['index']}] {m['parent_id']} -> {m['child_id']} ({m['joint_type']}): "
            f"range={m['observed_range']} rms_pos={m['fit_report']['rms_pos_err_m']*1e3:.2f}mm "
            f"rms_rot={np.degrees(m['fit_report']['rms_rot_err_rad']):.2f}deg"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
