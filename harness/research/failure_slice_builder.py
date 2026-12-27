"""Three-tier fast progressive screening builder for Research Lab V3.1.

Constructs:
  - **Tier-0 ``dev``**: 3–4 real failure short slices (1.5–2.5 s) extracted from historical production runs
    with ZERO ``controls_passed.npz`` (no answer leakage!) + anonymized ``<lab_root>/public/history/DEV_FAILURE_PANORAMA.json``
    verified by ``verify_no_tail_leakage`` to contain 0 blind_val/sealed/facility_check tokens.
  - **Tier-1 ``blind_val``**: 3 orthogonal unseen-mechanism short slices (e.g. slide / hinge / rigid)
    for fast regression-early-stop screening.
  - **Tier-2 ``sealed``**: remaining unseen full-clip tasks + 1 isolated ``private/`` ``role="facility_check"``
    calibration case so ``PREFLIGHT.json`` preserves ``ready_for_unseen_transfer=True``.

Every slice is verified via ``load_verified_checkpoint``, ``slice_controls_strict``, W0 replay
(asserting ``negative_qualified is False``), and ``check_cross_split_source_isolation``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from core.sim.bimanual import Scene
from harness.research.cases import (
    load_verified_checkpoint,
    slice_controls_strict,
    verify_no_tail_leakage,
)
from pass1.clip_preflight import check_cross_split_source_isolation
from workbench.native_eval import eval_native_batch

DEV_FAILURE_PANORAMA_SCHEMA = "trajectory.dev_failure_panorama.v1"


def _w0_check_negative_unqualified(
    scene: Scene,
    ckpt: Mapping[str, Any],
    sliced_controls_npz: Path,
    window_s: tuple[float, float],
    *,
    batch_root: Path,
    clip_path: Path | None = None,
    config_path: Path | None = None,
    reference_path: Path | None = None,
    observer_path: Path | None = None,
    evaluation_contract_path: Path | None = None,
) -> dict[str, Any]:
    """Replay sliced draft controls on clean W0 and return qualification + first_failure summary."""
    with np.load(sliced_controls_npz, allow_pickle=False) as z:
        dense = {k: np.array(z[k], copy=True) for k in z.files}
    start_state = np.asarray(ckpt["integration_state"], dtype=np.float64).reshape(-1)
    start_step = int(ckpt["native_step"])
    if observer_path is not None:
        from harness.research.eval_contract import build_research_contract_evaluator

        ev, _ = build_research_contract_evaluator(
            clip_path=str(clip_path),
            config_path=str(config_path),
            reference_path=str(reference_path),
            observer_path=str(observer_path),
            evaluation_contract_path=str(evaluation_contract_path) if evaluation_contract_path is not None else None,
            start_state=start_state,
            start_step=start_step,
            window_s=window_s,
        )
        raw_res = ev(dense, window_s=window_s, scene=scene, stop_on_failure=True, use_prefix_cache=False)
        ff = raw_res.get("first_failure")
        ff_dict = dict(ff) if isinstance(ff, Mapping) else {}
        return {
            "negative_qualified": bool(raw_res.get("qualified", False)),
            "horizon_complete": bool(raw_res.get("horizon_complete", False)),
            "max_valid_time_s": float(raw_res.get("max_valid_time_s", window_s[0])),
            "first_failure": ff_dict,
        }
    br = eval_native_batch(
        [dense],
        batch_root=batch_root,
        window_s=window_s,
        stop_on_failure=True,
        scene=scene,
        start_step=start_step,
        start_state=start_state,
        max_workers=1,
        use_prefix_cache=False,
    )
    row = br.rows[0]
    ff = getattr(row, "first_failure", None)
    ff_dict = dict(ff) if isinstance(ff, Mapping) else {}
    return {
        "negative_qualified": bool(getattr(row, "qualified", False)),
        "horizon_complete": bool(getattr(row, "horizon_complete", False)),
        "max_valid_time_s": float(getattr(row, "max_valid_time_s", window_s[0])),
        "first_failure": ff_dict,
    }


def extract_failure_slice_from_run(
    *,
    case_id: str,
    role: str,
    run_dir: str | Path,
    clip_path: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
    checkpoint_path: str | Path,
    negative_candidate_dir: str | Path,
    source_sequence_id: str,
    source_video_family_id: str,
    observer_path: str | Path | None = None,
    evaluation_contract_path: str | Path | None = None,
    mechanism_tag: str = "rigid",
    min_dur_s: float = 1.5,
    max_dur_s: float = 2.5,
    target_end_reference_time_s: float | None = None,
    verify_negative_fails_w0: bool = True,
    tmp_work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build and verify a short 1.5–2.5 s failure slice spec from an existing production run."""
    role_l = str(role).strip().lower()
    if role_l not in ("dev", "blind_val", "sealed", "facility_check"):
        raise ValueError(f"Unsupported slice role: {role!r}")

    clip_p = Path(clip_path).resolve()
    cfg_p = Path(config_path).resolve()
    ref_p = Path(reference_path).resolve()
    ckpt_p = Path(checkpoint_path).resolve()
    obs_p = Path(observer_path).resolve() if observer_path is not None else None
    evc_p = Path(evaluation_contract_path).resolve() if evaluation_contract_path is not None else None
    neg_dir = Path(negative_candidate_dir).resolve()
    neg_ctrl_p = neg_dir / "CONTROLS.npz"
    if not neg_ctrl_p.is_file():
        raise FileNotFoundError(f"Missing negative CONTROLS.npz under {neg_dir}")
    if obs_p is not None and not obs_p.is_file():
        raise FileNotFoundError(f"Missing observer_path: {obs_p}")
    if evc_p is not None and not evc_p.is_file():
        raise FileNotFoundError(f"Missing evaluation_contract_path: {evc_p}")

    scene = Scene(str(clip_p), str(cfg_p), str(ref_p))
    ckpt = load_verified_checkpoint(ckpt_p, scene=scene)
    start_ref_s = float(ckpt["reference_time_s"])

    with np.load(neg_ctrl_p, allow_pickle=False) as cz:
        ref_t = np.asarray(cz["reference_time_s"], dtype=np.float64).reshape(-1)
    avail_end_s = float(ref_t[-1])

    if target_end_reference_time_s is not None:
        end_ref_s = float(target_end_reference_time_s)
    else:
        desired_dur = min(float(max_dur_s), max(float(min_dur_s), min(2.0, avail_end_s - start_ref_s)))
        end_ref_s = min(avail_end_s, start_ref_s + desired_dur)

    if end_ref_s <= start_ref_s + 0.1:
        raise ValueError(
            f"Slice window degenerate for {case_id!r}: start={start_ref_s:.3f}s, end={end_ref_s:.3f}s, avail_end={avail_end_s:.3f}s"
        )

    import tempfile

    with tempfile.TemporaryDirectory(prefix=f"slice_chk_{case_id}_", dir=str(tmp_work_dir) if tmp_work_dir else None) as td:
        sliced_out = Path(td) / "DRAFT_CONTROLS.npz"
        slice_info = slice_controls_strict(
            neg_ctrl_p,
            start_actual_time_s=float(ckpt["actual_time_s"]),
            start_reference_time_s=start_ref_s,
            end_reference_time_s=end_ref_s,
            out_npz=sliced_out,
        )
        w0_res = _w0_check_negative_unqualified(
            scene,
            ckpt,
            sliced_out,
            window_s=(start_ref_s, float(slice_info["reference_window_s"][1])),
            batch_root=Path(td) / "batches",
            clip_path=clip_p,
            config_path=cfg_p,
            reference_path=ref_p,
            observer_path=obs_p,
            evaluation_contract_path=evc_p,
        )

    if verify_negative_fails_w0 and w0_res["negative_qualified"]:
        raise ValueError(
            f"Slice {case_id!r} draft controls already passed W0 (negative_qualified=True); "
            f"failure slice requires a real failing window!"
        )

    ff = w0_res.get("first_failure") or {}
    cond_raw = str(ff.get("condition_id") or ff.get("status") or "unknown").split(":", 1)[0].strip()

    spec: dict[str, Any] = {
        "case_id": str(case_id),
        "role": role_l,
        "clip_path": str(clip_p),
        "config_path": str(cfg_p),
        "reference_path": str(ref_p),
        "checkpoint_path": str(ckpt_p),
        "expected_state_sha256": str(ckpt["state_sha256"]),
        "expected_native_step": int(ckpt["native_step"]),
        "negative_candidate_dir": str(neg_dir),
        "end_reference_time_s": float(slice_info["reference_window_s"][1]),
        "source_sequence_id": str(source_sequence_id),
        "source_video_family_id": str(source_video_family_id),
        "mechanism_tag": str(mechanism_tag),
        "slice_duration_s": round(float(slice_info["reference_window_s"][1]) - start_ref_s, 4),
        "n_control_steps": int(slice_info["n_control_steps"]),
        "w0_draft_check": {
            "negative_qualified": bool(w0_res["negative_qualified"]),
            "max_valid_time_s": round(float(w0_res["max_valid_time_s"]), 4),
            "first_failure_condition": cond_raw,
        },
        "source_run_dir": str(Path(run_dir).resolve()),
    }
    if obs_p is not None:
        spec["observer_path"] = str(obs_p)
    if evc_p is not None:
        spec["evaluation_contract_path"] = str(evc_p)
    # Tier-0 dev slices MUST NEVER carry positive_candidate_dir or positive_controls_npz!
    return spec


def build_dev_failure_panorama(
    dev_slices: Sequence[Mapping[str, Any]],
    *,
    out_json_path: str | Path,
    forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Write anonymized ``<lab_root>/public/history/DEV_FAILURE_PANORAMA.json`` and verify 0 held-out leakage.

    Relies exclusively on Tier-0 dev slice summaries (ZERO ``controls_passed.npz``, ZERO ``physical_corpus/``).
    """
    out_p = Path(out_json_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cond_hist: dict[str, int] = {}
    mech_hist: dict[str, int] = {}
    durations: list[float] = []
    slice_summaries: list[dict[str, Any]] = []

    for sl in dev_slices:
        if str(sl.get("role") or "").strip().lower() != "dev":
            raise ValueError(f"DEV_FAILURE_PANORAMA only accepts role='dev' slices, got {sl.get('role')!r}")
        if sl.get("positive_candidate_dir") or sl.get("positive_controls_npz"):
            raise ValueError(f"Tier-0 dev slice {sl.get('case_id')!r} must NOT attach positive controls!")
        w0 = sl.get("w0_draft_check") if isinstance(sl.get("w0_draft_check"), Mapping) else {}
        cond = str(w0.get("first_failure_condition") or "unknown").split(":", 1)[0].strip() or "unknown"
        mech = str(sl.get("mechanism_tag") or "rigid").strip().lower()
        dur = float(sl.get("slice_duration_s") or 0.0)
        cond_hist[cond] = cond_hist.get(cond, 0) + 1
        mech_hist[mech] = mech_hist.get(mech, 0) + 1
        if dur > 0.0:
            durations.append(dur)
        slice_summaries.append(
            {
                "case_id": str(sl["case_id"]),
                "mechanism_tag": mech,
                "slice_duration_s": round(dur, 4),
                "n_control_steps": int(sl.get("n_control_steps") or 0),
                "w0_draft_qualified": bool(w0.get("negative_qualified", False)),
                "w0_draft_max_valid_time_s": w0.get("max_valid_time_s"),
                "first_failure_condition": cond,
            }
        )

    panorama: dict[str, Any] = {
        "schema": DEV_FAILURE_PANORAMA_SCHEMA,
        "n_dev_slices": len(slice_summaries),
        "has_positive_reference_solutions": False,
        "failure_condition_histogram": dict(sorted(cond_hist.items())),
        "mechanism_histogram": dict(sorted(mech_hist.items())),
        "slice_duration_s_range": [round(min(durations), 3), round(max(durations), 3)] if durations else None,
        "dev_slices": slice_summaries,
    }
    out_p.write_text(json.dumps(panorama, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Fail-closed leakage verification using SSOT verify_no_tail_leakage
    clean_tokens = [str(t).strip() for t in forbidden_tokens if isinstance(t, str) and len(str(t).strip()) >= 3]
    leak = verify_no_tail_leakage(
        out_p.parent,
        max_reference_time_s=1e9,
        forbidden_tokens=clean_tokens,
    )
    if not leak["ok"]:
        out_p.unlink(missing_ok=True)
        raise PermissionError(
            f"DEV_FAILURE_PANORAMA leakage check failed ({len(leak['violations'])} violations): {leak['violations'][:5]}"
        )
    return panorama


def build_three_tier_lab_manifest(
    *,
    dev_slices: Sequence[Mapping[str, Any]],
    blind_val_slices: Sequence[Mapping[str, Any]],
    sealed_cases: Sequence[Mapping[str, Any]],
    facility_check_case: Mapping[str, Any] | None,
    out_manifest_path: str | Path,
    public_history_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble and cross-split-verify the 3-tier Research Lab V3.1 manifest + ``DEV_FAILURE_PANORAMA.json``."""
    all_cases: list[dict[str, Any]] = []
    for sl in dev_slices:
        row = dict(sl)
        row["role"] = "dev"
        if row.get("positive_candidate_dir") or row.get("positive_controls_npz"):
            raise ValueError(f"Tier-0 dev case {row.get('case_id')!r} cannot contain positive controls")
        all_cases.append(row)

    for sl in blind_val_slices:
        row = dict(sl)
        row["role"] = "blind_val"
        all_cases.append(row)

    for sc in sealed_cases:
        row = dict(sc)
        row["role"] = "sealed"
        all_cases.append(row)

    if facility_check_case is not None:
        fc = dict(facility_check_case)
        fc["role"] = "facility_check"
        if not (fc.get("positive_candidate_dir") or fc.get("positive_controls_npz")):
            raise ValueError("facility_check calibration case requires positive_candidate_dir or positive_controls_npz")
        all_cases.append(fc)

    # Enforce strict source-sequence & video-family isolation across dev / blind_val / sealed
    iso = check_cross_split_source_isolation(all_cases)
    if not iso.get("ok"):
        raise ValueError(f"Cross-split source isolation failed: {iso.get('violations')}")

    out_m = Path(out_manifest_path).resolve()
    out_m.parent.mkdir(parents=True, exist_ok=True)
    manifest_doc = {
        "schema": "trajectory.research_cases_manifest.v2",
        "layout": "three_tier_fast_screening_v31",
        "counts": {
            "dev": len(dev_slices),
            "blind_val": len(blind_val_slices),
            "sealed": len(sealed_cases),
            "facility_check": 1 if facility_check_case is not None else 0,
        },
        "cases": all_cases,
    }
    out_m.write_text(json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    panorama: dict[str, Any] | None = None
    if public_history_dir is not None:
        forbidden_tokens: set[str] = set()
        for row in (*blind_val_slices, *sealed_cases, *([facility_check_case] if facility_check_case else [])):
            for key in ("case_id", "source_sequence_id", "source_video_family_id"):
                val = str(row.get(key) or "").strip()
                if val:
                    forbidden_tokens.add(val)
        panorama = build_dev_failure_panorama(
            dev_slices,
            out_json_path=Path(public_history_dir).resolve() / "DEV_FAILURE_PANORAMA.json",
            forbidden_tokens=sorted(forbidden_tokens),
        )

    return {
        "manifest_path": str(out_m),
        "counts": manifest_doc["counts"],
        "source_isolation": iso,
        "panorama": panorama,
    }


__all__ = [
    "DEV_FAILURE_PANORAMA_SCHEMA",
    "build_dev_failure_panorama",
    "build_three_tier_lab_manifest",
    "extract_failure_slice_from_run",
]
