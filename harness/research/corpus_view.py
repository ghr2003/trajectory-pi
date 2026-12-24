"""Semantic-free physical corpus panorama for Turn-0 research discovery.

Produces ``PHYSICAL_PANORAMA.json`` alongside ``CORPUS_INDEX.json`` using purely
objective physical dimensions (trajectory counts, paired draft-vs-passed availability,
hand/object counts, durations, 6D contact totals, wrist force/torque ranges, mesh counts,
and numeric tensor keys) while omitting task/dataset/object semantic names so autonomous
researchers can explore high-dimensional physical similarities without text-label bias.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from .isolation import assert_path_within

PHYSICAL_PANORAMA_SCHEMA = "trajectory.physical_corpus_panorama.v1"


def _atomic_write_text(path: Path, text: str) -> None:
    if path.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _num_stats(values: Sequence[Any]) -> dict[str, float | int | None]:
    nums = [
        float(v)
        for v in values
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    if not nums:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(nums),
        "min": round(min(nums), 4),
        "median": round(float(median(nums)), 4),
        "max": round(max(nums), 4),
    }


def build_anonymized_corpus_panorama(corpus_dir: str | Path) -> dict[str, Any]:
    """Build and atomically write ``PHYSICAL_PANORAMA.json`` from verified corpus entries.

    Zero prescribed experience representation and zero arbitrary constants: summarizes strictly
    measured physical metadata across all corpus entries with anonymized handles ``traj_001..N``.
    """
    from .corpus_export import _iter_corpus_entries_strict

    c_raw = Path(corpus_dir)
    if c_raw.is_symlink():
        raise PermissionError(f"Symlink forbidden for corpus_dir: {c_raw}")
    c_root = c_raw.resolve()
    c_root.mkdir(parents=True, exist_ok=True)

    entries_raw = _iter_corpus_entries_strict(c_root)
    entries_sorted = sorted(
        entries_raw,
        key=lambda item: (
            str(item[1].get("entry_id") or item[0].parent.name),
            item[0].parent.relative_to(c_root).as_posix(),
        ),
    )

    trajectories: list[dict[str, Any]] = []
    hand_count_hist: dict[str, int] = {}
    object_count_hist: dict[str, int] = {}
    ctrl_labels: set[str] = set()
    phys_array_keys: set[str] = set()
    durations: list[float] = []
    passed_forces: list[float] = []
    passed_torques: list[float] = []
    total_contacts = 0
    total_meshes = 0
    n_passed = 0
    n_paired_diff = 0

    for idx, (ep, doc) in enumerate(entries_sorted, start=1):
        rel_dir = ep.parent.relative_to(c_root).as_posix()
        n_hands = len(doc.get("hands") or ())
        n_objects = len(doc.get("objects") or ())
        geom = doc.get("geometry") if isinstance(doc.get("geometry"), Mapping) else {}
        n_meshes = len(geom)
        total_meshes += n_meshes
        hand_count_hist[str(n_hands)] = hand_count_hist.get(str(n_hands), 0) + 1
        object_count_hist[str(n_objects)] = object_count_hist.get(str(n_objects), 0) + 1

        obj_passed = doc.get("objective_passed") is True
        if obj_passed:
            n_passed += 1

        ctrls = doc.get("controls") if isinstance(doc.get("controls"), Mapping) else {}
        pfs = doc.get("physics_fields") if isinstance(doc.get("physics_fields"), Mapping) else {}
        for lbl in ctrls.keys():
            ctrl_labels.add(str(lbl))
        for pf in pfs.values():
            if isinstance(pf, Mapping):
                for ak in pf.get("arrays_keys") or ():
                    phys_array_keys.add(str(ak))

        has_diff = bool("draft" in pfs and "passed" in pfs)
        if has_diff:
            n_paired_diff += 1

        primary_ctrl = ctrls.get("passed") or ctrls.get("draft") or {}
        dur_s = primary_ctrl.get("duration_s") if isinstance(primary_ctrl, Mapping) else None
        n_steps = primary_ctrl.get("n_steps") if isinstance(primary_ctrl, Mapping) else None
        if isinstance(dur_s, (int, float)) and not isinstance(dur_s, bool) and math.isfinite(float(dur_s)):
            durations.append(float(dur_s))

        pf_passed = pfs.get("passed") if isinstance(pfs.get("passed"), Mapping) else {}
        pf_draft = pfs.get("draft") if isinstance(pfs.get("draft"), Mapping) else {}
        n_con_p = pf_passed.get("n_contacts_recorded")
        n_con_d = pf_draft.get("n_contacts_recorded")
        if isinstance(n_con_p, int):
            total_contacts += n_con_p
        elif isinstance(n_con_d, int):
            total_contacts += n_con_d

        f_p = pf_passed.get("peak_wrist_force_n")
        t_p = pf_passed.get("peak_wrist_torque_nm")
        if isinstance(f_p, (int, float)) and not isinstance(f_p, bool) and math.isfinite(float(f_p)):
            passed_forces.append(float(f_p))
        if isinstance(t_p, (int, float)) and not isinstance(t_p, bool) and math.isfinite(float(t_p)):
            passed_torques.append(float(t_p))

        trajectories.append({
            "traj_id": f"traj_{idx:03d}",
            "rel_dir": rel_dir,
            "n_hands": n_hands,
            "n_objects": n_objects,
            "n_meshes": n_meshes,
            "objective_passed": doc.get("objective_passed"),
            "has_draft_and_passed_diff": has_diff,
            "duration_s": dur_s,
            "n_steps": n_steps,
            "n_contacts_passed": n_con_p,
            "n_contacts_draft": n_con_d,
            "peak_wrist_force_n_passed": f_p,
            "peak_wrist_torque_nm_passed": t_p,
            "peak_wrist_force_n_draft": pf_draft.get("peak_wrist_force_n"),
            "peak_wrist_torque_nm_draft": pf_draft.get("peak_wrist_torque_nm"),
        })

    panorama = {
        "schema": PHYSICAL_PANORAMA_SCHEMA,
        "n_entries": len(trajectories),
        "n_objective_passed": n_passed,
        "n_paired_draft_and_passed": n_paired_diff,
        "total_geometry_meshes": total_meshes,
        "total_contacts_recorded": total_contacts,
        "hand_count_histogram": dict(sorted(hand_count_hist.items())),
        "object_count_histogram": dict(sorted(object_count_hist.items())),
        "duration_s_stats": _num_stats(durations),
        "peak_wrist_force_n_stats": _num_stats(passed_forces),
        "peak_wrist_torque_nm_stats": _num_stats(passed_torques),
        "available_control_labels": sorted(ctrl_labels),
        "available_physics_arrays": sorted(phys_array_keys),
        "trajectories": trajectories,
    }
    out_p = assert_path_within(c_root, "PHYSICAL_PANORAMA.json")
    _atomic_write_text(out_p, json.dumps(panorama, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return panorama


__all__ = [
    "PHYSICAL_PANORAMA_SCHEMA",
    "build_anonymized_corpus_panorama",
]
