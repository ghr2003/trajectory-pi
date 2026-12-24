"""Whitelist-only multimodal physical corpus exporter for V5 autonomous research.

Design invariants (V5.1, Codex-audited):
- **Whitelist projection ONLY**: Never copies transcripts, prompts, hostnames, API keys, daemon logs, or raw
  run directories into ``corpus/``. Exports strictly whitelisted factual geometry, controls, and physical
  contact/wrench tensors.
- **Honest provenance**: Explicitly records ``source_sequence_key``, canonical ``mesh_sha256_by_object``, and
  a factual ``privacy_note`` making clear that raw RGB / kinematics recordings are NOT claimed anonymous.
- **Rich 6D contact & world wrist-wrench sidecar export**: Replays dense controls through ``core.sim.bimanual.Scene``
  and ``core.sim.wrist_wrench.observe`` to persist per-step world contact normals, 6D contact forces/torques,
  body-local contact points/normals, world wrist force/torque vectors, object poses, and joint states in
  strictly numeric / fixed-width Unicode ``.npz`` arrays (ZERO ``dtype == object`` arrays!).
- **Research-only isolation**: Mounted strictly read-only when ``mode == 'research'``; hard-forbidden in
  ``mode == 'solve'`` and L0 smoke checks.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from core.sim.bimanual import Scene
from pass1.clip_preflight import canonical_obj_mesh_sha256, extract_clip_source_provenance
from workbench.research_ext import canonical_controls_digest

from .isolation import assert_path_within

CORPUS_ENTRY_SCHEMA = "trajectory.research_corpus_entry.v1"

_WHITELIST_CONTROL_KEYS: tuple[tuple[str, str], ...] = (
    ("wrist_position_world_m", "<f4"),
    ("wrist_quaternion_wxyz", "<f4"),
    ("actuator_target", "<f4"),
    ("actual_time_s", "<f8"),
    ("reference_time_s", "<f8"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    if path.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_savez_compressed(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    if path.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp_p, **arrays)
        os.replace(tmp_p, path)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def _sanitize_controls_npz(src_npz: str | Path, dst_npz: Path) -> dict[str, Any]:
    """Copy strictly whitelisted trajectory control arrays into ``dst_npz`` with zero metadata leakage."""
    src_p = Path(src_npz)
    if src_p.is_symlink() or not src_p.is_file():
        raise FileNotFoundError(f"Controls npz missing or symlinked: {src_p}")
    if dst_npz.is_symlink():
        raise PermissionError(f"Refusing to write controls to symlink: {dst_npz}")
    clean: dict[str, np.ndarray] = {}
    with np.load(src_p, allow_pickle=False) as z:
        for k, dt in _WHITELIST_CONTROL_KEYS:
            if k not in z.files:
                raise ValueError(f"Controls npz {src_p} missing required key {k!r}")
            arr = np.ascontiguousarray(z[k], dtype=dt)
            if not np.isfinite(arr).all():
                raise ValueError(f"Controls npz {src_p} has non-finite values in {k!r}")
            clean[k] = arr
        if "control_valid" in z.files:
            clean["control_valid"] = np.ascontiguousarray(z["control_valid"], dtype=np.bool_)
    _atomic_savez_compressed(dst_npz, clean)
    ref_t = clean["reference_time_s"]
    dur_s = round(float(ref_t[-1] - ref_t[0]), 6) if ref_t.size >= 2 else 0.0
    return {
        "file": dst_npz.name,
        "n_steps": int(clean["actuator_target"].shape[0]),
        "duration_s": dur_s,
        "controls_digest": canonical_controls_digest(clean),
        "file_sha256": _sha256_file(dst_npz),
    }


def _export_clip_geometry(clip_dir: Path, geom_out_dir: Path) -> dict[str, dict[str, Any]]:
    """Copy non-symlink ``.obj`` meshes (case-insensitive) under ``clip_dir`` with canonical ``mesh_sha256``."""
    if geom_out_dir.is_symlink():
        raise PermissionError(f"Refusing symlink geometry output dir: {geom_out_dir}")
    geom_out_dir.mkdir(parents=True, exist_ok=True)
    obj_files: list[Path] = []
    for p in sorted(clip_dir.rglob("*")):
        if p.suffix.lower() != ".obj":
            continue
        if p.is_symlink():
            raise PermissionError(f"Symlink OBJ forbidden during corpus export: {p}")
        if not p.is_file():
            continue
        obj_files.append(p)

    digests: dict[str, dict[str, Any]] = {}
    for p in obj_files:
        rel = p.relative_to(clip_dir).as_posix()
        mesh_sha = canonical_obj_mesh_sha256(p)
        out_name = f"{p.stem}_{mesh_sha[:10]}.obj"
        dst = assert_path_within(geom_out_dir, out_name)
        if dst.is_symlink():
            raise PermissionError(f"Refusing to overwrite symlink geometry file: {dst}")
        shutil.copy2(p, dst)
        key = p.stem if p.stem not in digests else f"{p.stem}_{mesh_sha[:8]}"
        digests[key] = {
            "exported_file": f"geometry/{out_name}",
            "canonical_mesh_sha256": mesh_sha,
            "source_rel_kind": Path(rel).suffix.lower(),
            "bytes": int(dst.stat().st_size),
        }
    dig_dst = assert_path_within(geom_out_dir, "MESH_DIGESTS.json")
    _atomic_write_text(dig_dst, json.dumps(digests, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return digests


def replay_export_physics_fields(
    *,
    clip_path: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
    controls_npz: str | Path,
    out_npz: str | Path,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Sidecar-replay dense controls through ``core.sim.bimanual.Scene`` and export 6D contact & world wrench fields."""
    src_p = Path(controls_npz)
    if src_p.is_symlink() or not src_p.is_file():
        raise FileNotFoundError(f"Controls npz missing or symlinked: {src_p}")
    with np.load(src_p, allow_pickle=False) as z:
        pos = np.asarray(z["wrist_position_world_m"], dtype=np.float64)
        quat = np.asarray(z["wrist_quaternion_wxyz"], dtype=np.float64)
        ctrl = np.asarray(z["actuator_target"], dtype=np.float64)
        act_t = np.asarray(z["actual_time_s"], dtype=np.float64).reshape(-1)
        ref_t = np.asarray(z["reference_time_s"], dtype=np.float64).reshape(-1)

    for nm, arr_chk in (
        ("wrist_position_world_m", pos),
        ("wrist_quaternion_wxyz", quat),
        ("actuator_target", ctrl),
        ("actual_time_s", act_t),
        ("reference_time_s", ref_t),
    ):
        if not np.isfinite(arr_chk).all():
            raise ValueError(f"Non-finite values in controls array {nm!r} ({src_p})")

    orig_n_cmd = int(ctrl.shape[0])
    if max_steps is not None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be a positive integer when provided, got {max_steps!r}")
        n_cmd = min(orig_n_cmd, int(max_steps))
    else:
        n_cmd = orig_n_cmd

    scene = Scene(str(Path(clip_path).resolve()), str(Path(config_path).resolve()), str(Path(reference_path).resolve()))
    scene.restore(scene.reset)
    hand_sides = [str(h["side"]) for h in scene.b.hands]
    obj_ids = [str(o["id"]) for o in scene.b.objects]
    n_h = len(hand_sides)
    n_o = len(obj_ids)

    if pos.ndim != 3 or pos.shape[0] < n_cmd or pos.shape[1] != n_h or pos.shape[2] != 3:
        raise ValueError(f"Invalid wrist_position_world_m shape {pos.shape}; expected (>={n_cmd}, {n_h}, 3)")
    if quat.ndim != 3 or quat.shape[0] < n_cmd or quat.shape[1] != n_h or quat.shape[2] != 4:
        raise ValueError(f"Invalid wrist_quaternion_wxyz shape {quat.shape}; expected (>={n_cmd}, {n_h}, 4)")
    if ctrl.ndim != 2 or ctrl.shape[1] != int(scene.m.nu):
        raise ValueError(f"Invalid actuator_target shape {ctrl.shape}; expected ({n_cmd}, {int(scene.m.nu)})")

    obs0 = scene.observe()
    obs_list: list[dict[str, Any]] = [obs0]
    actual_times: list[float] = [float(scene.d.time)]
    for i in range(n_cmd):
        for hi, h in enumerate(scene.b.hands):
            scene.d.mocap_pos[h["mocap_id"]] = pos[i, hi]
            scene.d.mocap_quat[h["mocap_id"]] = quat[i, hi]
        scene.d.ctrl[:] = ctrl[i]
        if np.any(scene.d.xfrc_applied) or np.any(scene.d.qfrc_applied):
            raise RuntimeError("pass2_external_assistance_forbidden")
        mujoco.mj_step(scene.m, scene.d)
        mujoco.mj_forward(scene.m, scene.d)
        actual_times.append(float(scene.d.time))
        obs_list.append(scene.observe())

    t_obs = len(obs_list)
    # Align reference_time_s using orig_n_cmd (NOT truncated n_cmd!) so max_steps slicing never shifts t=0 by 1 step!
    if len(ref_t) >= orig_n_cmd + 1:
        full_ref_t = ref_t[: orig_n_cmd + 1].astype(np.float64)
    elif len(ref_t) == orig_n_cmd:
        full_ref_t = np.concatenate([[0.0], ref_t.astype(np.float64)])
    else:
        full_ref_t = np.asarray(actual_times, dtype=np.float64)
    ref_t_aligned = full_ref_t[:t_obs]
    obj_poses = np.zeros((t_obs, n_o, 4, 4), dtype=np.float32)
    wrist_force_world = np.full((t_obs, n_h, 3), np.nan, dtype=np.float32)
    wrist_torque_world = np.full((t_obs, n_h, 3), np.nan, dtype=np.float32)
    wrist_force_norm = np.full((t_obs, n_h), np.nan, dtype=np.float32)
    wrist_torque_norm = np.full((t_obs, n_h), np.nan, dtype=np.float32)
    wrist_wrench_known = np.zeros((t_obs, n_h), dtype=np.bool_)

    per_hand_q_act: dict[str, list[np.ndarray]] = {s: [] for s in hand_sides}
    per_hand_q_cmd: dict[str, list[np.ndarray]] = {s: [] for s in hand_sides}
    per_hand_act_f: dict[str, list[np.ndarray]] = {s: [] for s in hand_sides}

    c_step: list[int] = []
    c_pos: list[list[float]] = []
    c_norm: list[list[float]] = []
    c_ft6: list[list[float]] = []
    c_fn: list[float] = []
    c_dist: list[float] = []
    c_tvel: list[list[float]] = []
    c_lp1: list[list[float]] = []
    c_lp2: list[list[float]] = []
    c_ln1: list[list[float]] = []
    c_ln2: list[list[float]] = []
    c_own1: list[str] = []
    c_own2: list[str] = []

    for ti, obs in enumerate(obs_list):
        objs_map = obs.get("objects") or {}
        for oi, oid in enumerate(obj_ids):
            if oid in objs_map:
                obj_poses[ti, oi] = np.asarray(objs_map[oid], dtype=np.float32)
        hands_map = obs.get("hands") or {}
        for hi, side in enumerate(hand_sides):
            hrow = hands_map.get(side) or {}
            per_hand_q_act[side].append(np.asarray(hrow.get("q_actual") or (), dtype=np.float32))
            per_hand_q_cmd[side].append(np.asarray(hrow.get("q_command") or (), dtype=np.float32))
            per_hand_act_f[side].append(np.asarray(hrow.get("actuator_force_nm") or (), dtype=np.float32))
            ww = hrow.get("weld_wrench") if isinstance(hrow.get("weld_wrench"), Mapping) else {}
            if ww.get("status") == "known":
                wrist_wrench_known[ti, hi] = True
                wrist_force_world[ti, hi] = np.asarray(ww["force_world_n"], dtype=np.float32)
                wrist_torque_world[ti, hi] = np.asarray(ww["torque_world_nm"], dtype=np.float32)
                wrist_force_norm[ti, hi] = float(ww["force_norm_n"])
                wrist_torque_norm[ti, hi] = float(ww["torque_norm_nm"])

        for con in obs.get("contacts") or ():
            c_step.append(ti)
            c_pos.append([float(x) for x in con["position_world_m"]])
            frame = con["frame"]
            c_norm.append([float(frame[0]), float(frame[1]), float(frame[2])])
            c_ft6.append([float(x) for x in con["force_torque_contact"]])
            c_fn.append(float(con["normal_force_n"]))
            c_dist.append(float(con["signed_distance_m"]))
            c_tvel.append([float(x) for x in con["tangential_relative_velocity_world_m_s"]])
            lpts = con["body_local_points_m"]
            lnrms = con["body_local_normals"]
            c_lp1.append([float(x) for x in lpts[0]])
            c_lp2.append([float(x) for x in lpts[1]])
            c_ln1.append([float(x) for x in lnrms[0]])
            c_ln2.append([float(x) for x in lnrms[1]])
            owns = con["owners"]
            c_own1.append(str(owns[0])[:64])
            c_own2.append(str(owns[1])[:64])

    n_con = len(c_step)
    arrays: dict[str, np.ndarray] = {
        "actual_time_s": np.asarray(actual_times, dtype=np.float64),
        "reference_time_s": ref_t_aligned,
        "hand_sides": np.asarray(hand_sides, dtype="<U16"),
        "object_ids": np.asarray(obj_ids, dtype="<U64"),
        "object_poses_world": obj_poses,
        "wrist_force_world_n": wrist_force_world,
        "wrist_torque_world_nm": wrist_torque_world,
        "wrist_force_norm_n": wrist_force_norm,
        "wrist_torque_norm_nm": wrist_torque_norm,
        "wrist_wrench_known": wrist_wrench_known,
        "contact_step_idx": np.asarray(c_step, dtype=np.int32),
        "contact_positions_world_m": np.asarray(c_pos, dtype=np.float32).reshape(n_con, 3),
        "contact_normals_world": np.asarray(c_norm, dtype=np.float32).reshape(n_con, 3),
        "contact_force_torque_6d": np.asarray(c_ft6, dtype=np.float32).reshape(n_con, 6),
        "contact_normal_force_n": np.asarray(c_fn, dtype=np.float32),
        "contact_signed_distance_m": np.asarray(c_dist, dtype=np.float32),
        "contact_tangential_rel_vel_m_s": np.asarray(c_tvel, dtype=np.float32).reshape(n_con, 3),
        "contact_body1_local_pos_m": np.asarray(c_lp1, dtype=np.float32).reshape(n_con, 3),
        "contact_body2_local_pos_m": np.asarray(c_lp2, dtype=np.float32).reshape(n_con, 3),
        "contact_body1_local_normal": np.asarray(c_ln1, dtype=np.float32).reshape(n_con, 3),
        "contact_body2_local_normal": np.asarray(c_ln2, dtype=np.float32).reshape(n_con, 3),
        "contact_owner1": np.asarray(c_own1, dtype="<U64"),
        "contact_owner2": np.asarray(c_own2, dtype="<U64"),
    }
    for side in hand_sides:
        arrays[f"hand_{side}_q_actual"] = np.stack(per_hand_q_act[side], axis=0)
        arrays[f"hand_{side}_q_command"] = np.stack(per_hand_q_cmd[side], axis=0)
        arrays[f"hand_{side}_actuator_force_nm"] = np.stack(per_hand_act_f[side], axis=0)

    out_p = Path(out_npz)
    _atomic_savez_compressed(out_p, arrays)

    finite_f = wrist_force_norm[wrist_wrench_known & np.isfinite(wrist_force_norm)]
    finite_t = wrist_torque_norm[wrist_wrench_known & np.isfinite(wrist_torque_norm)]
    return {
        "file": out_p.name,
        "n_obs_steps": t_obs,
        "n_contacts_recorded": n_con,
        "wrist_wrench_known_steps": int(np.sum(wrist_wrench_known)),
        "peak_wrist_force_n": round(float(np.max(finite_f)), 4) if finite_f.size else None,
        "peak_wrist_torque_nm": round(float(np.max(finite_t)), 4) if finite_t.size else None,
        "arrays_keys": sorted(arrays.keys()),
        "file_sha256": _sha256_file(out_p),
    }


def export_physical_corpus_entry(
    *,
    entry_id: str,
    corpus_dir: str | Path,
    clip_path: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
    passed_controls_npz: str | Path | None = None,
    draft_controls_npz: str | Path | None = None,
    objective_passed: bool | None = None,
    max_replay_steps: int | None = None,
) -> dict[str, Any]:
    """Export one sanitized multimodal physical corpus entry (geometry + controls + 6D contacts + world wrenches)."""
    eid = str(entry_id or "").strip()
    if not eid or eid in (".", "..") or eid.startswith(".") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", eid):
        raise ValueError(f"Invalid corpus entry_id: {entry_id!r}")
    c_raw = Path(corpus_dir)
    if c_raw.is_symlink():
        raise PermissionError(f"Symlink forbidden for corpus_dir: {c_raw}")
    for tag, raw_in in (("clip_path", clip_path), ("config_path", config_path), ("reference_path", reference_path)):
        if Path(raw_in).is_symlink():
            raise PermissionError(f"Symlink forbidden for {tag}: {raw_in}")
    c_root = c_raw.resolve()
    c_root.mkdir(parents=True, exist_ok=True)
    entry_dir = assert_path_within(c_root, eid)
    if entry_dir.is_symlink():
        raise PermissionError(f"Symlink forbidden for corpus entry_dir: {entry_dir}")
    entry_dir.mkdir(parents=True, exist_ok=True)

    clip_p = Path(clip_path).resolve()
    prov = extract_clip_source_provenance(clip_p)
    mesh_digests = _export_clip_geometry(clip_p, assert_path_within(entry_dir, "geometry"))

    controls_meta: dict[str, Any] = {}
    sanitized_passed_p: Path | None = None
    sanitized_draft_p: Path | None = None
    if passed_controls_npz is not None:
        sanitized_passed_p = assert_path_within(entry_dir, "controls_passed.npz")
        controls_meta["passed"] = _sanitize_controls_npz(passed_controls_npz, sanitized_passed_p)
    if draft_controls_npz is not None:
        sanitized_draft_p = assert_path_within(entry_dir, "controls_draft.npz")
        controls_meta["draft"] = _sanitize_controls_npz(draft_controls_npz, sanitized_draft_p)

    # Replay from the EXACT sanitized controls_*.npz just written (eliminates float32/float64 split & TOCTOU!)
    physics_meta: dict[str, Any] = {}
    if sanitized_passed_p is not None:
        physics_meta["passed"] = replay_export_physics_fields(
            clip_path=clip_p,
            config_path=config_path,
            reference_path=reference_path,
            controls_npz=sanitized_passed_p,
            out_npz=assert_path_within(entry_dir, "physics_fields_passed.npz"),
            max_steps=max_replay_steps,
        )
    if sanitized_draft_p is not None:
        physics_meta["draft"] = replay_export_physics_fields(
            clip_path=clip_p,
            config_path=config_path,
            reference_path=reference_path,
            controls_npz=sanitized_draft_p,
            out_npz=assert_path_within(entry_dir, "physics_fields_draft.npz"),
            max_steps=max_replay_steps,
        )

    entry_doc = {
        "schema": CORPUS_ENTRY_SCHEMA,
        "entry_id": eid,
        "source_dataset": prov.get("source_dataset"),
        "source_sequence_id": prov.get("source_sequence_id"),
        "source_sequence_key": prov.get("source_sequence_key"),
        "source_annotation_sha256": prov.get("source_annotation_sha256"),
        "hands": list(prov.get("hands") or ()),
        "objects": list(prov.get("objects") or ()),
        "objective_passed": objective_passed,
        "mesh_sha256_by_object": {k: v["canonical_mesh_sha256"] for k, v in sorted(mesh_digests.items())},
        "geometry": mesh_digests,
        "controls": controls_meta,
        "physics_fields": physics_meta,
        "privacy_note": (
            "Non-semantic host paths, transcripts, prompts, and run logs are scrubbed; raw kinematics and "
            "geometry remain source-bound via source_sequence_key and canonical mesh_sha256 and are NOT claimed anonymous."
        ),
    }
    entry_json = assert_path_within(entry_dir, "CORPUS_ENTRY.json")
    _atomic_write_text(entry_json, json.dumps(entry_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    write_corpus_index(c_root)
    return entry_doc


CORPUS_INDEX_SCHEMA = "trajectory.physical_corpus_index.v1"


def write_corpus_index(corpus_dir: str | Path) -> dict[str, Any]:
    """Build and atomically write ``CORPUS_INDEX.json`` summarizing all entries under ``corpus_dir``.

    Pure read-only discovery index (no prescribed experience representation): lets autonomous
    researchers inspect datasets, objects, hands, control durations, and available ``physics_fields``
    array keys/shapes across all entries in one read.
    """
    c_raw = Path(corpus_dir)
    if c_raw.is_symlink():
        raise PermissionError(f"Symlink forbidden for corpus_dir: {c_raw}")
    c_root = c_raw.resolve()
    c_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for ep, doc in _iter_corpus_entries_strict(c_root):
        eid = str(doc.get("entry_id") or ep.parent.name)
        ctrls_summary: dict[str, Any] = {}
        raw_ctrls = doc.get("controls") if isinstance(doc.get("controls"), Mapping) else {}
        for label, meta in sorted(raw_ctrls.items()):
            if isinstance(meta, Mapping):
                ctrls_summary[str(label)] = {
                    "file": meta.get("file"),
                    "n_steps": meta.get("n_steps"),
                    "duration_s": meta.get("duration_s"),
                }
        pf_summary: dict[str, Any] = {}
        raw_pf = doc.get("physics_fields") if isinstance(doc.get("physics_fields"), Mapping) else {}
        for label, meta in sorted(raw_pf.items()):
            if isinstance(meta, Mapping):
                pf_file = meta.get("file")
                arr_shapes: dict[str, list[int]] = {}
                if isinstance(pf_file, str) and pf_file:
                    if Path(pf_file).is_absolute():
                        raise PermissionError(f"Absolute path forbidden in corpus physics_fields file: {pf_file!r}")
                    pf_p = assert_path_within(ep.parent, pf_file)
                    if pf_p.is_symlink():
                        raise PermissionError(f"Symlink forbidden in corpus physics_fields file: {pf_p}")
                    if pf_p.is_file():
                        with np.load(pf_p, allow_pickle=False) as z:
                            for k in sorted(z.files):
                                arr_shapes[str(k)] = [int(x) for x in z[k].shape]
                n_obs = meta.get("n_obs_steps") if meta.get("n_obs_steps") is not None else meta.get("n_steps")
                n_con = meta.get("n_contacts_recorded") if meta.get("n_contacts_recorded") is not None else meta.get("n_contacts")
                pf_summary[str(label)] = {
                    "file": pf_file,
                    "n_obs_steps": n_obs,
                    "n_contacts_recorded": n_con,
                    "n_steps": n_obs,
                    "n_contacts": n_con,
                    "peak_wrist_force_n": meta.get("peak_wrist_force_n"),
                    "peak_wrist_torque_nm": meta.get("peak_wrist_torque_nm"),
                    "array_shapes": arr_shapes,
                }
        rows.append({
            "entry_id": eid,
            "rel_dir": ep.parent.relative_to(c_root).as_posix(),
            "source_dataset": doc.get("source_dataset"),
            "hands": list(doc.get("hands") or ()),
            "objects": list(doc.get("objects") or ()),
            "objective_passed": doc.get("objective_passed"),
            "controls": ctrls_summary,
            "physics_fields": pf_summary,
        })
    rows.sort(key=lambda r: (str(r.get("entry_id") or ""), str(r.get("rel_dir") or "")))
    index_doc = {
        "schema": CORPUS_INDEX_SCHEMA,
        "n_entries": len(rows),
        "entries": rows,
    }
    idx_p = assert_path_within(c_root, "CORPUS_INDEX.json")
    _atomic_write_text(idx_p, json.dumps(index_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    from .corpus_view import build_anonymized_corpus_panorama

    build_anonymized_corpus_panorama(c_root)
    return index_doc


def _iter_corpus_entries_strict(corpus_dir: str | Path | None) -> list[tuple[Path, dict[str, Any]]]:
    """Fail-closed scanner for ``CORPUS_ENTRY.json`` under ``corpus_dir`` (rejects symlinks & corrupt JSON)."""
    if corpus_dir is None:
        return []
    c_raw = Path(corpus_dir)
    if c_raw.is_symlink():
        raise PermissionError(f"Symlink forbidden for corpus_dir: {c_raw}")
    if not c_raw.is_dir():
        return []
    c_root = c_raw.resolve()
    entries: list[tuple[Path, dict[str, Any]]] = []
    for p in sorted(c_root.rglob("*")):
        if p.is_symlink():
            raise PermissionError(f"Symlink forbidden inside corpus_dir: {p}")
        if p.name != "CORPUS_ENTRY.json" or not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt CORPUS_ENTRY.json at {p}: {exc}") from exc
        if not isinstance(doc, Mapping):
            raise ValueError(f"CORPUS_ENTRY.json must be a JSON object: {p}")
        entries.append((p, dict(doc)))
    return entries


def collect_corpus_controls_digests(corpus_dir: str | Path | None) -> list[str]:
    """Return all canonical controls digests stored under ``corpus_dir`` (fail-closed on symlink/corrupt JSON)."""
    digests: set[str] = set()
    for _ep, doc in _iter_corpus_entries_strict(corpus_dir):
        ctrls = doc.get("controls") if isinstance(doc, Mapping) else None
        if isinstance(ctrls, Mapping):
            for row in ctrls.values():
                if isinstance(row, Mapping) and row.get("controls_digest"):
                    digests.add(str(row["controls_digest"]))
    return sorted(digests)


def collect_corpus_control_array_digests(corpus_dir: str | Path | None) -> list[str]:
    """Return canonical per-array SHA-256s of all corpus control arrays (defeats renamed-key trajectory smuggling)."""
    from .prior_audit import _canonical_array_bytes

    arr_shas: set[str] = set()
    for ep, _doc in _iter_corpus_entries_strict(corpus_dir):
        for fname in ("controls_passed.npz", "controls_draft.npz"):
            cp = ep.parent / fname
            if not cp.is_file():
                continue
            if cp.is_symlink():
                raise PermissionError(f"Symlink forbidden in corpus controls: {cp}")
            with np.load(cp, allow_pickle=False) as z:
                for k in sorted(z.files):
                    arr = np.asarray(z[k])
                    if arr.size >= 16:
                        _dt, _sh, raw_b = _canonical_array_bytes(arr)
                        arr_shas.add(hashlib.sha256(raw_b).hexdigest())
    return sorted(arr_shas)


def collect_corpus_mesh_digests(corpus_dir: str | Path | None) -> dict[str, list[str]]:
    """Map canonical ``mesh_sha256`` -> list of corpus ``entry_id`` tags for stratified mesh isolation."""
    by_sha: dict[str, list[str]] = {}
    for ep, doc in _iter_corpus_entries_strict(corpus_dir):
        eid = str(doc.get("entry_id") or ep.parent.name)
        m_map = doc.get("mesh_sha256_by_object") if isinstance(doc, Mapping) else None
        if isinstance(m_map, Mapping):
            for sha in m_map.values():
                if isinstance(sha, str) and sha.strip():
                    by_sha.setdefault(sha.strip().lower(), []).append(f"corpus:{eid}")
    return {k: sorted(set(v)) for k, v in by_sha.items()}


__all__ = [
    "CORPUS_ENTRY_SCHEMA",
    "CORPUS_INDEX_SCHEMA",
    "collect_corpus_control_array_digests",
    "collect_corpus_controls_digests",
    "collect_corpus_mesh_digests",
    "export_physical_corpus_entry",
    "replay_export_physics_fields",
    "write_corpus_index",
]
