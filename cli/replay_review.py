"""Local and remote Pass-2 replay, 3-way review triptych, and blinded visual verifier CLI."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if os.environ.get("MUJOCO_GL") in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import argparse
import gzip
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
from typing import Any, Callable, Mapping, Sequence
import uuid

from PIL import Image, ImageDraw, ImageFont

import core  # noqa: F401
from harness.verifier import (
    _FORBIDDEN_BLIND_FINGER_COUNT_RE,
    _FORBIDDEN_BLIND_WORDS_RE,
    VerificationBundle,
    VerifierAdapter,
    VerifierFinding,
    VerifierVerdict,
    scrub_blind_text,
    validate_blind_bundle,
    verdict_to_demo_fidelity_verdict,
)
from verifier.adapter import IndependentVisualVerifierAdapter
from verifier.evidence_pack import (
    build_blind_bundle,
    build_composite_triptych_images,
    build_entity_anonymizer,
    compute_embodiment_proportions,
    extract_kinematic_and_contact_facts,
    load_verified_closeup_manifest,
    sanitize_blind_mapping,
)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _write_json_atomic(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _is_native_prefix_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "RECEIPT.json").is_file()
        and (path / "trace.jsonl.gz").is_file()
        and (path / "END.json").is_file()
    )


def _load_ledger_head_prefixes(run_root: Path) -> list[dict[str, Any]]:
    db_path = run_root / "repair" / "ledger" / "state.sqlite3"
    if not db_path.is_file():
        return []
    try:
        with sqlite3.connect(str(db_path), timeout=10.0) as conn:
            rows = conn.execute("SELECT state_json FROM tasks").fetchall()
    except sqlite3.Error:
        return []
    best_prefixes: list[dict[str, Any]] = []
    best_rev = -1
    for (raw_state,) in rows:
        try:
            st = json.loads(raw_state)
        except (TypeError, ValueError):
            continue
        head = (st.get("repair_heads") or {}).get("active") if isinstance(st, Mapping) else None
        if not isinstance(head, Mapping):
            continue
        rev = int(head.get("revision") or 0)
        prefs = [dict(p) for p in (head.get("prefixes") or ()) if isinstance(p, Mapping)]
        if prefs and rev >= best_rev:
            best_rev = rev
            best_prefixes = prefs
    return best_prefixes


def _scan_execution_receipts(run_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    items: list[tuple[Path, dict[str, Any]]] = []
    for base in (run_root / "repair" / "executions", run_root / "executions"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            cand = child / "native" if (child / "native").is_dir() else child
            if not _is_native_prefix_dir(cand):
                continue
            rec = _read_json_safe(cand / "RECEIPT.json")
            if rec is None:
                continue
            if rec.get("status") not in ("executed", "committed_simulation"):
                continue
            items.append((cand.resolve(), rec))
    return items


def _collect_event_execution_dirs(run_root: Path) -> list[Path]:
    dirs: list[Path] = []
    for ev_path in (run_root / "EVENTS.jsonl", run_root / "daemon" / "DAEMON_EVENTS.jsonl"):
        if not ev_path.is_file():
            continue
        try:
            lines = ev_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            payload = row.get("payload") if isinstance(row, Mapping) else None
            if not isinstance(payload, Mapping):
                continue
            for key in ("native_dir", "prefix_dir", "execution_dir"):
                raw = payload.get(key)
                if raw:
                    p = Path(str(raw))
                    p = (p if p.is_absolute() else (run_root / p)).resolve()
                    cand = p / "native" if key == "execution_dir" and (p / "native").is_dir() else p
                    if _is_native_prefix_dir(cand) and cand not in dirs:
                        dirs.append(cand)
            eid = payload.get("execution_id")
            if eid:
                for base in (run_root / "repair" / "executions", run_root / "executions"):
                    cand = (base / str(eid) / "native").resolve()
                    if _is_native_prefix_dir(cand) and cand not in dirs:
                        dirs.append(cand)
    return dirs


def _assemble_contiguous_chain(items: Sequence[tuple[Path, dict[str, Any]]]) -> list[Path]:
    if not items:
        return []
    ordered = sorted(
        items,
        key=lambda kv: (
            int(kv[1].get("native_start_step") or 0),
            int(kv[1].get("native_end_step") or 0),
            kv[0].as_posix(),
        ),
    )
    chain: list[Path] = []
    expected_step = 0
    expected_sha: str | None = None
    for path, rec in ordered:
        s_step = int(rec.get("native_start_step") or 0)
        e_step = int(rec.get("native_end_step") or 0)
        if e_step <= s_step or s_step != expected_step:
            continue
        if expected_sha is not None and rec.get("start_sha256") != expected_sha:
            continue
        chain.append(path)
        expected_step = e_step
        expected_sha = str(rec.get("end_state_sha256") or "") or None
    return chain


def collect_committed_prefix_dirs(
    run_root: str | Path,
    *,
    stop_after_s: float | None = None,
) -> tuple[list[Path], int | None]:
    """Collect ordered committed native/ prefix dirs and optional end_step for stop_after_s."""
    root = Path(run_root).resolve()
    exec_index = _scan_execution_receipts(root)
    prefix_dirs: list[Path] = []

    head_prefixes = _load_ledger_head_prefixes(root)
    if head_prefixes:
        for p in head_prefixes:
            cand_dirs: list[Path] = []
            for key in ("native_dir", "prefix_dir"):
                if p.get(key):
                    raw = Path(str(p[key]))
                    cand_dirs.append((raw if raw.is_absolute() else (root / raw)).resolve())
            if p.get("execution_dir"):
                ed = Path(str(p["execution_dir"]))
                ed = (ed if ed.is_absolute() else (root / ed)).resolve()
                cand_dirs.extend([ed / "native", ed])
            if p.get("execution_id"):
                eid = str(p["execution_id"]).strip()
                if eid:
                    cand_dirs.extend([
                        (root / "repair" / "executions" / eid / "native").resolve(),
                        (root / "executions" / eid / "native").resolve(),
                    ])
            for rk in ("native_receipt_ref", "receipt_ref"):
                ref_obj = p.get(rk)
                if isinstance(ref_obj, Mapping) and ref_obj.get("path"):
                    rp = Path(str(ref_obj["path"]))
                    rp = (rp if rp.is_absolute() else (root / rp)).resolve()
                    cand_dirs.extend([rp.parent, rp.parent / "native"])
            matched = next((d for d in cand_dirs if _is_native_prefix_dir(d)), None)
            if matched is None:
                ns_start = (p.get("start_ref") or {}).get("native_step")
                ns_end = (p.get("actual_end") or {}).get("native_step")
                cdig = str(p.get("compiled_digest") or "").strip()
                for d, rec in exec_index:
                    if d in prefix_dirs:
                        continue
                    if ns_start is not None and rec.get("native_start_step") != int(ns_start):
                        continue
                    if ns_end is not None and rec.get("native_end_step") != int(ns_end):
                        continue
                    if cdig and rec.get("command_compiled_digest") and str(rec["command_compiled_digest"]) != cdig:
                        continue
                    matched = d
                    break
            if matched is not None and matched not in prefix_dirs:
                prefix_dirs.append(matched)

    if not prefix_dirs:
        ev_dirs = _collect_event_execution_dirs(root)
        if ev_dirs:
            ev_items = [(d, _read_json_safe(d / "RECEIPT.json") or {}) for d in ev_dirs]
            prefix_dirs = _assemble_contiguous_chain(ev_items) or ev_dirs

    if not prefix_dirs and exec_index:
        prefix_dirs = _assemble_contiguous_chain(exec_index)

    if stop_after_s is None or not prefix_dirs:
        return prefix_dirs, None

    target_s = float(stop_after_s)
    selected: list[Path] = []
    end_step: int | None = None
    for pdir in prefix_dirs:
        selected.append(pdir)
        rec = _read_json_safe(pdir / "RECEIPT.json") or {}
        ref_end_s = rec.get("reference_end_s")
        # Scan trace.jsonl.gz unless RECEIPT.json explicitly proves reference_end_s is strictly before target_s
        # on a non-final prefix.
        known_before_target = (
            ref_end_s is not None
            and float(ref_end_s) < target_s - 1e-9
            and pdir != prefix_dirs[-1]
        )
        if not known_before_target:
            with gzip.open(pdir / "trace.jsonl.gz", "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ns = int(row.get("native_step") or 0)
                    rt = float(row.get("reference_time_s") or 0.0)
                    if ns > 0 and rt >= target_s - 1e-9:
                        end_step = ns
                        break
            if end_step is not None:
                break
    return selected, end_step


def resolve_run_scene_inputs(
    run_root: str | Path,
    *,
    request_path: str | Path | None = None,
    clip_path: str | Path | None = None,
    config_path: str | Path | None = None,
    reference_path: str | Path | None = None,
) -> tuple[str, str, str, str | None]:
    """Resolve `(clip, config, reference, request_path)` from explicit args, SESSION.json, DOMAIN.json, or LedgerStore."""
    from core.shims.repair_min.scheduler import source_inputs

    root = Path(run_root).resolve()
    if clip_path and config_path and reference_path:
        return (
            str(Path(clip_path).resolve()),
            str(Path(config_path).resolve()),
            str(Path(reference_path).resolve()),
            str(Path(request_path).resolve()) if request_path else None,
        )

    req_candidates: list[Path] = []
    req_aids: list[str] = []
    if request_path:
        rp = Path(request_path)
        req_candidates.append((rp if rp.is_absolute() else (root / rp)).resolve())

    def _deref_input_path(inputs_map: Mapping[str, Any], raw_val: Any) -> tuple[Path | None, str | None]:
        cur = str(raw_val or "").strip()
        if not cur:
            return None, None
        seen: set[str] = set()
        last_aid: str | None = None
        while cur and cur not in seen and len(seen) < 8:
            seen.add(cur)
            mapped = inputs_map.get(cur)
            if mapped is None and not cur.startswith("art_"):
                break
            if mapped is not None and str(mapped).strip() and str(mapped).strip() != cur:
                if cur.startswith("art_"):
                    last_aid = cur
                cur = str(mapped).strip()
                continue
            if cur.startswith("art_"):
                last_aid = cur
                return None, last_aid
            break
        vp = Path(cur)
        return ((vp if vp.is_absolute() else (root / vp)).resolve(), last_aid)

    cfg_docs: list[dict[str, Any]] = []
    for cname in ("DOMAIN.json", "SESSION.json"):
        doc = _read_json_safe(root / cname)
        if doc is not None:
            cfg_docs.append(doc)
            inputs = doc.get("inputs") if isinstance(doc.get("inputs"), Mapping) else {}
            for key in ("request", "trajectory_request", "request_artifact_id"):
                val = inputs.get(key)
                if val:
                    deref_p, aid = _deref_input_path(inputs, val)
                    if deref_p is not None and deref_p not in req_candidates:
                        req_candidates.append(deref_p)
                    if aid and aid not in req_aids:
                        req_aids.append(aid)

    db_path = root / "repair" / "ledger" / "state.sqlite3"
    if db_path.is_file():
        try:
            sqlite_exact: list[Path] = []
            sqlite_fallback: list[Path] = []
            with sqlite3.connect(str(db_path), timeout=10.0) as conn:
                for aid_raw, ajson in conn.execute("SELECT artifact_id, artifact_json FROM artifacts"):
                    aitem = json.loads(ajson)
                    if isinstance(aitem, Mapping) and aitem.get("path"):
                        ap = Path(str(aitem["path"]))
                        ap_res = (ap if ap.is_absolute() else (root / ap)).resolve()
                        if not ap_res.is_file():
                            continue
                        if str(aid_raw) in req_aids or str(aitem.get("artifact_id") or "") in req_aids:
                            sqlite_exact.append(ap_res)
                        elif ap.name in ("TRAJECTORY_REQUEST.json", "request.json"):
                            sqlite_fallback.append(ap_res)
            for ap_res in (*sqlite_exact, *sqlite_fallback):
                if ap_res not in req_candidates:
                    req_candidates.append(ap_res)
        except (sqlite3.Error, ValueError):
            pass

    for fallback_name in ("TRAJECTORY_REQUEST.json", "request.json"):
        cand_f = root / fallback_name
        if cand_f not in req_candidates:
            req_candidates.append(cand_f)

    for cand in req_candidates:
        if not cand.is_file():
            continue
        try:
            clip, cfg, ref = source_inputs({"request_path": str(cand)})
            return clip, cfg, ref, str(cand)
        except Exception:
            continue

    # Fallback via DomainTools._resolve_scene_sources() if DOMAIN.json/SESSION.json uses store artifacts or import maps
    for cname in ("DOMAIN.json", "SESSION.json"):
        cfg_file = root / cname
        if not cfg_file.is_file():
            continue
        try:
            from harness.service import DomainTools

            tools = DomainTools(cfg_file)
            try:
                sources = tools._resolve_scene_sources()
                if sources is not None:
                    return sources[0], sources[1], sources[2], getattr(tools, "_resolved_request_path", None)
            finally:
                tools.close()
        except Exception:
            pass

    for doc in cfg_docs:
        inputs = doc.get("inputs") if isinstance(doc.get("inputs"), Mapping) else {}
        c_val = clip_path or inputs.get("clip") or inputs.get("clip_dir")
        g_val = config_path or inputs.get("config") or inputs.get("config_json")
        r_val = reference_path or inputs.get("reference") or inputs.get("retarget_npz")
        if c_val and g_val and r_val:
            c_p = Path(str(c_val))
            g_p = Path(str(g_val))
            r_p = Path(str(r_val))
            c_res = (c_p if c_p.is_absolute() else (root / c_p)).resolve()
            g_res = (g_p if g_p.is_absolute() else (root / g_p)).resolve()
            r_res = (r_p if r_p.is_absolute() else (root / r_p)).resolve()
            if c_res.exists() and g_res.is_file() and r_res.is_file():
                return str(c_res), str(g_res), str(r_res), None

    raise FileNotFoundError(f"Could not resolve Pass-1 scene inputs (clip/config/reference) under {root}")


_SAFE_CLOSEUP_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HOST_PATH_RE = re.compile(r"/(?:Users|root|home)/[^\s\"')\],;}]*")


def _scrub_blind_value(value: Any, *, feedback: bool = False) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else "unmeasured"
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if _HOST_PATH_RE.search(ks) or _FORBIDDEN_BLIND_WORDS_RE.search(ks) or _FORBIDDEN_BLIND_FINGER_COUNT_RE.search(ks):
                ks = "redacted_key"
            clean[ks] = _scrub_blind_value(v, feedback=feedback)
        return clean
    if isinstance(value, (list, tuple)):
        return [_scrub_blind_value(item, feedback=feedback) for item in value]
    txt = str(value)
    if _HOST_PATH_RE.search(txt):
        txt = _HOST_PATH_RE.sub("redacted_path", txt)
    txt = scrub_blind_text(txt, feedback=feedback, replacement="redacted")
    return txt


def _extract_triptych_images_for_bundle(
    out_dir: Path,
    *,
    anonymous_id: str,
    report_doc: Mapping[str, Any],
    reference_window_s: tuple[float, float],
    reference_to_actual_time_map: tuple[Sequence[float], Sequence[float]] | None = None,
    actual_window_s: tuple[float, float] | None = None,
    num_samples: int = 4,
    frames_per_sheet: int = 2,
    include_staged_panel: bool = True,
) -> list[str]:
    sheets_dir = out_dir / "blind_sheets"
    if sheets_dir.exists():
        shutil.rmtree(sheets_dir)

    video_mp4 = out_dir / "REVIEW_TRIPTYCH.mp4"
    if video_mp4.is_file():
        sheets = build_composite_triptych_images(
            output_dir=sheets_dir,
            anonymous_id=anonymous_id,
            triptych_video_path=video_mp4,
            reference_window_s=reference_window_s,
            reference_to_actual_time_map=reference_to_actual_time_map,
            actual_window_s=actual_window_s,
            num_samples=num_samples,
            frames_per_sheet=frames_per_sheet,
            include_staged_panel=include_staged_panel,
        )
        if sheets:
            return sheets

    preview_png = out_dir / "REVIEW_TRIPTYCH_PREVIEW.png"
    if not preview_png.is_file():
        return []

    vid_meta = report_doc.get("video") if isinstance(report_doc.get("video"), Mapping) else {}
    frame_h = int(vid_meta.get("height") or 306)
    with Image.open(preview_png) as full:
        rgb = full.convert("RGB")
        if frame_h <= 0 or rgb.height < frame_h:
            frame_h = rgb.height
        n_slices = max(1, rgb.height // frame_h)
        t0, t1 = reference_window_s
        frames: list[dict[str, Any]] = []
        for idx in range(n_slices):
            y0 = idx * frame_h
            y1 = min(rgb.height, y0 + frame_h)
            if y1 <= y0:
                continue
            alpha = 0.0 if n_slices == 1 else idx / float(n_slices - 1)
            t_s = t0 + alpha * max(0.0, t1 - t0)
            frames.append({"t_s": t_s, "image": rgb.crop((0, y0, rgb.width, y1))})

    if not frames:
        return []
    return build_composite_triptych_images(
        output_dir=sheets_dir,
        anonymous_id=anonymous_id,
        triptych_frames=frames,
        reference_window_s=reference_window_s,
        num_samples=max(len(frames), num_samples),
        frames_per_sheet=frames_per_sheet,
        include_staged_panel=include_staged_panel,
    )


def _load_npz_dict(path: Path) -> dict[str, Any] | None:
    import numpy as np

    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k], copy=True) for k in z.files}


def _resolve_whole_hand_contract_path(
    *,
    out_dir: Path | None = None,
    config_path: str | Path | None = None,
    request_path: str | Path | None = None,
) -> Path | None:
    candidates: list[Path] = []
    if config_path:
        cp = Path(config_path).resolve()
        cfg_doc = _read_json_safe(cp) or {}
        cc = cfg_doc.get("coupling_contract")
        if isinstance(cc, Mapping):
            cc_docs: list[tuple[Mapping[str, Any], Path]] = [(cc, cp.parent)]
            raw_cc_path = cc.get("path")
            if raw_cc_path:
                ccp = Path(str(raw_cc_path))
                ccp = ccp if ccp.is_absolute() else (cp.parent / ccp).resolve()
                cc_loaded = _read_json_safe(ccp)
                if cc_loaded is not None:
                    cc_docs.insert(0, (cc_loaded, ccp.parent))
            for cc_doc, base_dir in cc_docs:
                geom_ref = cc_doc.get("geometry_contract")
                raw_geom = geom_ref.get("path") if isinstance(geom_ref, Mapping) else geom_ref
                if raw_geom:
                    gp = Path(str(raw_geom))
                    if gp.is_absolute():
                        candidates.append(gp)
                    else:
                        candidates.extend([
                            (base_dir / gp).resolve(),
                            (cp.parent / gp).resolve(),
                            (cp.parent.parent / gp).resolve(),
                        ])
        candidates.extend([
            cp.parent / "WHOLE_HAND_CONTRACT.json",
            cp.parent.parent / "WHOLE_HAND_CONTRACT.json",
            cp.parent / "scene" / "WHOLE_HAND_CONTRACT.json",
        ])
    if request_path:
        rp = Path(request_path).resolve()
        rp_dir = rp.parent if rp.is_file() or rp.suffix else rp
        req_doc = _read_json_safe(rp) if rp.is_file() else None
        if isinstance(req_doc, Mapping):
            for key in ("whole_hand_contract", "geometry_contract"):
                raw_ref = req_doc.get(key)
                raw_p = raw_ref.get("path") if isinstance(raw_ref, Mapping) else raw_ref
                if raw_p:
                    gp = Path(str(raw_p))
                    candidates.append(gp if gp.is_absolute() else (rp_dir / gp).resolve())
        candidates.extend([
            rp_dir / "WHOLE_HAND_CONTRACT.json",
            rp_dir.parent / "WHOLE_HAND_CONTRACT.json",
            rp_dir / "scene" / "WHOLE_HAND_CONTRACT.json",
        ])
    if out_dir is not None:
        od = Path(out_dir).resolve()
        candidates.extend([
            od / "WHOLE_HAND_CONTRACT.json",
            od / "replay" / "WHOLE_HAND_CONTRACT.json",
            od.parent.parent / "WHOLE_HAND_CONTRACT.json",
            od.parent.parent / "scene" / "WHOLE_HAND_CONTRACT.json",
        ])
    seen: set[Path] = set()
    for cand in candidates:
        res = cand.resolve()
        if res in seen:
            continue
        seen.add(res)
        if res.is_file():
            return res
    return None


def _resolve_embodiment_spec(
    out_dir: Path,
    config_path: str | Path | None,
    *,
    request_path: str | Path | None = None,
) -> Mapping[str, Any] | None:
    if config_path and Path(config_path).is_file():
        cfg_doc = _read_json_safe(Path(config_path)) or {}
        if isinstance(cfg_doc.get("robot_embodiment"), Mapping):
            return cfg_doc["robot_embodiment"]
    whc_path = _resolve_whole_hand_contract_path(
        out_dir=out_dir, config_path=config_path, request_path=request_path
    )
    if whc_path is not None:
        whc_doc = _read_json_safe(whc_path) or {}
        if isinstance(whc_doc.get("robot_embodiment"), Mapping):
            return whc_doc["robot_embodiment"]
        if isinstance(whc_doc.get("hands"), Mapping) or any(
            k in whc_doc for k in ("hand_length_m", "palm_width_m", "fingers", "finger_links")
        ):
            return whc_doc
    return None


def _select_final_review_config(root: Path) -> Path | None:
    candidates = [root / "SESSION.json", root / "RUN_MACHINE.json", root / "DOMAIN.json"]
    existing: list[Path] = []
    for p in candidates:
        if not p.is_file():
            continue
        existing.append(p)
        doc = _read_json_safe(p) or {}
        repair = doc.get("repair") if isinstance(doc.get("repair"), Mapping) else {}
        if repair.get("experiment_protocol_ref"):
            return p
    return existing[0] if existing else None


def _read_json_strict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required review output file is missing: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt JSON file {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(doc).__name__}")
    return doc


def _extract_reference_window_from_outputs(out_dir: Path) -> tuple[dict[str, Any], dict[str, Any], tuple[float, float]]:
    report_path = out_dir / "REVIEW_DEVIATION_REPORT.json"
    report_doc = _read_json_strict(report_path)

    replay_dir = out_dir / "replay"
    result_doc: dict[str, Any] = {}
    for res_cand in (replay_dir / "RESULT.json", out_dir / "RESULT.json"):
        if res_cand.is_file():
            result_doc = _read_json_strict(res_cand)
            break

    pqr = report_doc.get("prefix_qualified_range") if isinstance(report_doc.get("prefix_qualified_range"), Mapping) else {}
    rep_ret = report_doc.get("retained_range") if isinstance(report_doc.get("retained_range"), Mapping) else {}
    res_ret = result_doc.get("retained_range") if isinstance(result_doc.get("retained_range"), Mapping) else {}

    t0_raw = pqr.get("reference_start_s", rep_ret.get("reference_start_s", res_ret.get("reference_start_s")))
    t1_raw = pqr.get("reference_end_s", rep_ret.get("reference_end_s", res_ret.get("reference_end_s")))
    if t0_raw is None or t1_raw is None:
        raise ValueError(f"Missing reference_start_s/reference_end_s in {report_path}")
    try:
        t0 = float(t0_raw)
        t1 = float(t1_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid reference_window_s bounds in {report_path}: {exc}") from exc
    if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0:
        raise ValueError(f"Non-finite or inverted reference_window_s in {report_path}: [{t0_raw!r}, {t1_raw!r}]")
    return report_doc, result_doc, (t0, t1)


def _select_replay_closeup_keyframes(
    replay_dir: Path,
    ref_win: tuple[float, float],
    *,
    max_events: int = 4,
    rgb_valid_info: Mapping[str, Any] | None = None,
    camera_track: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Independently select event keyframes via SSOT ``select_unified_evidence_keyframes`` (zero solver hints)."""
    import numpy as np
    from core.review.closeup_roi import (
        DEFAULT_COMMAND_SPIKE_FLOOR_RAD,
        DEFAULT_COMMAND_SPIKE_RATIO,
        DEFAULT_EVENT_DEDUP_S,
        DEFAULT_WRIST_DRIFT_MIN_M,
    )
    from core.review.evidence_keyframes import select_unified_evidence_keyframes
    from workbench.contact_diff import DEFAULT_LOAD_BEARING_FORCE_N

    t0, t1 = float(ref_win[0]), float(ref_win[1])
    if t1 < t0:
        t0, t1 = t1, t0

    contact_series: dict[str, Any] | None = None
    object_motion_series: dict[str, Any] | None = None
    drift_peaks: list[dict[str, Any]] = []
    extra_events: list[dict[str, Any]] = []

    states_gz = replay_dir / "states.jsonl.gz"
    if states_gz.is_file():
        t_list: list[float] = []
        f_list: list[float] = []
        side_list: list[str | None] = []
        try:
            with gzip.open(states_gz, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else row
                    rt = row.get("reference_time_s")
                    if rt is None and isinstance(obs, Mapping):
                        rt = obs.get("reference_time_s", obs.get("time_s"))
                    if not (isinstance(rt, (int, float)) and not isinstance(rt, bool) and math.isfinite(float(rt))):
                        continue
                    tv = float(rt)
                    if tv < t0 - 1e-6 or tv > t1 + 1e-6:
                        continue
                    ftot = 0.0
                    per_s = {"left": 0.0, "right": 0.0}
                    for c in (obs.get("contacts") or ()) if isinstance(obs, Mapping) else ():
                        if not isinstance(c, Mapping):
                            continue
                        owners = [str(o).lower() for o in (c.get("owners") or ())]
                        if len(owners) != 2:
                            continue
                        has_obj = any(o.startswith("object:") for o in owners)
                        hand_toks = [o for o in owners if o in ("left", "right", "left_hand", "right_hand") or o.startswith("hand:")]
                        if not (has_obj and hand_toks):
                            continue
                        nf = c.get("normal_force_n")
                        if isinstance(nf, (int, float)) and not isinstance(nf, bool) and math.isfinite(float(nf)) and float(nf) > 0.0:
                            fv = float(nf)
                            ftot += fv
                            hs = "left" if "left" in hand_toks[0] else ("right" if "right" in hand_toks[0] else "")
                            if hs in per_s:
                                per_s[hs] += fv
                    t_list.append(tv)
                    f_list.append(ftot)
                    side_list.append(max(("left", "right"), key=lambda s: per_s[s]) if ftot > 0.0 else None)
        except Exception:
            t_list = []

        if t_list:
            contact_series = {
                "times_s": np.asarray(t_list, dtype=np.float64),
                "total_force_n": np.asarray(f_list, dtype=np.float64),
                "dominant_side": side_list,
            }

    rollout = _load_npz_dict(replay_dir / "rollout.npz")
    retarget = _load_npz_dict(replay_dir / "retarget.npz")
    trans_npz = _load_npz_dict(replay_dir / "TRANSITIONS.npz")
    if rollout and "reference_time_s" in rollout and "object_pose" in rollout:
        rt_obj = np.asarray(rollout["reference_time_s"], dtype=np.float64).reshape(-1)
        op_arr = np.asarray(rollout["object_pose"], dtype=np.float64)
        if op_arr.ndim == 4 and op_arr.shape[0] == rt_obj.size and op_arr.shape[2:] == (4, 4):
            object_motion_series = {
                "times_s": rt_obj,
                "positions_m": {f"obj_{oi}": op_arr[:, oi, :3, 3] for oi in range(op_arr.shape[1])},
            }
        elif op_arr.ndim == 3 and op_arr.shape[0] == rt_obj.size and op_arr.shape[1:] == (4, 4):
            object_motion_series = {
                "times_s": rt_obj,
                "positions_m": {"obj_0": op_arr[:, :3, 3]},
            }

    if rollout and retarget and "hand_pose" in rollout and "reference_time_s" in rollout and "root_pose" in retarget:
        rt_r = np.asarray(rollout["reference_time_s"], dtype=np.float64).reshape(-1)
        hp = np.asarray(rollout["hand_pose"], dtype=np.float64)
        rp = np.asarray(retarget["root_pose"], dtype=np.float64)
        if hp.ndim == 4 and rp.ndim == 4 and hp.shape[0] == rt_r.size and hp.shape[1] == rp.shape[1]:
            hand_order = [str(s) for s in (trans_npz.get("hand_order") if trans_npz and "hand_order" in trans_npz else [f"hand_{i}" for i in range(hp.shape[1])])]
            ref_t_src = (
                np.asarray(retarget["time_s"], dtype=np.float64).reshape(-1)
                if "time_s" in retarget and len(retarget["time_s"]) == rp.shape[0]
                else np.linspace(t0, t1, rp.shape[0])
            )
            in_w = np.isfinite(rt_r) & (rt_r >= t0 - 1e-6) & (rt_r <= t1 + 1e-6)
            raw_drifts: list[tuple[float, float, str]] = []
            for hi in range(hp.shape[1]):
                slbl = str(hand_order[hi]).strip().lower() if hi < len(hand_order) else f"hand_{hi}"
                ref_pos = np.stack([np.interp(rt_r, ref_t_src, rp[:, hi, d, 3]) for d in range(3)], axis=-1)
                err = np.linalg.norm(hp[:, hi, :3, 3] - ref_pos, axis=-1)
                valid = in_w & np.isfinite(err)
                if np.any(valid):
                    vi = np.flatnonzero(valid)
                    pi = int(vi[int(np.argmax(err[vi]))])
                    if float(err[pi]) > float(DEFAULT_WRIST_DRIFT_MIN_M):
                        raw_drifts.append((float(err[pi]), float(rt_r[pi]), slbl))
            raw_drifts.sort(key=lambda x: (-x[0], x[1]))
            for rank_i, (_err_v, pt, slbl) in enumerate(raw_drifts):
                drift_peaks.append({
                    "time_s": pt,
                    "reason": f"wrist_drift_peak_{slbl}",
                    "side": slbl if slbl in ("left", "right") else None,
                    "priority": 2 if rank_i == 0 else 3,
                    "protected": rank_i == 0,
                })

    if trans_npz and "joint_command_rad" in trans_npz and "reference_time_s" in trans_npz:
        jc = np.asarray(trans_npz["joint_command_rad"], dtype=np.float64)
        rt_t = np.asarray(trans_npz["reference_time_s"], dtype=np.float64).reshape(-1)
        n_cmd = min(int(jc.shape[0]), int(rt_t.size)) if jc.ndim == 2 else 0
        if jc.ndim == 2 and n_cmd >= 3 and jc.shape[1] > 0:
            jc_use = jc[:n_cmd]
            rt_use = rt_t[:n_cmd]
            in_t = np.isfinite(rt_use) & (rt_use >= t0 - 1e-6) & (rt_use <= t1 + 1e-6)
            du = np.max(np.abs(np.diff(jc_use, axis=0)), axis=1)
            in_w_du = np.isfinite(du) & in_t[:-1] & in_t[1:]
            if np.any(in_w_du):
                med = float(np.median(du[in_w_du]))
                mi = int(np.argmax(np.where(in_w_du, du, -1.0)))
                if float(du[mi]) > max(float(DEFAULT_COMMAND_SPIKE_FLOOR_RAD), float(DEFAULT_COMMAND_SPIKE_RATIO) * med):
                    extra_events.append({
                        "time_s": float(rt_use[mi + 1]),
                        "reason": "command_spike_peak",
                        "side": None,
                        "priority": 4,
                        "protected": True,
                    })

    extra_events.append({"time_s": float(t1), "reason": "window_end", "side": None, "priority": 6, "protected": False})

    return select_unified_evidence_keyframes(
        (t0, t1),
        contact_series=contact_series,
        object_motion_series=object_motion_series,
        drift_peaks=drift_peaks,
        extra_events=extra_events,
        max_frames=max(1, int(max_events)),
        include_boundaries=False,
        mid_reason="window_mid",
        min_sep_divisor=10.0,
        min_sep_cap_s=0.15,
        load_bearing_force_n=float(DEFAULT_LOAD_BEARING_FORCE_N),
        event_dedup_s=float(DEFAULT_EVENT_DEDUP_S),
        always_include_side_key=True,
        rgb_valid_info=rgb_valid_info,
        camera_track=camera_track,
    )


def generate_replay_native_closeups(
    *,
    clip_path: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
    replay_dir: str | Path,
    out_dir: str | Path,
    reference_window_s: tuple[float, float] | None = None,
    max_rows: int = 4,
    rows_per_sheet: int = 2,
    include_staged_panel: bool = True,
) -> dict[str, Any]:
    """Pre-render bound, blinded native-res ROI close-up sheets from real video, calibration, and trusted replay."""
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from core.review.closeup_roi import (
        CLOSEUP_RENDER_VERSION,
        DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
        DEFAULT_CLOSEUP_HEADLIGHT_GAIN,
        DEFAULT_CLOSEUP_TILE_WH,
        MAX_RENDER_DIM,
        build_closeup_provenance_record,
        build_staged_snapshot_resolver,
        camera_azimuth_deg_from_pose,
        compute_aligned_roi_crop_box,
        decode_native_rgb_frame,
        draw_status_placeholder_tile,
        finalize_closeup_provenance,
        render_camera_matched_sim_crop,
        render_free_camera_tile,
        resolve_bimanual_focus_targets,
    )
    from core.review.zone_overlay import annotate_oblique_zone_markers
    from core.sim.bimanual import Scene
    from core.sim.common import load_clip
    from harness.research.cases import resolve_clip_video_path
    from library.review_triptych import _is_valid_se3, _letterbox_image, _resolve_video_path, _try_load_camera_track

    clip_p = Path(clip_path).resolve()
    cfg_p = Path(config_path).resolve()
    ref_p = Path(reference_path).resolve()
    rep_p = Path(replay_dir).resolve()
    out_p = Path(out_dir).resolve()
    cu_dir = out_p / "blind_closeups"
    if cu_dir.exists():
        shutil.rmtree(cu_dir)
    cu_dir.mkdir(parents=True, exist_ok=True)

    trans = _load_npz_dict(rep_p / "TRANSITIONS.npz")
    if not trans or "qpos" not in trans or "reference_time_s" not in trans:
        return {"status": "skipped", "reason": "transitions_missing", "images": [], "provenance": []}

    rt_arr = np.asarray(trans["reference_time_s"], dtype=np.float64).reshape(-1)
    qpos_arr = np.asarray(trans["qpos"], dtype=np.float64)
    qvel_arr = np.asarray(trans["qvel"], dtype=np.float64) if "qvel" in trans else None
    wrist_cmd_arr = np.asarray(trans["wrist_command_world"], dtype=np.float64) if "wrist_command_world" in trans else None
    if rt_arr.size == 0 or qpos_arr.ndim != 2 or qpos_arr.shape[0] == 0:
        return {"status": "skipped", "reason": "transitions_empty", "images": [], "provenance": []}

    scene = Scene(clip_p, cfg_p, ref_p)
    meta, _source = load_clip(clip_p)
    video_path = resolve_clip_video_path(clip_p, cfg_p)
    if video_path is None:
        video_path = _resolve_video_path(meta, clip_p, cfg_p)
    camera_track = _try_load_camera_track(clip_p, cfg_p)
    staged_resolver = build_staged_snapshot_resolver(scene, clip_p, ref_p)

    from core.review.evidence_keyframes import load_rgb_valid_info_for_video
    rgb_valid_info = load_rgb_valid_info_for_video(video_path)

    ref_win = reference_window_s if reference_window_s is not None else (float(rt_arr[0]), float(rt_arr[-1]))
    keyframes = _select_replay_closeup_keyframes(
        rep_p,
        ref_win,
        max_events=max(1, int(max_rows)),
        rgb_valid_info=rgb_valid_info,
        camera_track=camera_track,
    )

    rm = scene.m
    rd_sim = mujoco.MjData(rm)
    rd_staged = mujoco.MjData(rm)
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    cu_emb_spec = _resolve_embodiment_spec(out_p, cfg_p)
    cu_region_map: dict[str, str] = {}
    if cu_emb_spec:
        _, cu_region_map = compute_embodiment_proportions(cu_emb_spec, model=rm)

    def _populate_staged(t_q: float) -> bool:
        if staged_resolver is None:
            return False
        snap = staged_resolver(float(t_q))
        if not isinstance(snap, Mapping) or snap.get("integration_state") is None:
            return False
        mujoco.mj_resetData(rm, rd_staged)
        mujoco.mj_setState(
            rm,
            rd_staged,
            np.asarray(snap["integration_state"], dtype=np.float64).reshape(-1),
            int(mujoco.mjtState.mjSTATE_INTEGRATION),
        )
        mujoco.mj_forward(rm, rd_staged)
        return True

    def _populate_sim(k_idx: int) -> None:
        mujoco.mj_resetData(rm, rd_sim)
        rd_sim.qpos[:] = qpos_arr[k_idx]
        if qvel_arr is not None and k_idx < qvel_arr.shape[0]:
            rd_sim.qvel[:] = qvel_arr[k_idx]
        if wrist_cmd_arr is not None and int(rm.nmocap) > 0:
            wk = min(k_idx, wrist_cmd_arr.shape[0] - 1)
            for hi, h in enumerate(scene.b.hands):
                mid = h.get("mocap_id")
                if mid is not None and int(mid) >= 0 and hi < wrist_cmd_arr.shape[1]:
                    m4 = wrist_cmd_arr[wk, hi]
                    if _is_valid_se3(m4):
                        rd_sim.mocap_pos[int(mid)] = m4[:3, 3]
                        q_xyzw = Rotation.from_matrix(m4[:3, :3]).as_quat()
                        rd_sim.mocap_quat[int(mid)] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        mujoco.mj_forward(rm, rd_sim)

    tile_w, tile_h = DEFAULT_CLOSEUP_TILE_WH
    hdr_h = 22
    banner_h = 26
    font = ImageFont.load_default()
    row_entries: list[tuple[Image.Image, dict[str, Any]]] = []

    for kf in keyframes:
        if len(row_entries) >= max(1, int(max_rows)):
            break
        ts = float(kf["time_s"])
        reason = str(kf.get("reason") or "event")
        pref_side = kf.get("side")
        k_i = max(0, min(qpos_arr.shape[0] - 1, int(np.argmin(np.abs(rt_arr[: qpos_arr.shape[0]] - ts)))))
        staged_ok = _populate_staged(ts) if include_staged_panel else False
        _populate_sim(k_i)
        anchor_data = rd_staged if (include_staged_panel and staged_ok) else rd_sim

        rgb_doc = decode_native_rgb_frame(video_path, ts, camera_track=camera_track)
        cam_status = str(rgb_doc.get("camera_status") or "missing_camera")
        cam_err_s = rgb_doc.get("camera_time_error_s")
        T_wc = rgb_doc.get("T_world_camera")
        K_mat = rgb_doc.get("K")
        is_nat = bool(rgb_doc.get("is_native")) and bool(rgb_doc.get("delivered")) and rgb_doc.get("rgb") is not None
        nat_rgb = rgb_doc.get("rgb") if is_nat else None
        nat_wh = (int(nat_rgb.shape[1]), int(nat_rgb.shape[0])) if nat_rgb is not None else rgb_doc.get("camera_size_wh")

        # Anchor-first bimanual focus strictly from Stage-3 reference state (drifted sim cannot pull ROI off real hand!)
        targets = resolve_bimanual_focus_targets(
            rm,
            anchor_data,
            preferred_sides=[str(pref_side)] if pref_side in ("left", "right") else None,
            binding=scene.b,
        )
        slots = max(1, int(max_rows) - len(row_entries))
        for ft in targets[:slots]:
            ctr_w = np.asarray(ft["center_world_m"], dtype=np.float64)
            rad_m = float(ft["radius_m"])
            flbl = _scrub_blind_value(str(ft["focus_label"]))
            roi_info = (
                compute_aligned_roi_crop_box(ctr_w, rad_m, T_wc, K_mat, int(nat_wh[0]), int(nat_wh[1]), target_wh=(tile_w, tile_h))
                if (T_wc is not None and K_mat is not None and nat_wh is not None)
                else {"valid": False, "crop_box_xyxy": None, "norm_box": None, "K_crop": None}
            )
            crop_box = roi_info.get("crop_box_xyxy")
            norm_box = roi_info.get("norm_box")
            fallback_status_lbl = "roi_out_of_view" if (cam_status == "aligned" and not roi_info["valid"]) else cam_status

            if nat_rgb is not None and roi_info["valid"] and crop_box is not None:
                x0, y0, x1, y1 = crop_box
                rgb_tile = Image.fromarray(nat_rgb[y0:y1, x0:x1]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                rgb_hdr = f"t={ts:.2f}s | Real RGB [{flbl}] ({reason})"
            elif nat_rgb is not None:
                rgb_tile = _letterbox_image(Image.fromarray(nat_rgb, "RGB"), tile_w, tile_h)
                rgb_hdr = f"t={ts:.2f}s | Real RGB full [{fallback_status_lbl}]"
            else:
                rgb_tile = draw_status_placeholder_tile(tile_w, tile_h, time_s=ts, status_tag="RGB_DECODE_FAILED", detail=f"status={rgb_doc.get('status')}")
                rgb_hdr = f"t={ts:.2f}s | RGB_DECODE_FAILED"

            staged_tile = None
            staged_hdr = ""
            if T_wc is not None and K_mat is not None and nat_wh is not None and norm_box is not None:
                if include_staged_panel:
                    if staged_ok:
                        staged_tile = render_camera_matched_sim_crop(
                            rm, rd_staged, T_world_camera=T_wc, K_native=K_mat,
                            native_wh=(int(nat_wh[0]), int(nat_wh[1])), norm_box=norm_box,
                            out_wh=(tile_w, tile_h), max_render_dim=MAX_RENDER_DIM, scene_option=opt,
                            headlight_gain=DEFAULT_CLOSEUP_HEADLIGHT_GAIN, brightness_gain=DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
                        )["image"]
                        staged_hdr = f"t={ts:.2f}s | Stage 3 Ref [{flbl}] (cam-matched)"
                    else:
                        staged_tile = draw_status_placeholder_tile(
                            tile_w, tile_h, time_s=ts, status_tag="STAGED_REF_UNAVAILABLE", detail="stage3 snapshot unavailable"
                        )
                        staged_hdr = f"t={ts:.2f}s | Stage 3 Ref [UNAVAILABLE]"
                sim_tile = render_camera_matched_sim_crop(
                    rm, rd_sim, T_world_camera=T_wc, K_native=K_mat,
                    native_wh=(int(nat_wh[0]), int(nat_wh[1])), norm_box=norm_box,
                    out_wh=(tile_w, tile_h), max_render_dim=MAX_RENDER_DIM, scene_option=opt,
                    headlight_gain=DEFAULT_CLOSEUP_HEADLIGHT_GAIN, brightness_gain=DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
                )["image"]
                sim_hdr = f"t={ts:.2f}s | Candidate Sim [{flbl}] (cam-matched)"
            else:
                az0 = camera_azimuth_deg_from_pose(T_wc, ctr_w)
                d0 = max(0.28, 2.3 * rad_m)
                if include_staged_panel:
                    if staged_ok:
                        staged_tile = render_free_camera_tile(
                            rm, rd_staged, lookat=ctr_w, distance=d0, azimuth=az0, elevation=-24.0,
                            out_wh=(tile_w, tile_h), scene_option=opt,
                            headlight_gain=DEFAULT_CLOSEUP_HEADLIGHT_GAIN, brightness_gain=DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
                        )
                        staged_hdr = f"t={ts:.2f}s | Stage 3 Ref [{fallback_status_lbl}, sim-only]"
                    else:
                        staged_tile = draw_status_placeholder_tile(
                            tile_w, tile_h, time_s=ts, status_tag="STAGED_REF_UNAVAILABLE", detail="stage3 snapshot unavailable"
                        )
                        staged_hdr = f"t={ts:.2f}s | Stage 3 Ref [UNAVAILABLE]"
                sim_tile = render_free_camera_tile(
                    rm, rd_sim, lookat=ctr_w, distance=d0, azimuth=az0, elevation=-24.0,
                    out_wh=(tile_w, tile_h), scene_option=opt,
                    headlight_gain=DEFAULT_CLOSEUP_HEADLIGHT_GAIN, brightness_gain=DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
                )
                sim_hdr = f"t={ts:.2f}s | Candidate Sim [{fallback_status_lbl}, sim-only]"

            ob_dist = max(0.26, 2.1 * rad_m)
            ob_az = camera_azimuth_deg_from_pose(T_wc, ctr_w) + 65.0
            ob_el = -20.0
            oblique_tile = render_free_camera_tile(
                rm, rd_sim, lookat=ctr_w, distance=ob_dist,
                azimuth=ob_az, elevation=ob_el,
                out_wh=(tile_w, tile_h), scene_option=opt,
                headlight_gain=DEFAULT_CLOSEUP_HEADLIGHT_GAIN, brightness_gain=DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
            )
            if cu_emb_spec and cu_region_map:
                ft_side = str(ft.get("side") or "").strip()
                oblique_tile = annotate_oblique_zone_markers(
                    oblique_tile,
                    rm,
                    rd_sim,
                    lookat=ctr_w,
                    distance=ob_dist,
                    azimuth=ob_az,
                    elevation=ob_el,
                    embodiment_spec=cu_emb_spec,
                    region_map=cu_region_map,
                    focus_sides=[ft_side] if ft_side in ("left", "right") else None,
                )
            oblique_hdr = f"t={ts:.2f}s | Candidate Oblique [{flbl}] (sim-only)"

            tiles_seq = (
                ((rgb_hdr, rgb_tile), (staged_hdr, staged_tile), (sim_hdr, sim_tile), (oblique_hdr, oblique_tile))
                if include_staged_panel and staged_tile is not None
                else ((rgb_hdr, rgb_tile), (sim_hdr, sim_tile), (oblique_hdr, oblique_tile))
            )
            strip = Image.new("RGB", (len(tiles_seq) * tile_w, hdr_h + tile_h), (18, 20, 26))
            draw = ImageDraw.Draw(strip)
            for ci, (h_txt, pnl) in enumerate(tiles_seq):
                ox = ci * tile_w
                draw.text((ox + 6, 5), str(_scrub_blind_value(h_txt)), fill=(228, 234, 245), font=font)
                strip.paste(pnl, (ox, hdr_h))

            prov = build_closeup_provenance_record(
                ref_time_s=ts,
                source_frame=rgb_doc.get("frame_index"),
                source_pts_s=rgb_doc.get("source_pts_s"),
                crop_box_xyxy=crop_box,
                norm_box=norm_box,
                native_wh=nat_wh,
                is_native_rgb=bool(is_nat),
                rgb_status=str(rgb_doc.get("status") or "unavailable"),
                camera_status=cam_status,
                camera_time_error_s=cam_err_s,
                entity=str(flbl),
                focus_label=str(flbl),
                reason=str(_scrub_blind_value(reason)),
                K_crop=roi_info.get("K_crop"),
            )
            row_entries.append((strip, prov))

    if not row_entries:
        return {"status": "empty", "images": [], "provenance": []}

    images_out: list[dict[str, Any]] = []
    prov_out: list[dict[str, Any]] = []
    stride = max(1, int(rows_per_sheet))
    for s_idx, start in enumerate(range(0, len(row_entries), stride)):
        chunk = row_entries[start : start + stride]
        sw = max(st.width for st, _ in chunk)
        sh = banner_h + sum(st.height for st, _ in chunk)
        sheet = Image.new("RGB", (sw, sh), (14, 16, 22))
        draw_s = ImageDraw.Draw(sheet)
        draw_s.text(
            (8, 6),
            "Native-resolution ROI close-ups (Candidate Oblique is sim-only; return UNKNOWN if Real RGB contact is occluded)",
            fill=(235, 210, 140),
            font=font,
        )
        y_cur = banner_h
        for st_im, _ in chunk:
            sheet.paste(st_im, (0, y_cur))
            y_cur += st_im.height
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=90)
        raw_bytes = buf.getvalue()
        rel_name = f"BLIND_CLOSEUP_{s_idx:02d}.jpg"
        img_p = cu_dir / rel_name
        img_p.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        images_out.append({
            "rel_path": rel_name,
            "sha256": sha,
            "bytes": len(raw_bytes),
            "mime_type": "image/jpeg",
        })
        for _, prow in chunk:
            prov_out.append(finalize_closeup_provenance(prow, image_sha256=sha, image_rel_path=rel_name))

    manifest_doc = {
        "schema": "trajectory.blind_closeup_manifest.v1",
        "version": CLOSEUP_RENDER_VERSION,
        "include_staged_panel": bool(include_staged_panel),
        "reference_window_s": [round(float(ref_win[0]), 6), round(float(ref_win[1]), 6)],
        "images": images_out,
        "provenance": prov_out,
    }
    manifest_p = _write_json_atomic(cu_dir / "BLIND_CLOSEUP_MANIFEST.json", manifest_doc)
    return {
        "status": "ready",
        "manifest_path": str(manifest_p),
        "images": images_out,
        "provenance": prov_out,
    }


def _deterministic_blind_anonymous_id(out_dir: Path, ref_win: tuple[float, float]) -> str:
    """Derive a strictly blind, content-addressed 32-hex anonymous ID (zero run/path/attempt leakage)."""
    from harness.replay_cache import sha256_file

    h = hashlib.sha256()
    h.update(f"blind_anon_v1:{ref_win[0]:.6f}:{ref_win[1]:.6f}".encode("utf-8"))
    for rel in (
        "REPLAY_CACHE_KEY.json",
        "REVIEW_TRIPTYCH.mp4",
        "REVIEW_TRIPTYCH_PREVIEW.png",
        "REVIEW_DEVIATION_REPORT.json",
        "replay/RESULT.json",
        "blind_closeups/BLIND_CLOSEUP_MANIFEST.json",
    ):
        fp = out_dir / rel
        if fp.is_file():
            h.update(rel.encode("utf-8"))
            h.update(sha256_file(fp).encode("ascii"))
    cu_dir = out_dir / "blind_closeups"
    if cu_dir.is_dir():
        for img_p in sorted(cu_dir.iterdir()):
            if img_p.is_file() and img_p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                h.update(sha256_file(img_p).encode("ascii"))
    return h.hexdigest()[:32]


def _build_blinded_bundle_from_outputs(
    out_dir: Path,
    *,
    config_path: str | Path | None = None,
    request_path: str | Path | None = None,
    anonymous_id: str | None = None,
    hand_reference_provenance: str | None = None,
) -> VerificationBundle:
    report_doc, _result_doc, ref_win = _extract_reference_window_from_outputs(out_dir)
    aid = anonymous_id or _deterministic_blind_anonymous_id(out_dir, ref_win)
    replay_dir = out_dir / "replay"
    pqr = report_doc.get("prefix_qualified_range") if isinstance(report_doc.get("prefix_qualified_range"), Mapping) else {}
    t0, t1 = ref_win

    emb_props: dict[str, Any] = {"status": "unmeasured"}
    region_map: dict[str, str] = {}
    emb_spec = _resolve_embodiment_spec(out_dir, config_path, request_path=request_path)
    if isinstance(emb_spec, Mapping):
        emb_props, region_map = compute_embodiment_proportions(emb_spec)

    raw_obj_stats = (
        (report_doc.get("object_error_stats") or {}).get("per_object")
        if isinstance(report_doc.get("object_error_stats"), Mapping)
        else None
    )
    entity_ids = sorted(str(k) for k in (raw_obj_stats or {}).keys())

    transitions_p = replay_dir / "TRANSITIONS.npz"
    rollout_p = replay_dir / "rollout.npz"
    retarget_p = replay_dir / "retarget.npz"
    states_gz = replay_dir / "states.jsonl.gz"

    ref_to_act_map: tuple[Any, Any] | None = None
    act_win_s: tuple[float, float] | None = None
    if isinstance(pqr, Mapping):
        a0_raw, a1_raw = pqr.get("actual_start_s"), pqr.get("actual_end_s")
        if (
            isinstance(a0_raw, (int, float)) and not isinstance(a0_raw, bool) and math.isfinite(float(a0_raw))
            and isinstance(a1_raw, (int, float)) and not isinstance(a1_raw, bool) and math.isfinite(float(a1_raw))
            and float(a1_raw) > float(a0_raw)
        ):
            act_win_s = (float(a0_raw), float(a1_raw))

    from harness.pass1_loader import resolve_hand_reference_provenance

    hand_ref_prov = resolve_hand_reference_provenance(
        retarget=_load_npz_dict(retarget_p) if retarget_p.is_file() else None,
        manifest=hand_reference_provenance,
        config_path=config_path,
        request_path=request_path,
        out_dir=out_dir,
    )
    include_staged_panel = bool(hand_ref_prov["hand_3d_gt_available"])
    if transitions_p.is_file() or rollout_p.is_file():
        transitions = _load_npz_dict(transitions_p)
        rollout = _load_npz_dict(rollout_p)
        retarget = _load_npz_dict(retarget_p)
        if rollout is not None and "reference_time_s" in rollout and "time_s" in rollout:
            ref_to_act_map = (rollout["reference_time_s"], rollout["time_s"])
        elif transitions is not None and "reference_time_s" in transitions and "time_s" in transitions:
            ref_to_act_map = (transitions["reference_time_s"], transitions["time_s"])
        trace_rows: list[dict[str, Any]] = []
        if states_gz.is_file():
            with gzip.open(states_gz, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        trace_rows.append(json.loads(line))
        frozen_task_end_s: float | None = None
        if retarget is not None and "timestamps" in retarget:
            import numpy as np

            ts_arr = np.asarray(retarget["timestamps"], dtype=np.float64).reshape(-1)
            if ts_arr.size > 0 and np.all(np.isfinite(ts_arr)):
                frozen_task_end_s = float(ts_arr[-1] - ts_arr[0])
        if frozen_task_end_s is None:
            for cand_k in ("task_end_reference_s", "reference_duration_s", "frozen_task_end_s"):
                raw_te = pqr.get(cand_k) if isinstance(pqr, Mapping) else None
                if raw_te is None and isinstance(report_doc, Mapping):
                    raw_te = report_doc.get(cand_k)
                if isinstance(raw_te, (int, float)) and not isinstance(raw_te, bool) and math.isfinite(float(raw_te)):
                    frozen_task_end_s = float(raw_te)
                    break
        uncov_raw = pqr.get("uncovered_reference_s") if isinstance(pqr, Mapping) else None
        if uncov_raw is None and isinstance(_result_doc, Mapping):
            uncov_raw = _result_doc.get("uncovered_reference_s")
        uncovered_ref_s = (
            float(uncov_raw)
            if isinstance(uncov_raw, (int, float)) and not isinstance(uncov_raw, bool) and math.isfinite(float(uncov_raw))
            else (max(0.0, frozen_task_end_s - float(t1)) if frozen_task_end_s is not None else None)
        )
        seam_steps: list[int] = []
        if isinstance(_result_doc, Mapping):
            for rp_list_key in ("replayed_prefixes", "prefixes", "prefix_summaries", "reference_tracking_prefixes"):
                rp_items = _result_doc.get(rp_list_key)
                if isinstance(rp_items, list) and len(rp_items) > 1:
                    for pi in rp_items[:-1]:
                        if isinstance(pi, Mapping):
                            es = (
                                pi.get("retained_native_end_step")
                                if pi.get("retained_native_end_step") is not None
                                else (
                                    pi.get("source_native_end_step")
                                    if pi.get("source_native_end_step") is not None
                                    else (
                                        pi.get("end_step")
                                        if pi.get("end_step") is not None
                                        else (
                                            pi.get("native_end_step")
                                            if pi.get("native_end_step") is not None
                                            else (pi.get("actual_end") or {}).get("native_step")
                                        )
                                    )
                                )
                            )
                            if isinstance(es, int) and not isinstance(es, bool) and es > 0:
                                seam_steps.append(int(es))
                    if seam_steps:
                        break
        facts, _ = extract_kinematic_and_contact_facts(
            transitions=transitions,
            rollout=rollout,
            retarget=retarget,
            trace_rows=trace_rows,
            entity_ids=entity_ids,
            region_map=region_map,
            object_pose_errors=raw_obj_stats if isinstance(raw_obj_stats, Mapping) else None,
            reference_window_s=ref_win,
            frozen_task_end_s=frozen_task_end_s,
            uncovered_reference_s=uncovered_ref_s,
            seam_steps=seam_steps,
            hand_reference_provenance=hand_ref_prov["provenance"],
        )
    else:
        emap = build_entity_anonymizer(entity_ids)
        anon_obj: dict[str, Any] = {}
        if isinstance(raw_obj_stats, Mapping):
            for k, v in raw_obj_stats.items():
                anon_obj[emap.get(str(k), str(k))] = v
        facts = {
            "window_s": [round(t0, 4), round(t1, 4)],
            "local_state_consistency": {
                "all_states_identical": (report_doc.get("local_state_consistency") or {}).get("all_states_identical"),
                "replayed_steps": (report_doc.get("local_state_consistency") or {}).get("replayed_steps"),
            },
            "prefix_qualified_range": {
                "reference_start_s": pqr.get("reference_start_s"),
                "reference_end_s": pqr.get("reference_end_s"),
                "actual_start_s": pqr.get("actual_start_s"),
                "actual_end_s": pqr.get("actual_end_s"),
                "reference_timeline_complete": pqr.get("reference_timeline_complete"),
                "reference_tracking_chain_qualified": pqr.get("reference_tracking_chain_qualified"),
            },
            "object_tracking_errors": anon_obj if anon_obj else "unmeasured",
            "smoothness_stats": report_doc.get("smoothness_stats") or {"status": "unmeasured"},
            "wrist_wrench_peaks": report_doc.get("wrist_wrench_peaks") or {"status": "unknown"},
        }
        if not include_staged_panel:
            facts["windowed_wrist_kinematics"] = {
                "status": "unmeasured_no_3d_hand_mocap_gt",
                "anchor_source": "panel0_real_rgb_2d_only",
                "hand_reference_provenance": str(hand_ref_prov["provenance"]),
            }

    sheet_paths = _extract_triptych_images_for_bundle(
        out_dir,
        anonymous_id=aid,
        report_doc=report_doc,
        reference_window_s=ref_win,
        reference_to_actual_time_map=ref_to_act_map,
        actual_window_s=act_win_s,
        include_staged_panel=include_staged_panel,
    )
    closeup_paths, closeup_prov = load_verified_closeup_manifest(
        out_dir,
        expected_include_staged_panel=include_staged_panel,
    )
    if closeup_paths:
        sheet_paths = [*sheet_paths, *closeup_paths]
    if closeup_prov:
        facts["visual_closeup_provenance"] = closeup_prov
    scrubbed_facts = _scrub_blind_value(sanitize_blind_mapping(facts))
    scrubbed_props = _scrub_blind_value(sanitize_blind_mapping(emb_props))
    return build_blind_bundle(
        anonymous_id=aid,
        reference_window_s=ref_win,
        composite_triptych_images=sheet_paths,
        kinematic_and_contact_facts=scrubbed_facts,
        embodiment_proportions=scrubbed_props,
    )


def _verdict_to_dict(verdict: VerifierVerdict, *, skipped: bool = False, reason: str | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "trajectory.independent_verifier_verdict.v1",
        "anonymous_id": verdict.anonymous_id,
        "overall_status": verdict.overall_status,
        "demo_fidelity_verdict": verdict_to_demo_fidelity_verdict(verdict),
        "findings": [
            {
                "time_range_s": [float(f.time_range_s[0]), float(f.time_range_s[1])],
                "objective_discrepancy": f.objective_discrepancy,
                "evidence_refs": list(f.evidence_refs),
                "severity": f.severity,
            }
            for f in verdict.findings
        ],
        "latency_s": float(verdict.latency_s),
        "token_usage": dict(verdict.token_usage),
        "skipped": bool(skipped),
    }
    if reason:
        doc["reason"] = reason
    return doc


def run_blind_verifier_on_outputs(
    out_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    request_path: str | Path | None = None,
    skip_verifier: bool = False,
    verifier_adapter: VerifierAdapter | None = None,
    provider: str = "openai-codex",
    model: str = "gpt-6.3-astra",
    thinking: str = "high",
    auth_path: str | Path | None = None,
    models_path: str | Path | None = None,
    base_url: str | None = None,
    api: str | None = None,
    node_bin: str | Path | None = None,
    fallback_unknown_on_error: bool = False,
    use_cache: bool = True,
    replay_cache_key: str | None = None,
    hand_reference_provenance: str | None = None,
) -> dict[str, Any]:
    from harness.replay_cache import (
        compute_verifier_cache_key,
        lookup_verifier_cache,
        record_verifier_verdict,
    )

    out_p = Path(out_dir).resolve()
    if skip_verifier:
        aid = uuid.uuid4().hex
        _rep, _res, ref_win = _extract_reference_window_from_outputs(out_p)
        verdict = VerifierVerdict(
            anonymous_id=aid,
            overall_status="UNKNOWN",
            findings=(),
            latency_s=0.0,
            token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        )
        verdict_doc = _verdict_to_dict(verdict, skipped=True, reason="verifier_skipped")
        verdict_doc["reference_window_s"] = [float(ref_win[0]), float(ref_win[1])]
        verdict_doc["composite_triptych_images"] = []
        verdict_path = _write_json_atomic(out_p / "INDEPENDENT_VERIFIER_VERDICT.json", verdict_doc)
        return {
            "verdict_path": str(verdict_path),
            "verdict": verdict_doc,
            "bundle_anonymous_id": aid,
        }

    bundle = _build_blinded_bundle_from_outputs(
        out_p,
        config_path=config_path,
        request_path=request_path,
        hand_reference_provenance=hand_reference_provenance,
    )
    validate_blind_bundle(bundle)

    eff_replay_key = replay_cache_key
    if not eff_replay_key:
        rk_doc = _read_json_safe(out_p / "REPLAY_CACHE_KEY.json")
        if isinstance(rk_doc, Mapping) and rk_doc.get("replay_cache_key"):
            eff_replay_key = str(rk_doc["replay_cache_key"])

    v_cache_key = compute_verifier_cache_key(
        replay_cache_key=eff_replay_key,
        bundle_facts=bundle.kinematic_and_contact_facts,
        bundle_props=bundle.embodiment_proportions,
        reference_window_s=bundle.reference_window_s,
        image_paths=bundle.composite_triptych_images,
        provider=provider,
        model=model,
        thinking=thinking,
    )

    if use_cache and bundle.composite_triptych_images:
        sibling_cache_dirs: list[Path] = []
        if out_p.parent.name == "outputs" and out_p.parent.is_dir() and not out_p.parent.is_symlink():
            sibling_cache_dirs = [
                p for p in sorted(out_p.parent.iterdir())
                if p != out_p and p.is_dir() and not p.is_symlink()
            ]
        cached = lookup_verifier_cache(out_p, v_cache_key, extra_cache_dirs=sibling_cache_dirs)
        if cached is not None and isinstance(cached.get("verdict"), Mapping):
            verdict_doc = dict(cached["verdict"])
            verdict_doc["cache_hit"] = True
            verdict_doc["verifier_cache_key"] = v_cache_key
            verdict_doc["reference_window_s"] = [float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])]
            verdict_doc["composite_triptych_images"] = list(bundle.composite_triptych_images)
            verdict_doc.pop("verdict_history_path", None)
            hist_path_str: str | None = None
            if cached.get("cache_source_dir"):
                # Persist local VERIFIER_CACHE.json & immutable verdict_history entry so this output subdir stays self-contained.
                hist_p = record_verifier_verdict(out_p, v_cache_key, verdict_doc)
                hist_path_str = str(hist_p)
                verdict_doc["verdict_history_path"] = hist_path_str
            verdict_path = _write_json_atomic(out_p / "INDEPENDENT_VERIFIER_VERDICT.json", verdict_doc)
            return {
                "verdict_path": str(verdict_path),
                "verdict": verdict_doc,
                "bundle_anonymous_id": str(verdict_doc.get("anonymous_id") or bundle.anonymous_id),
                "verifier_cache_hit": True,
                "verifier_cache_key": v_cache_key,
                **({"verifier_cache_source": str(cached["cache_source_dir"])} if cached.get("cache_source_dir") else {}),
                **({"verdict_history_path": hist_path_str} if hist_path_str else {}),
            }

    if not bundle.composite_triptych_images:
        if not fallback_unknown_on_error:
            raise FileNotFoundError(f"Independent visual verifier requires composite triptych images in {out_p}")
        verdict = VerifierVerdict(
            anonymous_id=bundle.anonymous_id,
            overall_status="UNKNOWN",
            findings=(
                VerifierFinding(
                    time_range_s=(float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])),
                    objective_discrepancy="Composite triptych review images missing for independent verification",
                    evidence_refs=(),
                    severity="UNKNOWN",
                ),
            ),
            latency_s=0.0,
            token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        )
        verdict_doc = _verdict_to_dict(verdict, skipped=False, reason="missing_composite_triptych_images")
        verdict_doc["fallback_on_error"] = True
    else:
        adapter = verifier_adapter or IndependentVisualVerifierAdapter(
            provider=provider,
            model=model,
            thinking=thinking,
            auth_path=auth_path,
            models_path=models_path,
            base_url=base_url,
            api=api,
            node_bin=node_bin,
            fallback_unknown_on_error=fallback_unknown_on_error,
        )
        verdict = adapter.review_candidate(bundle)
        verdict_doc = _verdict_to_dict(verdict, skipped=False)
        last_rec = getattr(adapter, "last_review_record", None)
        if isinstance(last_rec, Mapping) and last_rec.get("error"):
            verdict_doc["fallback_on_error"] = True
            verdict_doc["reason"] = "verifier_invocation_or_parse_error"
        verdict_doc["findings"] = _scrub_blind_value(verdict_doc.get("findings") or [], feedback=True)

    verdict_doc["cache_hit"] = False
    verdict_doc["verifier_cache_key"] = v_cache_key
    verdict_doc["reference_window_s"] = [float(bundle.reference_window_s[0]), float(bundle.reference_window_s[1])]
    verdict_doc["composite_triptych_images"] = list(bundle.composite_triptych_images)
    hist_path = record_verifier_verdict(out_p, v_cache_key, verdict_doc)
    verdict_doc["verdict_history_path"] = str(hist_path)
    verdict_path = _write_json_atomic(out_p / "INDEPENDENT_VERIFIER_VERDICT.json", verdict_doc)
    return {
        "verdict_path": str(verdict_path),
        "verdict": verdict_doc,
        "bundle_anonymous_id": bundle.anonymous_id,
        "verifier_cache_hit": False,
        "verifier_cache_key": v_cache_key,
        "verdict_history_path": str(hist_path),
    }


def _is_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def run_local_replay_review(
    run_dir: str | Path,
    *,
    output_subdir: str = "review_15s",
    stop_after_s: float | None = None,
    final_review: bool = False,
    fps: int = 30,
    overwrite: bool = False,
    skip_verifier: bool = False,
    verifier_adapter: VerifierAdapter | None = None,
    request_path: str | Path | None = None,
    clip_path: str | Path | None = None,
    config_path: str | Path | None = None,
    reference_path: str | Path | None = None,
    provider: str = "openai-codex",
    model: str = "gpt-6.3-astra",
    thinking: str = "high",
    auth_path: str | Path | None = None,
    models_path: str | Path | None = None,
    base_url: str | None = None,
    api: str | None = None,
    node_bin: str | Path | None = None,
    fallback_unknown_on_error: bool = False,
) -> dict[str, Any]:
    import core  # noqa: F401
    from core.sim.bimanual_replay import replay
    from library.review_triptych import generate_review_triptych

    root = Path(run_dir).resolve()
    out_dir = (root / "outputs" / output_subdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = out_dir / "replay"

    prefix_dirs, end_step = collect_committed_prefix_dirs(root, stop_after_s=stop_after_s)
    if not prefix_dirs:
        raise FileNotFoundError(f"No committed native prefix directories found under {root}")

    clip, config, reference, resolved_req = resolve_run_scene_inputs(
        root,
        request_path=request_path,
        clip_path=clip_path,
        config_path=config_path,
        reference_path=reference_path,
    )

    from core.review.closeup_roi import CLOSEUP_RENDER_VERSION
    from harness.replay_cache import (
        compute_replay_cache_key,
        seed_replay_cache_from_sibling,
        verify_replay_cache,
        write_replay_cache_manifest,
    )

    from harness.pass1_loader import resolve_hand_reference_provenance

    pre_hand_prov = resolve_hand_reference_provenance(
        retarget=_load_npz_dict(Path(reference)) if Path(reference).is_file() else None,
        config_path=config,
        request_path=resolved_req,
        out_dir=out_dir,
    )
    include_staged_panel = bool(pre_hand_prov["hand_3d_gt_available"])
    eff_closeup_version = f"{CLOSEUP_RENDER_VERSION}:staged={int(include_staged_panel)}"

    cache_key_info = compute_replay_cache_key(
        clip=clip,
        config=config,
        reference=reference,
        prefix_dirs=prefix_dirs,
        end_step=end_step,
        fps=fps,
        closeup_version=eff_closeup_version,
        final_review=final_review,
        request_path=resolved_req,
    )
    replay_cache_key = cache_key_info["replay_cache_key"]
    closeup_cache_key = cache_key_info["closeup_cache_key"]
    final_review_cache_key = cache_key_info["final_review_cache_key"]
    use_cache = not overwrite
    verified_manifest = (
        verify_replay_cache(
            out_dir,
            replay_cache_key,
            expected_closeup_key=closeup_cache_key,
            require_triptych=True,
            require_closeups=False,
        )
        if use_cache
        else None
    )
    if use_cache and verified_manifest is None and out_dir.parent.name == "outputs" and out_dir.parent.is_dir() and not out_dir.parent.is_symlink():
        sibling_out_dirs = [
            p for p in sorted(out_dir.parent.iterdir())
            if p != out_dir and p.is_dir() and not p.is_symlink()
        ]
        verified_manifest = seed_replay_cache_from_sibling(
            out_dir,
            replay_cache_key,
            expected_closeup_key=closeup_cache_key,
            expected_final_review_key=(final_review_cache_key if final_review else None),
            sibling_dirs=sibling_out_dirs,
        )
    replay_cache_hit = verified_manifest is not None
    manifest_dirty = not replay_cache_hit

    if replay_cache_hit:
        replay_res = _read_json_safe(replay_dir / "RESULT.json") or {}
    else:
        if replay_dir.exists():
            shutil.rmtree(replay_dir)
        cu_stale = out_dir / "blind_closeups"
        if cu_stale.exists():
            shutil.rmtree(cu_stale)
        replay_res = replay(clip, config, reference, prefix_dirs, replay_dir, end_step=end_step)

    final_review_doc: dict[str, Any] | None = None
    if final_review:
        fr_key_match = (
            replay_cache_hit
            and isinstance(verified_manifest, Mapping)
            and str(verified_manifest.get("final_review_cache_key") or "") == final_review_cache_key
            and "replay/FINAL_REVIEW.json" in (verified_manifest.get("file_hashes") or {})
            and (replay_dir / "FINAL_REVIEW.json").is_file()
        )
        if fr_key_match:
            final_review_doc = _read_json_safe(replay_dir / "FINAL_REVIEW.json")
        else:
            stale_fr = replay_dir / "FINAL_REVIEW.json"
            if stale_fr.is_file():
                stale_fr.unlink()
                manifest_dirty = True
            elif isinstance(verified_manifest, Mapping) and verified_manifest.get("final_review_cache_key"):
                manifest_dirty = True
        if final_review_doc is None:
            if not resolved_req:
                final_review_doc = {
                    "status": "unavailable",
                    "objective_outcome": "unknown",
                    "error_code": "missing_request",
                    "error": "Pass-1 TRAJECTORY_REQUEST.json not found for evaluate_replay",
                }
            elif not _is_cuda_available():
                final_review_doc = {
                    "status": "unavailable",
                    "objective_outcome": "unknown",
                    "error_code": "cuda_unavailable",
                    "error": "CUDA is unavailable (torch.cuda.is_available() is False); FINAL_REVIEW.json requires CUDA",
                    "cuda_available": False,
                }
            else:
                from core.frozen.final_review import evaluate_replay
                from harness.service import DomainTools

                cfg_file = _select_final_review_config(root)
                tools = DomainTools(cfg_file if cfg_file is not None else {"run_root": str(root), "root": str(root)})
                try:
                    result_aid = tools.register(replay_dir / "RESULT.json", "actual_execution")
                    req_aid = tools.register(Path(resolved_req), "pass1_request")
                    final_review_doc = evaluate_replay(
                        tools,
                        {"request_artifact_id": req_aid},
                        {**replay_res, "receipts": {"RESULT.json": result_aid}},
                    )
                    manifest_dirty = True
                finally:
                    tools.close()

    if replay_cache_hit:
        dev_doc = _read_json_safe(out_dir / "REVIEW_DEVIATION_REPORT.json") or {}
        triptych_res = {
            "report_path": str(out_dir / "REVIEW_DEVIATION_REPORT.json"),
            "preview_path": str(out_dir / "REVIEW_TRIPTYCH_PREVIEW.png"),
            "video_path": str(out_dir / "REVIEW_TRIPTYCH.mp4") if (out_dir / "REVIEW_TRIPTYCH.mp4").is_file() else None,
            "video_status": "generated" if (out_dir / "REVIEW_TRIPTYCH.mp4").is_file() else "unavailable",
            "video_error": None,
            "frame_count": dev_doc.get("frame_count"),
        }
        cu_man = _read_json_safe(out_dir / "blind_closeups" / "BLIND_CLOSEUP_MANIFEST.json")
        if isinstance(cu_man, Mapping) and str((verified_manifest or {}).get("closeup_cache_key") or "") == closeup_cache_key:
            native_closeups_res = {
                "status": "ready",
                "manifest_path": str(out_dir / "blind_closeups" / "BLIND_CLOSEUP_MANIFEST.json"),
                "images": list(cu_man.get("images") or ()),
                "provenance": list(cu_man.get("provenance") or ()),
            }
        else:
            cu_stale = out_dir / "blind_closeups"
            if cu_stale.exists():
                shutil.rmtree(cu_stale)
            try:
                _rep_doc, _res_doc, ref_win_cu = _extract_reference_window_from_outputs(out_dir)
            except Exception:
                ref_win_cu = None
            try:
                native_closeups_res = generate_replay_native_closeups(
                    clip_path=clip,
                    config_path=config,
                    reference_path=reference,
                    replay_dir=replay_dir,
                    out_dir=out_dir,
                    reference_window_s=ref_win_cu,
                    include_staged_panel=include_staged_panel,
                )
            except Exception as exc:
                native_closeups_res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "images": [], "provenance": []}
            manifest_dirty = True
    else:
        staged_vid = next(
            (str(p) for p in (out_dir / "staged.mp4", Path(reference).parent / "reference.mp4") if p.is_file()),
            None,
        )
        triptych_res = generate_review_triptych(
            clip,
            config,
            reference,
            replay_dir,
            out_dir,
            staged_video_path=staged_vid,
            fps=fps,
        )

        try:
            ref_win_cu = None
            try:
                _rep_doc, _res_doc, ref_win_cu = _extract_reference_window_from_outputs(out_dir)
            except Exception:
                ref_win_cu = None
            native_closeups_res = generate_replay_native_closeups(
                clip_path=clip,
                config_path=config,
                reference_path=reference,
                replay_dir=replay_dir,
                out_dir=out_dir,
                reference_window_s=ref_win_cu,
                include_staged_panel=include_staged_panel,
            )
        except Exception as exc:
            native_closeups_res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "images": [], "provenance": []}

    if manifest_dirty:
        cache_rels = [
            "replay/RESULT.json",
            "replay/TRANSITIONS.npz",
            "replay/rollout.npz",
            "replay/retarget.npz",
            "replay/states.jsonl.gz",
            "REVIEW_DEVIATION_REPORT.json",
            "REVIEW_TRIPTYCH_PREVIEW.png",
            "REVIEW_TRIPTYCH.mp4",
            "blind_closeups/BLIND_CLOSEUP_MANIFEST.json",
        ]
        if (replay_dir / "FINAL_REVIEW.json").is_file() and (
            final_review or (isinstance(verified_manifest, Mapping) and "replay/FINAL_REVIEW.json" in (verified_manifest.get("file_hashes") or {}))
        ):
            cache_rels.append("replay/FINAL_REVIEW.json")
        cu_man_now = _read_json_safe(out_dir / "blind_closeups" / "BLIND_CLOSEUP_MANIFEST.json")
        if isinstance(cu_man_now, Mapping) and isinstance(cu_man_now.get("images"), list):
            for img_ent in cu_man_now["images"]:
                if isinstance(img_ent, Mapping):
                    rel_img = str(img_ent.get("rel_path") or "").strip()
                    if rel_img and _SAFE_CLOSEUP_BASENAME_RE.fullmatch(rel_img):
                        cache_rels.append(f"blind_closeups/{rel_img}")
        extra_meta: dict[str, Any] = {"closeup_cache_key": closeup_cache_key}
        if final_review and (replay_dir / "FINAL_REVIEW.json").is_file():
            extra_meta["final_review_cache_key"] = final_review_cache_key
        elif isinstance(verified_manifest, Mapping) and verified_manifest.get("final_review_cache_key") and (replay_dir / "FINAL_REVIEW.json").is_file():
            extra_meta["final_review_cache_key"] = verified_manifest["final_review_cache_key"]
        write_replay_cache_manifest(
            out_dir,
            replay_cache_key,
            rel_paths=cache_rels,
            extra=extra_meta,
        )

    from harness.pass1_loader import resolve_hand_reference_provenance

    local_hand_prov = resolve_hand_reference_provenance(
        retarget=_load_npz_dict(replay_dir / "retarget.npz"),
        config_path=config,
        request_path=resolved_req,
        out_dir=out_dir,
    )
    _write_json_atomic(
        out_dir / "HAND_REFERENCE_PROVENANCE.json",
        {
            "schema": "trajectory.hand_reference_provenance.v1",
            "hand_reference_provenance": local_hand_prov["provenance"],
            "hand_3d_gt_available": bool(local_hand_prov["hand_3d_gt_available"]),
            "source": str(local_hand_prov["source"]),
        },
    )

    verifier_res = run_blind_verifier_on_outputs(
        out_dir,
        config_path=config,
        request_path=resolved_req,
        skip_verifier=skip_verifier,
        verifier_adapter=verifier_adapter,
        provider=provider,
        model=model,
        thinking=thinking,
        auth_path=auth_path,
        models_path=models_path,
        base_url=base_url,
        api=api,
        node_bin=node_bin,
        fallback_unknown_on_error=fallback_unknown_on_error,
        use_cache=use_cache,
        replay_cache_key=replay_cache_key,
        hand_reference_provenance=local_hand_prov["provenance"],
    )

    whc_path = _resolve_whole_hand_contract_path(
        out_dir=out_dir, config_path=config, request_path=resolved_req
    )
    return {
        "schema": "trajectory.replay_review.v1",
        "mode": "local",
        "run_dir": str(root),
        "output_dir": str(out_dir),
        "replay_dir": str(replay_dir),
        "hand_reference_provenance": local_hand_prov["provenance"],
        "replay_cache_key": replay_cache_key,
        "closeup_cache_key": closeup_cache_key,
        "final_review_cache_key": final_review_cache_key,
        "replay_cache_hit": bool(replay_cache_hit),
        "prefix_dirs": [str(p) for p in prefix_dirs],
        "end_step": end_step,
        "whole_hand_contract_path": str(whc_path) if whc_path is not None else None,
        "replay_result": replay_res,
        "final_review": final_review_doc,
        "review_triptych": {
            "report_path": triptych_res.get("report_path"),
            "preview_path": triptych_res.get("preview_path"),
            "video_path": triptych_res.get("video_path"),
            "video_status": triptych_res.get("video_status"),
            "video_error": triptych_res.get("video_error"),
            "frame_count": triptych_res.get("frame_count"),
        },
        "native_closeups": {
            "status": native_closeups_res.get("status"),
            "manifest_path": native_closeups_res.get("manifest_path"),
            "image_count": len(native_closeups_res.get("images") or ()),
            "provenance_count": len(native_closeups_res.get("provenance") or ()),
            **({"error": native_closeups_res.get("error")} if native_closeups_res.get("error") else {}),
        },
        **verifier_res,
    }


def _parse_json_from_stdout(stdout: str | None) -> dict[str, Any]:
    """Parse multiline or log-prefixed top-level JSON object from remote CLI stdout without drilling into truncated nested dicts."""
    if not stdout:
        return {}
    stripped = stdout.strip()
    if not stripped:
        return {}
    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict):
            return direct
    except ValueError:
        pass

    decoder = json.JSONDecoder()
    parsed_dicts: list[dict[str, Any]] = []
    idx = 0
    n = len(stdout)
    while idx < n:
        nl = stdout.find("\n", idx)
        line_end = n if nl == -1 else nl
        if stdout.startswith("{", idx):
            try:
                obj, end = decoder.raw_decode(stdout, idx)
            except ValueError:
                idx = line_end + 1
                continue
            if isinstance(obj, dict):
                parsed_dicts.append(obj)
            # Advance to the start of the line following `end`
            after_nl = stdout.find("\n", max(end - 1, idx))
            idx = n if after_nl == -1 else after_nl + 1
            continue
        idx = line_end + 1

    if not parsed_dicts:
        # Single-line fallback only (never crosses newlines into truncated nested blocks)
        for line in reversed(stdout.splitlines()):
            bpos = line.find("{")
            if bpos == -1:
                continue
            try:
                obj, _end = decoder.raw_decode(line, bpos)
            except ValueError:
                continue
            if isinstance(obj, dict):
                parsed_dicts.append(obj)
                break

    for obj in reversed(parsed_dicts):
        if "schema" in obj:
            return obj
    return parsed_dicts[-1] if parsed_dicts else {}


def _default_ssh_runner(host: str, argv: Sequence[str], *, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    if not host or host.startswith("-"):
        raise ValueError(f"Unsafe or missing SSH host: {host!r}")
    return subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=15",
            "--",
            host,
            shlex.join(argv),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _default_scp_runner(host: str, remote_path: str, local_path: Path, *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    if not host or host.startswith("-"):
        raise ValueError(f"Unsafe or missing SSH host: {host!r}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            "scp",
            "-q",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=15",
            f"{host}:{remote_path}",
            str(local_path),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_remote_replay_review(
    *,
    ssh_host: str,
    remote_run_dir: str,
    local_out_dir: str | Path,
    remote_python: str = "python3",
    remote_source_root: str | None = None,
    output_subdir: str = "review_15s",
    stop_after_s: float | None = None,
    final_review: bool = False,
    fps: int = 30,
    overwrite: bool = False,
    skip_verifier: bool = False,
    verifier_adapter: VerifierAdapter | None = None,
    provider: str = "openai-codex",
    model: str = "gpt-6.3-astra",
    thinking: str = "high",
    auth_path: str | Path | None = None,
    models_path: str | Path | None = None,
    base_url: str | None = None,
    api: str | None = None,
    node_bin: str | Path | None = None,
    fallback_unknown_on_error: bool = False,
    ssh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    scp_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ssh_timeout_s: int = 900,
) -> dict[str, Any]:
    timeout_s = int(ssh_timeout_s)
    if timeout_s <= 0:
        raise ValueError(f"ssh_timeout_s must be positive, got {ssh_timeout_s!r}")
    local_out = Path(local_out_dir).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "replay").mkdir(parents=True, exist_ok=True)

    cli_args = [
        remote_python,
        "-B",
        "-m",
        "cli.replay_review",
        "--run-dir",
        remote_run_dir,
        "--output-subdir",
        output_subdir,
        "--fps",
        str(int(fps)),
        "--skip-verifier",
    ]
    if stop_after_s is not None:
        cli_args.extend(["--stop-after-s", str(float(stop_after_s))])
    if final_review:
        cli_args.append("--final-review")
    if overwrite:
        cli_args.append("--overwrite")

    env_vars = ["MUJOCO_GL=egl", "PYOPENGL_PLATFORM=egl"]
    if remote_source_root:
        env_vars.append(f"PYTHONPATH={remote_source_root}")
    remote_argv = ["env", *env_vars, *cli_args]
    run_ssh = ssh_runner or _default_ssh_runner
    if ssh_runner is None:
        proc = run_ssh(ssh_host, remote_argv, timeout=timeout_s)
    else:
        try:
            sig = inspect.signature(run_ssh)
            accepts_timeout = (
                "timeout" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            accepts_timeout = False
        proc = run_ssh(ssh_host, remote_argv, timeout=timeout_s) if accepts_timeout else run_ssh(ssh_host, remote_argv)
    if proc.returncode != 0:
        raise RuntimeError(f"Remote replay_review failed ({proc.returncode}): {proc.stderr or proc.stdout}")

    remote_summary = _parse_json_from_stdout(proc.stdout)

    remote_out_base = f"{remote_run_dir.rstrip('/')}/outputs/{output_subdir}"
    run_scp = scp_runner or _default_scp_runner
    required_files = [
        (f"{remote_out_base}/REVIEW_TRIPTYCH_PREVIEW.png", local_out / "REVIEW_TRIPTYCH_PREVIEW.png"),
        (f"{remote_out_base}/REVIEW_DEVIATION_REPORT.json", local_out / "REVIEW_DEVIATION_REPORT.json"),
        (f"{remote_out_base}/replay/RESULT.json", local_out / "replay" / "RESULT.json"),
    ]
    optional_files: list[tuple[str, Path]] = [
        (f"{remote_out_base}/replay/TRANSITIONS.npz", local_out / "replay" / "TRANSITIONS.npz"),
        (f"{remote_out_base}/replay/rollout.npz", local_out / "replay" / "rollout.npz"),
        (f"{remote_out_base}/replay/retarget.npz", local_out / "replay" / "retarget.npz"),
        (f"{remote_out_base}/replay/states.jsonl.gz", local_out / "replay" / "states.jsonl.gz"),
        (f"{remote_out_base}/REVIEW_TRIPTYCH.mp4", local_out / "REVIEW_TRIPTYCH.mp4"),
        (f"{remote_out_base}/replay/FINAL_REVIEW.json", local_out / "replay" / "FINAL_REVIEW.json"),
        (f"{remote_out_base}/REPLAY_CACHE_KEY.json", local_out / "REPLAY_CACHE_KEY.json"),
    ]
    remote_whc = remote_summary.get("whole_hand_contract_path")
    whc_candidates: list[str] = []
    if isinstance(remote_whc, str) and remote_whc.strip():
        whc_candidates.append(remote_whc.strip())
    whc_candidates.extend([
        f"{remote_out_base}/WHOLE_HAND_CONTRACT.json",
        f"{remote_run_dir.rstrip('/')}/WHOLE_HAND_CONTRACT.json",
        f"{remote_run_dir.rstrip('/')}/scene/WHOLE_HAND_CONTRACT.json",
    ])

    local_whc = local_out / "WHOLE_HAND_CONTRACT.json"
    local_cu_dir = local_out / "blind_closeups"
    remote_cu_meta = remote_summary.get("native_closeups") if isinstance(remote_summary.get("native_closeups"), Mapping) else {}
    remote_cu_expected = str(remote_cu_meta.get("status") or "").strip().lower() == "ready"
    remote_replay_key = str(remote_summary.get("replay_cache_key") or "").strip()
    remote_cu_key = str(remote_summary.get("closeup_cache_key") or "").strip() or None
    remote_fr_key = str(remote_summary.get("final_review_cache_key") or "").strip() or None

    from harness.replay_cache import verify_replay_cache

    local_cache_exact = False
    if (not overwrite) and remote_replay_key:
        verified_local = verify_replay_cache(
            local_out,
            remote_replay_key,
            expected_closeup_key=remote_cu_key,
            expected_final_review_key=remote_fr_key if final_review else None,
            require_triptych=True,
            require_closeups=remote_cu_expected,
            require_final_review=bool(final_review and isinstance(remote_summary.get("final_review"), Mapping) and remote_summary["final_review"].get("status") != "unavailable"),
        )
        local_cache_exact = verified_local is not None

    downloaded: list[str] = []
    if not local_cache_exact:
        # Always purge ALL previous local replay/triptych/optional/WHC/closeup files BEFORE downloading
        # whenever local cache does not strictly match the remote replay_cache_key so stale artifacts
        # from an earlier pre-rewind prefix can NEVER leak into the new bundle.
        if local_cu_dir.exists() or local_cu_dir.is_symlink():
            if local_cu_dir.is_symlink() or local_cu_dir.is_file():
                local_cu_dir.unlink()
            else:
                shutil.rmtree(local_cu_dir)
        for _rpath, lpath in (*required_files, *optional_files):
            if lpath.is_file():
                lpath.unlink()
        if local_whc.is_file():
            local_whc.unlink()
        local_hp_stale = local_out / "HAND_REFERENCE_PROVENANCE.json"
        if local_hp_stale.is_file() or local_hp_stale.is_symlink():
            local_hp_stale.unlink()

        for rpath, lpath in required_files:
            dl = run_scp(ssh_host, rpath, lpath)
            if dl.returncode != 0 or not lpath.is_file():
                raise RuntimeError(f"Failed downloading {rpath} from {ssh_host}: {dl.stderr or dl.stdout}")
            downloaded.append(str(lpath))

        for rpath, lpath in optional_files:
            if rpath.endswith("FINAL_REVIEW.json") and not final_review:
                continue
            if rpath.endswith(".mp4") and (remote_summary.get("review_triptych") or {}).get("video_status") == "unavailable":
                continue
            dl = run_scp(ssh_host, rpath, lpath)
            if dl.returncode == 0 and lpath.is_file():
                downloaded.append(str(lpath))

        for rpath in whc_candidates:
            if local_whc.is_file():
                break
            dl = run_scp(ssh_host, rpath, local_whc)
            if dl.returncode == 0 and local_whc.is_file():
                downloaded.append(str(local_whc))
                break

        # Download pre-rendered native-res ROI close-up manifest & verified JPEG sheets when present on remote
        remote_cu_manifest = f"{remote_out_base}/blind_closeups/BLIND_CLOSEUP_MANIFEST.json"
        local_cu_manifest = local_cu_dir / "BLIND_CLOSEUP_MANIFEST.json"
        dl_cu = run_scp(ssh_host, remote_cu_manifest, local_cu_manifest)
        if dl_cu.returncode != 0 or not local_cu_manifest.is_file():
            if remote_cu_expected:
                raise RuntimeError(
                    f"Remote reported native_closeups=ready but failed downloading {remote_cu_manifest}: {dl_cu.stderr or dl_cu.stdout}"
                )
        else:
            downloaded.append(str(local_cu_manifest))
            cu_doc = _read_json_safe(local_cu_manifest)
            if not isinstance(cu_doc, Mapping) or not isinstance(cu_doc.get("images"), list):
                raise RuntimeError(f"Invalid BLIND_CLOSEUP_MANIFEST.json downloaded from {remote_cu_manifest}")
            for item in cu_doc["images"]:
                if not isinstance(item, Mapping):
                    raise RuntimeError(f"Invalid non-object image entry in {remote_cu_manifest}")
                rel_img = str(item.get("rel_path") or "").strip()
                if not _SAFE_CLOSEUP_BASENAME_RE.fullmatch(rel_img):
                    raise RuntimeError(f"Unsafe close-up rel_path in remote manifest: {rel_img!r}")
                l_img = local_cu_dir / rel_img
                dl_img = run_scp(ssh_host, f"{remote_out_base}/blind_closeups/{rel_img}", l_img)
                if dl_img.returncode != 0 or not l_img.is_file():
                    raise RuntimeError(
                        f"Failed downloading referenced close-up image {rel_img} from {ssh_host}: {dl_img.stderr or dl_img.stdout}"
                    )
                downloaded.append(str(l_img))

        # Download optional hand reference provenance receipt so local/offline re-runs retain exact Track 1/2/3 provenance
        remote_hp = f"{remote_out_base}/HAND_REFERENCE_PROVENANCE.json"
        local_hp = local_out / "HAND_REFERENCE_PROVENANCE.json"
        dl_hp = run_scp(ssh_host, remote_hp, local_hp)
        if dl_hp.returncode == 0 and local_hp.is_file():
            downloaded.append(str(local_hp))
    elif (not remote_cu_expected) and (local_cu_dir.exists() or local_cu_dir.is_symlink()):
        # Purge stale local closeups whenever remote reported closeups unavailable/empty
        if local_cu_dir.is_symlink() or local_cu_dir.is_file():
            local_cu_dir.unlink()
        else:
            shutil.rmtree(local_cu_dir)

    remote_hand_prov = str(remote_summary.get("hand_reference_provenance") or "").strip() or None
    downloaded_hp = str(local_out / "HAND_REFERENCE_PROVENANCE.json") in downloaded
    if remote_hand_prov and not downloaded_hp:
        from harness.pass1_loader import resolve_hand_reference_provenance

        resolved_rhp = resolve_hand_reference_provenance(manifest=remote_hand_prov)
        _write_json_atomic(
            local_out / "HAND_REFERENCE_PROVENANCE.json",
            {
                "schema": "trajectory.hand_reference_provenance.v1",
                "hand_reference_provenance": resolved_rhp["provenance"],
                "hand_3d_gt_available": bool(resolved_rhp["hand_3d_gt_available"]),
                "source": "remote_summary",
            },
        )

    verifier_res = run_blind_verifier_on_outputs(
        local_out,
        config_path=None,
        skip_verifier=skip_verifier,
        verifier_adapter=verifier_adapter,
        provider=provider,
        model=model,
        thinking=thinking,
        auth_path=auth_path,
        models_path=models_path,
        base_url=base_url,
        api=api,
        node_bin=node_bin,
        fallback_unknown_on_error=fallback_unknown_on_error,
        use_cache=not overwrite,
        replay_cache_key=str(remote_summary.get("replay_cache_key") or "") or None,
        hand_reference_provenance=remote_hand_prov,
    )

    return {
        "schema": "trajectory.replay_review.v1",
        "mode": "remote",
        "ssh_host": ssh_host,
        "remote_run_dir": remote_run_dir,
        "output_dir": str(local_out),
        "downloaded_files": downloaded,
        "remote_summary": remote_summary,
        **verifier_res,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Replay committed native prefixes, render 3-way review triptych, and run blinded visual verification."
    )
    parser.add_argument("--run-dir", default=None, help="Local Pass-2 run root directory")
    parser.add_argument("--output-subdir", default="review_15s", help="Subdirectory under <run>/outputs/ (default: review_15s)")
    parser.add_argument("--stop-after-s", type=float, default=None, help="Optional reference horizon stop in seconds (e.g. 15.0)")
    parser.add_argument("--final-review", action="store_true", help="Also execute core.frozen.final_review.evaluate_replay")
    parser.add_argument("--fps", type=int, default=30, help="Triptych video FPS (default: 30)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing replay/review directory")
    parser.add_argument("--skip-verifier", action="store_true", help="Skip external LLM verifier call and emit UNKNOWN verdict")

    parser.add_argument("--request", default=None, help="Explicit Pass-1 TRAJECTORY_REQUEST.json path (local mode)")
    parser.add_argument("--clip", default=None, help="Explicit clip directory (local mode)")
    parser.add_argument("--config", default=None, help="Explicit scene config.json (local mode)")
    parser.add_argument("--reference", default=None, help="Explicit retarget.npz (local mode)")

    parser.add_argument("--ssh-host", default=None, help="Remote SSH host for remote replay + download")
    parser.add_argument("--remote-run-dir", default=None, help="Remote Pass-2 run root directory")
    parser.add_argument("--remote-python", default="python3", help="Remote Python executable")
    parser.add_argument("--remote-source-root", default=None, help="Remote source root added to PYTHONPATH")
    parser.add_argument("--local-out-dir", default=None, help="Local output dir for remote downloads (defaults to <run-dir>/outputs/<output-subdir>)")
    parser.add_argument("--ssh-timeout-s", type=int, default=900, help="SSH execution timeout in seconds for remote replay (default: 900)")

    parser.add_argument("--provider", default="openai-codex", help="Verifier provider")
    parser.add_argument("--model", default="gpt-6.3-astra", help="Verifier model")
    parser.add_argument("--thinking", default="high", help="Verifier thinking effort")
    parser.add_argument("--auth-path", default=None, help="Optional isolated Pi auth.json path")
    parser.add_argument("--models-path", default=None, help="Optional isolated Pi models.json path")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible relay base URL")
    parser.add_argument("--api", default=None, help="Optional Pi API protocol override (e.g. openai-responses)")
    parser.add_argument("--node", default=None, help="Explicit Node.js binary for llm_bridge.mjs")
    parser.add_argument("--fallback-unknown-on-error", action="store_true", help="Return UNKNOWN instead of raising on verifier error")
    args = parser.parse_args(argv)

    if args.ssh_host or args.remote_run_dir:
        if not (args.ssh_host and args.remote_run_dir):
            raise SystemExit("Remote mode requires both --ssh-host and --remote-run-dir")
        if args.local_out_dir:
            local_out = Path(args.local_out_dir).resolve()
        elif args.run_dir:
            local_out = (Path(args.run_dir).resolve() / "outputs" / args.output_subdir).resolve()
        else:
            local_out = (Path.cwd() / "outputs" / args.output_subdir).resolve()
        res = run_remote_replay_review(
            ssh_host=args.ssh_host,
            remote_run_dir=args.remote_run_dir,
            local_out_dir=local_out,
            remote_python=args.remote_python,
            remote_source_root=args.remote_source_root,
            output_subdir=args.output_subdir,
            stop_after_s=args.stop_after_s,
            final_review=args.final_review,
            fps=args.fps,
            overwrite=args.overwrite,
            skip_verifier=args.skip_verifier,
            provider=args.provider,
            model=args.model,
            thinking=args.thinking,
            auth_path=args.auth_path,
            models_path=args.models_path,
            base_url=args.base_url,
            api=args.api,
            node_bin=args.node,
            fallback_unknown_on_error=args.fallback_unknown_on_error,
            ssh_timeout_s=args.ssh_timeout_s,
        )
    else:
        if not args.run_dir:
            raise SystemExit("Local mode requires --run-dir")
        res = run_local_replay_review(
            args.run_dir,
            output_subdir=args.output_subdir,
            stop_after_s=args.stop_after_s,
            final_review=args.final_review,
            fps=args.fps,
            overwrite=args.overwrite,
            skip_verifier=args.skip_verifier,
            request_path=args.request,
            clip_path=args.clip,
            config_path=args.config,
            reference_path=args.reference,
            provider=args.provider,
            model=args.model,
            thinking=args.thinking,
            auth_path=args.auth_path,
            models_path=args.models_path,
            base_url=args.base_url,
            api=args.api,
            node_bin=args.node,
            fallback_unknown_on_error=args.fallback_unknown_on_error,
        )
    print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
