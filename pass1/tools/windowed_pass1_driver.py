"""White-box windowed Pass 1 Stage-3 orchestrator for long clips.

Executes the 4-phase windowed Pass 1 workflow while preserving a single global
FRONTEND_MANIFEST.json, global frozen Stage-1/2 state, global frame clock,
shared Pass 1 skill library (ctx.skills), and final authoritative full-clip
rehearse_and_verify (ground()) + submit_pass1 (publish()):

  Phase 1: Ensure shared global frozen_object_state.json exists
           (--from-frozen-object-state or global Stage 1+2 via pi/pass1.mjs).
  Phase 2: Plan overlapping windows via authoring_adapter.windowed_pass1.plan_stage3_windows
           and run Stage-3 window Pi workers (--base-state + --stage3-window),
           collecting each window's WINDOW_DRAFT.json.
  Phase 3: Merge all WINDOW_DRAFT.json files via merge_window_hand_drafts,
           persisting MERGED_GLOBAL_STATE.json & SEAM_AUDIT_REPORT.json
           (preserving union of non-overwritten skill_refs), with optional
           targeted overlap-refinement windows when status == 'seam_violations'.
  Phase 4: Run authoritative full-clip Stage 3 (--base-state MERGED_GLOBAL_STATE.json
           WITHOUT --stage3-window) to run real full-clip rehearse_and_verify
           and submit_pass1, emitting TRAJECTORY_REQUEST.json for Pass 2.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


HERE = Path(__file__).resolve().parents[1]
WINDOWED_DRIVER_SUMMARY_SCHEMA = 'pass1_windowed_driver_summary.v1'
SEAM_AUDIT_REPORT_SCHEMA = 'pass1_seam_audit_report.v1'
FINAL_STAGE3_BINDING_SCHEMA = 'pass1_final_stage3_binding.v1'
FINAL_STAGE3_BINDING_FILENAME = 'FINAL_STAGE3_BINDING.json'
AUTO_GEOMETRY_BINDING_SCHEMA = 'pass1_auto_geometry_binding.v1'
AUTO_GEOMETRY_BINDING_FILENAME = 'AUTO_GEOMETRY_BINDING.json'
VALID_STAGE3_MODES = ('privileged_rehearsal', 'geometric_init_v1')
VALID_RETARGET_MODES = ('auto', 'contact_28dof', 'legacy_video')
VALID_GLOBAL_HAND_PLANS = ('llm_refined', 'auto_geometry')
DEFAULT_GLOBAL_HAND_PLAN = 'llm_refined'


def resolve_pass1_production_modes(
    *,
    global_hand_plan: str | None = None,
    retarget_mode: str | None = None,
    stage3_mode: str | None = None,
) -> tuple[str, str | None, str | None]:
    """Resolve orthogonal (global_hand_plan, retarget_mode, stage3_mode) production settings.

    Default ``global_hand_plan`` remains ``'llm_refined'`` until Plan C acceptance passes.
    Under ``'auto_geometry'``, omitted ``retarget_mode`` / ``stage3_mode`` default to
    ``'contact_28dof'`` and ``'geometric_init_v1'`` respectively while explicit overrides are kept.
    """
    eff_plan = DEFAULT_GLOBAL_HAND_PLAN if global_hand_plan is None else str(global_hand_plan).strip()
    if eff_plan not in VALID_GLOBAL_HAND_PLANS:
        raise ValueError(
            f'Invalid global_hand_plan {global_hand_plan!r}; expected one of {VALID_GLOBAL_HAND_PLANS}'
        )
    eff_rt = str(retarget_mode).strip() if retarget_mode is not None else None
    if eff_rt is not None and eff_rt not in VALID_RETARGET_MODES:
        raise ValueError(f'Invalid retarget_mode {retarget_mode!r}; expected one of {VALID_RETARGET_MODES}')
    eff_s3 = str(stage3_mode).strip() if stage3_mode is not None else None
    if eff_s3 is not None and eff_s3 not in VALID_STAGE3_MODES:
        raise ValueError(f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
    if eff_plan == 'auto_geometry':
        if eff_rt is None:
            eff_rt = 'contact_28dof'
        if eff_s3 is None:
            eff_s3 = 'geometric_init_v1'
    return eff_plan, eff_rt, eff_s3


def compute_pass1_code_version(project: Path | None = None) -> str:
    """Compute a deterministic code-version digest for cache & resume isolation.

    Includes the 28-DoF contact retargeting solver (contact_retarget_28dof.py) and
    coupling mode contract builder (coupling_modes.py) so solver or contract changes
    immediately invalidate auto_geometry bindings and caches.
    """
    base = Path(project).resolve() if project is not None else HERE
    file_groups = (
        ('tools/windowed_pass1_driver.py',),
        ('pi/pass1_remote.py',),
        ('code/pipeline/scene_adapter/adapter.py', 'pipeline/scene_adapter/adapter.py'),
        ('code/pipeline/scene_adapter/contact_retarget_pass1.py', 'pipeline/scene_adapter/contact_retarget_pass1.py'),
        ('code/pipeline/bimanual_reference.py', 'pipeline/bimanual_reference.py'),
        ('code/pipeline/semantic_pass1.py', 'pipeline/semantic_pass1.py'),
        ('code/operation_library_v1/library/contact_retarget_28dof.py', 'operation_library_v1/library/contact_retarget_28dof.py'),
        ('code/operation_library_v1/library/coupling_modes.py', 'operation_library_v1/library/coupling_modes.py'),
        ('tools/prepare_from_pass1.py',),
    )
    h = hashlib.sha256()
    for group in file_groups:
        for rel in group:
            p = base / rel
            if p.is_file():
                h.update(group[0].encode('utf-8'))
                h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode('utf-8'))
                break
    return h.hexdigest()


def compute_solver_config_identity(
    project: Path | None = None,
    *,
    retarget_mode: str | None = None,
    solver_config_overrides: dict | None = None,
) -> dict:
    """Capture active 28-DoF retargeting solver file digest, version, and configuration."""
    base = Path(project).resolve() if project is not None else HERE
    solver_path = None
    for rel in (
        'code/operation_library_v1/library/contact_retarget_28dof.py',
        'operation_library_v1/library/contact_retarget_28dof.py',
    ):
        cand = base / rel
        if cand.is_file():
            solver_path = cand
            break
    solver_file_sha = hashlib.sha256(solver_path.read_bytes()).hexdigest() if solver_path is not None else None
    coupling_path = None
    for rel in (
        'code/operation_library_v1/library/coupling_modes.py',
        'operation_library_v1/library/coupling_modes.py',
    ):
        cand = base / rel
        if cand.is_file():
            coupling_path = cand
            break
    coupling_file_sha = hashlib.sha256(coupling_path.read_bytes()).hexdigest() if coupling_path is not None else None

    solver_version = None
    default_cfg: dict | None = None
    if solver_path is not None:
        try:
            from dataclasses import asdict as _asdict
            op_lib = str(solver_path.parents[1])
            if op_lib not in sys.path:
                sys.path.insert(0, op_lib)
            from library.contact_retarget_28dof import CONTACT_RETARGET_SOLVER_VERSION, ContactRetargetConfig
            solver_version = str(CONTACT_RETARGET_SOLVER_VERSION)
            default_cfg = _asdict(ContactRetargetConfig())
        except Exception:
            solver_version = None
            default_cfg = None

    effective_cfg = dict(default_cfg) if isinstance(default_cfg, dict) else {}
    if isinstance(solver_config_overrides, dict):
        effective_cfg.update(solver_config_overrides)

    payload = {
        'retarget_mode': str(retarget_mode) if retarget_mode is not None else None,
        'solver_version': solver_version,
        'solver_file_sha256': solver_file_sha,
        'coupling_modes_file_sha256': coupling_file_sha,
        'config': effective_cfg,
    }
    return {
        **payload,
        'solver_config_digest': _canonical_sha256(payload),
    }


def extract_release_manifest_identity(
    release: dict | None,
    *,
    manifest: dict | None = None,
    remote_root: str | Path | None = None,
) -> dict:
    """Extract immutable release manifest identity (release_id, digests, manifest sha256, remote_root)."""
    rel_dict = release if isinstance(release, dict) else {}
    if isinstance(rel_dict.get('release_manifest_identity'), dict):
        return copy.deepcopy(rel_dict['release_manifest_identity'])

    manifest_doc = manifest if isinstance(manifest, dict) else None
    manifest_path_raw = rel_dict.get('manifest')
    manifest_sha = None
    if isinstance(manifest_path_raw, (str, Path)) and str(manifest_path_raw).strip():
        mp = Path(manifest_path_raw)
        if mp.is_file():
            try:
                manifest_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
                if manifest_doc is None:
                    loaded = json.loads(mp.read_text(encoding='utf-8'))
                    if isinstance(loaded, dict):
                        manifest_doc = loaded
            except Exception:
                pass

    md = manifest_doc if isinstance(manifest_doc, dict) else {}
    return {
        'release_id': md.get('release_id') or rel_dict.get('release_id'),
        'catalog_digest': md.get('catalog_digest') or rel_dict.get('catalog_digest'),
        'protocol_digest': md.get('protocol_digest') or rel_dict.get('protocol_digest'),
        'manifest_sha256': manifest_sha,
        'remote_root': str(remote_root) if remote_root is not None else (
            str(rel_dict['remote_root']) if rel_dict.get('remote_root') is not None else None
        ),
    }


def _load_real_rgb_config_arg(raw: str | Path | None) -> dict | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith('{'):
        doc = json.loads(text)
    else:
        doc = read_json(Path(text).resolve(strict=True))
    if not isinstance(doc, dict) or not doc:
        raise ValueError('--real-rgb-config must decode to a non-empty JSON object')
    return doc


def _pass1_mjs_supports_flag(project: Path, flag_name: str) -> bool:
    script = Path(project) / 'pi/pass1.mjs'
    if not script.is_file():
        return False
    try:
        text = script.read_text(encoding='utf-8')
    except OSError:
        return False
    return f"'{flag_name}'" in text or f'"{flag_name}"' in text


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json_atomic(path: str | Path, document) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, dest)
    return dest


def merge_skill_refs(window_drafts: list[dict], *, base_skill_refs: list[dict] | None = None) -> list[dict]:
    """Build deterministic deduplicated union of non-overwritten Pass 1 skill_refs across windows."""
    merged: list[dict] = []
    seen_keys: set[tuple] = set()

    def _add_rows(rows, *, window_index=None):
        for row in (rows or ()):
            if not isinstance(row, dict):
                continue
            if row.get('overwritten') is True:
                continue
            sid = row.get('skill_id')
            if not isinstance(sid, str) or not sid.strip():
                continue
            key = (
                sid,
                int(row.get('skill_version', 1)),
                str(row.get('candidate_ref') or ''),
                str(row.get('adopted_state_ref') or ''),
                str(row.get('hand') or ''),
                tuple(row['frame_range']) if isinstance(row.get('frame_range'), (list, tuple)) else None,
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            entry = copy.deepcopy(row)
            if window_index is not None and 'window_index' not in entry:
                entry['window_index'] = int(window_index)
            merged.append(entry)

    _add_rows(base_skill_refs)
    for idx, draft in enumerate(window_drafts or ()):
        if not isinstance(draft, dict):
            continue
        win = draft.get('window') if isinstance(draft.get('window'), dict) else {}
        w_idx = win.get('window_index', idx)
        _add_rows(draft.get('skill_refs'), window_index=w_idx)
    return merged


def normalize_window_drafts_for_merge(
    base_state: dict,
    window_drafts: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Verify immutable global scope keys match across drafts and re-scope session IDs for merge_window_hand_drafts.

    Window workers each run with their own unique Pi authoring session ID, while
    sharing the exact same global (frontend, source, deployment) binding. This
    helper fails closed if any draft differs on (frontend, source, deployment)
    and normalizes each draft's authoring_state.scope to the shared base scope
    while preserving per-window worker session provenance.
    """
    if not isinstance(window_drafts, (list, tuple)) or not window_drafts:
        raise ValueError('window_drafts must be a non-empty list')
    base_scope = copy.deepcopy(base_state.get('scope') or {}) if isinstance(base_state, dict) else {}
    # Scene/video identity keys must match strictly across drafts; 'deployment' embeds release_id
    # in deployed RELEASE/DEPLOYMENT.json and may legitimately differ when reusing a frozen Stage-2
    # bundle or passing window draft across code-only releases (recorded in worker_audit for provenance).
    global_keys = ('frontend', 'source')
    all_scope_keys = ('frontend', 'source', 'deployment')

    # Fill missing base_scope keys from the first draft if base_state was a bare spec.
    first_scope = (
        (window_drafts[0].get('authoring_state') or {}).get('scope')
        if isinstance(window_drafts[0], dict) else None
    )
    if isinstance(first_scope, dict):
        for k in all_scope_keys:
            if k not in base_scope and k in first_scope:
                base_scope[k] = first_scope[k]
        if 'session' not in base_scope and 'session' in first_scope:
            base_scope['session'] = first_scope['session']

    normalized: list[dict] = []
    worker_audit: list[dict] = []
    for idx, draft in enumerate(window_drafts):
        if not isinstance(draft, dict) or 'window' not in draft or 'authoring_state' not in draft:
            raise ValueError(f'window_drafts[{idx}] must contain both "window" and "authoring_state"')
        st = copy.deepcopy(draft['authoring_state'])
        if not isinstance(st, dict) or not isinstance(st.get('spec'), dict):
            raise ValueError(f'window_drafts[{idx}].authoring_state must contain a valid spec')
        d_scope = st.get('scope') if isinstance(st.get('scope'), dict) else {}
        for k in global_keys:
            if k in base_scope and k in d_scope and d_scope[k] != base_scope[k]:
                raise ValueError(
                    f'window_drafts[{idx}] global scope mismatch on {k!r}: '
                    f'{d_scope[k]!r} != {base_scope[k]!r}'
                )
        worker_audit.append({
            'window_index': int((draft.get('window') or {}).get('window_index', idx)),
            'start_frame': (draft.get('window') or {}).get('start_frame'),
            'end_frame': (draft.get('window') or {}).get('end_frame'),
            'worker_session': d_scope.get('session'),
            'worker_deployment': d_scope.get('deployment'),
            'state_ref': draft.get('state_ref'),
            'draft_path': draft.get('draft_path'),
        })
        if base_scope:
            st['scope'] = copy.deepcopy(base_scope)
        item = {
            'window': copy.deepcopy(draft['window']),
            'authoring_state': st,
        }
        if 'state_ref' in draft:
            item['state_ref'] = draft['state_ref']
        if 'skill_refs' in draft:
            item['skill_refs'] = copy.deepcopy(draft['skill_refs'])
        normalized.append(item)
    return normalized, worker_audit


def summarize_window_plan(windows: list[dict]) -> dict:
    """Summarize planned Stage-3 windows and cutpoint hand-load analysis for dry-run inspection."""
    cutpoints = []
    in_grasp_cutpoints = 0
    for idx in range(len(windows) - 1):
        left = windows[idx]
        right = windows[idx + 1]
        exit_load = left.get('exit_hand_load') or {}
        entry_load = right.get('entry_hand_load') or {}
        active_hands = sorted({
            h for load in (exit_load, entry_load)
            for h, row in load.items()
            if isinstance(row, dict) and row.get('in_grasp')
        })
        in_grasp = bool(
            left.get('in_grasp_cutpoint_exit')
            or right.get('in_grasp_cutpoint_entry')
            or active_hands
        )
        if in_grasp:
            in_grasp_cutpoints += 1
        cutpoints.append({
            'seam_index': idx,
            'left_window_index': int(left.get('window_index', idx)),
            'right_window_index': int(right.get('window_index', idx + 1)),
            'cut_frame': int(left.get('core_end_frame', left['end_frame'])),
            'overlap_frames': left.get('overlap_with_next_frames') or right.get('overlap_with_prev_frames'),
            'in_grasp_cutpoint': in_grasp,
            'active_grasp_hands': active_hands,
            'exit_hand_load': exit_load,
            'entry_hand_load': entry_load,
        })
    first_frame = int(windows[0]['start_frame']) if windows else None
    last_frame = int(windows[-1]['end_frame']) if windows else None
    start_s = windows[0].get('start_time_s') if windows else None
    end_s = windows[-1].get('end_time_s') if windows else None
    return {
        'window_count': len(windows),
        'frame_range': [first_frame, last_frame] if first_frame is not None else None,
        'duration_s': round(float(end_s) - float(start_s), 4) if (start_s is not None and end_s is not None) else None,
        'seam_count': len(cutpoints),
        'in_grasp_cutpoint_count': in_grasp_cutpoints,
        'cutpoints': cutpoints,
    }


HAND_SEAM_VIOLATION_CHECKS = frozenset({
    'kinematics',
    'kinematic_continuity',
    'seam_penetration',
    'grasp_continuity',
    'encoding_round_trip',
    'encoding',
    'seam',
})
OBJECT_LAYER_VIOLATION_CHECKS = frozenset({
    'near_field_interactions',
})
_SINGLE_FRAME_KEYS = ('source_frame', 'frame', 'worst_frame')
_INTERVAL_OR_LIST_FRAME_KEYS = ('source_frames', 'frame_range', 'overlap_frames')
_DISCRETE_FRAME_LIST_KEYS = ('worst_source_frames', 'affected_frames', 'frames')
_OBJECT_LAYER_UNRESOLVED_REASON = (
    'Frozen Stage-1/2 object-layer violation (e.g. near_field_interactions between '
    'frozen object trajectories) cannot be repaired by hand-only Stage-3 seam '
    'refinement windows; global failure evidence is preserved unchanged.'
)


def _is_int_not_bool(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _dedup_dict_rows(rows) -> list[dict]:
    deduped: list[dict] = []
    seen: set[str] = set()
    for row in (rows or ()):
        if not isinstance(row, dict):
            continue
        key = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(copy.deepcopy(row))
    return deduped


def _extract_row_frames_and_intervals(row: dict) -> tuple[set[int], list[int], list[tuple[int, int]]]:
    """Parse seam_index, discrete frame points, and inclusive [start, end] frame intervals from one violation row."""
    indices: set[int] = set()
    frames: list[int] = []
    intervals: list[tuple[int, int]] = []
    if not isinstance(row, dict):
        return indices, frames, intervals

    if _is_int_not_bool(row.get('seam_index')):
        indices.add(int(row['seam_index']))

    for fk in _SINGLE_FRAME_KEYS:
        fv = row.get(fk)
        if _is_int_not_bool(fv):
            frames.append(int(fv))

    for ik in _INTERVAL_OR_LIST_FRAME_KEYS:
        iv = row.get(ik)
        if _is_int_not_bool(iv):
            frames.append(int(iv))
        elif isinstance(iv, (list, tuple)):
            if len(iv) == 2 and _is_int_not_bool(iv[0]) and _is_int_not_bool(iv[1]):
                a, b = int(iv[0]), int(iv[1])
                intervals.append((min(a, b), max(a, b)))
            elif len(iv) == 1 and _is_int_not_bool(iv[0]):
                frames.append(int(iv[0]))
            else:
                for x in iv:
                    if _is_int_not_bool(x):
                        frames.append(int(x))
                    elif isinstance(x, (list, tuple)) and len(x) == 2 and _is_int_not_bool(x[0]) and _is_int_not_bool(x[1]):
                        a, b = int(x[0]), int(x[1])
                        intervals.append((min(a, b), max(a, b)))

    for lk in _DISCRETE_FRAME_LIST_KEYS:
        lv = row.get(lk)
        if isinstance(lv, (list, tuple)):
            for x in lv:
                if _is_int_not_bool(x):
                    frames.append(int(x))
                elif isinstance(x, (list, tuple)) and len(x) == 2 and _is_int_not_bool(x[0]) and _is_int_not_bool(x[1]):
                    a, b = int(x[0]), int(x[1])
                    intervals.append((min(a, b), max(a, b)))

    for iv in (row.get('affected_source_intervals') or ()):
        if isinstance(iv, (list, tuple)) and len(iv) == 2 and _is_int_not_bool(iv[0]) and _is_int_not_bool(iv[1]):
            a, b = int(iv[0]), int(iv[1])
            intervals.append((min(a, b), max(a, b)))

    return indices, frames, intervals


def _normalize_row_source_frames(row: dict):
    """Return a clean JSON-serializable representation of a row's source_frames interval or frame list."""
    if not isinstance(row, dict):
        return None
    for key in ('source_frames', 'frame_range'):
        val = row.get(key)
        if _is_int_not_bool(val):
            return [int(val), int(val)]
        if isinstance(val, (list, tuple)) and val:
            if all(_is_int_not_bool(x) for x in val):
                if len(val) == 2:
                    a, b = int(val[0]), int(val[1])
                    return [min(a, b), max(a, b)]
                return [int(x) for x in val]
            nested = [
                [min(int(x[0]), int(x[1])), max(int(x[0]), int(x[1]))]
                for x in val
                if isinstance(x, (list, tuple)) and len(x) == 2 and _is_int_not_bool(x[0]) and _is_int_not_bool(x[1])
            ]
            if nested:
                return nested
    _idx, frames, intervals = _extract_row_frames_and_intervals(row)
    if intervals:
        return [intervals[0][0], intervals[0][1]] if len(intervals) == 1 else [[s, e] for s, e in intervals]
    if frames:
        return sorted(set(frames))
    return None


def _matching_seam_indices(
    seam_reports: list[dict],
    *,
    indices: set[int],
    frames: list[int],
    intervals: list[tuple[int, int]],
    pad_frames: int,
) -> list[int]:
    """Return ordered seam indices whose padded overlap [s_ov - pad, e_ov + pad] matches indices, frames, or intervals."""
    matched: list[int] = []
    seen: set[int] = set()
    pad = int(pad_frames)
    for idx, sr in enumerate(seam_reports or ()):
        if not isinstance(sr, dict):
            continue
        ov = sr.get('overlap_frames')
        if not (isinstance(ov, (list, tuple)) and len(ov) == 2):
            continue
        if not (_is_int_not_bool(ov[0]) and _is_int_not_bool(ov[1])):
            continue
        s_ov, e_ov = int(ov[0]), int(ov[1])
        if s_ov > e_ov:
            s_ov, e_ov = e_ov, s_ov
        s_idx = int(sr['seam_index']) if _is_int_not_bool(sr.get('seam_index')) else idx
        lo = s_ov - pad
        hi = e_ov + pad
        hits_point = any(lo <= f <= hi for f in frames)
        hits_interval = any(iv_s <= hi and iv_e >= lo for iv_s, iv_e in intervals)
        if s_idx in indices or hits_point or hits_interval:
            if s_idx not in seen:
                seen.add(s_idx)
                matched.append(s_idx)
    return matched


def _violation_check_name(v_item: dict) -> str:
    raw = v_item.get('check')
    if not isinstance(raw, str) or not raw.strip():
        raw = v_item.get('kind')
    if not isinstance(raw, str) or not raw.strip():
        return 'unknown'
    return raw.strip().lower()


def classify_post_merge_violations(
    post_merge_verification: dict | None,
    seam_reports: list[dict] | None = None,
    *,
    pad_frames: int = 30,
) -> dict:
    """Classify post_merge_verification failures into hand-seam-repairable vs object-layer/non-hand-seam violations.

    Preserves 100% of failure evidence (object pairs, source_frames intervals, raw detail rows, and
    unresolved reasons) while preventing hand-only seam refinement loops from spinning on frozen
    object-layer violations such as near_field_interactions.
    """
    pmv = post_merge_verification if isinstance(post_merge_verification, dict) else {}
    seams = seam_reports if isinstance(seam_reports, list) else []
    post_merge_passed = pmv.get('passed') if isinstance(pmv.get('passed'), bool) else None

    raw_violations = [v for v in (pmv.get('violations') or ()) if isinstance(v, dict)]
    by_check_details: dict[str, list[dict]] = {}
    by_check_items: dict[str, list[dict]] = {}
    for v_item in raw_violations:
        chk = _violation_check_name(v_item)
        by_check_items.setdefault(chk, []).append(v_item)
        if isinstance(v_item.get('details'), list):
            by_check_details.setdefault(chk, []).extend(
                d for d in v_item['details'] if isinstance(d, dict)
            )

    hand_seam_violations: list[dict] = []
    object_layer_violations: list[dict] = []
    non_hand_seam_violations: list[dict] = []
    handled_checks: set[str] = set()

    # 1. Explicit hand-seam-layer checks (kinematics, seam_penetration, grasp_continuity, encoding).
    explicit_hand_specs = (
        ('kinematics', ('kinematics', 'kinematic_continuity'), 'kinematics_passed', 'kinematics_failures'),
        ('seam_penetration', ('seam_penetration',), 'seam_penetration_passed', 'seam_penetration_failures'),
        ('grasp_continuity', ('grasp_continuity',), 'grasp_continuity_passed', 'grasp_continuity_failures'),
    )
    for canonical_check, aliases, passed_key, failures_key in explicit_hand_specs:
        handled_checks.update(aliases)
        combined_rows: list[dict] = []
        if isinstance(pmv.get(failures_key), list):
            combined_rows.extend(r for r in pmv[failures_key] if isinstance(r, dict))
        for alias in aliases:
            combined_rows.extend(by_check_details.get(alias, ()))
        details = _dedup_dict_rows(combined_rows)
        has_flag_fail = pmv.get(passed_key) is False
        has_violation_item = any(alias in by_check_items for alias in aliases)
        if has_flag_fail or has_violation_item or details:
            hand_seam_violations.append({
                'check': canonical_check,
                'layer': 'hand_seam',
                'repairable_by_hand_seam_window': True,
                'count': len(details) if details else sum(int(v.get('count') or 1) for a in aliases for v in by_check_items.get(a, ())) or 1,
                'details': details,
            })

    encoding_aliases = ('encoding_round_trip', 'encoding')
    handled_checks.update(encoding_aliases)
    encoding_items = [copy.deepcopy(v) for a in encoding_aliases for v in by_check_items.get(a, ())]
    if pmv.get('encoding_passed') is False or encoding_items:
        enc_details: list[dict] = []
        for item in encoding_items:
            if isinstance(item.get('details'), list):
                enc_details.extend(d for d in item['details'] if isinstance(d, dict))
            else:
                enc_details.append(copy.deepcopy(item))
        hand_seam_violations.append({
            'check': 'encoding_round_trip',
            'layer': 'hand_seam',
            'repairable_by_hand_seam_window': True,
            'count': len(enc_details) if enc_details else 1,
            'details': _dedup_dict_rows(enc_details),
        })

    # 2. Explicit object-layer / global-base checks (frozen object near_field_interactions).
    handled_checks.update(OBJECT_LAYER_VIOLATION_CHECKS)
    nf_rows_raw: list[dict] = []
    if isinstance(pmv.get('degraded_pairs'), list):
        nf_rows_raw.extend(r for r in pmv['degraded_pairs'] if isinstance(r, dict))
    for obj_chk in sorted(OBJECT_LAYER_VIOLATION_CHECKS):
        nf_rows_raw.extend(by_check_details.get(obj_chk, ()))
    nf_details = _dedup_dict_rows(nf_rows_raw)
    has_nf_fail = pmv.get('near_field_passed') is False or any(chk in by_check_items for chk in OBJECT_LAYER_VIOLATION_CHECKS) or bool(nf_details)
    if has_nf_fail:
        if nf_details:
            for row in nf_details:
                r_indices, r_frames, r_intervals = _extract_row_frames_and_intervals(row)
                ov_seams = _matching_seam_indices(
                    seams,
                    indices=r_indices,
                    frames=r_frames,
                    intervals=r_intervals,
                    pad_frames=pad_frames,
                )
                entry = {
                    'check': 'near_field_interactions',
                    'layer': 'object_layer',
                    'repairable_by_hand_seam_window': False,
                    'unresolved_reason': _OBJECT_LAYER_UNRESOLVED_REASON,
                    'actor': row.get('actor'),
                    'target': row.get('target'),
                    'target_kind': row.get('target_kind'),
                    'source_frames': _normalize_row_source_frames(row),
                    'window_s': copy.deepcopy(row.get('window_s')) if row.get('window_s') is not None else None,
                    'status': row.get('status'),
                    'overlapping_seam_indices': ov_seams,
                    'details': copy.deepcopy(row),
                }
                object_layer_violations.append(entry)
                non_hand_seam_violations.append(copy.deepcopy(entry))
        else:
            entry = {
                'check': 'near_field_interactions',
                'layer': 'object_layer',
                'repairable_by_hand_seam_window': False,
                'unresolved_reason': _OBJECT_LAYER_UNRESOLVED_REASON,
                'actor': None,
                'target': None,
                'target_kind': None,
                'source_frames': None,
                'window_s': None,
                'status': 'failed_without_pair_details',
                'overlapping_seam_indices': [],
                'details': {},
            }
            object_layer_violations.append(entry)
            non_hand_seam_violations.append(copy.deepcopy(entry))

    # 3. Remaining violation items (legacy/custom seam checks or explicitly tagged non-hand-seam checks).
    for chk, items in by_check_items.items():
        if chk in handled_checks:
            continue
        for v_item in items:
            raw_details = _dedup_dict_rows(v_item.get('details')) if isinstance(v_item.get('details'), list) else []
            declared_layer = str(v_item.get('layer') or '').strip().lower()
            is_non_hand = (
                v_item.get('repairable_by_hand_seam_window') is False
                or declared_layer in ('object_layer', 'non_hand_seam', 'global_base')
            )
            if is_non_hand:
                layer = 'object_layer' if declared_layer == 'object_layer' else 'non_hand_seam'
                reason = str(v_item.get('unresolved_reason') or (
                    _OBJECT_LAYER_UNRESOLVED_REASON
                    if layer == 'object_layer'
                    else f'Non-hand-seam violation {chk!r} cannot be repaired by hand-only Stage-3 seam windows.'
                ))
                rows_to_emit = raw_details if raw_details else [copy.deepcopy(v_item)]
                for row in rows_to_emit:
                    r_indices, r_frames, r_intervals = _extract_row_frames_and_intervals(row)
                    ov_seams = _matching_seam_indices(
                        seams,
                        indices=r_indices,
                        frames=r_frames,
                        intervals=r_intervals,
                        pad_frames=pad_frames,
                    )
                    entry = {
                        'check': chk,
                        'layer': layer,
                        'repairable_by_hand_seam_window': False,
                        'unresolved_reason': reason,
                        'actor': row.get('actor'),
                        'target': row.get('target'),
                        'target_kind': row.get('target_kind'),
                        'source_frames': _normalize_row_source_frames(row),
                        'window_s': copy.deepcopy(row.get('window_s')) if row.get('window_s') is not None else None,
                        'status': row.get('status'),
                        'overlapping_seam_indices': ov_seams,
                        'details': copy.deepcopy(row),
                    }
                    non_hand_seam_violations.append(entry)
                    if layer == 'object_layer':
                        object_layer_violations.append(copy.deepcopy(entry))
            else:
                # Fail-closed: unknown or legacy 'seam' checks stay routable to hand seam refinement.
                row_list = raw_details if raw_details else ([copy.deepcopy(v_item)] if _extract_row_frames_and_intervals(v_item) != (set(), [], []) else [])
                hand_seam_violations.append({
                    'check': chk,
                    'layer': 'hand_seam',
                    'repairable_by_hand_seam_window': True,
                    'count': len(row_list) if row_list else int(v_item.get('count') or 1),
                    'details': row_list,
                })

    # Fail-closed fallback when passed == False with zero structured violation details.
    if post_merge_passed is False and not hand_seam_violations and not non_hand_seam_violations:
        hand_seam_violations.append({
            'check': 'unspecified_post_merge_failure',
            'layer': 'hand_seam',
            'repairable_by_hand_seam_window': True,
            'count': 1,
            'details': [],
        })

    # 4. Localize hand-seam violations onto concrete seam overlap intervals.
    hand_indices: set[int] = set()
    hand_frames: list[int] = []
    hand_intervals: list[tuple[int, int]] = []
    has_unlocalized_hand_violation = False
    for hv in hand_seam_violations:
        details_rows = hv.get('details') or ()
        if not details_rows:
            has_unlocalized_hand_violation = True
            continue
        for row in details_rows:
            r_idx, r_fr, r_iv = _extract_row_frames_and_intervals(row)
            if not (r_idx or r_fr or r_iv):
                has_unlocalized_hand_violation = True
            hand_indices.update(r_idx)
            hand_frames.extend(r_fr)
            hand_intervals.extend(r_iv)

    valid_seam_indices: list[int] = []
    for idx, sr in enumerate(seams):
        if not isinstance(sr, dict):
            continue
        ov = sr.get('overlap_frames')
        if isinstance(ov, (list, tuple)) and len(ov) == 2 and _is_int_not_bool(ov[0]) and _is_int_not_bool(ov[1]):
            s_idx = int(sr['seam_index']) if _is_int_not_bool(sr.get('seam_index')) else idx
            valid_seam_indices.append(s_idx)

    matched_seam_indices = _matching_seam_indices(
        seams,
        indices=hand_indices,
        frames=hand_frames,
        intervals=hand_intervals,
        pad_frames=pad_frames,
    )

    if not hand_seam_violations:
        hand_seam_status = 'clean'
        selected_seam_indices: list[int] = []
        requires_hand_seam_refinement = False
        if non_hand_seam_violations:
            skipped_non_hand_seam_refinement = True
            routing_reason = (
                'object_layer_only_not_hand_seam_repairable'
                if len(object_layer_violations) == len(non_hand_seam_violations)
                else 'non_hand_seam_only_not_hand_seam_repairable'
            )
        else:
            skipped_non_hand_seam_refinement = False
            routing_reason = 'all_checks_clean'
    elif has_unlocalized_hand_violation:
        hand_seam_status = 'seam_violations'
        selected_seam_indices = list(dict.fromkeys(valid_seam_indices))
        requires_hand_seam_refinement = bool(selected_seam_indices)
        skipped_non_hand_seam_refinement = False
        if not selected_seam_indices:
            routing_reason = 'no_valid_seam_overlaps_for_hand_violation'
        elif matched_seam_indices:
            routing_reason = 'targeted_plus_unlocalized_hand_violation_all_seams'
        else:
            routing_reason = 'fallback_all_seams_unlocalized_hand_violation'
    elif matched_seam_indices:
        hand_seam_status = 'seam_violations'
        selected_seam_indices = matched_seam_indices
        requires_hand_seam_refinement = True
        skipped_non_hand_seam_refinement = False
        routing_reason = 'targeted_hand_seam_violations'
    else:
        hand_seam_status = 'hand_violations_outside_seams'
        selected_seam_indices = []
        requires_hand_seam_refinement = False
        skipped_non_hand_seam_refinement = False
        routing_reason = 'hand_violations_outside_all_seam_windows'

    return {
        'post_merge_passed': post_merge_passed,
        'hand_seam_status': hand_seam_status,
        'has_hand_seam_violations': bool(hand_seam_violations),
        'has_object_layer_violations': bool(object_layer_violations),
        'has_non_hand_seam_violations': bool(non_hand_seam_violations),
        'hand_seam_violations': hand_seam_violations,
        'object_layer_violations': object_layer_violations,
        'non_hand_seam_violations': non_hand_seam_violations,
        'hand_violating_seam_indices': sorted(hand_indices),
        'hand_violating_frames': sorted(set(hand_frames)),
        'hand_violating_intervals': [[s, e] for s, e in sorted(set(hand_intervals))],
        'selected_seam_indices': selected_seam_indices,
        'requires_hand_seam_refinement': requires_hand_seam_refinement,
        'skipped_non_hand_seam_refinement': skipped_non_hand_seam_refinement,
        'routing_reason': routing_reason,
    }


def _summarize_seam_routing(routing: dict) -> dict:
    """Compact white-box routing decision metadata persisted in SEAM_AUDIT_REPORT and WINDOWED_DRIVER_SUMMARY."""
    return {
        'post_merge_passed': routing.get('post_merge_passed'),
        'hand_seam_status': routing.get('hand_seam_status'),
        'routing_reason': routing.get('routing_reason'),
        'requires_hand_seam_refinement': bool(routing.get('requires_hand_seam_refinement')),
        'skipped_non_hand_seam_refinement': bool(routing.get('skipped_non_hand_seam_refinement')),
        'selected_seam_indices': list(routing.get('selected_seam_indices') or ()),
        'hand_seam_violation_checks': sorted({str(v.get('check')) for v in (routing.get('hand_seam_violations') or ()) if isinstance(v, dict)}),
        'object_layer_violation_checks': sorted({str(v.get('check')) for v in (routing.get('object_layer_violations') or ()) if isinstance(v, dict)}),
        'non_hand_seam_violation_checks': sorted({str(v.get('check')) for v in (routing.get('non_hand_seam_violations') or ()) if isinstance(v, dict)}),
        'hand_seam_violations_count': len(routing.get('hand_seam_violations') or ()),
        'object_layer_violations_count': len(routing.get('object_layer_violations') or ()),
        'non_hand_seam_violations_count': len(routing.get('non_hand_seam_violations') or ()),
        'hand_violating_frames': list(routing.get('hand_violating_frames') or ()),
        'hand_violating_intervals': list(routing.get('hand_violating_intervals') or ()),
    }


def route_seam_refinement(
    seam_reports: list[dict],
    post_merge_verification: dict | None,
    *,
    pad_frames: int = 30,
    min_frame: int = 0,
    max_frame: int | None = None,
) -> dict:
    """Classify post-merge violations and build targeted hand-seam refinement windows only for hand-repairable seams."""
    classification = classify_post_merge_violations(
        post_merge_verification,
        seam_reports,
        pad_frames=int(pad_frames),
    )
    selected_set = set(classification['selected_seam_indices'])
    selected_seams: list[dict] = []
    if isinstance(seam_reports, list) and selected_set:
        for idx, sr in enumerate(seam_reports):
            if not isinstance(sr, dict):
                continue
            ov = sr.get('overlap_frames')
            if not (isinstance(ov, (list, tuple)) and len(ov) == 2 and _is_int_not_bool(ov[0]) and _is_int_not_bool(ov[1])):
                continue
            s_idx = int(sr['seam_index']) if _is_int_not_bool(sr.get('seam_index')) else idx
            if s_idx in selected_set:
                selected_seams.append(sr)

    refinement_windows: list[dict] = []
    for r_i, sr in enumerate(selected_seams):
        s_ov, e_ov = int(sr['overlap_frames'][0]), int(sr['overlap_frames'][1])
        if s_ov > e_ov:
            s_ov, e_ov = e_ov, s_ov
        r_start = max(int(min_frame), s_ov - int(pad_frames))
        r_end = e_ov + int(pad_frames)
        if max_frame is not None:
            r_end = min(int(max_frame), r_end)
        hands_rep = sr.get('hands') if isinstance(sr.get('hands'), dict) else {}
        boundary_load = {}
        for side, hrow in sorted(hands_rep.items()):
            if not isinstance(hrow, dict):
                continue
            dom_ent = hrow.get('dominant_grasp_entity')
            active_ents = hrow.get('active_grasp_entities') or []
            in_grasp = bool(dom_ent or active_ents)
            boundary_load[side] = {
                'in_grasp': in_grasp,
                'entity': dom_ent or (active_ents[0] if active_ents else None),
                'role': 'grasp' if in_grasp else None,
            }
        prev_ov = [r_start, s_ov] if r_start < s_ov else [r_start, min(r_end, s_ov)]
        next_ov = [e_ov, r_end] if e_ov < r_end else [max(r_start, e_ov), r_end]
        refinement_windows.append({
            'window_index': int(r_i),
            'start_frame': r_start,
            'end_frame': r_end,
            'core_start_frame': s_ov,
            'core_end_frame': e_ov,
            'overlap_with_prev_frames': prev_ov,
            'overlap_with_next_frames': next_ov,
            'entry_hand_load': copy.deepcopy(boundary_load),
            'exit_hand_load': copy.deepcopy(boundary_load),
            'cutpoint_reason': f"seam_refinement_seam_{sr.get('seam_index', r_i)}",
        })

    return {
        **classification,
        'refinement_windows': refinement_windows,
    }


def extract_seam_refinement_windows(
    seam_reports: list[dict],
    post_merge_verification: dict | None,
    *,
    pad_frames: int = 30,
    min_frame: int = 0,
    max_frame: int | None = None,
) -> list[dict]:
    """Build targeted overlap-refinement windows [s_ov - pad, e_ov + pad] for seams with hand-repairable violations."""
    return route_seam_refinement(
        seam_reports,
        post_merge_verification,
        pad_frames=pad_frames,
        min_frame=min_frame,
        max_frame=max_frame,
    )['refinement_windows']


def group_non_overlapping_seam_windows(seam_specs: list[dict]) -> list[list[dict]]:
    """Partition padded seam refinement window specs into the minimum number of non-overlapping batches.

    Greedy interval partitioning ordered deterministically by (start_frame, end_frame, window_index, orig_index).
    Two inclusive intervals [s1, e1] and [s2, e2] are strictly non-overlapping iff e1 < s2.
    """
    if not isinstance(seam_specs, (list, tuple)) or not seam_specs:
        return []
    indexed = []
    for orig_i, spec in enumerate(seam_specs):
        if not isinstance(spec, dict) or 'start_frame' not in spec or 'end_frame' not in spec:
            raise ValueError(f'seam_specs[{orig_i}] must be a dict containing start_frame and end_frame')
        s = int(spec['start_frame'])
        e = int(spec['end_frame'])
        if s > e:
            raise ValueError(f'seam_specs[{orig_i}] start_frame ({s}) must be <= end_frame ({e})')
        w_idx = int(spec.get('window_index', orig_i))
        indexed.append((s, e, w_idx, orig_i, spec))
    indexed.sort(key=lambda row: (row[0], row[1], row[2], row[3]))

    batches: list[list[dict]] = []
    batch_ends: list[int] = []
    for s, e, _w_idx, _orig_i, spec in indexed:
        placed = False
        for b_i, last_end in enumerate(batch_ends):
            if last_end < s:
                batches[b_i].append(spec)
                batch_ends[b_i] = e
                placed = True
                break
        if not placed:
            batches.append([spec])
            batch_ends.append(e)
    return batches


def build_refinement_merge_sequence(
    current_merged_state: dict,
    refinement_drafts: list[dict],
    *,
    min_frame: int,
    max_frame: int,
) -> list[dict]:
    """Interleave global merged state with non-overlapping refinement drafts for merge_window_hand_drafts."""
    ordered = sorted(
        refinement_drafts,
        key=lambda d: (int(d['window']['start_frame']), int(d['window']['end_frame'])),
    )
    seq: list[dict] = []
    cursor_start = int(min_frame)
    prev_ov_for_next_base = None

    for ref_item in ordered:
        r_win = ref_item['window']
        r_s = int(r_win['start_frame'])
        r_e = int(r_win['end_frame'])
        c_s = int(r_win.get('core_start_frame', r_s))
        c_e = int(r_win.get('core_end_frame', r_e))

        ov_left = [r_s, max(r_s, min(c_s, r_e))] if r_s > cursor_start else None
        if ov_left is not None and ov_left[0] == ov_left[1] and r_e > r_s:
            ov_left = [r_s, min(r_e, r_s + 2)]

        if r_s > cursor_start:
            seq.append({
                'window': {
                    'window_index': len(seq),
                    'start_frame': cursor_start,
                    'end_frame': ov_left[1],
                    'core_start_frame': cursor_start,
                    'core_end_frame': ov_left[0],
                    'overlap_with_prev_frames': prev_ov_for_next_base,
                    'overlap_with_next_frames': ov_left,
                    'entry_hand_load': {},
                    'exit_hand_load': copy.deepcopy(r_win.get('entry_hand_load') or {}),
                },
                'authoring_state': copy.deepcopy(current_merged_state),
            })

        ov_right = [min(r_e, max(c_e, r_s)), r_e] if r_e < int(max_frame) else None
        if ov_right is not None and ov_right[0] == ov_right[1] and r_e > r_s:
            ov_right = [max(r_s, r_e - 2), r_e]

        seq.append({
            'window': {
                'window_index': len(seq),
                'start_frame': r_s,
                'end_frame': r_e,
                'core_start_frame': c_s,
                'core_end_frame': c_e,
                'overlap_with_prev_frames': ov_left,
                'overlap_with_next_frames': ov_right,
                'entry_hand_load': copy.deepcopy(r_win.get('entry_hand_load') or {}),
                'exit_hand_load': copy.deepcopy(r_win.get('exit_hand_load') or {}),
            },
            'authoring_state': copy.deepcopy(ref_item['authoring_state']),
            'state_ref': ref_item.get('state_ref'),
            'skill_refs': copy.deepcopy(ref_item.get('skill_refs') or []),
        })
        cursor_start = ov_right[0] if ov_right is not None else int(max_frame)
        prev_ov_for_next_base = ov_right

    if ordered and int(ordered[-1]['window']['end_frame']) < int(max_frame):
        last_win = ordered[-1]['window']
        seq.append({
            'window': {
                'window_index': len(seq),
                'start_frame': cursor_start,
                'end_frame': int(max_frame),
                'core_start_frame': prev_ov_for_next_base[1] if prev_ov_for_next_base else cursor_start,
                'core_end_frame': int(max_frame),
                'overlap_with_prev_frames': prev_ov_for_next_base,
                'overlap_with_next_frames': None,
                'entry_hand_load': copy.deepcopy(last_win.get('exit_hand_load') or {}),
                'exit_hand_load': {},
            },
            'authoring_state': copy.deepcopy(current_merged_state),
        })
    return seq


def build_pass1_stage12_cmd(
    *,
    project: Path,
    machine: Path,
    output: Path,
    release_root: str | Path,
    target: str | Path,
    workspace: str | Path,
    stage3_mode: str | None = None,
    retarget_mode: str | None = None,
    resume: bool = False,
) -> list[str]:
    cmd = [
        'node', str(Path(project) / 'pi/pass1.mjs'),
        '--mode', 'authoring',
        '--machine', str(machine),
        '--output', str(output),
        '--release', str(release_root),
        '--target', str(target),
        '--workspace', str(workspace),
        '--stop-after-stage', 'object_semantic',
    ]
    if stage3_mode:
        cmd.extend(['--stage3-mode', str(stage3_mode)])
    if retarget_mode and _pass1_mjs_supports_flag(project, 'retarget-mode'):
        cmd.extend(['--retarget-mode', str(retarget_mode)])
    if resume:
        cmd.append('--resume')
    return cmd


def build_pass1_window_cmd(
    *,
    project: Path,
    machine: Path,
    output: Path,
    release_root: str | Path,
    target: str | Path,
    workspace: str | Path,
    base_state_path: str | Path,
    stage3_window: dict,
    shared_cache_dir: str | Path | None = None,
    stage3_mode: str | None = None,
    retarget_mode: str | None = None,
    resume: bool = False,
) -> list[str]:
    cmd = [
        'node', str(Path(project) / 'pi/pass1.mjs'),
        '--mode', 'authoring',
        '--machine', str(machine),
        '--output', str(output),
        '--release', str(release_root),
        '--target', str(target),
        '--workspace', str(workspace),
        '--base-state', str(base_state_path),
        '--stage3-window', json.dumps(stage3_window, ensure_ascii=False, separators=(',', ':')),
    ]
    if shared_cache_dir is not None:
        cmd.extend(['--shared-cache-dir', str(shared_cache_dir)])
    if stage3_mode:
        cmd.extend(['--stage3-mode', str(stage3_mode)])
    if retarget_mode and _pass1_mjs_supports_flag(project, 'retarget-mode'):
        cmd.extend(['--retarget-mode', str(retarget_mode)])
    if resume:
        cmd.append('--resume')
    return cmd


def _canonical_sha256(obj) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(',', ':'),
        allow_nan=False,
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def build_final_stage3_binding(
    *,
    merged_authoring_state: dict,
    target: str | Path,
    retarget_mode: str | None = None,
    stage3_mode: str | None = None,
    global_hand_plan: str = DEFAULT_GLOBAL_HAND_PLAN,
    code_version: str | None = None,
    frontend_manifest_sha256: str | None = None,
    base_state_doc: dict | None = None,
) -> dict:
    """Compute deterministic input-identity binding for Phase 4 final global Stage-3 publication."""
    merged_sha = _canonical_sha256(merged_authoring_state)
    fe_sha = frontend_manifest_sha256.strip() if isinstance(frontend_manifest_sha256, str) and frontend_manifest_sha256.strip() else None
    if not fe_sha and isinstance(merged_authoring_state, dict):
        scope = merged_authoring_state.get('scope')
        if isinstance(scope, dict) and isinstance(scope.get('frontend'), str) and scope['frontend'].strip():
            fe_sha = scope['frontend'].strip()
    if not fe_sha and isinstance(base_state_doc, dict):
        scope = base_state_doc.get('scope')
        if isinstance(scope, dict) and isinstance(scope.get('frontend'), str) and scope['frontend'].strip():
            fe_sha = scope['frontend'].strip()

    identity_payload = {
        'merged_state_sha256': merged_sha,
        'frontend_manifest_sha256': fe_sha,
        'target': str(target),
        'global_hand_plan': str(global_hand_plan),
        'retarget_mode': str(retarget_mode) if retarget_mode is not None else None,
        'stage3_mode': str(stage3_mode) if stage3_mode is not None else None,
    }
    if code_version is not None:
        identity_payload['code_version'] = str(code_version)
    binding_digest = _canonical_sha256(identity_payload)
    return {
        'schema': FINAL_STAGE3_BINDING_SCHEMA,
        **identity_payload,
        'binding_digest': binding_digest,
    }


def build_auto_geometry_binding(
    *,
    frozen_state_doc: dict,
    target: str | Path,
    retarget_mode: str,
    stage3_mode: str,
    global_hand_plan: str = 'auto_geometry',
    code_version: str | None = None,
    frontend_manifest_sha256: str | None = None,
    t0_unaided_horizon_s: float | None = None,
    skip_t0_unaided_check: bool = False,
    skip_final_publish: bool = False,
    release_manifest_identity: dict | str | None = None,
    solver_config: dict | None = None,
) -> dict:
    """Compute deterministic cache & resume isolation binding for Plan C auto_geometry."""
    frozen_sha = _canonical_sha256(frozen_state_doc)
    fe_sha = (
        frontend_manifest_sha256.strip()
        if isinstance(frontend_manifest_sha256, str) and frontend_manifest_sha256.strip()
        else None
    )
    if not fe_sha and isinstance(frozen_state_doc, dict):
        scope = frozen_state_doc.get('scope')
        if isinstance(scope, dict) and isinstance(scope.get('frontend'), str) and scope['frontend'].strip():
            fe_sha = scope['frontend'].strip()
    publish_mode = 'skip_final_publish' if bool(skip_final_publish) else 'publish'
    identity_payload = {
        'global_hand_plan': str(global_hand_plan),
        'retarget_mode': str(retarget_mode),
        'stage3_mode': str(stage3_mode),
        'publish_mode': publish_mode,
        'skip_final_publish': bool(skip_final_publish),
        'frozen_state_sha256': frozen_sha,
        'frontend_manifest_sha256': fe_sha,
        'target': str(target),
        'code_version': str(code_version) if code_version is not None else None,
        'release_manifest_identity': copy.deepcopy(release_manifest_identity) if release_manifest_identity is not None else None,
        'solver_config': copy.deepcopy(solver_config) if solver_config is not None else None,
        't0_unaided_horizon_s': float(t0_unaided_horizon_s) if t0_unaided_horizon_s is not None else None,
        'skip_t0_unaided_check': bool(skip_t0_unaided_check),
    }
    binding_digest = _canonical_sha256(identity_payload)
    return {
        'schema': AUTO_GEOMETRY_BINDING_SCHEMA,
        **identity_payload,
        'binding_digest': binding_digest,
    }


def _read_auto_geometry_binding(directory: Path) -> dict | None:
    bpath = Path(directory) / AUTO_GEOMETRY_BINDING_FILENAME
    if not bpath.is_file():
        return None
    try:
        doc = read_json(bpath)
    except Exception:
        return None
    if not isinstance(doc, dict) or doc.get('schema') != AUTO_GEOMETRY_BINDING_SCHEMA:
        return None
    digest = doc.get('binding_digest')
    if not isinstance(digest, str) or not digest.strip():
        return None
    return doc


def resolve_auto_geometry_target(
    local_out: Path,
    remote_workspace: Path,
    binding: dict,
    *,
    resume_requested: bool,
    skip_final_publish: bool = False,
) -> dict:
    """Resolve isolated Plan C auto_geometry local/remote directories with fail-closed resume."""
    digest = str(binding['binding_digest'])
    short_tag = digest[:8]
    default_name = 'auto_geometry_stage3'
    default_local = Path(local_out) / default_name
    default_remote = Path(remote_workspace) / default_name

    def _has_completed(directory: Path) -> bool:
        res_path = directory / 'AUTO_GEOMETRY_RESULT.json'
        if not res_path.is_file():
            return False
        try:
            res_obj = read_json(res_path)
        except Exception:
            return False
        if not isinstance(res_obj, dict):
            return False
        status = str(res_obj.get('status') or '')
        if skip_final_publish:
            return status == 'auto_geometry_grounded_not_published'
        return status == 'published' and (directory / 'SUBMISSION.json').is_file()

    def _pick_fresh(reason: str, stale_reason: str | None, stale_digest: str | None) -> dict:
        for name in (f'auto_geometry_stage3_{short_tag}', f'auto_geometry_stage3_{digest}'):
            cand_local = Path(local_out) / name
            if not _dir_has_any_entries(cand_local):
                return {
                    'auto_geo_local': cand_local,
                    'auto_geo_remote': Path(remote_workspace) / name,
                    'can_reuse_completed': False,
                    'resolution': reason,
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
        suffix = 2
        while True:
            name = f'auto_geometry_stage3_{short_tag}_{suffix}'
            cand_local = Path(local_out) / name
            if not _dir_has_any_entries(cand_local):
                return {
                    'auto_geo_local': cand_local,
                    'auto_geo_remote': Path(remote_workspace) / name,
                    'can_reuse_completed': False,
                    'resolution': reason,
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
            suffix += 1

    if not _dir_has_any_entries(default_local):
        return {
            'auto_geo_local': default_local,
            'auto_geo_remote': default_remote,
            'can_reuse_completed': False,
            'resolution': 'fresh_default_dir',
            'stale_default_dir_reason': None,
            'stale_default_binding_digest': None,
        }

    default_binding = _read_auto_geometry_binding(default_local)
    if default_binding is not None and default_binding.get('binding_digest') == digest:
        if resume_requested and _has_completed(default_local):
            return {
                'auto_geo_local': default_local,
                'auto_geo_remote': default_remote,
                'can_reuse_completed': True,
                'resolution': 'reused_matching_default_dir',
                'stale_default_dir_reason': None,
                'stale_default_binding_digest': None,
            }
        if not _has_completed(default_local):
            return {
                'auto_geo_local': default_local,
                'auto_geo_remote': default_remote,
                'can_reuse_completed': False,
                'resolution': 'reused_matching_default_dir_incomplete',
                'stale_default_dir_reason': None,
                'stale_default_binding_digest': None,
            }
        return _pick_fresh('isolated_fresh_non_resume_dir', 'existing_artifacts_without_resume_flag', digest)

    stale_reason = 'missing_binding' if default_binding is None else 'binding_digest_mismatch'
    stale_digest = default_binding.get('binding_digest') if default_binding is not None else None
    for scoped_name in (f'auto_geometry_stage3_{short_tag}', f'auto_geometry_stage3_{digest}'):
        scoped_local = Path(local_out) / scoped_name
        scoped_remote = Path(remote_workspace) / scoped_name
        if not _dir_has_any_entries(scoped_local):
            return {
                'auto_geo_local': scoped_local,
                'auto_geo_remote': scoped_remote,
                'can_reuse_completed': False,
                'resolution': f'isolated_new_dir_after_{stale_reason}',
                'stale_default_dir_reason': stale_reason,
                'stale_default_binding_digest': stale_digest,
            }
        scoped_binding = _read_auto_geometry_binding(scoped_local)
        if scoped_binding is not None and scoped_binding.get('binding_digest') == digest:
            if resume_requested and _has_completed(scoped_local):
                return {
                    'auto_geo_local': scoped_local,
                    'auto_geo_remote': scoped_remote,
                    'can_reuse_completed': True,
                    'resolution': 'reused_matching_scoped_dir',
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
            if not _has_completed(scoped_local):
                return {
                    'auto_geo_local': scoped_local,
                    'auto_geo_remote': scoped_remote,
                    'can_reuse_completed': False,
                    'resolution': 'reused_matching_scoped_dir_incomplete',
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
    return _pick_fresh(f'isolated_new_dir_after_{stale_reason}', stale_reason, stale_digest)


def _read_final_stage3_binding(directory: Path) -> dict | None:
    binding_path = Path(directory) / FINAL_STAGE3_BINDING_FILENAME
    if not binding_path.is_file():
        return None
    try:
        doc = read_json(binding_path)
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    digest = doc.get('binding_digest')
    if not isinstance(digest, str) or not digest.strip():
        return None
    return doc


def _dir_has_any_entries(directory: Path) -> bool:
    p = Path(directory)
    if not p.is_dir():
        return p.exists()
    try:
        return any(p.iterdir())
    except OSError:
        return True


def _dir_has_final_session_artifacts(directory: Path) -> bool:
    p = Path(directory)
    return (p / 'AUTHORING_SESSION').is_file() or (p / 'SUBMISSION.json').is_file()


def resolve_final_stage3_target(
    local_out: Path,
    remote_workspace: Path,
    binding: dict,
    *,
    resume_requested: bool,
) -> dict:
    """Resolve Phase 4 final_global_stage3 local/remote directories and fail-closed resume eligibility.

    Only permits --resume when the candidate directory contains FINAL_STAGE3_BINDING.json with an
    exact binding_digest match. Whenever an existing default directory lacks a binding or mismatches
    the current digest (e.g. re-merged state or switched retarget_mode/stage3_mode/target/frontend),
    isolates Phase 4 into a dedicated final_global_stage3_<binding_digest[:8]> directory so stale
    SUBMISSION.json / AUTHORING_SESSION artifacts can never be reused.
    """
    digest = str(binding['binding_digest'])
    short_tag = digest[:8]
    default_name = 'final_global_stage3'
    default_local = Path(local_out) / default_name
    default_remote = Path(remote_workspace) / default_name

    def _pick_fresh_scoped_dir(reason: str, stale_reason: str | None, stale_digest: str | None) -> dict:
        candidates = [f'final_global_stage3_{short_tag}', f'final_global_stage3_{digest}']
        for name in candidates:
            cand_local = Path(local_out) / name
            if not _dir_has_any_entries(cand_local):
                return {
                    'final_local': cand_local,
                    'final_remote': Path(remote_workspace) / name,
                    'resume': False,
                    'resolution': reason,
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
        suffix = 2
        while True:
            name = f'final_global_stage3_{short_tag}_{suffix}'
            cand_local = Path(local_out) / name
            if not _dir_has_any_entries(cand_local):
                return {
                    'final_local': cand_local,
                    'final_remote': Path(remote_workspace) / name,
                    'resume': False,
                    'resolution': reason,
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
            suffix += 1

    if not _dir_has_any_entries(default_local):
        return {
            'final_local': default_local,
            'final_remote': default_remote,
            'resume': False,
            'resolution': 'fresh_default_dir',
            'stale_default_dir_reason': None,
            'stale_default_binding_digest': None,
        }

    default_binding = _read_final_stage3_binding(default_local)
    if default_binding is not None and default_binding.get('binding_digest') == digest:
        if resume_requested:
            can_resume = (default_local / 'AUTHORING_SESSION').is_file()
            return {
                'final_local': default_local,
                'final_remote': default_remote,
                'resume': can_resume,
                'resolution': 'resumed_matching_default_dir' if can_resume else 'reused_matching_default_dir_fresh_session',
                'stale_default_dir_reason': None,
                'stale_default_binding_digest': None,
            }
        if not _dir_has_final_session_artifacts(default_local):
            return {
                'final_local': default_local,
                'final_remote': default_remote,
                'resume': False,
                'resolution': 'reused_matching_default_dir_fresh_session',
                'stale_default_dir_reason': None,
                'stale_default_binding_digest': None,
            }
        return _pick_fresh_scoped_dir(
            'isolated_fresh_non_resume_dir',
            'existing_session_artifacts_without_resume_flag',
            digest,
        )

    stale_reason = 'missing_binding' if default_binding is None else 'binding_digest_mismatch'
    stale_digest = default_binding.get('binding_digest') if default_binding is not None else None

    # Check whether a matching digest-scoped directory already exists (e.g. second --resume for the new binding).
    for scoped_name in (f'final_global_stage3_{short_tag}', f'final_global_stage3_{digest}'):
        scoped_local = Path(local_out) / scoped_name
        scoped_remote = Path(remote_workspace) / scoped_name
        if not _dir_has_any_entries(scoped_local):
            return {
                'final_local': scoped_local,
                'final_remote': scoped_remote,
                'resume': False,
                'resolution': f'isolated_new_dir_after_{stale_reason}',
                'stale_default_dir_reason': stale_reason,
                'stale_default_binding_digest': stale_digest,
            }
        scoped_binding = _read_final_stage3_binding(scoped_local)
        if scoped_binding is not None and scoped_binding.get('binding_digest') == digest:
            if resume_requested:
                can_resume = (scoped_local / 'AUTHORING_SESSION').is_file()
                return {
                    'final_local': scoped_local,
                    'final_remote': scoped_remote,
                    'resume': can_resume,
                    'resolution': 'resumed_matching_scoped_dir' if can_resume else 'reused_matching_scoped_dir_fresh_session',
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }
            if not _dir_has_final_session_artifacts(scoped_local):
                return {
                    'final_local': scoped_local,
                    'final_remote': scoped_remote,
                    'resume': False,
                    'resolution': 'reused_matching_scoped_dir_fresh_session',
                    'stale_default_dir_reason': stale_reason,
                    'stale_default_binding_digest': stale_digest,
                }

    return _pick_fresh_scoped_dir(
        f'isolated_new_dir_after_{stale_reason}',
        stale_reason,
        stale_digest,
    )


def build_pass1_final_cmd(
    *,
    project: Path,
    machine: Path,
    output: Path,
    release_root: str | Path,
    target: str | Path,
    workspace: str | Path,
    base_state_path: str | Path,
    shared_cache_dir: str | Path | None = None,
    stage3_mode: str | None = None,
    retarget_mode: str | None = None,
    resume: bool = False,
) -> list[str]:
    cmd = [
        'node', str(Path(project) / 'pi/pass1.mjs'),
        '--mode', 'authoring',
        '--machine', str(machine),
        '--output', str(output),
        '--release', str(release_root),
        '--target', str(target),
        '--workspace', str(workspace),
        '--base-state', str(base_state_path),
    ]
    if shared_cache_dir is not None:
        cmd.extend(['--shared-cache-dir', str(shared_cache_dir)])
    if stage3_mode:
        cmd.extend(['--stage3-mode', str(stage3_mode)])
    if retarget_mode and _pass1_mjs_supports_flag(project, 'retarget-mode'):
        cmd.extend(['--retarget-mode', str(retarget_mode)])
    if resume:
        cmd.append('--resume')
    return cmd


_REMOTE_RESOLVE_DOCUMENT_HELPER = r"""
def _resolve_bound_paths(release_root, target_path):
    from pathlib import Path
    import json
    release = Path(release_root).resolve(strict=True)
    dep_path = release / 'DEPLOYMENT.json'
    dep = json.loads(dep_path.read_text(encoding='utf-8'))
    fc = dep.get('frontend_code')
    if fc and fc not in sys.path:
        sys.path.insert(0, str(fc))
    target = Path(target_path).resolve(strict=True)
    if target.is_file():
        front_path = target
        front_doc = json.loads(front_path.read_text(encoding='utf-8'))
        hints_path = Path(front_doc['artifacts']['hints']['path']).resolve(strict=True)
    else:
        plan = json.loads((target / 'PLAN.json').read_text(encoding='utf-8'))
        result = json.loads((target / 'RESULT.json').read_text(encoding='utf-8'))
        bound = plan['inputs']
        front_ref = bound.get('frontend_manifest') or result['authoring_pause']['frontend_manifest']
        front_path = Path(front_ref['path']).resolve(strict=True)
        hints_path = Path(bound['agent_hints']['path']).resolve(strict=True)
    return front_path, dep_path, hints_path
"""


_REMOTE_BUILD_MOCAP_FRONTEND_SCRIPT = r"""
import json, sys, time
from pathlib import Path

payload = json.loads(sys.stdin.read())
t0 = time.monotonic()
release = Path(payload['release_root']).resolve(strict=True)
dep_path = release / 'DEPLOYMENT.json'
for p in (release / 'harness/src', release / 'pipeline', release / 'operation_library_v1'):
    ps = str(p)
    if ps not in sys.path:
        sys.path.insert(0, ps)

from frontend.components import artifact
from frontend.mocap_frontend import (
    INPUT_SOURCE_MODE,
    build_mocap_frontend,
    build_mocap_semantic_spec_and_state,
)
from frontend.run import write as write_json

clip_dir = Path(payload['clip_dir']).resolve(strict=True)
out = Path(payload['frontend_out']).resolve()
out.mkdir(parents=True, exist_ok=False)

stage1 = build_mocap_frontend(
    clip_dir,
    dep_path,
    out / 'frontend',
    prefer_mujoco_render=bool(payload.get('prefer_mujoco_render', True)),
    validate_manifest=True,
    real_rgb_config=payload.get('real_rgb_config'),
)
stage2 = build_mocap_semantic_spec_and_state(
    Path(stage1['frontend_manifest']),
    dep_path,
    out / 'authoring',
    clip_dir=clip_dir,
)
receipt = {
    'schema': 'mocap_pass1_receipt.v1',
    'input_source_mode': INPUT_SOURCE_MODE,
    'uses_egodex_labels': False,
    'llm_tokens_spent': 0,
    'clip_dir': str(clip_dir),
    'deployment': artifact(dep_path),
    'frontend_manifest': artifact(stage1['frontend_manifest']),
    'hints': artifact(stage1['hints']),
    'source_video': artifact(stage1['source_video']),
    'video_semantic_spec': artifact(stage2['semantic_path']),
    'authoring_state': artifact(stage2['state_path']),
    'semantic_sha256': stage2['semantic_sha256'],
    'state_ref': stage2['state_ref'],
    'mocap_provenance': stage1['mocap_provenance'],
    'status': 'frontend_and_semantics_ready',
    'wall_seconds': round(time.monotonic() - t0, 3),
}
if stage1.get('real_rgb_alignment'):
    receipt['real_rgb_alignment'] = artifact(stage1['real_rgb_alignment'])
    receipt['composite_mode'] = stage1.get('composite_mode')
    receipt['primary_view_id'] = stage1.get('primary_view_id')
    receipt['same_camera_contract_valid'] = bool(stage1.get('same_camera_contract_valid', False))
write_json(out / 'MOCAP_PASS1_RECEIPT.json', receipt)
print(json.dumps({
    'status': receipt['status'],
    'frontend_manifest': stage1['frontend_manifest'],
    'source_video': stage1['source_video'],
    'primary_view_id': stage1.get('primary_view_id'),
    'composite_mode': stage1.get('composite_mode'),
    'same_camera_contract_valid': stage1.get('same_camera_contract_valid'),
    'real_rgb_alignment': stage1.get('real_rgb_alignment'),
    'wall_seconds': receipt['wall_seconds'],
}, ensure_ascii=False, allow_nan=False))
"""


_REMOTE_PLAN_WINDOWS_SCRIPT = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    + _REMOTE_RESOLVE_DOCUMENT_HELPER
    + r"""
payload = json.loads(sys.stdin.read())
front_path, dep_path, hints_path = _resolve_bound_paths(payload['release_root'], payload['target'])
from scene_adapter.frontend import build_input_manifest
from authoring_adapter.windowed_pass1 import plan_stage3_windows

document = build_input_manifest(front_path, dep_path, hints_path)
if payload.get('retarget_mode'):
    document['hand_retarget_mode'] = str(payload['retarget_mode'])
state_path = Path(payload['frozen_object_state_path']).resolve(strict=True)
state_doc = json.loads(state_path.read_text(encoding='utf-8'))
if 'spec' in state_doc and isinstance(state_doc['spec'], dict):
    document['authoring_state'] = state_doc
else:
    document['authoring_state'] = {'scope': {}, 'spec': state_doc}

windows = plan_stage3_windows(
    document,
    window_s=float(payload['window_s']),
    overlap_s=float(payload['overlap_s']),
    min_window_s=float(payload['min_window_s']),
)
print(json.dumps({
    'status': 'ok',
    'windows': windows,
    'frozen_object_state_path': str(state_path),
}, ensure_ascii=False, allow_nan=False))
"""
)


_REMOTE_MERGE_DRAFTS_SCRIPT = (
    "import copy, json, os, sys, tempfile\n"
    "from pathlib import Path\n"
    + _REMOTE_RESOLVE_DOCUMENT_HELPER
    + r"""
def _write_atomic(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as f:
        json.dump(doc, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
        tmp = f.name
    os.replace(tmp, path)
    return path

payload = json.loads(sys.stdin.read())
front_path, dep_path, hints_path = _resolve_bound_paths(payload['release_root'], payload['target'])
from scene_adapter.frontend import build_input_manifest
from authoring_adapter.windowed_pass1 import merge_window_hand_drafts

base_document = build_input_manifest(front_path, dep_path, hints_path)
if payload.get('retarget_mode'):
    base_document['hand_retarget_mode'] = str(payload['retarget_mode'])
base_state_path = Path(payload['frozen_object_state_path']).resolve(strict=True)
base_state_doc = json.loads(base_state_path.read_text(encoding='utf-8'))
if 'spec' in base_state_doc and isinstance(base_state_doc['spec'], dict):
    base_document['authoring_state'] = base_state_doc
else:
    base_document['authoring_state'] = {'scope': {}, 'spec': base_state_doc}

model_cache = Path(payload['model_cache_dir']) if payload.get('model_cache_dir') else None
res = merge_window_hand_drafts(
    base_document,
    payload['window_drafts'],
    model_cache=model_cache,
    sync_settled_objects=bool(payload.get('sync_settled_objects', True)),
)

merged_state_out = copy.deepcopy(res['merged_authoring_state'])
if isinstance(base_state_doc, dict):
    for carry_key in ('reviewed_frames', 'reviewed_rgb_frames', 'scene_annotations', 'task_criteria', 'base_state_frozen_object_ref'):
        if carry_key in base_state_doc and base_state_doc[carry_key] is not None and carry_key not in merged_state_out:
            merged_state_out[carry_key] = copy.deepcopy(base_state_doc[carry_key])
if payload.get('skill_refs'):
    merged_state_out['skill_refs'] = payload['skill_refs']

out_dir = Path(payload['remote_output_dir'])
merged_path = _write_atomic(out_dir / 'MERGED_GLOBAL_STATE.json', merged_state_out)
seam_report_doc = {
    'schema': 'pass1_seam_audit_report.v1',
    'status': res['status'],
    'window_count': res.get('window_count', len(payload['window_drafts'])),
    'merged_state_path': str(merged_path),
    'encoding_max_pos_err_m': res.get('encoding_max_pos_err_m'),
    'encoding_max_rot_err_rad': res.get('encoding_max_rot_err_rad'),
    'encoding_max_q_err_rad': res.get('encoding_max_q_err_rad'),
    'seam_reports': res.get('seam_reports', []),
    'post_merge_verification': res.get('post_merge_verification', {}),
    'worker_sessions': payload.get('worker_sessions', []),
    'skill_refs': payload.get('skill_refs', []),
}
seam_path = _write_atomic(out_dir / 'SEAM_AUDIT_REPORT.json', seam_report_doc)

print(json.dumps({
    'status': res['status'],
    'merged_state_path': str(merged_path),
    'seam_audit_path': str(seam_path),
    'merged_authoring_state': merged_state_out,
    'seam_reports': res.get('seam_reports', []),
    'post_merge_verification': res.get('post_merge_verification', {}),
    'encoding_max_pos_err_m': res.get('encoding_max_pos_err_m'),
    'encoding_max_rot_err_rad': res.get('encoding_max_rot_err_rad'),
    'encoding_max_q_err_rad': res.get('encoding_max_q_err_rad'),
    'skill_refs': payload.get('skill_refs', []),
}, ensure_ascii=False, allow_nan=False))
"""
)


_REMOTE_EXTRACT_FROZEN_OBJECT_STATE_SCRIPT = r"""
import copy, json, os, sys, tempfile
from pathlib import Path

payload = json.loads(sys.stdin.read())
stage12_workspace = Path(payload['stage12_workspace']).resolve(strict=True)
session = payload['session']
out_path = Path(payload['remote_frozen_state_path'])
folder = stage12_workspace / 'authoring' / session
stage_state = json.loads((folder / 'STAGE_STATE.json').read_text(encoding='utf-8'))
frozen_ref = stage_state.get('frozen_object_state_ref')
if not frozen_ref:
    raise ValueError(f'Missing frozen_object_state_ref in {folder / "STAGE_STATE.json"}')
state_path = folder / 'states' / f'{frozen_ref}.json'
state_doc = json.loads(state_path.read_text(encoding='utf-8'))

reviewed = set()
for receipt in folder.glob('inspect.*/result/RESULT.json'):
    insp = json.loads(receipt.read_text(encoding='utf-8'))
    for row in insp.get('frames', ()):
        if isinstance(row.get('frame'), int):
            reviewed.add(int(row['frame']))
for fid in (stage_state.get('seeded_reviewed_frames') or ()):
    if isinstance(fid, int):
        reviewed.add(int(fid))
if reviewed:
    state_doc['reviewed_frames'] = sorted(reviewed)
if stage_state.get('scene_annotations'):
    state_doc['scene_annotations'] = stage_state['scene_annotations']
tc_path = folder / 'TASK_CRITERIA.json'
if tc_path.is_file():
    state_doc['task_criteria'] = json.loads(tc_path.read_text(encoding='utf-8'))
obj_ev_path = folder / 'OBJECT_INTERACTION_EVIDENCE.json'
if obj_ev_path.is_file():
    state_doc['object_interaction_evidence'] = json.loads(obj_ev_path.read_text(encoding='utf-8'))
elif isinstance(stage_state.get('object_interaction_evidence'), dict):
    state_doc['object_interaction_evidence'] = stage_state['object_interaction_evidence']
state_doc['base_state_frozen_object_ref'] = frozen_ref

out_path.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile('w', dir=out_path.parent, delete=False, encoding='utf-8') as f:
    json.dump(state_doc, f, indent=2, ensure_ascii=False, allow_nan=False)
    f.write('\n')
    tmp = f.name
os.replace(tmp, out_path)
print(json.dumps({
    'status': 'ok',
    'frozen_object_state_ref': frozen_ref,
    'frozen_object_state_path': str(out_path),
    'reviewed_frames': sorted(reviewed),
    'authoring_state': state_doc,
}, ensure_ascii=False, allow_nan=False))
"""


_REMOTE_PREWARM_BASE_PROBE_SCRIPT = r"""
import hashlib, importlib.util, json, os, sys, time
from pathlib import Path

payload = json.loads(sys.stdin.read())
t0 = time.monotonic()
release_root = Path(payload['release_root']).resolve(strict=True)
remote_mod_path = release_root / 'pi' / 'pass1_remote.py'
spec = importlib.util.spec_from_file_location('pass1_remote_prewarm', remote_mod_path)
remote_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote_mod)

base_state_path = str(Path(payload['base_state_path']).resolve(strict=True))
shared_cache_dir = str(Path(payload['shared_cache_dir']).resolve())
session_id = hashlib.sha256(f'prewarm:{base_state_path}'.encode('utf-8')).hexdigest()
cfg = dict(
    release=str(release_root),
    target=str(payload['target']),
    workspace=str(payload['prewarm_workspace']),
    mode='authoring',
    session=session_id,
    runtime=sys.executable,
    base_state_path=base_state_path,
    shared_base_probe_cache_dir=shared_cache_dir,
)
if payload.get('stage3_mode'):
    cfg['stage3_mode'] = str(payload['stage3_mode'])
if payload.get('retarget_mode'):
    cfg['retarget_mode'] = str(payload['retarget_mode'])
if payload.get('global_hand_plan'):
    cfg['global_hand_plan'] = str(payload['global_hand_plan'])
st = remote_mod.tool(cfg, 'stage_status', {})
src_frames = st.get('source_frames') or [0]
res = remote_mod.tool(cfg, 'preview_hands', {'frames': [int(src_frames[0])], 'views': []})
print(json.dumps({
    'status': res.get('status', 'ok'),
    'state_ref': res.get('state_ref'),
    'shared_cache_dir': shared_cache_dir,
    'cache_hit': bool((res.get('timing_s') or {}).get('shared_base_probe_cache_hit') or res.get('preview_cache_hit')),
    'elapsed_s': round(time.monotonic() - t0, 3),
}, ensure_ascii=False, allow_nan=False))
"""


_REMOTE_AUTO_GEOMETRY_PUBLISH_SCRIPT = r"""
import importlib.util, json, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
release_root = Path(payload['release_root']).resolve(strict=True)
remote_mod_path = release_root / 'pi' / 'pass1_remote.py'
spec = importlib.util.spec_from_file_location('pass1_remote_auto_geo', remote_mod_path)
remote_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote_mod)

res = remote_mod.publish_auto_geometry_from_frozen_state(
    release_root=release_root,
    target=payload['target'],
    frozen_state_path=payload['frozen_state_path'],
    output_dir=payload['output_dir'],
    model_cache_dir=payload.get('model_cache_dir'),
    retarget_mode=payload.get('retarget_mode') or 'contact_28dof',
    stage3_mode=payload.get('stage3_mode') or 'geometric_init_v1',
    skip_final_publish=bool(payload.get('skip_final_publish', False)),
    t0_unaided_horizon_s=payload.get('t0_unaided_horizon_s'),
    skip_t0_unaided_check=bool(payload.get('skip_t0_unaided_check', False)),
    t0_cache_dir=payload.get('t0_cache_dir'),
)
print(json.dumps(res, ensure_ascii=False, allow_nan=False))
"""


def run_auto_geometry_publish_remote(
    remote_python,
    *,
    release_root: str | Path,
    target: str | Path,
    frozen_state_path: str | Path,
    remote_output_dir: str | Path,
    model_cache_dir: str | Path | None = None,
    retarget_mode: str = 'contact_28dof',
    stage3_mode: str = 'geometric_init_v1',
    skip_final_publish: bool = False,
    t0_unaided_horizon_s: float | None = None,
    skip_t0_unaided_check: bool = False,
    t0_cache_dir: str | Path | None = None,
    timeout: int = 1800,
) -> dict:
    """Run Plan C deterministic 28-DoF geometric initialization, grounding, t=0 check, and publish remotely."""
    payload = {
        'release_root': str(release_root),
        'target': str(target),
        'frozen_state_path': str(frozen_state_path),
        'output_dir': str(remote_output_dir),
        'model_cache_dir': str(model_cache_dir) if model_cache_dir is not None else None,
        'retarget_mode': str(retarget_mode),
        'stage3_mode': str(stage3_mode),
        'skip_final_publish': bool(skip_final_publish),
        't0_unaided_horizon_s': float(t0_unaided_horizon_s) if t0_unaided_horizon_s is not None else None,
        'skip_t0_unaided_check': bool(skip_t0_unaided_check),
        't0_cache_dir': str(t0_cache_dir) if t0_cache_dir is not None else None,
    }
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return remote_python(_REMOTE_AUTO_GEOMETRY_PUBLISH_SCRIPT, payload=raw, timeout=timeout)


def build_mocap_frontend_remote(
    remote_python,
    *,
    release_root: str | Path,
    clip_dir: str | Path,
    frontend_out: str | Path,
    real_rgb_config: dict | None = None,
    prefer_mujoco_render: bool = True,
    timeout: int = 1800,
) -> dict:
    """Run build_mocap_frontend + deterministic Stage 2 on the compute host before windowed Pass 1."""
    payload = {
        'release_root': str(release_root),
        'clip_dir': str(clip_dir),
        'frontend_out': str(frontend_out),
        'real_rgb_config': real_rgb_config,
        'prefer_mujoco_render': bool(prefer_mujoco_render),
    }
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return remote_python(_REMOTE_BUILD_MOCAP_FRONTEND_SCRIPT, payload=raw, timeout=timeout)


def prewarm_shared_base_probe_cache_remote(
    remote_python,
    *,
    release_root: str | Path,
    target: str | Path,
    base_state_path: str | Path,
    shared_cache_dir: str | Path,
    prewarm_workspace: str | Path,
    stage3_mode: str | None = None,
    retarget_mode: str | None = None,
    global_hand_plan: str | None = None,
    timeout: int = 600,
) -> dict:
    """Pre-warm the cross-window shared read-only base probe cache once on the compute host before fanning out workers."""
    payload = {
        'release_root': str(release_root),
        'target': str(target),
        'base_state_path': str(base_state_path),
        'shared_cache_dir': str(shared_cache_dir),
        'prewarm_workspace': str(prewarm_workspace),
        'stage3_mode': stage3_mode,
        'retarget_mode': retarget_mode,
        'global_hand_plan': global_hand_plan,
    }
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return remote_python(_REMOTE_PREWARM_BASE_PROBE_SCRIPT, payload=raw, timeout=timeout)


def plan_windows_remote(
    remote_python,
    *,
    release_root: str | Path,
    target: str | Path,
    frozen_object_state_path: str | Path,
    window_s: float = 15.0,
    overlap_s: float = 1.5,
    min_window_s: float = 6.0,
    retarget_mode: str | None = None,
    timeout: int = 300,
) -> dict:
    """Invoke authoring_adapter.windowed_pass1.plan_stage3_windows on the compute host."""
    payload = {
        'release_root': str(release_root),
        'target': str(target),
        'frozen_object_state_path': str(frozen_object_state_path),
        'window_s': float(window_s),
        'overlap_s': float(overlap_s),
        'min_window_s': float(min_window_s),
        'retarget_mode': retarget_mode,
    }
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    res = remote_python(_REMOTE_PLAN_WINDOWS_SCRIPT, payload=raw, timeout=timeout)
    windows = res.get('windows') if isinstance(res, dict) else res
    if not isinstance(windows, list) or not windows:
        raise RuntimeError(f'plan_stage3_windows returned unexpected payload: {res!r}')
    return {
        'status': 'ok',
        'windows': windows,
        'summary': summarize_window_plan(windows),
        'frozen_object_state_path': str(frozen_object_state_path),
    }


def merge_drafts_remote(
    remote_python,
    *,
    release_root: str | Path,
    target: str | Path,
    frozen_object_state_path: str | Path,
    base_state_doc: dict,
    window_drafts: list[dict],
    remote_output_dir: str | Path,
    model_cache_dir: str | Path | None = None,
    sync_settled_objects: bool = True,
    base_skill_refs: list[dict] | None = None,
    retarget_mode: str | None = None,
    timeout: int = 600,
) -> dict:
    """Invoke authoring_adapter.windowed_pass1.merge_window_hand_drafts on the compute host."""
    norm_drafts, worker_audit = normalize_window_drafts_for_merge(base_state_doc, window_drafts)
    combined_skills = merge_skill_refs(window_drafts, base_skill_refs=base_skill_refs)
    payload = {
        'release_root': str(release_root),
        'target': str(target),
        'frozen_object_state_path': str(frozen_object_state_path),
        'window_drafts': norm_drafts,
        'remote_output_dir': str(remote_output_dir),
        'model_cache_dir': str(model_cache_dir) if model_cache_dir else None,
        'sync_settled_objects': bool(sync_settled_objects),
        'worker_sessions': worker_audit,
        'skill_refs': combined_skills,
        'retarget_mode': retarget_mode,
    }
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return remote_python(_REMOTE_MERGE_DRAFTS_SCRIPT, payload=raw, timeout=timeout)


def make_remote_python_runner(project: Path, *, retarget_mode: str | None = None):
    """Build remote_python runner + release/profile metadata matching tools/video_pipeline.py."""
    proj = Path(project).resolve()
    if str(proj) not in sys.path:
        sys.path.insert(0, str(proj))
    from release_tools import current, ssh

    release, manifest, profile = current()
    if not (Path(release['manifest']).parent / 'DEPLOYED.json').is_file():
        raise ValueError('Install the selected immutable release before running windowed Pass 1')
    compute = profile['compute']
    remote_root = Path(release['remote_root'])
    release_bound = dict(
        release,
        release_manifest_identity=extract_release_manifest_identity(
            release, manifest=manifest, remote_root=remote_root,
        ),
    )
    base_python = compute.get('preview_python') or compute['python']
    remote_env = dict(compute.get('environment') or {})
    remote_env['PYTHONPATH'] = ':'.join(filter(None, [
        str(remote_root / 'harness/src'),
        str(remote_root / 'pipeline'),
        str(remote_root / 'operation_library_v1'),
        remote_env.get('PYTHONPATH'),
    ]))
    remote_env['PYTHONDONTWRITEBYTECODE'] = '1'
    remote_env.setdefault('OMP_NUM_THREADS', '1')
    remote_env.setdefault('OPENBLAS_NUM_THREADS', '1')
    remote_env.setdefault('MKL_NUM_THREADS', '1')
    # retarget_mode is passed explicitly via CLI/payload/document (never out-of-band env vars).
    _ = retarget_mode

    def remote_python(code: str, *arguments, payload: bytes | None = None, timeout: int = 300):
        env_args = [f'{k}={v}' for k, v in remote_env.items()]
        return ssh(
            profile,
            ['env', *env_args, base_python, '-B', '-c', code, *map(str, arguments)],
            payload,
            timeout,
        )

    return release_bound, profile, remote_root, remote_python


def _run_node_command(cmd: list[str], *, env: dict, log_path: Path | None = None) -> None:
    if log_path is None:
        subprocess.run([*cmd, '--check'], check=True, env=env)
        subprocess.run(cmd, check=True, env=env)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a', encoding='utf-8') as stream:
        stream.write(f'\n=== windowed_pass1_driver start {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} ===\n')
        stream.flush()
        subprocess.run([*cmd, '--check'], check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)
        subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)


def run_windowed_pass1(args: argparse.Namespace) -> dict:
    project = Path(args.project).resolve()
    local_out = Path(args.output).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    log_path = local_out / 'WINDOWED_PASS1_STATUS.jsonl'
    event_lock = threading.Lock()

    def record_event(phase: str, data: dict) -> None:
        row = {'time': time.time(), 'phase': phase, **data}
        line = json.dumps(row, ensure_ascii=False)
        with event_lock:
            with log_path.open('a', encoding='utf-8') as stream:
                stream.write(line + '\n')
            print(line, flush=True)

    raw_global_hand_plan = getattr(args, 'global_hand_plan', None)
    raw_stage3_mode = getattr(args, 'stage3_mode', None)
    raw_retarget_mode = getattr(args, 'retarget_mode', None)
    global_hand_plan, retarget_mode, stage3_mode = resolve_pass1_production_modes(
        global_hand_plan=raw_global_hand_plan,
        retarget_mode=raw_retarget_mode,
        stage3_mode=raw_stage3_mode,
    )
    t0_unaided_horizon_s = getattr(args, 't0_unaided_horizon_s', None)
    skip_t0_unaided_check = bool(getattr(args, 'skip_t0_unaided_check', False))
    code_version = compute_pass1_code_version(project)
    mocap_clip = getattr(args, 'mocap_clip', None)
    real_rgb_cfg = _load_real_rgb_config_arg(getattr(args, 'real_rgb_config', None))
    prefer_mujoco_render = not bool(getattr(args, 'no_mujoco_render', False))

    runner_kwargs = {'retarget_mode': retarget_mode} if retarget_mode is not None else {}
    release, profile, remote_root, remote_python = make_remote_python_runner(
        project,
        **runner_kwargs,
    )
    release_manifest_identity = extract_release_manifest_identity(
        release if isinstance(release, dict) else None,
        remote_root=remote_root,
    )
    solver_config_identity = compute_solver_config_identity(
        project,
        retarget_mode=retarget_mode,
    )
    machine_json = project / 'machine.json'
    compute = profile['compute']
    env = os.environ.copy()
    proxy = (profile.get('network') or {}).get('proxy')
    if proxy:
        env.update(HTTPS_PROXY=proxy, HTTP_PROXY=proxy, ALL_PROXY=proxy, NODE_USE_ENV_PROXY='1')

    if args.remote_workspace:
        remote_workspace = Path(args.remote_workspace)
    else:
        remote_workspace = Path(remote_python(
            "import json, sys, tempfile; print(json.dumps(tempfile.mkdtemp(prefix='windowed_pass1.', dir=sys.argv[1])))",
            compute['root'],
            timeout=60,
        ))

    shared_cache_dir = (
        Path(args.shared_cache_dir)
        if getattr(args, 'shared_cache_dir', None)
        else (remote_workspace / 'shared_base_probe_cache')
    )

    resolved_target = str(args.target) if getattr(args, 'target', None) else None
    if mocap_clip:
        fe_out_arg = getattr(args, 'frontend_out', None)
        fe_remote_out = Path(fe_out_arg) if fe_out_arg else (remote_workspace / 'mocap_frontend')
        fe_manifest_cand = fe_remote_out / 'frontend' / 'FRONTEND_MANIFEST.json'
        reused_fe = False
        if args.resume:
            exists_ok = remote_python(
                "import json, sys; from pathlib import Path; print(json.dumps(Path(sys.argv[1]).is_file()))",
                str(fe_manifest_cand),
                timeout=60,
            )
            if exists_ok is True:
                resolved_target = str(fe_manifest_cand)
                reused_fe = True
                record_event('phase0_mocap_frontend_resumed', {
                    'clip_dir': str(mocap_clip),
                    'frontend_manifest': resolved_target,
                })
        if not reused_fe:
            record_event('phase0_mocap_frontend_started', {
                'clip_dir': str(mocap_clip),
                'frontend_out': str(fe_remote_out),
                'has_real_rgb_config': real_rgb_cfg is not None,
            })
            fe_res = build_mocap_frontend_remote(
                remote_python,
                release_root=remote_root,
                clip_dir=mocap_clip,
                frontend_out=fe_remote_out,
                real_rgb_config=real_rgb_cfg,
                prefer_mujoco_render=prefer_mujoco_render,
            )
            resolved_target = str(fe_res['frontend_manifest'])
            record_event('phase0_mocap_frontend_ready', fe_res)

    if not resolved_target:
        raise ValueError('Either --target or --mocap-clip must be provided')

    record_event('init', {
        'target': resolved_target,
        'mocap_clip': str(mocap_clip) if mocap_clip else None,
        'has_real_rgb_config': real_rgb_cfg is not None,
        'global_hand_plan': global_hand_plan,
        'stage3_mode': stage3_mode,
        'retarget_mode': retarget_mode,
        'code_version': code_version,
        't0_unaided_horizon_s': t0_unaided_horizon_s,
        'skip_t0_unaided_check': skip_t0_unaided_check,
        'release_root': str(remote_root),
        'remote_workspace': str(remote_workspace),
        'shared_cache_dir': str(shared_cache_dir),
        'window_s': args.window_s,
        'overlap_s': args.overlap_s,
        'min_window_s': args.min_window_s,
        'max_parallel_windows': args.max_parallel_windows,
        'max_seam_refinements': args.max_seam_refinements,
        'dry_run_plan': bool(args.dry_run_plan),
    })
    write_json_atomic(local_out / 'PASS1_PRODUCTION_CONFIG.json', {
        'schema': 'pass1_production_config.v1',
        'global_hand_plan': global_hand_plan,
        'retarget_mode': retarget_mode,
        'stage3_mode': stage3_mode,
        'code_version': code_version,
        'target': resolved_target,
        't0_unaided_horizon_s': t0_unaided_horizon_s,
        'skip_t0_unaided_check': skip_t0_unaided_check,
    })

    # ---------- Phase 1: Ensure shared global frozen_object_state.json ----------
    if args.from_frozen_object_state:
        frozen_remote_path = str(args.from_frozen_object_state)
        base_state_doc = remote_python(
            "import json, sys; from pathlib import Path; "
            "p = Path(sys.argv[1]).resolve(strict=True); "
            "print(p.read_text(encoding='utf-8'))",
            frozen_remote_path,
            timeout=60,
        )
        record_event('phase1_reused_frozen_object_state', {
            'frozen_object_state_path': frozen_remote_path,
        })
    else:
        if args.dry_run_plan:
            raise ValueError(
                '--dry-run-plan requires --from-frozen-object-state <remote_state.json> '
                'so Stage-3 window planning can run without launching Stage 1+2 Pi sessions'
            )
        s12_local = local_out / 'phase1_stage12'
        s12_remote_ws = remote_workspace / 'phase1_stage12'
        s12_sub_path = s12_local / 'SUBMISSION.json'
        if not (args.resume and s12_sub_path.is_file()):
            cmd_s12 = build_pass1_stage12_cmd(
                project=project,
                machine=machine_json,
                output=s12_local,
                release_root=remote_root,
                target=resolved_target,
                workspace=s12_remote_ws,
                stage3_mode=stage3_mode,
                retarget_mode=retarget_mode,
                resume=bool(args.resume and (s12_local / 'AUTHORING_SESSION').is_file()),
            )
            _run_node_command(cmd_s12, env=env)
        s12_session = (s12_local / 'AUTHORING_SESSION').read_text(encoding='utf-8').strip()
        extracted = remote_python(
            _REMOTE_EXTRACT_FROZEN_OBJECT_STATE_SCRIPT,
            payload=json.dumps({
                'stage12_workspace': str(s12_remote_ws),
                'session': s12_session,
                'remote_frozen_state_path': str(remote_workspace / 'frozen_object_state.json'),
            }).encode('utf-8'),
            timeout=120,
        )
        frozen_remote_path = extracted['frozen_object_state_path']
        base_state_doc = extracted['authoring_state']
        write_json_atomic(local_out / 'frozen_object_state.json', base_state_doc)
        record_event('phase1_frozen_object_state_ready', {
            'frozen_object_state_path': frozen_remote_path,
            'frozen_object_state_ref': extracted['frozen_object_state_ref'],
            'reviewed_frames_count': len(extracted.get('reviewed_frames') or ()),
        })

    # ---------- Plan C Branch: global_hand_plan == 'auto_geometry' ----------
    # Branch strictly AFTER acquiring the shared frozen Stage 2 state and BEFORE window planning / prewarm.
    if global_hand_plan == 'auto_geometry':
        auto_geo_binding = build_auto_geometry_binding(
            frozen_state_doc=base_state_doc if isinstance(base_state_doc, dict) else {},
            target=resolved_target,
            retarget_mode=retarget_mode,
            stage3_mode=stage3_mode,
            global_hand_plan=global_hand_plan,
            code_version=code_version,
            t0_unaided_horizon_s=t0_unaided_horizon_s,
            skip_t0_unaided_check=skip_t0_unaided_check,
            skip_final_publish=bool(args.skip_final_publish),
            release_manifest_identity=release_manifest_identity,
            solver_config=solver_config_identity,
        )
        record_event('phase2_auto_geometry_branch_selected', {
            'global_hand_plan': global_hand_plan,
            'retarget_mode': retarget_mode,
            'stage3_mode': stage3_mode,
            'frozen_object_state_path': frozen_remote_path,
            'binding_digest': auto_geo_binding['binding_digest'],
            'skip_final_publish': bool(args.skip_final_publish),
            'dry_run_plan': bool(args.dry_run_plan),
        })
        if args.dry_run_plan:
            dry_res = {
                'schema': WINDOWED_DRIVER_SUMMARY_SCHEMA,
                'status': 'auto_geometry_dry_run',
                'global_hand_plan': global_hand_plan,
                'retarget_mode': retarget_mode,
                'stage3_mode': stage3_mode,
                'windows': [],
                'window_count': 0,
                'llm_stage3_invocations': 0,
                'frozen_object_state_path': frozen_remote_path,
                'auto_geometry_binding': auto_geo_binding,
            }
            print(json.dumps(dry_res, indent=2, ensure_ascii=False))
            return dry_res

        target_info = resolve_auto_geometry_target(
            local_out,
            remote_workspace,
            auto_geo_binding,
            resume_requested=bool(args.resume),
            skip_final_publish=bool(args.skip_final_publish),
        )
        auto_geo_local = target_info['auto_geo_local']
        auto_geo_remote = target_info['auto_geo_remote']
        binding_path = write_json_atomic(auto_geo_local / AUTO_GEOMETRY_BINDING_FILENAME, auto_geo_binding)

        if target_info['can_reuse_completed']:
            pub_res = read_json(auto_geo_local / 'AUTO_GEOMETRY_RESULT.json')
            reused_auto_geo = True
            record_event('phase2_auto_geometry_resumed', {
                'auto_geometry_dir': str(auto_geo_local),
                'binding_digest': auto_geo_binding['binding_digest'],
                'resolution': target_info['resolution'],
            })
        else:
            reused_auto_geo = False
            model_cache_dir = shared_cache_dir / 'compiled_models'
            t0_cache_dir = shared_cache_dir / 'formal_t0_cache' / auto_geo_binding['binding_digest'][:16]
            record_event('phase2_auto_geometry_started', {
                'auto_geometry_dir': str(auto_geo_local),
                'auto_geometry_remote': str(auto_geo_remote),
                'binding_digest': auto_geo_binding['binding_digest'],
                'resolution': target_info['resolution'],
                'stale_default_dir_reason': target_info['stale_default_dir_reason'],
                'stale_default_binding_digest': target_info['stale_default_binding_digest'],
            })
            pub_res = run_auto_geometry_publish_remote(
                remote_python,
                release_root=remote_root,
                target=resolved_target,
                frozen_state_path=frozen_remote_path,
                remote_output_dir=auto_geo_remote,
                model_cache_dir=model_cache_dir,
                retarget_mode=retarget_mode,
                stage3_mode=stage3_mode,
                skip_final_publish=bool(args.skip_final_publish),
                t0_unaided_horizon_s=t0_unaided_horizon_s,
                skip_t0_unaided_check=skip_t0_unaided_check,
                t0_cache_dir=t0_cache_dir,
            )
            write_json_atomic(auto_geo_local / 'AUTO_GEOMETRY_RESULT.json', pub_res)

        if isinstance(pub_res.get('stage3_evidence_layers'), dict):
            write_json_atomic(auto_geo_local / 'STAGE3_EVIDENCE_LAYERS.json', pub_res['stage3_evidence_layers'])
            write_json_atomic(local_out / 'STAGE3_EVIDENCE_LAYERS.json', pub_res['stage3_evidence_layers'])

        if args.skip_final_publish:
            if pub_res.get('trajectory_request') is not None or pub_res.get('published') is True:
                raise RuntimeError('--skip-final-publish MUST NOT deliver a formal trajectory_request')
            summary = {
                'schema': WINDOWED_DRIVER_SUMMARY_SCHEMA,
                'status': pub_res.get('status', 'auto_geometry_grounded_not_published'),
                'published': False,
                'global_hand_plan': global_hand_plan,
                'retarget_mode': retarget_mode,
                'stage3_mode': stage3_mode,
                'code_version': code_version,
                'window_count': 0,
                'refinement_rounds': 0,
                'llm_stage3_invocations': 0,
                'frozen_object_state_path': frozen_remote_path,
                'trajectory_request': None,
                'publication_qualification': pub_res.get('publication_qualification'),
                'formal_t0_unaided_verification': pub_res.get('formal_t0_unaided_verification'),
                'object_interaction_evidence': pub_res.get('object_interaction_evidence'),
                'stage3_evidence_layers': pub_res.get('stage3_evidence_layers'),
                'auto_geometry_dir': str(auto_geo_local),
                'auto_geometry_binding': auto_geo_binding,
                'auto_geometry_binding_path': str(binding_path),
                'auto_geometry_resumed': reused_auto_geo,
                'auto_geometry_binding_resolution': target_info['resolution'],
            }
            write_json_atomic(local_out / 'WINDOWED_DRIVER_SUMMARY.json', summary)
            record_event('phase4_auto_geometry_skipped_publish', {
                'status': summary['status'],
                'binding_digest': auto_geo_binding['binding_digest'],
            })
            print(json.dumps(summary, ensure_ascii=False))
            return summary

        if pub_res.get('status') != 'published' or not isinstance(pub_res.get('trajectory_request'), dict):
            raise RuntimeError(f'Plan C auto_geometry publication failed: {pub_res}')
        write_json_atomic(auto_geo_local / 'SUBMISSION.json', pub_res)
        write_json_atomic(local_out / 'SUBMISSION.json', pub_res)
        summary = {
            'schema': WINDOWED_DRIVER_SUMMARY_SCHEMA,
            'status': pub_res.get('status', 'published'),
            'published': True,
            'global_hand_plan': global_hand_plan,
            'retarget_mode': retarget_mode,
            'stage3_mode': stage3_mode,
            'code_version': code_version,
            'window_count': 0,
            'refinement_rounds': 0,
            'llm_stage3_invocations': 0,
            'frozen_object_state_path': frozen_remote_path,
            'trajectory_request': pub_res.get('trajectory_request'),
            'pass1_provenance': pub_res.get('pass1_provenance'),
            'publication_qualification': pub_res.get('publication_qualification'),
            'formal_t0_unaided_verification': pub_res.get('formal_t0_unaided_verification'),
            'object_interaction_evidence': pub_res.get('object_interaction_evidence'),
            'stage3_evidence_layers': pub_res.get('stage3_evidence_layers'),
            'final_submission_path': str(auto_geo_local / 'SUBMISSION.json'),
            'auto_geometry_dir': str(auto_geo_local),
            'auto_geometry_binding': auto_geo_binding,
            'auto_geometry_binding_path': str(binding_path),
            'auto_geometry_resumed': reused_auto_geo,
            'auto_geometry_binding_resolution': target_info['resolution'],
        }
        write_json_atomic(local_out / 'WINDOWED_DRIVER_SUMMARY.json', summary)
        record_event('phase4_auto_geometry_published', {
            'status': summary['status'],
            'trajectory_request': summary['trajectory_request'],
            'auto_geometry_dir': str(auto_geo_local),
            'binding_digest': auto_geo_binding['binding_digest'],
        })
        print(json.dumps(summary, ensure_ascii=False))
        return summary

    # ---------- Phase 2: Plan overlapping windows (global_hand_plan == 'llm_refined') ----------
    plan_kwargs = {'retarget_mode': retarget_mode} if retarget_mode is not None else {}
    plan_res = plan_windows_remote(
        remote_python,
        release_root=remote_root,
        target=resolved_target,
        frozen_object_state_path=frozen_remote_path,
        window_s=args.window_s,
        overlap_s=args.overlap_s,
        min_window_s=args.min_window_s,
        **plan_kwargs,
    )
    windows = plan_res['windows']
    write_json_atomic(local_out / 'WINDOW_PLAN.json', plan_res)
    record_event('phase2_window_plan', plan_res['summary'])

    if args.dry_run_plan:
        print(json.dumps(plan_res, indent=2, ensure_ascii=False))
        return plan_res

    # ---------- Phase 2B: Execute Stage-3 window Pi workers ----------
    def _run_one_window(win_spec: dict, *, out_subdir: str, remote_subdir: str, base_path: str,
                        isolate_log: bool = False) -> dict:
        w_idx = int(win_spec['window_index'])
        w_s, w_e = int(win_spec['start_frame']), int(win_spec['end_frame'])
        w_local = local_out / out_subdir / f'win_{w_idx:02d}_{w_s}_{w_e}'
        w_remote = remote_workspace / remote_subdir / f'win_{w_idx:02d}_{w_s}_{w_e}'
        draft_file = w_local / 'WINDOW_DRAFT.json'
        if args.resume and draft_file.is_file():
            draft_doc = read_json(draft_file)
            draft_plan = draft_doc.get('global_hand_plan')
            draft_rt = draft_doc.get('retarget_mode')
            draft_s3 = draft_doc.get('stage3_mode')
            mode_matches = (
                (draft_plan is None or draft_plan == global_hand_plan)
                and (draft_rt is None or retarget_mode is None or draft_rt == retarget_mode)
                and (draft_s3 is None or stage3_mode is None or draft_s3 == stage3_mode)
            )
            if mode_matches and (draft_doc.get('local_verification') or {}).get('passed', True):
                record_event('phase2_window_resumed', {
                    'window_index': w_idx,
                    'frames': [w_s, w_e],
                    'state_ref': draft_doc.get('state_ref'),
                    'draft_file': str(draft_file),
                })
                return draft_doc
        worker_log = (w_local / 'WORKER.log') if isolate_log else None
        cmd = build_pass1_window_cmd(
            project=project,
            machine=machine_json,
            output=w_local,
            release_root=remote_root,
            target=resolved_target,
            workspace=w_remote,
            base_state_path=base_path,
            stage3_window=win_spec,
            shared_cache_dir=shared_cache_dir,
            stage3_mode=stage3_mode,
            retarget_mode=retarget_mode,
            resume=bool(args.resume and (w_local / 'AUTHORING_SESSION').is_file()),
        )
        record_event('phase2_window_started', {
            'window_index': w_idx,
            'frames': [w_s, w_e],
            'resumed_session': bool(args.resume and (w_local / 'AUTHORING_SESSION').is_file()),
            'worker_log': str(worker_log) if worker_log else None,
        })
        try:
            _run_node_command(cmd, env=env, log_path=worker_log)
        except subprocess.CalledProcessError as exc:
            tail = ''
            if worker_log and worker_log.is_file():
                tail = '\n'.join(worker_log.read_text(encoding='utf-8', errors='replace').splitlines()[-40:])
            record_event('phase2_window_failed', {
                'window_index': w_idx,
                'frames': [w_s, w_e],
                'returncode': exc.returncode,
                'worker_log': str(worker_log) if worker_log else None,
                'log_tail': tail[-2000:] if tail else None,
            })
            raise
        if not draft_file.is_file():
            raise RuntimeError(f'Window worker {w_idx} ([{w_s}, {w_e}]) finished without writing {draft_file}')
        draft_doc = read_json(draft_file)
        record_event('phase2_window_done', {
            'window_index': w_idx,
            'frames': [w_s, w_e],
            'state_ref': draft_doc.get('state_ref'),
            'local_verification_passed': (draft_doc.get('local_verification') or {}).get('passed'),
            'skill_refs_count': len(draft_doc.get('skill_refs') or ()),
        })
        return draft_doc

    # Pre-warm the cross-window shared read-only base probe cache ONCE before fanning out Phase 2 workers.
    if len(windows) > 1:
        try:
            prewarm_extra = {'global_hand_plan': global_hand_plan}
            if stage3_mode is not None:
                prewarm_extra['stage3_mode'] = stage3_mode
            if retarget_mode is not None:
                prewarm_extra['retarget_mode'] = retarget_mode
            prewarm_res = prewarm_shared_base_probe_cache_remote(
                remote_python,
                release_root=remote_root,
                target=resolved_target,
                base_state_path=frozen_remote_path,
                shared_cache_dir=shared_cache_dir,
                prewarm_workspace=remote_workspace / '_prewarm_phase2',
                **prewarm_extra,
            )
            record_event('phase2_base_probe_prewarmed', prewarm_res if isinstance(prewarm_res, dict) else {'result': prewarm_res})
        except Exception as prewarm_exc:
            record_event('phase2_base_probe_prewarm_skipped', {'error': f'{type(prewarm_exc).__name__}: {prewarm_exc}'})

    window_drafts_by_idx: dict[int, dict] = {}
    max_workers = max(1, int(args.max_parallel_windows))
    if max_workers == 1 or len(windows) <= 1:
        for w in windows:
            window_drafts_by_idx[int(w['window_index'])] = _run_one_window(
                w, out_subdir='windows', remote_subdir='windows', base_path=frozen_remote_path,
                isolate_log=False,
            )
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(windows))) as pool:
            futs = {
                pool.submit(
                    _run_one_window, w, out_subdir='windows', remote_subdir='windows',
                    base_path=frozen_remote_path, isolate_log=True,
                ): int(w['window_index'])
                for w in windows
            }
            for fut in as_completed(futs):
                w_idx = futs[fut]
                window_drafts_by_idx[w_idx] = fut.result()

    ordered_drafts = [window_drafts_by_idx[int(w['window_index'])] for w in windows]

    # ---------- Phase 3: Merge drafts + optional targeted seam refinement ----------
    merge_remote_dir = remote_workspace / 'merged'
    model_cache_dir = shared_cache_dir / 'compiled_models'
    merge_extra = {'retarget_mode': retarget_mode} if retarget_mode is not None else {}
    merge_res = merge_drafts_remote(
        remote_python,
        release_root=remote_root,
        target=resolved_target,
        frozen_object_state_path=frozen_remote_path,
        base_state_doc=base_state_doc,
        window_drafts=ordered_drafts,
        remote_output_dir=merge_remote_dir,
        model_cache_dir=model_cache_dir,
        sync_settled_objects=True,
        base_skill_refs=(base_state_doc.get('skill_refs') or base_state_doc.get('pass1_skill_refs')) if isinstance(base_state_doc, dict) else None,
        **merge_extra,
    )
    min_frame = int(windows[0]['start_frame'])
    max_frame = int(windows[-1]['end_frame'])
    seam_routing = route_seam_refinement(
        merge_res.get('seam_reports') or [],
        merge_res.get('post_merge_verification'),
        pad_frames=int(args.seam_pad_frames),
        min_frame=min_frame,
        max_frame=max_frame,
    )
    write_json_atomic(local_out / 'MERGED_GLOBAL_STATE.json', merge_res['merged_authoring_state'])
    write_json_atomic(local_out / 'SEAM_AUDIT_REPORT.json', {
        'schema': SEAM_AUDIT_REPORT_SCHEMA,
        'status': merge_res['status'],
        'hand_seam_status': seam_routing['hand_seam_status'],
        'merged_state_path': merge_res['merged_state_path'],
        'seam_reports': merge_res.get('seam_reports', []),
        'post_merge_verification': merge_res.get('post_merge_verification', {}),
        'hand_seam_violations': seam_routing['hand_seam_violations'],
        'object_layer_violations': seam_routing['object_layer_violations'],
        'non_hand_seam_violations': seam_routing['non_hand_seam_violations'],
        'seam_routing': _summarize_seam_routing(seam_routing),
        'skill_refs': merge_res.get('skill_refs', []),
    })
    record_event('phase3_merged', {
        'status': merge_res['status'],
        'hand_seam_status': seam_routing['hand_seam_status'],
        'routing_reason': seam_routing['routing_reason'],
        'merged_state_path': merge_res['merged_state_path'],
        'seam_audit_path': merge_res['seam_audit_path'],
        'violations_count': len((merge_res.get('post_merge_verification') or {}).get('violations') or ()),
        'hand_seam_violations_count': len(seam_routing['hand_seam_violations']),
        'object_layer_violations_count': len(seam_routing['object_layer_violations']),
        'non_hand_seam_violations_count': len(seam_routing['non_hand_seam_violations']),
        'skill_refs_count': len(merge_res.get('skill_refs') or ()),
    })

    refinement_round = 0
    while merge_res['status'] == 'seam_violations' and refinement_round < int(args.max_seam_refinements):
        ref_windows = seam_routing['refinement_windows']
        if not ref_windows:
            record_event('phase3_seam_refinement_skipped', {
                'round_completed': refinement_round,
                'merge_status': merge_res['status'],
                'hand_seam_status': seam_routing['hand_seam_status'],
                'routing_reason': seam_routing['routing_reason'],
                'selected_seam_indices': [],
                'hand_seam_violations_count': len(seam_routing['hand_seam_violations']),
                'object_layer_violations_count': len(seam_routing['object_layer_violations']),
                'non_hand_seam_violations_count': len(seam_routing['non_hand_seam_violations']),
                'object_layer_violations': seam_routing['object_layer_violations'],
                'non_hand_seam_violations': seam_routing['non_hand_seam_violations'],
            })
            break
        refinement_round += 1
        seam_batches = group_non_overlapping_seam_windows(ref_windows)
        record_event('phase3_seam_refinement_started', {
            'round': refinement_round,
            'hand_seam_status': seam_routing['hand_seam_status'],
            'routing_reason': seam_routing['routing_reason'],
            'selected_seam_indices': seam_routing['selected_seam_indices'],
            'hand_seam_violations_count': len(seam_routing['hand_seam_violations']),
            'object_layer_violations_count': len(seam_routing['object_layer_violations']),
            'refinement_windows': [[w['start_frame'], w['end_frame']] for w in ref_windows],
            'batch_count': len(seam_batches),
            'batches': [[[w['start_frame'], w['end_frame']] for w in batch] for batch in seam_batches],
        })
        for batch_i, batch in enumerate(seam_batches):
            batch_sub = (
                f'seam_refinement_r{refinement_round}'
                if len(seam_batches) == 1
                else f'seam_refinement_r{refinement_round}_b{batch_i}'
            )
            batch_base_path = merge_res['merged_state_path']
            if max_workers > 1 and len(batch) > 1:
                try:
                    seam_prewarm_extra = {'global_hand_plan': global_hand_plan}
                    if stage3_mode is not None:
                        seam_prewarm_extra['stage3_mode'] = stage3_mode
                    if retarget_mode is not None:
                        seam_prewarm_extra['retarget_mode'] = retarget_mode
                    prewarm_seam = prewarm_shared_base_probe_cache_remote(
                        remote_python,
                        release_root=remote_root,
                        target=resolved_target,
                        base_state_path=batch_base_path,
                        shared_cache_dir=shared_cache_dir,
                        prewarm_workspace=remote_workspace / f'_prewarm_{batch_sub}',
                        **seam_prewarm_extra,
                    )
                    record_event('phase3_seam_base_probe_prewarmed', {
                        'round': refinement_round,
                        'batch_index': batch_i,
                        **(prewarm_seam if isinstance(prewarm_seam, dict) else {'result': prewarm_seam}),
                    })
                except Exception as prewarm_exc:
                    record_event('phase3_seam_base_probe_prewarm_skipped', {
                        'round': refinement_round,
                        'batch_index': batch_i,
                        'error': f'{type(prewarm_exc).__name__}: {prewarm_exc}',
                    })
                batch_drafts_by_pos: dict[int, dict] = {}
                with ThreadPoolExecutor(max_workers=min(max_workers, len(batch))) as pool:
                    futs = {
                        pool.submit(
                            _run_one_window,
                            rw,
                            out_subdir=batch_sub,
                            remote_subdir=batch_sub,
                            base_path=batch_base_path,
                            isolate_log=True,
                        ): pos_i
                        for pos_i, rw in enumerate(batch)
                    }
                    for fut in as_completed(futs):
                        batch_drafts_by_pos[futs[fut]] = fut.result()
                batch_drafts = [batch_drafts_by_pos[pos_i] for pos_i in range(len(batch))]
            else:
                batch_drafts = [
                    _run_one_window(
                        rw,
                        out_subdir=batch_sub,
                        remote_subdir=batch_sub,
                        base_path=batch_base_path,
                        isolate_log=False,
                    )
                    for rw in batch
                ]
            seq_drafts = build_refinement_merge_sequence(
                merge_res['merged_authoring_state'],
                batch_drafts,
                min_frame=min_frame,
                max_frame=max_frame,
            )
            round_remote_dir = (
                remote_workspace / f'merged_r{refinement_round}'
                if len(seam_batches) == 1
                else remote_workspace / f'merged_r{refinement_round}_b{batch_i}'
            )
            merge_res = merge_drafts_remote(
                remote_python,
                release_root=remote_root,
                target=resolved_target,
                frozen_object_state_path=frozen_remote_path,
                base_state_doc=base_state_doc,
                window_drafts=seq_drafts,
                remote_output_dir=round_remote_dir,
                model_cache_dir=model_cache_dir,
                sync_settled_objects=True,
                base_skill_refs=merge_res.get('skill_refs'),
                **merge_extra,
            )
        seam_routing = route_seam_refinement(
            merge_res.get('seam_reports') or [],
            merge_res.get('post_merge_verification'),
            pad_frames=int(args.seam_pad_frames),
            min_frame=min_frame,
            max_frame=max_frame,
        )
        write_json_atomic(local_out / 'MERGED_GLOBAL_STATE.json', merge_res['merged_authoring_state'])
        write_json_atomic(local_out / 'SEAM_AUDIT_REPORT.json', {
            'schema': SEAM_AUDIT_REPORT_SCHEMA,
            'round': refinement_round,
            'status': merge_res['status'],
            'hand_seam_status': seam_routing['hand_seam_status'],
            'merged_state_path': merge_res['merged_state_path'],
            'seam_reports': merge_res.get('seam_reports', []),
            'post_merge_verification': merge_res.get('post_merge_verification', {}),
            'hand_seam_violations': seam_routing['hand_seam_violations'],
            'object_layer_violations': seam_routing['object_layer_violations'],
            'non_hand_seam_violations': seam_routing['non_hand_seam_violations'],
            'seam_routing': _summarize_seam_routing(seam_routing),
            'skill_refs': merge_res.get('skill_refs', []),
        })
        record_event('phase3_seam_refinement_merged', {
            'round': refinement_round,
            'status': merge_res['status'],
            'hand_seam_status': seam_routing['hand_seam_status'],
            'routing_reason': seam_routing['routing_reason'],
            'merged_state_path': merge_res['merged_state_path'],
            'violations_count': len((merge_res.get('post_merge_verification') or {}).get('violations') or ()),
            'hand_seam_violations_count': len(seam_routing['hand_seam_violations']),
            'object_layer_violations_count': len(seam_routing['object_layer_violations']),
            'non_hand_seam_violations_count': len(seam_routing['non_hand_seam_violations']),
        })

    routing_summary_fields = {
        'hand_seam_status': seam_routing['hand_seam_status'],
        'post_merge_passed': seam_routing['post_merge_passed'],
        'hand_seam_violations_count': len(seam_routing['hand_seam_violations']),
        'object_layer_violations_count': len(seam_routing['object_layer_violations']),
        'non_hand_seam_violations_count': len(seam_routing['non_hand_seam_violations']),
        'hand_seam_violations': seam_routing['hand_seam_violations'],
        'object_layer_violations': seam_routing['object_layer_violations'],
        'non_hand_seam_violations': seam_routing['non_hand_seam_violations'],
        'seam_refinement_routing': _summarize_seam_routing(seam_routing),
    }

    if args.skip_final_publish:
        summary = {
            'schema': WINDOWED_DRIVER_SUMMARY_SCHEMA,
            'status': 'merged_ready_for_final_verification',
            'merge_status': merge_res['status'],
            **routing_summary_fields,
            'merged_state_path': merge_res['merged_state_path'],
            'seam_audit_path': merge_res['seam_audit_path'],
            'window_count': len(windows),
            'refinement_rounds': refinement_round,
            'skill_refs_count': len(merge_res.get('skill_refs') or ()),
            'global_hand_plan': global_hand_plan,
            'stage3_mode': stage3_mode,
            'retarget_mode': retarget_mode,
            'code_version': code_version,
        }
        write_json_atomic(local_out / 'WINDOWED_DRIVER_SUMMARY.json', summary)
        print(json.dumps(summary, ensure_ascii=False))
        return summary

    # ---------- Phase 4: Authoritative full-clip Stage 3 rehearse_and_verify + submit_pass1 ----------
    final_stage3_binding = build_final_stage3_binding(
        merged_authoring_state=merge_res['merged_authoring_state'],
        target=resolved_target,
        retarget_mode=retarget_mode,
        stage3_mode=stage3_mode,
        global_hand_plan=global_hand_plan,
        code_version=code_version,
        base_state_doc=base_state_doc if isinstance(base_state_doc, dict) else None,
    )
    final_target_info = resolve_final_stage3_target(
        local_out,
        remote_workspace,
        final_stage3_binding,
        resume_requested=bool(args.resume),
    )
    final_local = final_target_info['final_local']
    final_remote = final_target_info['final_remote']
    final_resume = bool(final_target_info['resume'])
    final_binding_path = write_json_atomic(final_local / FINAL_STAGE3_BINDING_FILENAME, final_stage3_binding)
    final_cmd = build_pass1_final_cmd(
        project=project,
        machine=machine_json,
        output=final_local,
        release_root=remote_root,
        target=resolved_target,
        workspace=final_remote,
        base_state_path=merge_res['merged_state_path'],
        shared_cache_dir=shared_cache_dir,
        stage3_mode=stage3_mode,
        retarget_mode=retarget_mode,
        resume=final_resume,
    )
    record_event('phase4_final_global_rehearsal_started', {
        'base_state_path': merge_res['merged_state_path'],
        'final_local': str(final_local),
        'final_remote': str(final_remote),
        'final_stage3_dir': str(final_local),
        'resume': final_resume,
        'binding_resolution': final_target_info['resolution'],
        'binding_digest': final_stage3_binding['binding_digest'],
        'final_stage3_binding': final_stage3_binding,
        'stale_default_dir_reason': final_target_info['stale_default_dir_reason'],
        'stale_default_binding_digest': final_target_info['stale_default_binding_digest'],
    })
    _run_node_command(final_cmd, env=env)
    final_sub = read_json(final_local / 'SUBMISSION.json')
    write_json_atomic(local_out / 'SUBMISSION.json', final_sub)
    summary = {
        'schema': WINDOWED_DRIVER_SUMMARY_SCHEMA,
        'status': final_sub.get('status', 'published'),
        'merge_status': merge_res['status'],
        **routing_summary_fields,
        'merged_state_path': merge_res['merged_state_path'],
        'seam_audit_path': merge_res['seam_audit_path'],
        'window_count': len(windows),
        'refinement_rounds': refinement_round,
        'global_hand_plan': global_hand_plan,
        'stage3_mode': stage3_mode,
        'retarget_mode': retarget_mode,
        'code_version': code_version,
        'trajectory_request': final_sub.get('trajectory_request'),
        'pass1_provenance': final_sub.get('pass1_provenance'),
        'final_submission_path': str(final_local / 'SUBMISSION.json'),
        'final_stage3_dir': str(final_local),
        'final_stage3_binding': final_stage3_binding,
        'final_stage3_binding_path': str(final_binding_path),
        'final_stage3_resumed': final_resume,
        'final_stage3_binding_resolution': final_target_info['resolution'],
    }
    write_json_atomic(local_out / 'WINDOWED_DRIVER_SUMMARY.json', summary)
    record_event('phase4_published', {
        'status': summary['status'],
        'trajectory_request': summary['trajectory_request'],
        'final_stage3_dir': str(final_local),
        'binding_digest': final_stage3_binding['binding_digest'],
    })
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument('--target', default=None, help='Remote Pass-1 run directory or verified FRONTEND_MANIFEST.json')
    src_group.add_argument('--mocap-clip', default=None, help='Remote canonical mocap clip directory to build via build_mocap_frontend before Phase 1')
    parser.add_argument('--real-rgb-config', default=None, help='Optional local JSON file path or inline JSON object configuring real RGB alignment when using --mocap-clip')
    parser.add_argument('--frontend-out', default=None, help='Optional remote output directory for build_mocap_frontend when using --mocap-clip (default: <remote-workspace>/mocap_frontend)')
    parser.add_argument('--no-mujoco-render', action='store_true', help='Disable MuJoCo offscreen GL rendering when building a mocap frontend via --mocap-clip')
    parser.add_argument('--global-hand-plan', choices=list(VALID_GLOBAL_HAND_PLANS), default=DEFAULT_GLOBAL_HAND_PLAN, help='Pass-1 global Stage 3 hand production plan (default: llm_refined; Plan C: auto_geometry)')
    parser.add_argument('--stage3-mode', choices=list(VALID_STAGE3_MODES), default=None, help='Optional Pass-1 Stage 3 grounding mode forwarded to pi/pass1.mjs (privileged_rehearsal or geometric_init_v1)')
    parser.add_argument('--retarget-mode', choices=list(VALID_RETARGET_MODES), default=None, help='Optional Pass-1 hand retargeting mode forwarded to remote assembly/merge/workers (auto, contact_28dof, legacy_video)')
    parser.add_argument('--t0-unaided-horizon-s', type=float, default=None, help='Optional explicit short-horizon duration (seconds) for Plan C formal t=0 unaided opening check (defaults to opening phase boundary)')
    parser.add_argument('--skip-t0-unaided-check', action='store_true', help='Skip Plan C short-horizon formal t=0 unaided opening check (recorded explicitly as status=not_run)')
    parser.add_argument('--output', type=Path, required=True, help='Local output directory for window sessions and merged state')
    parser.add_argument('--from-frozen-object-state', default=None, help='Existing remote frozen global authoring_state JSON (skips Phase 1 Stage 1+2)')
    parser.add_argument('--remote-workspace', default=None, help='Optional remote workspace directory')
    parser.add_argument('--shared-cache-dir', default=None, help='Optional remote cross-window shared read-only base probe cache directory (default: <remote-workspace>/shared_base_probe_cache)')
    parser.add_argument('--window-s', type=float, default=15.0, help='Target Stage-3 window duration in seconds (default: 15.0)')
    parser.add_argument('--overlap-s', type=float, default=1.5, help='Overlap duration between adjacent windows in seconds (default: 1.5)')
    parser.add_argument('--min-window-s', type=float, default=6.0, help='Minimum window duration in seconds (default: 6.0)')
    parser.add_argument('--max-parallel-windows', type=int, default=1, help='Max concurrent CPU MuJoCo Stage-3 window workers (default: 1)')
    parser.add_argument('--max-seam-refinements', type=int, default=2, help='Max targeted overlap-refinement rounds when status == seam_violations (default: 2)')
    parser.add_argument('--seam-pad-frames', type=int, default=30, help='Padding frames on each side of a violating seam overlap [s_ov-pad, e_ov+pad] (default: 30)')
    parser.add_argument('--dry-run-plan', action='store_true', help='Print the Stage-3 window plan and cutpoint grasp analysis without launching Pi')
    parser.add_argument('--skip-final-publish', action='store_true', help='Stop after Phase 3 MERGED_GLOBAL_STATE.json without launching Phase 4 full-clip publication')
    parser.add_argument('--resume', action='store_true', help='Reuse already-exported local WINDOW_DRAFT.json files and resumable sessions')
    parser.add_argument('--project', type=Path, default=HERE, help='Local spline-rpc project root')
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (math.isfinite(args.window_s) and args.window_s > 0.0):
        parser.error('--window-s must be positive and finite')
    if not (math.isfinite(args.overlap_s) and args.overlap_s >= 0.0):
        parser.error('--overlap-s must be non-negative and finite')
    if not (math.isfinite(args.min_window_s) and args.min_window_s > 0.0):
        parser.error('--min-window-s must be positive and finite')
    if args.max_parallel_windows < 1:
        parser.error('--max-parallel-windows must be >= 1')
    if args.max_seam_refinements < 0:
        parser.error('--max-seam-refinements must be >= 0')
    if args.seam_pad_frames < 0:
        parser.error('--seam-pad-frames must be >= 0')
    if args.target and not Path(args.target).is_absolute():
        parser.error('--target must be an absolute remote path')
    if args.mocap_clip and not Path(args.mocap_clip).is_absolute():
        parser.error('--mocap-clip must be an absolute remote path')
    if args.frontend_out and not Path(args.frontend_out).is_absolute():
        parser.error('--frontend-out must be an absolute remote path')
    if args.real_rgb_config and not args.mocap_clip:
        parser.error('--real-rgb-config requires --mocap-clip')
    if args.from_frozen_object_state and not Path(args.from_frozen_object_state).is_absolute():
        parser.error('--from-frozen-object-state must be an absolute remote path')
    if args.t0_unaided_horizon_s is not None and (not math.isfinite(args.t0_unaided_horizon_s) or args.t0_unaided_horizon_s <= 0.0):
        parser.error('--t0-unaided-horizon-s must be positive and finite')
    return run_windowed_pass1(args)


if __name__ == '__main__':
    main()
