"""Authoritative frozen Pass-1 task end reference clock resolver (single source of truth).

Rules:
- Derives ``task_end_reference_s`` strictly from frozen Pass-1 reference timeline inputs
  (loaded scene ``t[-1]``, ``reference_tracks.json`` -> ``trajectory.npz``, or ``request.json``).
- Never substitutes last commit time, editable operational goal range, or ``stop_after_reference_s``.
- Fails closed on explicit config vs frozen Pass-1 conflict (``> 1e-6 s``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_CONFLICT_TOL_S = 1e-6
REFERENCE_TIME_EPS_S = 1e-9


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _read_json_safe(path: Path) -> Mapping[str, Any] | None:
    try:
        if path.is_file():
            doc = json.loads(path.read_text(encoding='utf-8'))
            return doc if isinstance(doc, Mapping) else None
    except (OSError, ValueError):
        return None
    return None


def _read_npz_end_time_s(npz_path: Path) -> float | None:
    if not npz_path.is_file():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            for key in ('timestamps', 'times_s', 'reference_time_s', 'time_s', 't'):
                if key in z.files:
                    arr = np.asarray(z[key], dtype=np.float64).reshape(-1)
                    if arr.size > 0 and np.all(np.isfinite(arr)):
                        # Match core/sim/bimanual.py: self.t = ref['timestamps'] - ref['timestamps'][0]
                        if key == 'timestamps':
                            return float(arr[-1] - arr[0])
                        return float(arr[-1])
    except (OSError, ValueError):
        return None
    return None


def _extract_path_str(obj: Any) -> str | None:
    if isinstance(obj, str) and obj.strip():
        return obj.strip()
    if isinstance(obj, Mapping):
        for k in ('path', 'file', 'uri'):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        art = obj.get('artifact')
        if isinstance(art, Mapping):
            return _extract_path_str(art)
    return None


def _resolve_existing_path(raw: str | None, bases: tuple[Path, ...] = ()) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.exists() else None
    for b in bases:
        cand = b / p
        if cand.exists():
            return cand
    return p if p.exists() else None


def _load_artifact_index(root: Path | None) -> dict[str, Path]:
    if root is None:
        return {}
    idx_path = root / 'artifacts' / 'INDEX.json'
    doc = _read_json_safe(idx_path)
    if not isinstance(doc, Mapping):
        return {}
    out: dict[str, Path] = {}
    items = doc.get('artifacts') if isinstance(doc.get('artifacts'), Mapping) else doc
    if isinstance(items, Mapping):
        for aid, entry in items.items():
            p_str = _extract_path_str(entry)
            if p_str:
                resolved = _resolve_existing_path(p_str, (root, idx_path.parent))
                if resolved is not None:
                    out[str(aid)] = resolved
    return out


def _resolve_input_ref_path(
    inputs: Mapping[str, Any],
    key: str,
    *,
    bases: tuple[Path, ...] = (),
    artifact_index: Mapping[str, Path] | None = None,
) -> Path | None:
    val = inputs.get(key)
    if not isinstance(val, str) or not val.strip():
        return None
    s = val.strip()
    if s in inputs and isinstance(inputs[s], str) and inputs[s].strip():
        s = inputs[s].strip()
    if artifact_index and s in artifact_index:
        return artifact_index[s]
    p = _resolve_existing_path(s, bases)
    return p if (p is not None and p.is_file()) else None


def _resolve_from_bundle_doc(bdoc: Mapping[str, Any], bundle_dir: Path) -> tuple[float | None, str | None]:
    # 1) Canonical core.shims.repair_min.scheduler layout: bundle['artifacts']['reference'] / ['clip']
    arts = bdoc.get('artifacts')
    if isinstance(arts, Mapping):
        for fld in ('reference', 'trajectory', 'retarget'):
            p_str = _extract_path_str(arts.get(fld))
            p = _resolve_existing_path(p_str, (bundle_dir,))
            if p is not None and p.is_file() and p.suffix.lower() == '.npz':
                end_s = _read_npz_end_time_s(p)
                if end_s is not None and end_s > 0.0:
                    return end_s, f'frozen_bundle:artifacts.{fld}'
        clip_str = _extract_path_str(arts.get('clip'))
        clip_p = _resolve_existing_path(clip_str, (bundle_dir,))
        if clip_p is not None:
            clip_dir = clip_p.parent if clip_p.is_file() else clip_p
            if clip_p.is_file() and clip_p.suffix.lower() == '.json':
                cdoc = _read_json_safe(clip_p)
                if cdoc is not None:
                    tp = _resolve_existing_path(_extract_path_str(cdoc.get('trajectory')), (clip_dir,))
                    if tp is not None and tp.is_file():
                        end_s = _read_npz_end_time_s(tp)
                        if end_s is not None and end_s > 0.0:
                            return end_s, 'frozen_bundle:clip.trajectory'
            sib_t = clip_dir / 'trajectory.npz'
            end_s = _read_npz_end_time_s(sib_t)
            if end_s is not None and end_s > 0.0:
                return end_s, 'frozen_bundle:clip_dir_trajectory'

    # 2) Flat bundle keys
    for fld in ('trajectory', 'retarget', 'reference'):
        p_str = _extract_path_str(bdoc.get(fld))
        p = _resolve_existing_path(p_str, (bundle_dir,))
        if p is not None and p.is_file() and p.suffix.lower() == '.npz':
            end_s = _read_npz_end_time_s(p)
            if end_s is not None and end_s > 0.0:
                return end_s, f'frozen_bundle:{fld}'

    # 3) Standard sibling files next to bundle RESULT.json
    for rel, tag in (('retarget.npz', 'sibling_retarget'), ('clip/trajectory.npz', 'sibling_trajectory')):
        end_s = _read_npz_end_time_s(bundle_dir / rel)
        if end_s is not None and end_s > 0.0:
            return end_s, f'frozen_bundle:{tag}'
    return None, None


def _resolve_from_frozen_inputs(
    inputs: Mapping[str, Any] | None,
    *,
    root: Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[float | None, str | None]:
    eff_in = inputs if isinstance(inputs, Mapping) else {}
    bases: tuple[Path, ...] = (root,) if root is not None else ()
    art_index = _load_artifact_index(root)

    # 1) Frozen reference_tracks.json -> clip trajectory.npz (authoritative Pass-1 reference timeline)
    rt_path = _resolve_input_ref_path(eff_in, 'reference_tracks', bases=bases, artifact_index=art_index)
    if rt_path is not None:
        rt_doc = _read_json_safe(rt_path)
        if rt_doc is not None:
            for fld in ('trajectory', 'retarget', 'reference'):
                p_str = _extract_path_str(rt_doc.get(fld))
                p = _resolve_existing_path(p_str, (rt_path.parent, *bases))
                if p is not None and p.is_file():
                    end_s = _read_npz_end_time_s(p)
                    if end_s is not None and end_s > 0.0:
                        return end_s, f'frozen_reference_tracks:{fld}'

    # 2) Frozen request.json -> immutable_original_demo_reference / bundle RESULT.json
    req_candidates: list[Path] = []
    for req_key in ('request', 'trajectory_request', 'request_artifact_id'):
        rp = _resolve_input_ref_path(eff_in, req_key, bases=bases, artifact_index=art_index)
        if rp is not None and rp not in req_candidates:
            req_candidates.append(rp)
    if root is not None and (root / 'TRAJECTORY_REQUEST.json').is_file():
        tr = root / 'TRAJECTORY_REQUEST.json'
        if tr not in req_candidates:
            req_candidates.append(tr)

    for req_path in req_candidates:
        req_doc = _read_json_safe(req_path)
        if req_doc is None:
            continue
        req_bases = (req_path.parent, *bases)
        ref_layers = req_doc.get('reference_layers')
        if isinstance(ref_layers, Mapping):
            orig = ref_layers.get('immutable_original_demo_reference')
            if isinstance(orig, Mapping):
                p_str = _extract_path_str(orig.get('clip_trajectory'))
                p = _resolve_existing_path(p_str, req_bases)
                if p is not None and p.is_file():
                    end_s = _read_npz_end_time_s(p)
                    if end_s is not None and end_s > 0.0:
                        return end_s, 'frozen_request:clip_trajectory'
        bundle_str = _extract_path_str(req_doc.get('bundle'))
        bundle_p = _resolve_existing_path(bundle_str, req_bases)
        if bundle_p is not None and bundle_p.is_file():
            bdoc = _read_json_safe(bundle_p)
            if bdoc is not None:
                end_s, src = _resolve_from_bundle_doc(bdoc, bundle_p.parent)
                if end_s is not None:
                    return end_s, src

    # 3) Direct clip / reference path inside inputs (used by local test fixtures)
    for key in ('trajectory', 'reference', 'retarget', 'retarget_npz'):
        p = _resolve_input_ref_path(eff_in, key, bases=bases, artifact_index=art_index)
        if p is not None and p.suffix.lower() == '.npz':
            end_s = _read_npz_end_time_s(p)
            if end_s is not None and end_s > 0.0:
                return end_s, f'frozen_inputs:{key}'

    # 4) Clip directory in inputs or config -> trajectory.npz
    cfg = config if isinstance(config, Mapping) else {}
    for raw_cd in (eff_in.get('clip'), eff_in.get('clip_dir'), cfg.get('clip_dir'), cfg.get('clip')):
        if isinstance(raw_cd, str) and raw_cd.strip():
            cp = _resolve_existing_path(raw_cd.strip(), bases)
            if cp is not None:
                cdir = cp.parent if cp.is_file() else cp
                end_s = _read_npz_end_time_s(cdir / 'trajectory.npz')
                if end_s is not None and end_s > 0.0:
                    return end_s, 'frozen_clip_dir:trajectory'
    return None, None


def resolve_frozen_task_end_reference_s(
    config: Mapping[str, Any] | None = None,
    *,
    root: Path | str | None = None,
    inputs: Mapping[str, Any] | None = None,
    scene: Any | None = None,
) -> tuple[float | None, str | None]:
    """Resolve authoritative ``task_end_reference_s`` from frozen Pass-1 inputs and check config conflicts.

    Raises ``ValueError`` if explicit config ``task_end_reference_s`` conflicts with frozen Pass-1
    reference timeline (or if top-level and ``repair`` config values disagree).
    """
    cfg = config if isinstance(config, Mapping) else {}
    repair_cfg = cfg.get('repair') if isinstance(cfg.get('repair'), Mapping) else {}
    root_p = Path(root) if root is not None else None

    cfg_top = _finite_float_or_none(cfg.get('task_end_reference_s'))
    cfg_rep = _finite_float_or_none(repair_cfg.get('task_end_reference_s'))
    if cfg_top is not None and cfg_rep is not None and abs(cfg_top - cfg_rep) > _CONFLICT_TOL_S:
        raise ValueError(
            f'Conflicting task_end_reference_s in config ({cfg_top:.6f}s) vs repair ({cfg_rep:.6f}s)'
        )
    explicit_cfg_end = cfg_top if cfg_top is not None else cfg_rep

    # Merge inputs from DOMAIN.json on disk, config['inputs'], and explicit arg
    eff_inputs: dict[str, Any] = {}
    eff_cfg: dict[str, Any] = dict(cfg)
    if root_p is not None:
        dom_doc = _read_json_safe(root_p / 'DOMAIN.json')
        if isinstance(dom_doc, Mapping):
            dom_in = dom_doc.get('inputs')
            if isinstance(dom_in, Mapping):
                eff_inputs.update(dom_in)
            for k in ('clip_dir', 'clip'):
                if k not in eff_cfg and dom_doc.get(k):
                    eff_cfg[k] = dom_doc.get(k)
            dom_top = _finite_float_or_none(dom_doc.get('task_end_reference_s'))
            dom_rep = _finite_float_or_none(
                (dom_doc.get('repair') or {}).get('task_end_reference_s')
                if isinstance(dom_doc.get('repair'), Mapping)
                else None
            )
            if dom_top is not None and dom_rep is not None and abs(dom_top - dom_rep) > _CONFLICT_TOL_S:
                raise ValueError(
                    f'Conflicting task_end_reference_s in DOMAIN.json ({dom_top:.6f}s) vs repair ({dom_rep:.6f}s)'
                )
            dom_end = dom_top if dom_top is not None else dom_rep
            if dom_end is not None:
                if explicit_cfg_end is not None and abs(explicit_cfg_end - dom_end) > _CONFLICT_TOL_S:
                    raise ValueError(
                        f'Conflicting task_end_reference_s in config ({explicit_cfg_end:.6f}s) '
                        f'vs DOMAIN.json ({dom_end:.6f}s)'
                    )
                if explicit_cfg_end is None:
                    explicit_cfg_end = dom_end
    if isinstance(cfg.get('inputs'), Mapping):
        eff_inputs.update(cfg['inputs'])
    if isinstance(inputs, Mapping):
        eff_inputs.update(inputs)

    frozen_end: float | None = None
    frozen_src: str | None = None

    # Prefer loaded frozen scene timeline (`scene.t`) if present
    scene_t = getattr(scene, 't', None) if scene is not None else None
    if scene_t is not None:
        arr = np.asarray(scene_t, dtype=np.float64).reshape(-1)
        if arr.size > 0 and np.all(np.isfinite(arr)) and float(arr[-1]) > 0.0:
            frozen_end = float(arr[-1])
            frozen_src = 'frozen_scene:t'

    if frozen_end is None:
        frozen_end, frozen_src = _resolve_from_frozen_inputs(eff_inputs, root=root_p, config=eff_cfg)

    if explicit_cfg_end is not None and frozen_end is not None:
        if abs(explicit_cfg_end - frozen_end) > _CONFLICT_TOL_S:
            raise ValueError(
                f'Conflicting task_end_reference_s: explicit config={explicit_cfg_end:.6f}s '
                f'!= frozen Pass-1 reference={frozen_end:.6f}s (source={frozen_src})'
            )
        return frozen_end, frozen_src

    if frozen_end is not None:
        return frozen_end, frozen_src
    if explicit_cfg_end is not None:
        return explicit_cfg_end, 'config:task_end_reference_s'
    return None, None


__all__ = ['REFERENCE_TIME_EPS_S', 'resolve_frozen_task_end_reference_s']
