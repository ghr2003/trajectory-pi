"""System 2 Memory Agent advisor, 7 read-only declarative operators, and ctx.memory facade."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from verifier.provider_auth import is_codex_subscription_provider

from .capture import UNKNOWN
from .eligibility import POOL_NEGATIVE, POOL_POSITIVE, POOL_QUARANTINE, strictest_pool
from .index import IndexQueryConfig, MultiModalIndex
from .store import MotorMemoryStore
from .transforms import mirror_geometry, reindex_hands

MAX_CHAT_HINT_TOKENS = 120

ALLOWED_OPERATORS: tuple[str, ...] = (
    'select_fields',
    'align_contact_patch',
    'reindex_hands',
    'mirror_geometry',
    'align_events',
    'extract_comparison',
    'overlay_curves',
)
_ALLOWED_OPERATOR_SET = frozenset(ALLOWED_OPERATORS)
_UNSAFE_CODE_RE = re.compile(
    r'(?:__import__|eval\s*\(|exec\s*\(|subprocess|os\.system|\bimport\s+|\blambda\s+)',
    re.IGNORECASE,
)


class OperatorValidationError(ValueError):
    """Raised when a declarative Memory Agent plan violates the 7-operator read-only contract."""


def estimate_tokens(text: str) -> int:
    s = str(text or '').strip()
    if not s:
        return 0
    return max(len(s.split()), math.ceil(len(s) / 4))


def clamp_hint_tokens(hint: str, max_tokens: int = MAX_CHAT_HINT_TOKENS) -> str:
    clean = re.sub(r'\s+', ' ', str(hint or '')).strip()
    if not clean:
        return ''
    if estimate_tokens(clean) <= max_tokens:
        return clean
    words = clean.split(' ')
    out = ''
    for w in words:
        cand = f'{out} {w}' if out else w
        if estimate_tokens(cand) > max_tokens:
            break
        out = cand
    while out and estimate_tokens(out) > max_tokens:
        out = out[:-1].rstrip()
    return out


def _contains_unsafe_code(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, float)):
        return False
    if isinstance(val, str):
        return bool(_UNSAFE_CODE_RE.search(val))
    if isinstance(val, Mapping):
        return any(_contains_unsafe_code(k) or _contains_unsafe_code(v) for k, v in val.items())
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return any(_contains_unsafe_code(x) for x in val)
    return False


def validate_operator_plan(operators: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate declarative composition plan strictly against the 7 read-only operators."""
    if not isinstance(operators, Sequence) or isinstance(operators, (str, bytes)):
        raise OperatorValidationError('Operator plan must be a sequence of operator objects')
    cleaned: list[dict[str, Any]] = []
    for idx, step in enumerate(operators):
        if not isinstance(step, Mapping):
            raise OperatorValidationError(f'Operator step[{idx}] must be a mapping')
        op = str(step.get('op') or '').strip()
        if op not in _ALLOWED_OPERATOR_SET:
            raise OperatorValidationError(f'Forbidden or unknown operator {op!r} at step[{idx}]')
        if _contains_unsafe_code(step):
            raise OperatorValidationError(f'Code execution syntax rejected in operator step[{idx}]')
        src_ids = [str(s) for s in (step.get('source_ids') or ()) if str(s).strip()]
        params = dict(step.get('params') or {}) if isinstance(step.get('params'), Mapping) else {}
        cleaned.append({'op': op, 'source_ids': src_ids, 'params': params})
    return cleaned


def _resolve_node_bin(explicit: str | None = None) -> str | None:
    for cand in (explicit, os.environ.get('NODE_BIN'), os.environ.get('TRAJECTORY_NODE_BIN'), shutil.which('node')):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    return None


def render_coupled_dynamics_curve_png(
    out_path: Path,
    *,
    query_bundle: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> Path | None:
    """Render lightweight synchronized dynamics micro-curve PNG using PIL + NumPy (CPU-only)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    w, h = 640, 240
    img = Image.new('RGB', (w, h), (18, 22, 28))
    draw = ImageDraw.Draw(img)

    # Plot up to 3 traces: total_normal_force_n, weakest_opposing_load_share, load_share_alpha
    bundles_to_plot = [('query', query_bundle)] + [
        (str(c.get('bundle_id') or f'cand_{i}'), c.get('bundle') if isinstance(c.get('bundle'), Mapping) else c)
        for i, c in enumerate(candidates[:2])
    ]
    colors = [(95, 200, 255), (120, 230, 140), (255, 165, 90)]

    for b_idx, (label, b) in enumerate(bundles_to_plot):
        col = colors[b_idx % len(colors)]
        hands = b.get('hands') if isinstance(b.get('hands'), Mapping) else {}
        if not hands:
            continue
        first_h = next(iter(hands.values()))
        md = first_h.get('M_dyn') if isinstance(first_h, Mapping) and isinstance(first_h.get('M_dyn'), Mapping) else {}
        fn = md.get('total_normal_force_n')
        if isinstance(fn, (list, tuple)) and len(fn) >= 2:
            arr = np.asarray([float(x) if isinstance(x, (int, float)) else 0.0 for x in fn], dtype=np.float64)
            mx = max(float(np.max(np.abs(arr))), 1.0)
            pts = []
            for i, v in enumerate(arr):
                px = 20 + int((w - 40) * (i / max(1, len(arr) - 1)))
                py = h - 30 - int((h - 60) * min(1.0, max(0.0, v / mx)))
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
        draw.text((20 + b_idx * 190, 8), label[:24], fill=col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format='PNG')
    return out_path


def _extract_bundle_from_hit(hit: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    b = hit.get('bundle') if isinstance(hit.get('bundle'), Mapping) else hit
    rec = hit.get('record') if isinstance(hit.get('record'), Mapping) else {}
    pool = str(hit.get('pool') or rec.get('pool') or POOL_QUARANTINE)
    return copy.deepcopy(dict(b)), pool


def execute_declarative_composition(
    operators: Sequence[Mapping[str, Any]],
    *,
    hits: Sequence[Mapping[str, Any]],
    query_bundle: Mapping[str, Any],
    target_model_digest: str = UNKNOWN,
    target_dt_s: float | None = None,
    kinematic_mirror_map: Mapping[str, Any] | None = None,
    scene_hand_geoms: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Execute validated 7-operator read-only composition with strictest-source permission inheritance."""
    plan = validate_operator_plan(operators)
    by_id: dict[str, tuple[dict[str, Any], str]] = {}
    ordered_ids: list[str] = []
    for h in hits:
        b, pool = _extract_bundle_from_hit(h)
        bid = str(b.get('bundle_id') or '')
        if bid:
            by_id[bid] = (b, pool)
            ordered_ids.append(bid)

    if not by_id:
        raise OperatorValidationError('No eligible hits available for declarative composition')

    working: dict[str, dict[str, Any]] = {bid: copy.deepcopy(b) for bid, (b, _) in by_id.items()}
    contributing_ids: set[str] = set()
    selected_fields: dict[str, Any] = {}
    aligned_patches: list[dict[str, Any]] = []
    aligned_events: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    overlaid_curves: list[dict[str, Any]] = []
    operator_trace: list[dict[str, Any]] = []
    any_mirrored = False
    any_reindexed_locked = False

    def _resolve_targets(src_ids: Sequence[str]) -> list[str]:
        if not src_ids:
            return [ordered_ids[0]]
        resolved: list[str] = []
        for sid in src_ids:
            if sid not in working:
                raise OperatorValidationError(f'Unknown source_id {sid!r} in operator step')
            resolved.append(sid)
        return resolved

    for step in plan:
        op = step['op']
        params = step['params']
        targets = _resolve_targets(step['source_ids'])
        contributing_ids.update(targets)

        if op == 'select_fields':
            fields = list(params.get('fields') or ('M_dyn', 'M_geo', 'M_body', 'M_edge', 'outcome'))
            for tid in targets:
                wb = working[tid]
                proj: dict[str, Any] = {'bundle_id': tid, 'episode_id': wb.get('episode_id')}
                for fk in fields:
                    f_str = str(fk)
                    if f_str in wb:
                        proj[f_str] = copy.deepcopy(wb[f_str])
                    elif isinstance(wb.get('hands'), Mapping):
                        proj.setdefault('hands', {})
                        for hs, hm in wb['hands'].items():
                            if isinstance(hm, Mapping) and f_str in hm:
                                proj['hands'].setdefault(hs, {})[f_str] = copy.deepcopy(hm[f_str])
                selected_fields[tid] = proj

        elif op == 'align_contact_patch':
            target_frame = params.get('target_frame') or 'query_contact_frame'
            for tid in targets:
                wb = working[tid]
                for hs, hm in (wb.get('hands') or {}).items():
                    mg = hm.get('M_geo') if isinstance(hm, Mapping) else None
                    aligned_patches.append({
                        'source_bundle_id': tid,
                        'hand_id': hs,
                        'target_frame': target_frame,
                        'eigenvalues_m2': copy.deepcopy(mg.get('eigenvalues_m2')) if isinstance(mg, Mapping) else UNKNOWN,
                        'shape_ratios': copy.deepcopy(mg.get('shape_ratios')) if isinstance(mg, Mapping) else UNKNOWN,
                        'opposing_thickness_m': mg.get('opposing_thickness_m', UNKNOWN) if isinstance(mg, Mapping) else UNKNOWN,
                    })

        elif op == 'reindex_hands':
            hmap = params.get('hand_mapping') if isinstance(params.get('hand_mapping'), Mapping) else None
            for tid in targets:
                working[tid] = reindex_hands(working[tid], hmap)
                if working[tid].get('transform_provenance', {}).get('controls_locked', False):
                    any_reindexed_locked = True

        elif op == 'mirror_geometry':
            mat = params.get('mirror_matrix') or [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
            for tid in targets:
                working[tid] = mirror_geometry(working[tid], mat, kinematic_mirror_map=kinematic_mirror_map)
                if working[tid].get('transform_provenance', {}).get('controls_locked', True):
                    any_mirrored = True

        elif op == 'align_events':
            anchor = str(params.get('anchor') or 'contact_onset')
            for tid in targets:
                wb = working[tid]
                aligned_events.append({
                    'source_bundle_id': tid,
                    'anchor': anchor,
                    'cut_time_s': wb.get('causal_cut', {}).get('time_s', UNKNOWN),
                    'window_s': copy.deepcopy(wb.get('window_s')),
                })

        elif op == 'extract_comparison':
            cid_a = targets[0]
            cid_b = targets[1] if len(targets) >= 2 else None
            wb_a = working[cid_a]
            out_a = wb_a.get('outcome') if isinstance(wb_a.get('outcome'), Mapping) else {}
            comp_doc: dict[str, Any] = {
                'source_a': cid_a,
                'outcome_a': copy.deepcopy(out_a),
                'comparison_id': wb_a.get('value_payload', {}).get('comparison_id', UNKNOWN),
            }
            if cid_b is not None:
                wb_b = working[cid_b]
                comp_doc['source_b'] = cid_b
                comp_doc['outcome_b'] = copy.deepcopy(wb_b.get('outcome'))
            comparisons.append(comp_doc)

        elif op == 'overlay_curves':
            curve_name = str(params.get('curve') or 'total_normal_force_n')
            series_map: dict[str, Any] = {}
            for tid in targets:
                wb = working[tid]
                for hs, hm in (wb.get('hands') or {}).items():
                    md = hm.get('M_dyn') if isinstance(hm, Mapping) else {}
                    if isinstance(md, Mapping) and curve_name in md:
                        series_map[f'{tid}:{hs}'] = copy.deepcopy(md[curve_name])
            overlaid_curves.append({'curve': curve_name, 'series': series_map})

        operator_trace.append({'op': op, 'source_ids': targets})

    if not contributing_ids:
        contributing_ids.add(ordered_ids[0])

    # Strictest-source permission inheritance!
    contrib_pools = [by_id[sid][1] for sid in sorted(contributing_ids)]
    inherited_pool = strictest_pool(contrib_pools)
    is_counterexample = inherited_pool == POOL_NEGATIVE

    # Control unlocking conditions (strict fail-closed):
    # 1. inherited_pool == 'positive' (never negative, diagnostic, or quarantine!)
    # 2. not locked by unvalidated mirror or unvalidated hand reindex
    # 3. BOTH target and source model_digest & dt_s MUST be known and strictly identical!
    controls_locked = (
        (inherited_pool != POOL_POSITIVE)
        or any_mirrored
        or any_reindexed_locked
        or (target_model_digest == UNKNOWN)
        or (target_dt_s is None)
    )
    unlocked_controls: list[dict[str, Any]] = []
    if not controls_locked:
        for sid in sorted(contributing_ids):
            wb = working[sid]
            vp = wb.get('value_payload') if isinstance(wb.get('value_payload'), Mapping) else {}
            if bool(vp.get('controls_locked', True)):
                controls_locked = True
                break
            cr = vp.get('control_responses')
            if not isinstance(cr, Mapping):
                controls_locked = True
                break
            src_mdig = str(cr.get('model_digest') or UNKNOWN)
            src_dt = cr.get('dt_s', UNKNOWN)
            if src_mdig == UNKNOWN or src_mdig != target_model_digest:
                controls_locked = True
                break
            if not isinstance(src_dt, (int, float)) or isinstance(src_dt, bool) or abs(float(src_dt) - float(target_dt_s)) > 1e-6:
                controls_locked = True
                break
            unlocked_controls.append({
                'source_bundle_id': sid,
                'source_episode_id': wb.get('episode_id'),
                'delta_actuator_target': copy.deepcopy(cr.get('delta_actuator_target')),
                'dt_s': src_dt,
                'model_digest': src_mdig,
            })

    if controls_locked:
        unlocked_controls = []

    # Deterministic current-scene adaptation layer
    contact_priors: list[dict[str, Any]] = []
    coordination_priors: list[dict[str, Any]] = []
    motion_examples: list[dict[str, Any]] = []
    failure_examples: list[dict[str, Any]] = []
    solver_sources: list[dict[str, Any]] = []
    provenance_fields: list[dict[str, Any]] = []

    q_hands = sorted((query_bundle.get('hands') or {}).keys())
    for sid in sorted(contributing_ids):
        wb = working[sid]
        src_pool = by_id[sid][1]
        ep_id = str(wb.get('episode_id') or sid)
        fam_id = str(wb.get('source_video_family_id') or UNKNOWN)
        provenance_fields.append({
            'source_bundle_id': sid,
            'source_episode_id': ep_id,
            'source_pool': src_pool,
            'source_video_family_id': fam_id,
            'is_mirrored': bool((wb.get('transform_provenance') or {}).get('is_mirrored', False)),
        })

        for hs, hm in (wb.get('hands') or {}).items():
            if not isinstance(hm, Mapping):
                continue
            bound_geoms = list((scene_hand_geoms or {}).get(hs) or ())
            md = hm.get('M_dyn') if isinstance(hm.get('M_dyn'), Mapping) else {}
            mb = hm.get('M_body') if isinstance(hm.get('M_body'), Mapping) else {}
            mg = hm.get('M_geo') if isinstance(hm.get('M_geo'), Mapping) else {}
            entry = {
                'source_episode_id': ep_id,
                'source_bundle_id': sid,
                'source_pool': src_pool,
                'hand_id': hs if hs in q_hands or not q_hands else q_hands[0],
                'bound_scene_geoms': bound_geoms,
                'weakest_opposing_load_share': copy.deepcopy(md.get('weakest_opposing_load_share', UNKNOWN)),
                'tangential_rel_velocity_world_m_s': copy.deepcopy(md.get('tangential_rel_velocity_world_m_s', UNKNOWN)),
                'approach_dir_world': copy.deepcopy((mb.get('cross_morphology') or {}).get('approach_dir_world', UNKNOWN)),
                'shape_ratios': copy.deepcopy(mg.get('shape_ratios', UNKNOWN)),
            }
            if src_pool == POOL_NEGATIVE:
                failure_examples.append({**entry, 'warning': 'COUNTEREXAMPLE_DO_NOT_REPLICATE', 'outcome': copy.deepcopy(wb.get('outcome'))})
            elif src_pool == POOL_POSITIVE:
                contact_priors.append(entry)
                motion_examples.append({
                    'source_episode_id': ep_id,
                    'source_bundle_id': sid,
                    'hand_id': entry['hand_id'],
                    'M_future': copy.deepcopy(hm.get('M_future')),
                    'M_dyn_forces': copy.deepcopy(md.get('total_normal_force_n', UNKNOWN)),
                })
            else:
                failure_examples.append({**entry, 'outcome': copy.deepcopy(wb.get('outcome'))})

        edge = wb.get('M_edge')
        if isinstance(edge, Mapping) and edge.get('status') != 'single_hand_only':
            coordination_priors.append({
                'source_episode_id': ep_id,
                'source_bundle_id': sid,
                'source_pool': src_pool,
                'M_edge': copy.deepcopy(edge),
            })

        solver_sources.append({
            'source_episode_id': ep_id,
            'source_bundle_id': sid,
            'source_pool': src_pool,
            'executable': False,
            'non_instructional_summary': f'episode={ep_id},pool={src_pool},window={wb.get("window_s")}',
        })

    return {
        'schema': 'motor_memory.advice_package.v1',
        'inherited_pool': inherited_pool,
        'is_counterexample': is_counterexample,
        'controls_locked': controls_locked,
        'contact_priors': contact_priors,
        'coordination_priors': coordination_priors,
        'motion_examples': motion_examples,
        'control_responses': unlocked_controls if (not controls_locked and unlocked_controls) else None,
        'failure_examples': failure_examples,
        'solver_sources': solver_sources,
        'operator_outputs': {
            'selected_fields': selected_fields,
            'aligned_patches': aligned_patches,
            'aligned_events': aligned_events,
            'comparisons': comparisons,
            'overlaid_curves': overlaid_curves,
        },
        'provenance': {
            'sources': provenance_fields,
            'operator_trace': operator_trace,
        },
    }


@dataclass(frozen=True)
class AdvisoryDecision:
    """Bounded System 2 advisor outcome (never holds solver control authority)."""

    status: str  # 'OFFER' | 'ABSTAIN'
    offer_id: str | None
    chat_hint: str
    reason: str
    inherited_pool: str | None = None
    latency_ms: float = 0.0


class MemoryAdvisor:
    """Isolated-budget System 2 Memory Agent orchestrator (pi/memory-review.mjs + 7-op engine)."""

    def __init__(
        self,
        *,
        store: MotorMemoryStore,
        index: MultiModalIndex | None = None,
        snapshot_id: str | None = None,
        source_video_family_id: str = UNKNOWN,
        max_hint_tokens: int = MAX_CHAT_HINT_TOKENS,
        review_timeout_s: float = 15.0,
        node_bin: str | None = None,
        review_script_path: str | Path | None = None,
        review_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        kinematic_mirror_map: Mapping[str, Any] | None = None,
        artifact_dir: str | Path | None = None,
        provider: str | None = None,
        model: str | None = None,
        thinking: str | None = None,
        auth_path: str | Path | None = None,
        models_path: str | Path | None = None,
        credential_path: str | Path | None = None,
        base_url: str | None = None,
        api: str | None = None,
    ) -> None:
        self._store = store
        self._index = index or MultiModalIndex()
        self._snapshot_id = snapshot_id
        self._source_video_family_id = str(source_video_family_id or UNKNOWN)
        self._max_hint_tokens = min(MAX_CHAT_HINT_TOKENS, max(1, int(max_hint_tokens)))
        self._review_timeout_s = max(0.05, float(review_timeout_s))
        self._node_bin = node_bin
        self._review_script_path = (
            Path(review_script_path).resolve()
            if review_script_path is not None
            else (Path(__file__).resolve().parents[1] / 'pi' / 'memory-review.mjs')
        )
        self._review_fn = review_fn
        self._kinematic_mirror_map = dict(kinematic_mirror_map) if isinstance(kinematic_mirror_map, Mapping) else None
        self._artifact_dir = Path(artifact_dir).resolve() if artifact_dir is not None else (store.run_root / 'repair' / 'motor_memory_cache')
        self._provider = str(provider).strip() if isinstance(provider, str) and provider.strip() else None
        self._model = str(model).strip() if isinstance(model, str) and model.strip() else None
        self._thinking = str(thinking).strip() if isinstance(thinking, str) and thinking.strip() else None
        self._auth_path = str(Path(auth_path).expanduser().resolve()) if auth_path else None
        self._models_path = str(Path(models_path).expanduser().resolve()) if models_path else None
        self._credential_path = str(Path(credential_path).expanduser().resolve()) if credential_path else None
        self._base_url = str(base_url).strip() if isinstance(base_url, str) and base_url.strip() else None
        self._api = str(api).strip() if isinstance(api, str) and api.strip() else None
        self._lock = threading.Lock()
        self._offers: dict[str, dict[str, Any]] = {}
        self._max_offers = 32
        self._max_curve_files = 16
        self._abstain_count = 0

    def _invoke_isolated_review(self, payload: dict[str, Any]) -> dict[str, Any]:
        if callable(self._review_fn):
            return dict(self._review_fn(payload))
        node_exe = _resolve_node_bin(self._node_bin)
        if not node_exe or not self._review_script_path.is_file():
            return {'decision': 'ABSTAIN', 'reason': 'node_or_memory_review_script_unavailable', 'hint': '', 'operators': []}
        proc = subprocess.run(
            [node_exe, str(self._review_script_path)],
            input=json.dumps(payload, ensure_ascii=False, separators=(',', ':')),
            capture_output=True,
            text=True,
            timeout=self._review_timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {'decision': 'ABSTAIN', 'reason': f'memory_review_rc_{proc.returncode}', 'hint': '', 'operators': []}
        return json.loads(proc.stdout.strip())

    def review_and_compose(
        self,
        query_bundle: Mapping[str, Any],
        *,
        snapshot_id: str | None = None,
        query_config: IndexQueryConfig | None = None,
        target_model_digest: str = UNKNOWN,
        target_dt_s: float | None = None,
        scene_hand_geoms: Mapping[str, Sequence[str]] | None = None,
        composite_images: Sequence[str] = (),
        allow_same_family: bool = False,
    ) -> AdvisoryDecision:
        """Retrieve pre-filtered candidates, run isolated System 2 review, and compose read-only offer."""
        t0 = time.perf_counter()
        sid = snapshot_id or self._snapshot_id
        if not sid:
            with self._lock:
                self._abstain_count += 1
            return AdvisoryDecision(status='ABSTAIN', offer_id=None, chat_hint='', reason='no_snapshot_configured')

        q_fam = str(query_bundle.get('source_video_family_id') or self._source_video_family_id or UNKNOWN)
        q_origin_meta = query_bundle.get('family_lineage') or query_bundle.get('origin_metadata')
        pre = self._store.query_snapshot_candidates(
            sid,
            query_source_video_family_id=q_fam,
            query_origin_metadata=q_origin_meta if isinstance(q_origin_meta, Mapping) else None,
            allow_same_family=allow_same_family,
        )
        eligible = pre['records']
        if not eligible:
            with self._lock:
                self._abstain_count += 1
            return AdvisoryDecision(status='ABSTAIN', offer_id=None, chat_hint='', reason='empty_eligible_store')

        norm_stats = (pre.get('manifest') or {}).get('normalization_stats') if isinstance(pre.get('manifest'), Mapping) else None
        idx = MultiModalIndex(norm_stats) if norm_stats else self._index
        search_res = idx.search(query_bundle, eligible, config=query_config)
        hits = search_res['hits']
        if not hits:
            with self._lock:
                self._abstain_count += 1
            return AdvisoryDecision(status='ABSTAIN', offer_id=None, chat_hint='', reason='no_multimodal_hits')

        images: list[str] = [str(p) for p in composite_images if str(p).strip()]
        curve_path = render_coupled_dynamics_curve_png(
            self._artifact_dir / f'curves_{hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:12]}.png',
            query_bundle=query_bundle,
            candidates=hits,
        )
        if curve_path is not None and curve_path.is_file():
            images.append(str(curve_path))
            # Bounded rolling cleanup of cached curve PNGs
            try:
                old_curves = sorted(self._artifact_dir.glob('curves_*.png'), key=lambda p: p.stat().st_mtime)
                for stale_p in old_curves[: max(0, len(old_curves) - self._max_curve_files)]:
                    stale_p.unlink(missing_ok=True)
            except OSError:
                pass

        review_req = {
            'timeout_ms': int(self._review_timeout_s * 1000),
            'max_hint_tokens': self._max_hint_tokens,
            'images': images,
            'query_summary': {
                'window_s': query_bundle.get('window_s'),
                'hands': sorted((query_bundle.get('hands') or {}).keys()),
                'outcome': query_bundle.get('outcome'),
            },
            'candidates': [
                {
                    'bundle_id': h['bundle_id'],
                    'pool': h['pool'],
                    'combined_distance': h['combined_distance'],
                    'per_modality_distances': h['per_modality_distances'],
                    'transform_applied': h['transform_applied'],
                    'physical_facts': {
                        'window_s': h['bundle'].get('window_s'),
                        'outcome': h['bundle'].get('outcome'),
                    },
                }
                for h in hits
            ],
            'non_instructional_notes': [
                f"bundle={h['bundle_id']},pool={h['pool']},dist={h['combined_distance']}"
                for h in hits
            ],
        }
        if self._provider:
            review_req['provider'] = self._provider
        if self._model:
            review_req['model'] = self._model
        if self._thinking:
            review_req['thinking'] = self._thinking
        if self._auth_path:
            review_req['auth_path'] = self._auth_path
        if self._models_path:
            review_req['models_path'] = self._models_path
        if self._credential_path and (not self._provider or is_codex_subscription_provider(self._provider)):
            review_req['credential_path'] = self._credential_path
        if self._base_url:
            review_req['base_url'] = self._base_url
        if self._api:
            review_req['api'] = self._api

        try:
            review_out = self._invoke_isolated_review(review_req)
        except (subprocess.TimeoutExpired, ValueError, OSError, RuntimeError) as exc:
            with self._lock:
                self._abstain_count += 1
            return AdvisoryDecision(
                status='ABSTAIN',
                offer_id=None,
                chat_hint='',
                reason=f'silent_abstain:{type(exc).__name__}',
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        decision = str(review_out.get('decision') or 'ABSTAIN').strip().upper()
        if decision != 'OFFER':
            with self._lock:
                self._abstain_count += 1
            return AdvisoryDecision(
                status='ABSTAIN',
                offer_id=None,
                chat_hint='',
                reason=str(review_out.get('reason') or 'abstained'),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        ops = review_out.get('operators') or [{'op': 'select_fields', 'source_ids': [hits[0]['bundle_id']], 'params': {}}]
        try:
            composed = execute_declarative_composition(
                ops,
                hits=hits,
                query_bundle=query_bundle,
                target_model_digest=target_model_digest,
                target_dt_s=target_dt_s,
                kinematic_mirror_map=self._kinematic_mirror_map,
                scene_hand_geoms=scene_hand_geoms,
            )
        except OperatorValidationError as exc:
            with self._lock:
                self._abstain_count += 1
            return AdvisoryDecision(
                status='ABSTAIN',
                offer_id=None,
                chat_hint='',
                reason=f'operator_validation_failed:{exc}',
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        hint = clamp_hint_tokens(str(review_out.get('hint') or ''), self._max_hint_tokens)
        offer_id = 'offer_' + hashlib.sha256(
            f"{hits[0]['bundle_id']}:{len(self._offers)}:{time.monotonic_ns()}".encode('utf-8')
        ).hexdigest()[:16]
        composed['offer_id'] = offer_id
        composed['snapshot_id'] = sid
        composed['chat_hint'] = hint
        composed['search_hits_meta'] = [
            {
                'bundle_id': h['bundle_id'],
                'raw_recall_rank': h['raw_recall_rank'],
                'combined_distance': h['combined_distance'],
                'per_modality_distances': h['per_modality_distances'],
                'transform_applied': h['transform_applied'],
                'pool': h['pool'],
                'distance_is_not_success_probability': True,
            }
            for h in hits
        ]

        with self._lock:
            self._offers[offer_id] = composed
            while len(self._offers) > self._max_offers:
                oldest_key = next(iter(self._offers))
                self._offers.pop(oldest_key, None)

        return AdvisoryDecision(
            status='OFFER',
            offer_id=offer_id,
            chat_hint=hint,
            reason=str(review_out.get('reason') or 'offer_ready'),
            inherited_pool=composed['inherited_pool'],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def list_offers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    'offer_id': oid,
                    'chat_hint': pkg['chat_hint'],
                    'inherited_pool': pkg['inherited_pool'],
                    'is_counterexample': pkg['is_counterexample'],
                    'controls_locked': pkg['controls_locked'],
                }
                for oid, pkg in self._offers.items()
            ]

    def get_offer(self, offer_id: str) -> dict[str, Any]:
        with self._lock:
            if offer_id not in self._offers:
                raise KeyError(f'Unknown motor_memory offer_id={offer_id!r}')
            return copy.deepcopy(self._offers[offer_id])

    def revoke_stale_offers(self) -> None:
        with self._lock:
            self._offers.clear()

    @property
    def abstain_count(self) -> int:
        with self._lock:
            return self._abstain_count


class MemoryWorkbenchFacade:
    """Typed read-only ``ctx.memory`` surface exposed only when ``mode != 'off'``."""

    def __init__(
        self,
        *,
        mode: str,
        advisor: MemoryAdvisor,
        context: Any = None,
        prefetch_worker: Any = None,
    ) -> None:
        self.mode = str(mode)
        self._advisor = advisor
        self._ctx = context
        self._prefetch_worker = prefetch_worker

    def available(self) -> list[dict[str, Any]]:
        """List currently prepared read-only offers (zero solver control mutation)."""
        return self._advisor.list_offers()

    def get(self, offer_id: str) -> dict[str, Any]:
        """Materialize typed read-only advice package with full source provenance."""
        return self._advisor.get_offer(offer_id)

    def consult(
        self,
        query_bundle: Mapping[str, Any] | None = None,
        *,
        snapshot_id: str | None = None,
        allow_same_family: bool = False,
    ) -> AdvisoryDecision:
        """Explicit solver pull request; silently returns ABSTAIN on empty store/timeout/error."""
        qb = dict(query_bundle) if isinstance(query_bundle, Mapping) else {
            'schema': 'motor_memory.micro_bundle.v1',
            'source_video_family_id': self._advisor._source_video_family_id,
            'window_s': list(getattr(self._ctx, '_window_s', (0.0, 1.0))),
            'hands': {},
        }
        return self._advisor.review_and_compose(
            qb,
            snapshot_id=snapshot_id,
            allow_same_family=allow_same_family,
        )

    @property
    def abstain_count(self) -> int:
        return self._advisor.abstain_count


__all__ = [
    'ALLOWED_OPERATORS',
    'AdvisoryDecision',
    'MAX_CHAT_HINT_TOKENS',
    'MemoryAdvisor',
    'MemoryWorkbenchFacade',
    'OperatorValidationError',
    'clamp_hint_tokens',
    'estimate_tokens',
    'execute_declarative_composition',
    'render_coupled_dynamics_curve_png',
    'validate_operator_plan',
]
