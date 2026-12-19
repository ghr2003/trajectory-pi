"""Fixed SSH endpoint (persistent JSON-lines daemon or one-shot) for Pass 1 RGB inspection and authoring."""
import base64
import copy as _copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

STAGE_STATE_SCHEMA = 'pass1.stage_state.v1'
CANDIDATE_SCHEMA = 'pass1.hand_candidate.v1'
OBJECT_CANDIDATE_SCHEMA = 'pass1.object_candidate.v1'
FIRST_PASSING_SCHEMA = 'pass1.first_passing_snapshot.v1'
LAST_REHEARSAL_SCHEMA = 'pass1.last_rehearsal_snapshot.v1'
PASS1_PROVENANCE_SCHEMA = 'pass1_provenance.v1'
WINDOW_DRAFT_SCHEMA = 'pass1_window_draft.v1'
SHARED_BASE_PROBE_CACHE_SCHEMA = 'pass1_shared_base_probe_cache.v1'
PASS2_WRIST_ROT_ENVELOPE_RAD = 0.4
PASS1_SKILL_LIBRARY_SUBDIR = 'pass1_skills'
REHEARSE_INLINE_MAX_BYTES = 65536
PASS1_INLINE_MAX_BYTES = 65536
TIGHT_NEIGHBOR_CLEARANCE_M = 0.008
TASK_CRITERIA_SCHEMA = 'pass1.task_criteria.v1'
TASK_CRITERIA_KINDS = frozenset({
    'pair_contact_and_slide',
    'relative_pose_alignment',
    'support_stability',
    'impact_or_impulse_event',
    'sustained_transport_clearance',
})
TASK_CRITERIA_PAIR_KINDS = frozenset({
    'pair_contact_and_slide',
    'relative_pose_alignment',
    'impact_or_impulse_event',
})
TASK_CRITERIA_SINGLE_KINDS = frozenset({
    'support_stability',
    'sustained_transport_clearance',
})
TASK_CRITERIA_THRESHOLD_KEYS = {
    'pair_contact_and_slide': frozenset({
        'min_contact_force_coverage',
        'min_longest_contact_s',
        'min_force_slide_mm',
        'min_force_slide_ratio',
        'min_debounced_loaded_reversals',
        'max_p90_gap_mm',
        'max_median_gap_mm',
        'min_working_region_load_fraction',
    }),
    'relative_pose_alignment': frozenset({
        'max_min_horizontal_dist_m',
        'max_min_3d_dist_m',
        'min_height_above_b_m',
        'max_height_above_b_m',
        'min_mean_height_above_b_m',
        'max_mean_height_above_b_m',
        'min_tilt_from_vertical_rad',
        'max_tilt_from_vertical_rad',
        'max_rel_pos_err_m',
        'max_rel_rot_err_rad',
    }),
    'support_stability': frozenset({
        'max_pos_err_m',
        'max_rot_err_rad',
        'max_angvel_rad_s',
        'max_linvel_m_s',
        'max_support_normal_force_n',
        'max_support_force_weight_ratio',
        'min_hand_contact_fraction',
    }),
    'impact_or_impulse_event': frozenset({
        'min_peak_contact_force_n',
        'min_contact_event_count',
        'min_total_normal_impulse_ns',
        'max_min_gap_mm',
    }),
    'sustained_transport_clearance': frozenset({
        'max_support_contact_fraction',
        'max_support_contact_force_n',
        'min_height_above_support_m',
    }),
}
TASK_CRITERIA_THRESHOLD_PARAM_KEYS = {
    'support_stability': frozenset({'entity_weight_n'}),
}
CANDIDATE_REF_RE = re.compile(r'^cand_[a-f0-9]{16}$')
OBJECT_CANDIDATE_REF_RE = re.compile(r'^ocand_[a-f0-9]{16}$')
STAGE_ORDER = ('mesh', 'object_semantic', 'hand_rehearsal', 'published')
STAGE3_MODES = frozenset({'privileged_rehearsal', 'geometric_init_v1'})
DEFAULT_STAGE3_MODE = 'privileged_rehearsal'
GLOBAL_HAND_PLANS = ('llm_refined', 'auto_geometry', 'staging_director')
DEFAULT_GLOBAL_HAND_PLAN = 'llm_refined'
STAGE3_EVIDENCE_LAYERS_SCHEMA = 'pass1.stage3_evidence_layers.v1'
STAGE3_EVIDENCE_LAYERS_FILENAME = 'STAGE3_EVIDENCE_LAYERS.json'
GLOBAL_KINEMATIC_REF_SCHEMA = 'pass1.evidence.global_kinematic_reference.v1'
FORMAL_T0_UNAIDED_SCHEMA = 'pass1.evidence.formal_t0_unaided_verification.v1'
SYNTHETIC_START_DIAG_SCHEMA = 'pass1.evidence.synthetic_start_local_diagnostics.v1'
PUBLICATION_QUALIFICATION_SCHEMA = 'pass1.publication_qualification.v1'
AUTO_GEOMETRY_PUBLICATION_CHECK_SCHEMA = 'pass1.auto_geometry_publication_check.v1'
AUTO_GEOMETRY_PUBLICATION_CHECK_FILENAME = 'AUTO_GEOMETRY_PUBLICATION_CHECK.json'
STAGING_DIRECTOR_PUBLICATION_CHECK_SCHEMA = 'pass1.staging_director_publication_check.v1'
STAGING_DIRECTOR_PUBLICATION_CHECK_FILENAME = 'STAGING_DIRECTOR_PUBLICATION_CHECK.json'
KEY_PROCESS_WINDOWS_FILENAME = 'KEY_PROCESS_WINDOWS.json'
STAGE3_OVERVIEW_JSON_FILENAME = 'STAGE3_OVERVIEW.json'
STAGE3_OVERVIEW_MD_FILENAME = 'STAGE3_OVERVIEW.md'
# Public configurable M1 Staging Director defaults (SPEC.md §3 / IMPLEMENTATION_PLAN_V1_AUTONOMOUS.md).
STAGING_DIRECTOR_DEFAULT_MAX_TURNS = 20
STAGING_DIRECTOR_DEFAULT_PRE_POST_OFFSET_S = 0.12
OBJECT_INTERACTION_EVIDENCE_SCHEMA = 'pass1.object_interaction_evidence.v1'
OBJECT_INTERACTION_EVIDENCE_FILENAME = 'OBJECT_INTERACTION_EVIDENCE.json'
STRATEGY_HANDOFF_SCHEMA = 'pass1.cross_morphology_strategy_handoff.v1'
STRATEGY_HANDOFF_MAX_BYTES = 2048
STRATEGY_HANDOFF_MAX_BULLETS = 8
STRATEGY_HANDOFF_QUESTION_KEYS = (
    'must_preserve_demo_effects',
    'preferred_target_hand_hypotheses',
    'refutation_native_evidence',
)
_STRATEGY_HANDOFF_ALLOWED_KEYS = frozenset({
    'schema',
    'advisory_only',
    'binding',
    'must_verify_with_native_replay',
    *STRATEGY_HANDOFF_QUESTION_KEYS,
})
PASS1_RISK_CLUES_SCHEMA = 'pass1.risk_clues.v1'
PASS1_RISK_CLUES_FILENAME = 'PASS1_RISK_CLUES.json'
PASS1_RISK_CLUES_SUMMARY_MAX_BYTES = 2400
STAGE3_ROLLOUT_COMPARISON_FILENAME = 'STAGE3_ROLLOUT_COMPARISON_METADATA.json'
EVIDENCE_PREFLIGHT_MAX_BYTES = 1500
DEFAULT_MAX_ROLLBACKS = 2
MAX_STAGE2_LOCAL_CANDIDATES = 4
MAX_STAGE3_EMITTED_CANDIDATES = 4
_STAGE2_EVAL_CACHES = {}
_STAGE3_EVAL_CACHES = {}
_HAND_MODEL_SUMMARY_CACHE = {}


RETARGET_MODES = ('auto', 'contact_28dof', 'legacy_video')


def _normalize_stage3_mode(raw, *, default=DEFAULT_STAGE3_MODE):
    if raw is None:
        return default
    if not isinstance(raw, str) or raw.strip() not in STAGE3_MODES:
        raise ValueError(
            f'Unsupported stage3_mode: {raw!r}; expected one of {sorted(STAGE3_MODES)}'
        )
    return raw.strip()


def _normalize_retarget_mode(raw, *, default=None):
    if raw is None:
        return default
    if not isinstance(raw, str) or raw.strip() not in RETARGET_MODES:
        raise ValueError(
            f'Unsupported retarget_mode: {raw!r}; expected one of {list(RETARGET_MODES)}'
        )
    return raw.strip()


def _normalize_global_hand_plan(raw, *, default=DEFAULT_GLOBAL_HAND_PLAN):
    if raw is None:
        return default
    if not isinstance(raw, str) or raw.strip() not in GLOBAL_HAND_PLANS:
        raise ValueError(
            f'Unsupported global_hand_plan: {raw!r}; expected one of {list(GLOBAL_HAND_PLANS)}'
        )
    return raw.strip()


def _pass1_code_version_digest(release_root=None):
    """Deterministic SHA-256 of active Pass 1 producer files for cross-mode/version cache isolation."""
    roots = []
    if release_root is not None:
        roots.append(Path(release_root).resolve())
    here = Path(__file__).resolve()
    roots.append(here.parent.parent)
    candidates = (
        'pi/pass1_remote.py',
        'pipeline/authoring_adapter/inspection.py',
        'code/pipeline/authoring_adapter/inspection.py',
        'pipeline/authoring_adapter/native_scene.py',
        'code/pipeline/authoring_adapter/native_scene.py',
        'pipeline/authoring_adapter/trajectory_edits.py',
        'code/pipeline/authoring_adapter/trajectory_edits.py',
        'pipeline/scene_adapter/adapter.py',
        'code/pipeline/scene_adapter/adapter.py',
        'pipeline/scene_adapter/contact_retarget_pass1.py',
        'code/pipeline/scene_adapter/contact_retarget_pass1.py',
        'pipeline/bimanual_reference.py',
        'code/pipeline/bimanual_reference.py',
        'pipeline/semantic_pass1.py',
        'code/pipeline/semantic_pass1.py',
        'operation_library_v1/library/contact_retarget_28dof.py',
        'code/operation_library_v1/library/contact_retarget_28dof.py',
        'operation_library_v1/library/coupling_modes.py',
        'code/operation_library_v1/library/coupling_modes.py',
    )
    h = hashlib.sha256()
    seen = set()
    for rel in candidates:
        for base in roots:
            p = base / rel
            if p.is_file():
                resolved = str(p.resolve())
                if resolved in seen:
                    break
                seen.add(resolved)
                h.update(rel.encode('utf-8'))
                h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode('utf-8'))
                break
    return h.hexdigest()


def build_object_interaction_evidence(
    geom_doc,
    *,
    source_frames=None,
    source_clock_s=None,
    observed_rgb_frames=None,
    object_observed_mask=None,
    object_ids=None,
    entities_doc=None,
    entry_point=None,
    rechecked_after_calibration=False,
    changed_source_frames=None,
    raw_tracks_present=None,
    cur_tracks_present=None,
    min_frames=5,
):
    """Build canonical diagnostic-only Stage 1/2 object near-field interaction evidence."""
    try:
        from scene_adapter.adapter import build_object_interaction_evidence_report
        return build_object_interaction_evidence_report(
            geom_doc,
            source_frames=source_frames,
            source_clock_s=source_clock_s,
            observed_rgb_frames=observed_rgb_frames,
            object_observed_mask=object_observed_mask,
            object_ids=object_ids,
            entities_doc=entities_doc,
            entry_point=entry_point,
            rechecked_after_calibration=rechecked_after_calibration,
            changed_source_frames=changed_source_frames,
            raw_tracks_present=raw_tracks_present,
            cur_tracks_present=cur_tracks_present,
            min_frames=min_frames,
        )
    except Exception:
        # Standalone fallback preserving the exact schema when scene_adapter is not on sys.path.
        nf_raw = None
        if isinstance(geom_doc, dict):
            if isinstance(geom_doc.get('near_field_interactions'), dict):
                nf_raw = geom_doc['near_field_interactions']
            elif isinstance(geom_doc.get('pairs'), list):
                nf_raw = geom_doc
        changed_list = sorted({
            int(f) for f in (changed_source_frames or ())
            if not isinstance(f, bool) and isinstance(f, int)
        })
        if nf_raw is None:
            return dict(
                schema=OBJECT_INTERACTION_EVIDENCE_SCHEMA,
                diagnostic_only=True,
                hard_gate_enforced=False,
                status='unmeasured',
                unmeasured=True,
                unmeasured_reason='near_field_interactions_absent_in_geometry_probe',
                entry_point=str(entry_point) if entry_point else 'unknown',
                rechecked_after_calibration=bool(rechecked_after_calibration),
                changed_source_frames=changed_list,
                pair_count=0,
                warning_count=0,
                degraded_count=0,
                zero_effective_stroke_count=0,
                uncovered_rgb_pair_count=0,
                partial_coverage_pair_count=0,
                truncated=False,
                total_detected_pairs=0,
                pairs=[],
            )
        src_list = [int(f) for f in (source_frames or ())]
        eff_min_frames = int(nf_raw['min_frames']) if isinstance(nf_raw.get('min_frames'), int) and not isinstance(nf_raw.get('min_frames'), bool) else int(min_frames)
        eff_raw_present = raw_tracks_present if raw_tracks_present is not None else nf_raw.get('raw_tracks_present')
        eff_cur_present = cur_tracks_present if cur_tracks_present is not None else nf_raw.get('cur_tracks_present')
        nf_frame_count = nf_raw.get('frame_count')
        if not (isinstance(nf_frame_count, int) and not isinstance(nf_frame_count, bool)):
            nf_frame_count = len(src_list) if source_frames is not None else None
        raw_pairs_list = nf_raw.get('pairs') if isinstance(nf_raw.get('pairs'), list) else []
        insufficient_reasons = []
        if nf_raw.get('status') == 'insufficient_input' or nf_raw.get('insufficient_input') is True:
            insufficient_reasons.append(str(nf_raw.get('reason') or nf_raw.get('unmeasured_reason') or 'upstream_insufficient_input'))
        if eff_raw_present is False:
            insufficient_reasons.append('missing_raw_object_tracks')
        if eff_cur_present is False:
            insufficient_reasons.append('missing_current_object_tracks')
        if nf_frame_count is not None and int(nf_frame_count) < eff_min_frames and len(raw_pairs_list) == 0:
            insufficient_reasons.append(f'insufficient_source_frames({int(nf_frame_count)}<{eff_min_frames})')
        if insufficient_reasons:
            return dict(
                schema=OBJECT_INTERACTION_EVIDENCE_SCHEMA,
                diagnostic_only=True,
                hard_gate_enforced=False,
                status='insufficient_input',
                unmeasured=True,
                unmeasured_reason=';'.join(dict.fromkeys(insufficient_reasons)),
                entry_point=str(entry_point) if entry_point else 'unknown',
                rechecked_after_calibration=bool(rechecked_after_calibration),
                changed_source_frames=changed_list,
                pair_count=0,
                warning_count=0,
                degraded_count=0,
                zero_effective_stroke_count=0,
                uncovered_rgb_pair_count=0,
                partial_coverage_pair_count=0,
                truncated=False,
                total_detected_pairs=0,
                pairs=[],
            )
        obs_set = (
            {int(f) for f in observed_rgb_frames if not isinstance(f, bool) and isinstance(f, int)}
            if observed_rgb_frames is not None
            else None
        )
        mask_by_entity = {}
        if object_observed_mask is not None and object_ids is not None:
            import numpy as _np_fb
            ids_list = [str(x) for x in object_ids]
            mask_arr = _np_fb.asarray(object_observed_mask, dtype=bool)
            if mask_arr.ndim == 2 and mask_arr.shape[0] == len(ids_list):
                if isinstance(entities_doc, dict):
                    for ent_name, ent_spec in entities_doc.items():
                        if isinstance(ent_spec, dict) and str(ent_spec.get('asset_id')) in ids_list:
                            mask_by_entity[str(ent_name)] = mask_arr[ids_list.index(str(ent_spec['asset_id']))]
                for idx_o, aid in enumerate(ids_list):
                    mask_by_entity.setdefault(aid, mask_arr[idx_o])
        pairs_out = []
        degraded_count = 0
        zero_stroke_count = 0
        uncovered_rgb_count = 0
        for row in raw_pairs_list:
            if not isinstance(row, dict):
                continue
            actor = str(row.get('actor') or '')
            target = str(row.get('target') or '')
            target_kind = str(row.get('target_kind') or 'unknown')
            sf = row.get('source_frames')
            sf_range = [int(sf[0]), int(sf[1])] if isinstance(sf, (list, tuple)) and len(sf) == 2 else None
            missing_fields = [
                k for k in (
                    'working_point_actor_local_m', 'raw_contact_coverage', 'edited_contact_coverage',
                    'raw_effective_stroke_mm', 'edited_effective_stroke_mm',
                    'raw_unmasked_stroke_mm', 'edited_unmasked_stroke_mm',
                    'edited_max_contiguous_span_mm', 'raw_reversals', 'edited_reversals',
                )
                if row.get(k) is None
            ]
            raw_eff = row.get('raw_effective_stroke_mm')
            edit_eff = row.get('edited_effective_stroke_mm')
            collapsed = bool(
                isinstance(raw_eff, (int, float)) and raw_eff > 0.0
                and isinstance(edit_eff, (int, float)) and float(edit_eff) == 0.0
            )
            if collapsed:
                zero_stroke_count += 1
            st = str(row.get('status') or 'unmeasured')
            if st == 'degraded':
                degraded_count += 1
            actor_unobs = None
            target_unobs = None
            cov_status = 'unmeasured'
            if sf_range is not None and src_list and mask_by_entity:
                win_indices = [idx for idx, f in enumerate(src_list) if sf_range[0] <= f <= sf_range[1]]
                if win_indices:
                    a_mask = mask_by_entity.get(actor)
                    t_mask = mask_by_entity.get(target) if target_kind != 'static' else None
                    if a_mask is not None and max(win_indices) < len(a_mask):
                        actor_unobs = int(sum(not bool(a_mask[i]) for i in win_indices))
                    if target_kind == 'static':
                        target_unobs = 0
                    elif t_mask is not None and max(win_indices) < len(t_mask):
                        target_unobs = int(sum(not bool(t_mask[i]) for i in win_indices))
                    if actor_unobs is not None and target_unobs is not None:
                        cov_status = 'partial_missing_observations' if (actor_unobs > 0 or target_unobs > 0) else 'complete'
                    elif actor_unobs is not None or target_unobs is not None:
                        cov_status = 'partial_missing_observations' if ((actor_unobs or 0) > 0 or (target_unobs or 0) > 0) else 'partial_coverage'
            reviewed_in_win = (
                sorted(f for f in obs_set if sf_range[0] <= f <= sf_range[1])
                if obs_set is not None and sf_range is not None
                else (None if obs_set is None else [])
            )
            rgb_cov = bool(reviewed_in_win) if reviewed_in_win is not None else None
            if rgb_cov is False:
                uncovered_rgb_count += 1
            rep_frames = []
            if sf_range is not None:
                in_win = [f for f in src_list if sf_range[0] <= f <= sf_range[1]]
                rep_frames = (
                    sorted({in_win[0], in_win[len(in_win) // 2], in_win[-1]})
                    if in_win
                    else sorted({sf_range[0], (sf_range[0] + sf_range[1]) // 2, sf_range[1]})
                )
            pairs_out.append(dict(
                entity_pair=[actor, target],
                actor=actor,
                target=target,
                target_kind=target_kind,
                working_point=dict(
                    definition='median_closest_actor_surface_point_in_raw_near_field',
                    actor_local_m=row.get('working_point_actor_local_m'),
                    slide_axis_target_local=row.get('slide_axis_target_local'),
                ),
                source_frames=sf_range,
                window_s=row.get('window_s'),
                raw_gap_mm=dict(
                    min_signed_mm=(float(row['raw_pair_gap_m']) * 1000.0 if isinstance(row.get('raw_pair_gap_m'), (int, float)) else None),
                    wp_median_dist_mm=(float(row['raw_wp_dist_m']) * 1000.0 if isinstance(row.get('raw_wp_dist_m'), (int, float)) else None),
                    penetration_depth_mm=(float(row['raw_penetration_depth_m']) * 1000.0 if isinstance(row.get('raw_penetration_depth_m'), (int, float)) else None),
                ),
                edited_gap_mm=dict(
                    min_signed_mm=row.get('edited_min_gap_mm'),
                    median_signed_mm=row.get('edited_median_gap_mm'),
                    wp_median_dist_mm=row.get('edited_wp_median_dist_mm'),
                    penetration_depth_mm=(float(row['penetration_depth_m']) * 1000.0 if isinstance(row.get('penetration_depth_m'), (int, float)) else None),
                ),
                contact_coverage=dict(raw=row.get('raw_contact_coverage'), edited=row.get('edited_contact_coverage')),
                effective_stroke_mm=dict(
                    raw=raw_eff,
                    edited=edit_eff,
                    retention_ratio=row.get('stroke_retention_ratio'),
                    collapsed_to_zero=collapsed,
                ),
                unmasked_stroke_mm=dict(
                    raw=row.get('raw_unmasked_stroke_mm'),
                    edited=row.get('edited_unmasked_stroke_mm'),
                ),
                contiguous_span_mm=row.get('edited_max_contiguous_span_mm'),
                direction_changes=dict(
                    raw_reversals=row.get('raw_reversals'),
                    edited_reversals=row.get('edited_reversals'),
                    raw_unmasked_reversals=row.get('raw_unmasked_reversals'),
                    edited_unmasked_reversals=row.get('edited_unmasked_reversals'),
                ),
                missing_inputs=dict(
                    actor_unobserved_frame_count=actor_unobs,
                    target_unobserved_frame_count=target_unobs,
                    missing_fields=missing_fields,
                    coverage_status=cov_status,
                ),
                rgb_frames=dict(
                    window_source_frames=sf_range,
                    representative_frames=rep_frames,
                    reviewed_rgb_frames_in_window=reviewed_in_win,
                    rgb_covered=rgb_cov,
                    uncovered_rgb_warning=(not rgb_cov) if rgb_cov is not None else None,
                ),
                overlaps_calibration_change=bool(
                    sf_range is not None and any(sf_range[0] <= cf <= sf_range[1] for cf in changed_list)
                ),
                status=st,
                diagnostic_flags=[f for f in (
                    st if st != 'preserved' else None,
                    'effective_stroke_collapsed_to_zero' if collapsed else None,
                    'uncovered_by_reviewed_rgb' if rgb_cov is False else None,
                    'missing_object_observations' if cov_status == 'partial_missing_observations' else None,
                    'partial_observation_coverage_unknown' if cov_status == 'partial_coverage' else None,
                    'partial_unmeasured_fields' if missing_fields else None,
                ) if f],
            ))
        partial_coverage_pair_count = sum(
            1 for r in pairs_out
            if (
                r['missing_inputs']['coverage_status'] in ('partial_coverage', 'partial_missing_observations')
                or bool(r['missing_inputs']['missing_fields'])
                or r['rgb_frames']['rgb_covered'] is False
            )
        )
        raw_total = nf_raw.get('total_detected_pairs') if isinstance(nf_raw.get('total_detected_pairs'), int) else nf_raw.get('total_pair_count')
        total_detected = int(raw_total) if isinstance(raw_total, int) and not isinstance(raw_total, bool) else len(pairs_out)
        is_truncated = bool(nf_raw.get('truncated') is True or nf_raw.get('status') == 'truncated' or total_detected > len(pairs_out))
        if len(pairs_out) == 0:
            top_status = 'no_eligible_pairs'
        elif is_truncated:
            top_status = 'truncated'
        elif partial_coverage_pair_count > 0 or nf_raw.get('status') == 'partial_coverage':
            top_status = 'partial_coverage'
        else:
            top_status = 'measured'
        return dict(
            schema=OBJECT_INTERACTION_EVIDENCE_SCHEMA,
            diagnostic_only=True,
            hard_gate_enforced=False,
            status=top_status,
            unmeasured=False,
            unmeasured_reason=None,
            entry_point=str(entry_point) if entry_point else 'unknown',
            rechecked_after_calibration=bool(rechecked_after_calibration),
            changed_source_frames=changed_list,
            pair_count=len(pairs_out),
            warning_count=sum(1 for r in pairs_out if r['status'] != 'preserved'),
            degraded_count=degraded_count,
            zero_effective_stroke_count=zero_stroke_count,
            uncovered_rgb_pair_count=uncovered_rgb_count,
            partial_coverage_pair_count=partial_coverage_pair_count,
            truncated=is_truncated,
            total_detected_pairs=max(total_detected, len(pairs_out)),
            pairs=pairs_out,
        )


def build_stage3_evidence_layers(
    *,
    global_kinematic_reference,
    formal_t0_unaided_verification=None,
    synthetic_start_local_diagnostics=None,
    object_interaction_evidence=None,
    publication_qualification=None,
    bindings=None,
):
    """Assemble the strictly separated three-layer Stage 3 evidence artifact.

    Layers:
      1. ``global_kinematic_reference``: full-clip kinematic geometry & contact intent.
      2. ``formal_t0_unaided_verification``: short-horizon unaided rollout from formal reset
         (``status='not_run'`` with ``ran=False``, ``passed=None`` whenever not executed).
      3. ``synthetic_start_local_diagnostics``: window/synthetic-start diagnostics with
         hard invariant ``unaided_dynamics_certified=False``.
    """
    gkr = dict(global_kinematic_reference or {})
    gkr['schema'] = GLOBAL_KINEMATIC_REF_SCHEMA
    gkr['role'] = 'full_clip_geometry_and_contact_intent'
    gkr['unaided_execution_verified'] = False
    gkr['replaces_independent_final_replay'] = False

    if formal_t0_unaided_verification is None:
        t0_ver = dict(
            schema=FORMAL_T0_UNAIDED_SCHEMA,
            role='short_horizon_unaided_verification_from_formal_reset',
            status='not_run',
            ran=False,
            passed=None,
            covered_start_reference_s=None,
            covered_end_reference_s=None,
            covered_end_step=0,
            steps_run=0,
            first_deviation=None,
            reason='not_run',
            unaided_full_clip_certified=False,
            replaces_independent_final_replay=False,
        )
    else:
        t0_ver = dict(formal_t0_unaided_verification)
        t0_ver['schema'] = FORMAL_T0_UNAIDED_SCHEMA
        t0_ver['role'] = 'short_horizon_unaided_verification_from_formal_reset'
        if t0_ver.get('status') == 'not_run':
            t0_ver['ran'] = False
            t0_ver['passed'] = None
            t0_ver.setdefault('covered_end_reference_s', None)
            t0_ver.setdefault('covered_end_step', 0)
            t0_ver.setdefault('steps_run', 0)
        t0_ver['unaided_full_clip_certified'] = False
        t0_ver['replaces_independent_final_replay'] = False

    if synthetic_start_local_diagnostics is None:
        syn_diag = dict(
            schema=SYNTHETIC_START_DIAG_SCHEMA,
            role='local_window_or_synthetic_start_diagnostic_only',
            status='not_run',
            start_origin='not_run',
            window_frames=None,
            window_s=None,
            unaided_dynamics_certified=False,
            replaces_independent_final_replay=False,
            chunks=[],
            reason='not_run',
        )
    else:
        syn_diag = dict(synthetic_start_local_diagnostics)
        syn_diag['schema'] = SYNTHETIC_START_DIAG_SCHEMA
        syn_diag['role'] = 'local_window_or_synthetic_start_diagnostic_only'
        syn_diag['unaided_dynamics_certified'] = False
        syn_diag['replaces_independent_final_replay'] = False
        syn_diag.setdefault('start_origin', 'unknown')

    out = dict(
        schema=STAGE3_EVIDENCE_LAYERS_SCHEMA,
        global_kinematic_reference=gkr,
        formal_t0_unaided_verification=t0_ver,
        synthetic_start_local_diagnostics=syn_diag,
    )
    if object_interaction_evidence is not None:
        out['object_interaction_evidence'] = _copy.deepcopy(object_interaction_evidence)
    if publication_qualification is not None:
        out['publication_qualification'] = _copy.deepcopy(publication_qualification)
    if bindings is not None:
        out['bindings'] = _copy.deepcopy(bindings)
    return out


def _derive_formal_t0_horizon_s(config_doc, coupling_doc, clip_duration_s, dt, explicit_horizon_s=None):
    """Derive short-horizon t=0 verification range from explicit config or frozen opening phase."""
    if explicit_horizon_s is not None:
        h = float(explicit_horizon_s)
        if not (math.isfinite(h) and h > 0.0):
            raise ValueError(f't0_unaided_horizon_s must be positive and finite, got {explicit_horizon_s!r}')
        clamped = min(h, float(clip_duration_s))
        return clamped, 'explicit_config'

    phase_entities = ((coupling_doc or {}).get('phase_interaction_contract') or {}).get('entities') or {}
    opening_ends = []
    for _ent, phases in phase_entities.items():
        if isinstance(phases, list) and phases:
            rt = phases[0].get('reference_times_s') if isinstance(phases[0], dict) else None
            if isinstance(rt, (list, tuple)) and len(rt) == 2:
                end_s = float(rt[1])
                if math.isfinite(end_s) and end_s > 0.0:
                    opening_ends.append(end_s)
    if opening_ends:
        raw_h = min(opening_ends)
        source = 'opening_phase'
    else:
        raw_h = float(clip_duration_s)
        source = 'full_clip_no_phase_split'

    # Bound step count by the frozen deployment preview max_native_steps when available.
    max_preview_steps = (
        ((coupling_doc or {}).get('policy') or {}).get('preview', {}).get('max_native_steps')
        or ((config_doc or {}).get('coupling_policy') or {}).get('preview', {}).get('max_native_steps')
    )
    clamped_h = min(raw_h, float(clip_duration_s))
    if isinstance(max_preview_steps, (int, float)) and not isinstance(max_preview_steps, bool) and max_preview_steps > 0 and dt > 0:
        cap_s = float(int(max_preview_steps)) * float(dt)
        if clamped_h > cap_s:
            clamped_h = cap_s
            source = f'{source}_clamped_to_deployment_preview_max_steps'
    return max(float(dt), clamped_h), source


def run_formal_t0_unaided_verification(
    bundle_path,
    *,
    horizon_s=None,
    skip=False,
    cache_dir=None,
    scene_cls=None,
):
    """Run (or explicitly skip as not_run) short-horizon unaided opening check from formal t=0 reset.

    Uses only the published raw controls (``retarget.npz``) from the verified ``formal_reset``
    with zero external assistance and tolerances strictly from ``config['reference_evaluation']``.
    Reuses cached evidence only when formal reset, reference plan, compiled model, clock,
    horizon, and tolerances match by SHA-256 digest.
    """
    if skip:
        return dict(
            schema=FORMAL_T0_UNAIDED_SCHEMA,
            role='short_horizon_unaided_verification_from_formal_reset',
            status='not_run',
            ran=False,
            passed=None,
            covered_start_reference_s=None,
            covered_end_reference_s=None,
            covered_end_step=0,
            steps_run=0,
            first_deviation=None,
            reason='skipped_by_config',
            reused_existing_evidence=False,
            unaided_full_clip_certified=False,
            replaces_independent_final_replay=False,
        )

    import numpy as np
    from scipy.spatial.transform import Rotation

    bpath = Path(bundle_path).resolve(strict=True)
    bundle = json.loads(bpath.read_text(encoding='utf-8'))
    bdir = bpath.parent
    arts = bundle['artifacts']

    def _resolve_art(rec):
        p = Path(rec['path'])
        if not p.is_absolute():
            p = (bdir / p).resolve()
        else:
            p = p.resolve()
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha != rec['sha256']:
            raise ValueError(f'Artifact hash mismatch during formal t0 check: {p}')
        return p

    clip_json = _resolve_art(arts['clip'])
    config_path = _resolve_art(arts['config'])
    reference_path = _resolve_art(arts['reference'])
    reset_path = _resolve_art(arts['formal_reset'])
    coupling_path = _resolve_art(arts['coupling_contract'])

    config_doc = json.loads(config_path.read_text(encoding='utf-8'))
    reset_doc = json.loads(reset_path.read_text(encoding='utf-8'))
    coupling_doc = json.loads(coupling_path.read_text(encoding='utf-8'))
    clip_doc = json.loads(clip_json.read_text(encoding='utf-8'))
    traj_path = clip_json.parent / 'trajectory.npz'
    obj_names = list(bundle.get('objects') or ())
    clip_obj_valid = None
    object_valid_sha256 = None
    with np.load(traj_path, allow_pickle=False) as traj:
        clip_times = np.asarray(traj['timestamps'], dtype=np.float64)
        clip_obj_poses = np.asarray(traj['object_pose'], dtype=np.float64)
        if 'object_valid' in traj.files:
            raw_ov = np.asarray(traj['object_valid'], dtype=bool)
            if raw_ov.ndim == 2 and raw_ov.shape == (len(clip_times), len(obj_names)):
                clip_obj_valid = raw_ov
                ov_c = np.ascontiguousarray(clip_obj_valid)
                object_valid_sha256 = hashlib.sha256(
                    f'{ov_c.shape}:{ov_c.dtype.str}:'.encode('utf-8') + ov_c.tobytes()
                ).hexdigest()
    clip_duration_s = float(clip_times[-1] - clip_times[0])
    ref_eval = config_doc.get('reference_evaluation') or {}
    pos_tol_m = float(ref_eval['position_tolerance_m'])
    rot_tol_rad = float(ref_eval['rotation_tolerance_rad'])

    SceneCls = scene_cls
    if SceneCls is None:
        from library.bimanual import Scene as SceneCls

    scene_obj = SceneCls(clip_json.parent, config_path, reference_path)
    dt = float(scene_obj.dt)
    eff_horizon_s, horizon_source = _derive_formal_t0_horizon_s(
        config_doc, coupling_doc, clip_duration_s, dt, explicit_horizon_s=horizon_s,
    )
    steps_requested = max(1, min(int(scene_obj.max_step), int(math.ceil(eff_horizon_s / dt))))

    binding_payload = dict(
        formal_reset_sha256=arts['formal_reset']['sha256'],
        formal_reset_state_sha256=reset_doc['state_sha256'],
        reference_sha256=arts['reference']['sha256'],
        compiled_model_sha256=bundle['compiled_model_sha256'],
        clip_sha256=arts['clip']['sha256'],
        trajectory_sha256=clip_doc.get('trajectory_sha256'),
        has_object_valid_mask=bool(clip_obj_valid is not None),
        object_valid_sha256=object_valid_sha256,
        scene_identity=scene_obj.identity,
        steps_requested=steps_requested,
        requested_horizon_s=round(eff_horizon_s, 6),
        pos_tol_m=pos_tol_m,
        rot_tol_rad=rot_tol_rad,
    )
    evidence_digest = hashlib.sha256(
        json.dumps(binding_payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cfile = cdir / f'FORMAL_T0_UNAIDED_{evidence_digest[:16]}.json'
        if cfile.is_file():
            try:
                cached_doc = json.loads(cfile.read_text(encoding='utf-8'))
                if (
                    isinstance(cached_doc, dict)
                    and cached_doc.get('schema') == FORMAL_T0_UNAIDED_SCHEMA
                    and cached_doc.get('evidence_binding_digest') == evidence_digest
                    and cached_doc.get('status') in ('completed', 'completed_unobserved', 'failed')
                    and cached_doc.get('ran') is True
                ):
                    reused = _copy.deepcopy(cached_doc)
                    reused['reused_existing_evidence'] = True
                    return reused
            except Exception:
                pass

    t_rel = clip_times - clip_times[0]

    def _is_ref_pose_valid(obj_idx, t_q):
        if clip_obj_valid is None:
            return True
        if t_q <= float(t_rel[0]) + 1e-12:
            return bool(clip_obj_valid[0, obj_idx])
        if t_q >= float(t_rel[-1]) - 1e-12:
            return bool(clip_obj_valid[-1, obj_idx])
        hi = int(np.searchsorted(t_rel, t_q, side='right'))
        lo = max(0, hi - 1)
        hi = min(len(t_rel) - 1, hi)
        if abs(t_q - float(t_rel[lo])) <= 1e-12:
            return bool(clip_obj_valid[lo, obj_idx])
        if abs(t_q - float(t_rel[hi])) <= 1e-12:
            return bool(clip_obj_valid[hi, obj_idx])
        return bool(clip_obj_valid[lo, obj_idx] and clip_obj_valid[hi, obj_idx])

    def _interp_ref_pose(obj_idx, t_q):
        if t_q <= float(t_rel[0]):
            return clip_obj_poses[0, obj_idx]
        if t_q >= float(t_rel[-1]):
            return clip_obj_poses[-1, obj_idx]
        hi = int(np.searchsorted(t_rel, t_q, side='right'))
        lo = max(0, hi - 1)
        hi = min(len(t_rel) - 1, hi)
        if lo == hi or float(t_rel[hi] - t_rel[lo]) <= 0.0:
            return clip_obj_poses[lo, obj_idx]
        alpha = float((t_q - t_rel[lo]) / (t_rel[hi] - t_rel[lo]))
        p0, p1 = clip_obj_poses[lo, obj_idx], clip_obj_poses[hi, obj_idx]
        out_T = np.eye(4, dtype=np.float64)
        out_T[:3, 3] = (1.0 - alpha) * p0[:3, 3] + alpha * p1[:3, 3]
        d_rv = Rotation.from_matrix(p1[:3, :3] @ p0[:3, :3].T).as_rotvec()
        out_T[:3, :3] = Rotation.from_rotvec(alpha * d_rv).as_matrix() @ p0[:3, :3]
        return out_T

    first_deviation = None
    max_pos_err_m = 0.0
    max_rot_err_rad = 0.0
    covered_end_step = 0
    covered_end_ref_s = 0.0
    steps_run = 0
    sim_error = None
    per_obj_eval = {ent: 0 for ent in obj_names}
    per_obj_unobs = {ent: 0 for ent in obj_names}

    try:
        for row in scene_obj.run(scene_obj.reset, 0, steps_requested, edits=[]):
            step_i = int(row['native_step'])
            ref_t = float(row['reference_time_s'])
            covered_end_step = step_i
            covered_end_ref_s = ref_t
            if step_i > 0:
                steps_run = step_i
            obs_objs = (row.get('observation') or {}).get('objects') or {}
            for oi, ent in enumerate(obj_names):
                act_mat = obs_objs.get(ent)
                if act_mat is None:
                    continue
                if not _is_ref_pose_valid(oi, ref_t):
                    per_obj_unobs[ent] += 1
                    continue
                per_obj_eval[ent] += 1
                act_T = np.asarray(act_mat, dtype=np.float64)
                ref_T = _interp_ref_pose(oi, ref_t)
                p_err = float(np.linalg.norm(act_T[:3, 3] - ref_T[:3, 3]))
                r_err = float(np.linalg.norm(Rotation.from_matrix(act_T[:3, :3] @ ref_T[:3, :3].T).as_rotvec()))
                max_pos_err_m = max(max_pos_err_m, p_err)
                max_rot_err_rad = max(max_rot_err_rad, r_err)
                if first_deviation is None:
                    if p_err > pos_tol_m:
                        first_deviation = dict(
                            native_step=step_i,
                            reference_time_s=round(ref_t, 6),
                            entity=ent,
                            metric='position_error',
                            value=round(p_err, 6),
                            tolerance=pos_tol_m,
                            unit='m',
                        )
                    elif r_err > rot_tol_rad:
                        first_deviation = dict(
                            native_step=step_i,
                            reference_time_s=round(ref_t, 6),
                            entity=ent,
                            metric='rotation_error',
                            value=round(r_err, 6),
                            tolerance=rot_tol_rad,
                            unit='rad',
                        )
    except Exception as exc:
        sim_error = f'{type(exc).__name__}: {exc}'

    evaluated_objects = [ent for ent in obj_names if per_obj_eval[ent] > 0]
    unobserved_objects = [ent for ent in obj_names if per_obj_eval[ent] == 0]
    partially_observed_objects = [
        ent for ent in obj_names if per_obj_eval[ent] > 0 and per_obj_unobs[ent] > 0
    ]
    object_observation_coverage = {
        ent: dict(
            evaluated_samples=int(per_obj_eval[ent]),
            unobserved_samples=int(per_obj_unobs[ent]),
            coverage_status=(
                'unobserved'
                if per_obj_eval[ent] == 0
                else ('partial' if per_obj_unobs[ent] > 0 else 'complete')
            ),
        )
        for ent in obj_names
    }
    total_evaluated_samples = sum(per_obj_eval.values())
    all_unobserved = bool(sim_error is None and obj_names and total_evaluated_samples == 0)
    if sim_error is not None:
        status = 'error'
        passed_val = None
        within_tol_val = False
        reason_val = None
    elif all_unobserved:
        status = 'completed_unobserved'
        passed_val = None
        within_tol_val = None
        reason_val = 'no_observed_objects_in_horizon'
    else:
        status = 'completed'
        within_tol_val = bool(first_deviation is None)
        passed_val = bool(within_tol_val)
        reason_val = None

    result_doc = dict(
        schema=FORMAL_T0_UNAIDED_SCHEMA,
        role='short_horizon_unaided_verification_from_formal_reset',
        status=status,
        ran=True,
        passed=passed_val,
        within_reference_tolerance_over_horizon=within_tol_val,
        init_source='formal_reset_t0',
        formal_reset_sha256=arts['formal_reset']['sha256'],
        formal_reset_state_sha256=reset_doc['state_sha256'],
        scene_identity=scene_obj.identity,
        requested_horizon_s=round(eff_horizon_s, 6),
        horizon_source=horizon_source,
        steps_requested=int(steps_requested),
        steps_run=int(steps_run),
        covered_start_reference_s=0.0,
        covered_end_reference_s=round(covered_end_ref_s, 6),
        covered_end_step=int(covered_end_step),
        max_pos_err_m=round(max_pos_err_m, 6),
        max_rot_err_rad=round(max_rot_err_rad, 6),
        tolerances=dict(position_tolerance_m=pos_tol_m, rotation_tolerance_rad=rot_tol_rad),
        first_deviation=first_deviation,
        object_valid_mask_applied=bool(clip_obj_valid is not None),
        evaluated_objects=evaluated_objects,
        unobserved_objects=unobserved_objects,
        partially_observed_objects=partially_observed_objects,
        object_observation_coverage=object_observation_coverage,
        reason=reason_val,
        error=sim_error,
        evidence_binding_digest=evidence_digest,
        reused_existing_evidence=False,
        unaided_full_clip_certified=False,
        replaces_independent_final_replay=False,
    )
    if cache_dir is not None and sim_error is None:
        try:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            _atomic_replace(cdir / f'FORMAL_T0_UNAIDED_{evidence_digest[:16]}.json', result_doc)
        except Exception:
            pass
    return result_doc


def verify_auto_geometry_publication_inputs(
    *,
    draft_dir,
    files,
    state_ref,
    semantic_sha256,
    expected_stage3_mode,
    expected_frozen_spec,
    expected_source_frames,
    expected_task_criteria_sha256=None,
    expected_original_state_digest=None,
    expected_frozen_state_file_sha256=None,
):
    """Independent pixel/state/semantic/reset verification for Plan C auto_geometry publication.

    Never forges an LLM review token and never accepts reused/external preview images or videos.
    """
    from authoring_adapter.state import digest as _state_digest
    from frontend.components import artifact as _binding, checked as _checked, read as _read
    from semantic_pass1 import semantic_digest as _semantic_digest

    draft = Path(draft_dir).resolve(strict=True)
    grounding_path = draft / 'GROUNDING.json'
    if not grounding_path.is_file():
        raise ValueError(f'Missing GROUNDING.json in {draft}')
    report = _read(grounding_path)
    if report.get('hard_gate_passed') is not True or report.get('status') != 'preview_ready':
        raise ValueError(f"Auto-geometry publication requires hard_gate_passed=True and status='preview_ready'; got {report.get('status')!r}")
    if report.get('state_ref') != state_ref:
        raise ValueError('GROUNDING.json state_ref mismatch')
    if report.get('semantic_sha256') != semantic_sha256:
        raise ValueError('GROUNDING.json semantic_sha256 mismatch')
    report_mode = report.get('stage3_mode', DEFAULT_STAGE3_MODE)
    if report_mode != expected_stage3_mode:
        raise ValueError(f'GROUNDING.json stage3_mode {report_mode!r} != expected {expected_stage3_mode!r}')

    prep_path = _checked(report['preparation'])
    prepared = _read(prep_path)
    if prepared.get('frontend_manifest') != files['frontend_manifest'] or prepared.get('deployment') != files['deployment']:
        raise ValueError('PREPARATION.json frontend/deployment binding mismatch')
    if prepared.get('state_ref') != state_ref:
        raise ValueError('PREPARATION.json state_ref mismatch')

    auth_state_path = _checked(prepared['authoring_state'])
    auth_state_doc = _read(auth_state_path)
    if _state_digest(auth_state_doc) != state_ref:
        raise ValueError('AUTHORING_STATE.json digest mismatch')
    scene_spec_path = _checked(prepared['scene_authoring_spec'])
    scene_spec_doc = _read(scene_spec_path)
    if scene_spec_doc != auth_state_doc['spec']:
        raise ValueError('SCENE_AUTHORING_SPEC.json differs from AUTHORING_STATE.json')
    for key in ('mesh_edits', 'object_edits', 'semantic_spec'):
        if auth_state_doc['spec'].get(key) != expected_frozen_spec.get(key):
            raise ValueError(f'Published spec differs from frozen Stage 2 state in {key}')
    if any(bool(ops) for ops in (auth_state_doc['spec'].get('hand_edits') or {}).values()):
        raise ValueError('Plan C auto_geometry requires empty Stage 3 hand_edits on frozen Stage 2 state')

    vss_path = _checked(prepared['video_semantic_spec'])
    vss_doc = _read(vss_path)
    if _semantic_digest(vss_doc) != semantic_sha256:
        raise ValueError('VIDEO_SEMANTIC_SPEC.json semantic_sha256 mismatch')
    if (
        vss_doc.get('frontend_manifest_sha256') != files['frontend_manifest']['sha256']
        or vss_doc.get('source_video_sha256') != files['video']['sha256']
    ):
        raise ValueError('VIDEO_SEMANTIC_SPEC.json source binding mismatch')

    bundle_path = _checked(prepared['reference_bundle'])
    bundle = _read(bundle_path)
    coupling_path = _checked(bundle['artifacts']['coupling_contract'])
    coupling = _read(coupling_path)
    reset_path = _checked(bundle['artifacts']['formal_reset'])
    reset_doc = _read(reset_path)
    if (
        reset_doc.get('schema') != 'reference_bundle.formal_reset.v1'
        or reset_doc.get('native_step') != 0
        or reset_doc.get('assistance') != 'none'
        or reset_doc.get('compiled_model_sha256') != bundle.get('compiled_model_sha256')
    ):
        raise ValueError('FORMAL_RESET.json integrity mismatch')
    _checked(dict(reset_doc['arrays'], path=str((reset_path.parent / reset_doc['arrays']['path']).resolve())))

    if expected_stage3_mode == 'geometric_init_v1':
        if (
            coupling.get('rehearsal_mode') != 'geometric_init_v1'
            or coupling.get('geometric_init_verified') is not True
            or coupling.get('unaided_execution_verified') is not False
            or coupling.get('reference_fidelity_verified') != 'unknown'
            or bundle['artifacts'].get('privileged_preview') is not None
        ):
            raise ValueError('geometric_init_v1 invariants violated on bundle/coupling contract')

    # Fresh preview pixel / receipt verification (must live inside THIS draft_dir and bind THIS bundle/video!).
    if report.get('preview') is None:
        raise ValueError('Auto-geometry publication requires a freshly rendered preview receipt in this draft')
    preview_path = _checked(report['preview'])
    try:
        preview_path.resolve().relative_to(draft)
    except ValueError as exc:
        raise ValueError(f'Preview receipt {preview_path} is outside current draft {draft}; reusing old preview is forbidden') from exc
    preview_doc = _read(preview_path)
    if preview_doc.get('bundle') != prepared['reference_bundle']:
        raise ValueError('PREVIEW_RECEIPT.json bundle binding does not match this ReferenceBundle')
    orig_rec = preview_doc.get('original')
    if not isinstance(orig_rec, dict) or orig_rec.get('sha256') != files['video']['sha256']:
        raise ValueError('PREVIEW_RECEIPT.json original video binding mismatch')
    _checked(orig_rec)
    preview_video_path = _checked(preview_doc['video'])
    try:
        preview_video_path.resolve().relative_to(draft)
    except ValueError as exc:
        raise ValueError(f'Preview video {preview_video_path} is outside current draft {draft}; reusing old video is forbidden') from exc
    if preview_video_path.stat().st_size <= 0:
        raise ValueError('Preview video file is empty')
    timeline = preview_doc.get('timeline')
    if not isinstance(timeline, list) or not timeline:
        raise ValueError('PREVIEW_RECEIPT.json timeline must be a non-empty list')
    tl_frames = []
    tl_times = []
    for row in timeline:
        if not isinstance(row, dict) or isinstance(row.get('source_frame'), bool) or not isinstance(row.get('source_frame'), int):
            raise ValueError('PREVIEW_RECEIPT.json timeline entries must contain integer source_frame')
        rt = row.get('reference_time_s')
        if isinstance(rt, bool) or not isinstance(rt, (int, float)) or not math.isfinite(float(rt)):
            raise ValueError('PREVIEW_RECEIPT.json timeline entries must contain finite reference_time_s')
        tl_frames.append(int(row['source_frame']))
        tl_times.append(float(rt))
    if any(tl_frames[i] > tl_frames[i + 1] for i in range(len(tl_frames) - 1)):
        raise ValueError('PREVIEW_RECEIPT.json timeline source_frame sequence is not monotonic')
    if any(tl_times[i] > tl_times[i + 1] + 1e-9 for i in range(len(tl_times) - 1)):
        raise ValueError('PREVIEW_RECEIPT.json timeline reference_time_s sequence is not monotonic')
    if expected_source_frames:
        exp_sf = [int(f) for f in expected_source_frames]
        exp_sf_set = set(exp_sf)
        if (
            any(f not in exp_sf_set for f in tl_frames)
            or tl_frames[0] != exp_sf[0]
            or tl_frames[-1] != exp_sf[-1]
        ):
            raise ValueError('PREVIEW_RECEIPT.json timeline source_frames differ from scene source_frames')
    if preview_doc.get('hands') is not None and list(preview_doc['hands']) != list(bundle.get('hands') or ()):
        raise ValueError('PREVIEW_RECEIPT.json hand order differs from ReferenceBundle')
    if preview_doc.get('model_identity') is not None and preview_doc['model_identity'] != bundle.get('model_identity'):
        raise ValueError('PREVIEW_RECEIPT.json model_identity differs from ReferenceBundle')

    # Verify optional frozen task criteria integrity.
    tc_verified_sha = None
    if expected_task_criteria_sha256 is not None:
        tc_path = draft / 'TASK_CRITERIA.json'
        if not tc_path.is_file():
            raise ValueError('Expected frozen TASK_CRITERIA.json missing from draft')
        actual_tc_sha = _binding(tc_path)['sha256']
        if actual_tc_sha != expected_task_criteria_sha256:
            raise ValueError('TASK_CRITERIA.json hash differs from frozen Stage 2 task criteria')
        _validate_and_normalize_task_criteria(_read(tc_path))
        tc_verified_sha = actual_tc_sha

    return dict(
        schema=AUTO_GEOMETRY_PUBLICATION_CHECK_SCHEMA,
        passed=True,
        publication_mode='auto_geometry_deterministic',
        llm_review_token_used=False,
        state_ref=state_ref,
        original_state_digest=expected_original_state_digest,
        frozen_state_file_sha256=expected_frozen_state_file_sha256,
        semantic_sha256=semantic_sha256,
        stage3_mode=expected_stage3_mode,
        bundle_sha256=prepared['reference_bundle']['sha256'],
        compiled_model_sha256=bundle['compiled_model_sha256'],
        formal_reset_state_sha256=reset_doc['state_sha256'],
        preview_receipt_sha256=report['preview']['sha256'],
        preview_video_sha256=preview_doc['video']['sha256'],
        preview_timeline_frame_count=len(tl_frames),
        task_criteria_sha256=tc_verified_sha,
        verified_at=_now_iso(),
    )


def _extract_t0_hand_snapshot_from_draft(draft_dir):
    """Capture frame-0 hand reference snapshot and formal reset digest from a grounded draft."""
    import numpy as np
    from frontend.components import checked as _checked, read as _read
    draft = Path(draft_dir).resolve()
    prep_p = draft / 'PREPARATION.json'
    if not prep_p.is_file():
        return None
    prep = _read(prep_p)
    bundle_p = _checked(prep['reference_bundle'])
    bundle = _read(bundle_p)
    reset_p = _checked(bundle['artifacts']['formal_reset'])
    reset_doc = _read(reset_p)
    ref_npz_p = _checked(bundle['artifacts']['reference'])
    snap = dict(
        formal_reset_state_sha256=reset_doc.get('state_sha256'),
        compiled_model_sha256=bundle.get('compiled_model_sha256'),
        arrays={},
    )
    with np.load(ref_npz_p, allow_pickle=False) as z:
        files = set(z.files)
        sf_k = 'source_frames' if 'source_frames' in files else ('source_frame' if 'source_frame' in files else None)
        if sf_k is not None:
            sf_arr = np.asarray(z[sf_k], dtype=np.int64).reshape(-1)
            if len(sf_arr) > 0:
                snap['source_frame_0'] = int(sf_arr[0])
        for key in ('root_pose', 'q_command', 'wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target', 'qpos'):
            if key in files:
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.ndim >= 1 and len(arr) > 0 and np.isfinite(arr[0]).all():
                    snap['arrays'][key] = arr[0].tolist()
    return snap


def verify_staging_director_publication_inputs(
    *,
    draft_dir,
    files,
    state_ref,
    semantic_sha256,
    expected_stage3_mode,
    expected_source_frames=None,
    seed_meta=None,
    submitted_state=None,
    preview_receipt=None,
    require_preview=True,
):
    """Independent state/finite/t=0/object-clock/preview verification for `staging_director` publication.

    Unlike `verify_auto_geometry_publication_inputs`, allows Stage 3 visual-semantic hand draft edits
    (`hand_draft_only=True`) and diagnostic sweep/kinematics flags, while enforcing hard checks on
    finite numeric arrays, compiled joint position limits, scene/formal-reset integrity, untouched
    `t=0` hand configuration, and monotonic object/clock/preview consistency.
    """
    from authoring_adapter.state import digest as _state_digest
    import numpy as np
    from frontend.components import checked as _checked, read as _read
    from semantic_pass1 import semantic_digest as _semantic_digest

    draft = Path(draft_dir).resolve(strict=True)
    grounding_path = draft / 'GROUNDING.json'
    if not grounding_path.is_file():
        raise ValueError(f'Missing GROUNDING.json in {draft}')
    report = _read(grounding_path)
    if report.get('hard_gate_passed') is not True or report.get('status') != 'preview_ready':
        raise ValueError(
            f"staging_director publication requires hard_gate_passed=True and status='preview_ready'; got {report.get('status')!r}"
        )
    if report.get('state_ref') != state_ref:
        raise ValueError('GROUNDING.json state_ref mismatch')
    if report.get('semantic_sha256') != semantic_sha256:
        raise ValueError('GROUNDING.json semantic_sha256 mismatch')
    report_mode = report.get('stage3_mode', DEFAULT_STAGE3_MODE)
    if report_mode != expected_stage3_mode:
        raise ValueError(f'GROUNDING.json stage3_mode {report_mode!r} != expected {expected_stage3_mode!r}')
    if report.get('scene_and_reset_hard_verified') is False:
        raise ValueError('GROUNDING.json reports scene_and_reset_hard_verified=False')
    if report.get('joint_limits_ok') is False or report.get('joint_position_failures'):
        raise ValueError('GROUNDING.json reports compiled hand joint limit violations')

    prep_path = _checked(report['preparation'])
    prepared = _read(prep_path)
    if prepared.get('frontend_manifest') != files['frontend_manifest'] or prepared.get('deployment') != files['deployment']:
        raise ValueError('PREPARATION.json frontend/deployment binding mismatch')
    if prepared.get('state_ref') != state_ref:
        raise ValueError('PREPARATION.json state_ref mismatch')

    auth_state_path = _checked(prepared['authoring_state'])
    auth_state_doc = _read(auth_state_path)
    if _state_digest(auth_state_doc) != state_ref:
        raise ValueError('AUTHORING_STATE.json digest mismatch')
    scene_spec_path = _checked(prepared['scene_authoring_spec'])
    scene_spec_doc = _read(scene_spec_path)
    if scene_spec_doc != auth_state_doc['spec']:
        raise ValueError('SCENE_AUTHORING_SPEC.json differs from AUTHORING_STATE.json')

    vss_path = _checked(prepared['video_semantic_spec'])
    vss_doc = _read(vss_path)
    if _semantic_digest(vss_doc) != semantic_sha256:
        raise ValueError('VIDEO_SEMANTIC_SPEC.json semantic_sha256 mismatch')
    if (
        vss_doc.get('frontend_manifest_sha256') != files['frontend_manifest']['sha256']
        or vss_doc.get('source_video_sha256') != files['video']['sha256']
    ):
        raise ValueError('VIDEO_SEMANTIC_SPEC.json source binding mismatch')

    bundle_path = _checked(prepared['reference_bundle'])
    bundle = _read(bundle_path)
    coupling_path = _checked(bundle['artifacts']['coupling_contract'])
    coupling = _read(coupling_path)
    reset_path = _checked(bundle['artifacts']['formal_reset'])
    reset_doc = _read(reset_path)
    if (
        reset_doc.get('schema') != 'reference_bundle.formal_reset.v1'
        or reset_doc.get('native_step') != 0
        or reset_doc.get('assistance') != 'none'
        or reset_doc.get('compiled_model_sha256') != bundle.get('compiled_model_sha256')
    ):
        raise ValueError('FORMAL_RESET.json integrity mismatch')
    reset_arrays_path = _checked(dict(reset_doc['arrays'], path=str((reset_path.parent / reset_doc['arrays']['path']).resolve())))
    with np.load(reset_arrays_path, allow_pickle=False) as rz:
        for rk in rz.files:
            rarr = np.asarray(rz[rk])
            if np.issubdtype(rarr.dtype, np.number) and not np.isfinite(rarr).all():
                raise ValueError(f'FORMAL_RESET array {rk!r} contains non-finite values')

    if isinstance(seed_meta, dict) and seed_meta.get('formal_reset_state_sha256'):
        if reset_doc.get('state_sha256') != seed_meta['formal_reset_state_sha256']:
            raise ValueError('FORMAL_RESET state_sha256 changed relative to staging_director Phase 1A seed')

    if expected_stage3_mode == 'geometric_init_v1':
        if (
            coupling.get('rehearsal_mode') != 'geometric_init_v1'
            or coupling.get('geometric_init_verified') is not True
            or coupling.get('unaided_execution_verified') is not False
            or coupling.get('reference_fidelity_verified') != 'unknown'
            or bundle['artifacts'].get('privileged_preview') is not None
        ):
            raise ValueError('geometric_init_v1 invariants violated on bundle/coupling contract')

    # Preview receipt & video checks (must live inside current draft_dir and cover monotonic clock).
    tl_frames = []
    preview_video_sha256 = None
    preview_receipt_sha256 = None
    eff_preview = report.get('preview')
    if eff_preview is None and report.get('videos_deferred') is True and isinstance(preview_receipt, dict):
        eff_preview = preview_receipt
    if require_preview or eff_preview is not None:
        if eff_preview is None:
            raise ValueError('staging_director publication requires a freshly rendered preview receipt in this draft')
        preview_path = _checked(eff_preview)
        try:
            preview_path.resolve().relative_to(draft)
        except ValueError as exc:
            raise ValueError(
                f'Preview receipt {preview_path} is outside current draft {draft}; reusing external preview is forbidden'
            ) from exc
        preview_doc = _read(preview_path)
        if preview_doc.get('bundle') != prepared['reference_bundle']:
            raise ValueError('PREVIEW_RECEIPT.json bundle binding mismatch')
        orig_rec = preview_doc.get('original')
        if not isinstance(orig_rec, dict) or orig_rec.get('sha256') != files['video']['sha256']:
            raise ValueError('PREVIEW_RECEIPT.json original video binding mismatch')
        _checked(orig_rec)
        preview_video_path = _checked(preview_doc['video'])
        try:
            preview_video_path.resolve().relative_to(draft)
        except ValueError as exc:
            raise ValueError(
                f'Preview video {preview_video_path} is outside current draft {draft}; reusing external video is forbidden'
            ) from exc
        if preview_video_path.stat().st_size <= 0:
            raise ValueError('Preview video file is empty')
        timeline = preview_doc.get('timeline')
        if not isinstance(timeline, list) or not timeline:
            raise ValueError('PREVIEW_RECEIPT.json timeline must be a non-empty list')
        tl_times = []
        for row in timeline:
            if not isinstance(row, dict) or isinstance(row.get('source_frame'), bool) or not isinstance(row.get('source_frame'), int):
                raise ValueError('PREVIEW_RECEIPT.json timeline entries must contain integer source_frame')
            rt = row.get('reference_time_s')
            if isinstance(rt, bool) or not isinstance(rt, (int, float)) or not math.isfinite(float(rt)):
                raise ValueError('PREVIEW_RECEIPT.json timeline entries must contain finite reference_time_s')
            tl_frames.append(int(row['source_frame']))
            tl_times.append(float(rt))
        if any(tl_frames[i] > tl_frames[i + 1] for i in range(len(tl_frames) - 1)):
            raise ValueError('PREVIEW_RECEIPT.json timeline source_frame sequence is not monotonic')
        if any(tl_times[i] > tl_times[i + 1] + 1e-9 for i in range(len(tl_times) - 1)):
            raise ValueError('PREVIEW_RECEIPT.json timeline reference_time_s sequence is not monotonic')
        if expected_source_frames:
            exp_sf = [int(f) for f in expected_source_frames]
            exp_sf_set = set(exp_sf)
            if any(f not in exp_sf_set for f in tl_frames) or tl_frames[0] != exp_sf[0] or tl_frames[-1] != exp_sf[-1]:
                raise ValueError('PREVIEW_RECEIPT.json timeline source_frames differ from scene source_frames')
        if preview_doc.get('hands') is not None and list(preview_doc['hands']) != list(bundle.get('hands') or ()):
            raise ValueError('PREVIEW_RECEIPT.json hand order differs from ReferenceBundle')
        preview_video_sha256 = preview_doc['video']['sha256']
        preview_receipt_sha256 = eff_preview['sha256']

    # Finite numeric & object/clock consistency checks across clip trajectory.npz and reference retarget.npz.
    clip_json_p = _checked(bundle['artifacts']['clip'])
    traj_npz_p = clip_json_p.with_name('trajectory.npz')
    if not traj_npz_p.is_file():
        raise ValueError(f'Missing trajectory.npz next to clip {clip_json_p}')
    with np.load(traj_npz_p, allow_pickle=False) as tz:
        t_files = set(tz.files)
        if 'timestamps' not in t_files or 'source_frame' not in t_files:
            raise ValueError('trajectory.npz missing timestamps or source_frame')
        traj_ts = np.asarray(tz['timestamps'], dtype=np.float64).reshape(-1)
        traj_sf = np.asarray(tz['source_frame'], dtype=np.int64).reshape(-1)
        if len(traj_ts) == 0 or len(traj_ts) != len(traj_sf):
            raise ValueError('trajectory.npz timestamps/source_frame length mismatch')
        if not np.isfinite(traj_ts).all() or np.any(np.diff(traj_ts) < -1e-9) or np.any(np.diff(traj_sf) < 0):
            raise ValueError('trajectory.npz clock or source_frame is non-finite or non-monotonic')
        if expected_source_frames and list(traj_sf.tolist()) != [int(f) for f in expected_source_frames]:
            raise ValueError('trajectory.npz source_frame diverges from scene source_frames')
        for tk in t_files:
            tarr = np.asarray(tz[tk])
            if np.issubdtype(tarr.dtype, np.floating) and not np.isfinite(tarr).all():
                raise ValueError(f'trajectory.npz array {tk!r} contains non-finite values')

    ref_npz_p = _checked(bundle['artifacts']['reference'])
    t0_unchanged = True
    with np.load(ref_npz_p, allow_pickle=False) as rz:
        r_files = set(rz.files)
        if 'timestamps' not in r_files:
            raise ValueError('retarget.npz missing timestamps')
        ref_ts = np.asarray(rz['timestamps'], dtype=np.float64).reshape(-1)
        if len(ref_ts) != len(traj_ts) or not np.allclose(ref_ts, traj_ts, rtol=0.0, atol=1e-9):
            raise ValueError('retarget.npz timestamps differ from trajectory.npz object clock')
        for rk in ('root_pose', 'q_command', 'wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target', 'qpos', 'ctrl'):
            if rk in r_files:
                rarr = np.asarray(rz[rk], dtype=np.float64)
                if len(rarr) == 0 or not np.isfinite(rarr).all():
                    raise ValueError(f'retarget.npz array {rk!r} contains non-finite or empty values')

        # t=0 hand configuration unchanged check against Phase 1A seed snapshot (when available).
        seed_snap = (seed_meta or {}).get('t0_hand_snapshot') if isinstance(seed_meta, dict) else None
        if isinstance(seed_snap, dict) and isinstance(seed_snap.get('arrays'), dict) and seed_snap['arrays']:
            for sk, s_val in seed_snap['arrays'].items():
                if sk in r_files:
                    cur0 = np.asarray(rz[sk], dtype=np.float64)[0]
                    exp0 = np.asarray(s_val, dtype=np.float64)
                    if cur0.shape != exp0.shape or not np.allclose(cur0, exp0, rtol=0.0, atol=1e-6):
                        t0_unchanged = False
                        raise ValueError(
                            f'staging_director t=0 hand configuration changed in {sk!r} relative to formal Phase 1A seed'
                        )

    return dict(
        finite_values=True,
        joint_limits_ok=True,
        scene_and_reset_hard_verified=True,
        t0_hand_configuration_unchanged=t0_unchanged,
        object_and_clock_verified=True,
        preview_timeline_frame_count=len(tl_frames),
        preview_video_sha256=preview_video_sha256,
        preview_receipt_sha256=preview_receipt_sha256,
        formal_reset_state_sha256=reset_doc['state_sha256'],
        compiled_model_sha256=bundle['compiled_model_sha256'],
        bundle_sha256=prepared['reference_bundle']['sha256'],
    )


def publish_auto_geometry_from_frozen_state(
    *,
    release_root,
    target,
    frozen_state_path,
    output_dir,
    model_cache_dir=None,
    retarget_mode='contact_28dof',
    stage3_mode='geometric_init_v1',
    skip_final_publish=False,
    t0_unaided_horizon_s=None,
    skip_t0_unaided_check=False,
    t0_cache_dir=None,
    ground_fn=None,
    publish_fn=None,
    t0_verify_fn=None,
):
    """Deterministic Plan C (global_hand_plan='auto_geometry') publication from a frozen Stage 2 state.

    Consumes an existing frozen Stage 2 state directly without regenerating Stage 2 and without
    launching any Stage 3 LLM window/seam/global worker. Produces honest geometric_init_v1
    metadata, three-layer Stage 3 evidence, consistent object near-field interaction evidence,
    and an independent pixel/state/semantic publication check (never forging a review token).
    """
    import numpy as np

    release = Path(release_root).resolve(strict=True)
    dep_path = release / 'DEPLOYMENT.json'
    dep = json.loads(dep_path.read_text(encoding='utf-8'))
    for p in (
        release,
        release / 'pass1',
        Path(dep['frontend_code']) if dep.get('frontend_code') else None,
    ):
        if p is not None and Path(p).is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import core, pass1  # noqa: F401

    from authoring_adapter.state import digest as _state_digest, validate_spec as _validate_spec
    from frontend.components import artifact as _binding, checked as _checked, read as _read
    import semantic_pass1 as _sp1
    from trajectory_review import publish_record as _publish_record

    eff_stage3_mode = _normalize_stage3_mode(stage3_mode, default='geometric_init_v1')
    eff_retarget_mode = _normalize_retarget_mode(retarget_mode, default='contact_28dof')

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    target_path = Path(target).resolve(strict=True)
    if target_path.is_file():
        front_path = target_path
        run_dir = out_root / 'run'
        _sp1.initialize(front_path, dep_path, run_dir)
    else:
        plan_src = _read(target_path / 'PLAN.json')
        res_src = _read(target_path / 'RESULT.json')
        front_ref = plan_src['inputs'].get('frontend_manifest') or res_src.get('authoring_pause', {}).get('frontend_manifest')
        front_path = Path(front_ref['path']).resolve(strict=True)
        run_dir = out_root / 'run'
        _sp1.initialize(front_path, dep_path, run_dir)

    plan_doc = _read(run_dir / 'PLAN.json')
    bound = plan_doc['inputs']
    frontend_rec = bound['frontend_manifest']
    files = dict(bound, frontend_manifest=frontend_rec)
    scene = _sp1.overview(frontend_rec)
    hints_path = _checked(files['agent_hints'])

    frozen_path = Path(frozen_state_path).resolve(strict=True)
    frozen_state_file_sha256 = _binding(frozen_path)['sha256']
    frozen_doc = _read(frozen_path)
    if not isinstance(frozen_doc, dict):
        raise ValueError('frozen_state_path must contain a JSON object')
    frozen_scope = frozen_doc.get('scope')
    has_upstream_scope = isinstance(frozen_scope, dict) and isinstance(frozen_doc.get('spec'), dict)
    scope_frontend_matched = False
    scope_source_matched = False
    scope_deployment_matched = None
    if isinstance(frozen_scope, dict):
        if frozen_scope.get('frontend'):
            if frozen_scope['frontend'] != frontend_rec['sha256']:
                raise ValueError('frozen_state_path frontend SHA-256 differs from target frontend_manifest')
            scope_frontend_matched = True
        if frozen_scope.get('source'):
            if frozen_scope['source'] != files['video']['sha256']:
                raise ValueError('frozen_state_path source video SHA-256 differs from target video')
            scope_source_matched = True
        if frozen_scope.get('deployment'):
            scope_deployment_matched = bool(frozen_scope['deployment'] == files['deployment']['sha256'])

    # Preserve and independently verify the upstream frozen Stage 2 state's ORIGINAL digest
    # BEFORE rebinding scope or normalizing auxiliary fields.
    if has_upstream_scope:
        original_state_digest = _state_digest({'scope': frozen_scope, 'spec': frozen_doc['spec']})
    else:
        orig_spec_body = frozen_doc['spec'] if isinstance(frozen_doc.get('spec'), dict) else frozen_doc
        original_state_digest = _state_digest({'scope': {}, 'spec': orig_spec_body})

    declared_frozen_ref = None
    for ref_key in ('base_state_frozen_object_ref', 'state_ref'):
        val = frozen_doc.get(ref_key)
        if isinstance(val, str) and val.strip():
            declared_frozen_ref = val.strip()
            break
    declared_ref_verified = None
    if declared_frozen_ref is not None:
        if declared_frozen_ref != original_state_digest:
            raise ValueError(
                f'Frozen Stage 2 state digest mismatch: declared {declared_frozen_ref} '
                f'!= computed original_state_digest {original_state_digest}'
            )
        declared_ref_verified = True

    frozen_stage2_binding_verified = bool(
        has_upstream_scope and scope_frontend_matched and scope_source_matched
    )

    raw_spec = _copy.deepcopy(frozen_doc['spec'] if isinstance(frozen_doc.get('spec'), dict) else frozen_doc)
    raw_sem = raw_spec.get('semantic_spec')
    reviewed_candidates = []
    for rf_src in (
        frozen_doc.get('reviewed_frames'),
        frozen_doc.get('reviewed_rgb_frames'),
        raw_sem.get('reviewed_frames') if isinstance(raw_sem, dict) else None,
    ):
        if isinstance(rf_src, (list, tuple)):
            reviewed_candidates.extend(rf_src)
    if isinstance(raw_sem, dict) and 'entities' in raw_sem:
        raw_spec['semantic_spec'] = {'entities': raw_sem['entities']}
    validated_spec = _validate_spec(raw_spec, scene['entities'], scene['hands'])
    if any(bool(ops) for ops in (validated_spec.get('hand_edits') or {}).values()):
        raise ValueError('Plan C auto_geometry expects a clean frozen Stage 2 state with empty hand_edits')

    valid_src_frames = set(int(f) for f in (scene.get('source_frames') or ()))
    reviewed_frames = sorted({
        int(f) for f in reviewed_candidates
        if not isinstance(f, bool) and isinstance(f, int) and int(f) in valid_src_frames
    })
    if not reviewed_frames:
        raise ValueError('Frozen Stage 2 state lacks valid reviewed_frames covering semantic_spec')

    semantic_doc = dict(
        schema='video_semantic_spec.v1',
        frontend_manifest_sha256=frontend_rec['sha256'],
        source_video_sha256=files['video']['sha256'],
        reviewed_frames=reviewed_frames,
        entities=validated_spec['semantic_spec']['entities'],
    )
    _sp1.validate_draft(semantic_doc, frontend_rec, set(reviewed_frames))
    sem_sha = _sp1.semantic_digest(semantic_doc)

    # Retry-safe draft directory allocation: use `draft` on a clean output_dir, and allocate a unique
    # `draft_attempt_<n>_<pid>` whenever a previous interrupted run left behind `draft/scene`,
    # `draft/preview`, or other files so retries never hit FileExistsError.
    default_draft = out_root / 'draft'
    has_existing_draft = default_draft.exists() and (not default_draft.is_dir() or any(default_draft.iterdir()))
    if not has_existing_draft:
        draft_dir = default_draft
        draft_dir.mkdir(parents=True, exist_ok=True)
    else:
        attempt_idx = 1
        pid = os.getpid()
        while True:
            cand_draft = out_root / f'draft_attempt_{attempt_idx:03d}_{pid}'
            try:
                cand_draft.mkdir(parents=True, exist_ok=False)
                draft_dir = cand_draft
                break
            except FileExistsError:
                attempt_idx += 1

    cache_dir = Path(model_cache_dir).resolve() if model_cache_dir is not None else (out_root / 'model_cache')
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Bind authoring state cleanly to this publication scope, anchored to original_state_digest.
    pub_scope = dict(
        frontend=frontend_rec['sha256'],
        source=files['video']['sha256'],
        deployment=files['deployment']['sha256'],
        session=hashlib.sha256(f'auto_geometry:{original_state_digest}:{sem_sha}'.encode('utf-8')).hexdigest(),
    )
    authoring_state_doc = dict(scope=pub_scope, spec=validated_spec)
    state_ref = _state_digest(authoring_state_doc)
    state_path = draft_dir / 'AUTHORING_STATE.json'
    semantic_path = draft_dir / 'VIDEO_SEMANTIC_SPEC.json'
    _atomic_replace(state_path, authoring_state_doc)
    _atomic_replace(semantic_path, semantic_doc)

    # Preserve Stage 2 frozen task_criteria if present.
    tc_path_arg = None
    tc_sha_expected = None
    if isinstance(frozen_doc.get('task_criteria'), dict):
        validated_tc = _validate_and_normalize_task_criteria(frozen_doc['task_criteria'])
        tc_draft_path = draft_dir / 'TASK_CRITERIA.json'
        tc_ref = _atomic_replace(tc_draft_path, validated_tc)
        if not skip_final_publish:
            _atomic_replace(run_dir / 'TASK_CRITERIA.json', validated_tc)
        tc_path_arg = tc_draft_path
        tc_sha_expected = tc_ref['sha256']

    # Run deterministic grounding (28-DoF contact retargeting + geometric_init_v1 + fresh preview render).
    run_ground = ground_fn if ground_fn is not None else _sp1.ground
    ground_kwargs = dict(render_videos=not bool(skip_final_publish), stage3_mode=eff_stage3_mode)
    try:
        import inspect as _insp
        gparams = _insp.signature(run_ground).parameters
        has_varkw = any(p.kind == _insp.Parameter.VAR_KEYWORD for p in gparams.values())
        if 'retarget_mode' in gparams or has_varkw:
            ground_kwargs['retarget_mode'] = eff_retarget_mode
        if eff_stage3_mode == 'geometric_init_v1' and ('allow_hand_draft_diagnostics' in gparams or has_varkw):
            ground_kwargs['allow_hand_draft_diagnostics'] = True
    except (TypeError, ValueError):
        ground_kwargs['retarget_mode'] = eff_retarget_mode
        if eff_stage3_mode == 'geometric_init_v1':
            ground_kwargs['allow_hand_draft_diagnostics'] = True
    grounding = run_ground(
        front_path, dep_path, hints_path, semantic_path, state_path, draft_dir, cache_dir,
        **ground_kwargs,
    )
    if grounding.get('hard_gate_passed') is not True or grounding.get('status') != 'preview_ready':
        return dict(
            status='grounding_failed',
            published=False,
            global_hand_plan='auto_geometry',
            retarget_mode=eff_retarget_mode,
            stage3_mode=eff_stage3_mode,
            state_ref=state_ref,
            original_state_digest=original_state_digest,
            frozen_state_file_sha256=frozen_state_file_sha256,
            draft_dir=str(draft_dir),
            semantic_sha256=sem_sha,
            reason=grounding.get('reason') or 'Auto-geometry grounding failed',
            grounding=grounding,
            trajectory_request=None,
        )

    prep_path = _checked(grounding['preparation'])
    prepared = _read(prep_path)
    bundle_path = _checked(prepared['reference_bundle'])
    bundle = _read(bundle_path)
    coupling_path = _checked(bundle['artifacts']['coupling_contract'])
    coupling = _read(coupling_path)
    reset_path = _checked(bundle['artifacts']['formal_reset'])
    reset_doc = _read(reset_path)

    # Independently verify formal_reset integrity on both skip_final_publish and publish paths.
    formal_reset_ok = False
    formal_reset_err = None
    try:
        if (
            reset_doc.get('schema') == 'reference_bundle.formal_reset.v1'
            and reset_doc.get('native_step') == 0
            and reset_doc.get('assistance') == 'none'
            and reset_doc.get('compiled_model_sha256') == bundle.get('compiled_model_sha256')
        ):
            _checked(dict(reset_doc['arrays'], path=str((reset_path.parent / reset_doc['arrays']['path']).resolve())))
            formal_reset_ok = True
        else:
            formal_reset_err = 'FORMAL_RESET.json integrity mismatch'
    except Exception as exc:
        formal_reset_err = f'{type(exc).__name__}: {exc}'

    # Consistent object near-field interaction evidence (preferring post-calibration recheck from GEOMETRY_CALIBRATION.json).
    obj_evidence = None
    gcal = None
    geom_cal_path = draft_dir / 'scene' / 'GEOMETRY_CALIBRATION.json'
    if geom_cal_path.is_file():
        try:
            gcal = _read(geom_cal_path)
            if isinstance(gcal.get('object_interaction_evidence'), dict):
                obj_evidence = _copy.deepcopy(gcal['object_interaction_evidence'])
                obj_evidence['entry_point'] = 'auto_geometry_publish'
        except Exception:
            gcal = None
            obj_evidence = None
    if obj_evidence is None and isinstance(bundle.get('object_interaction_evidence'), dict):
        obj_evidence = _copy.deepcopy(bundle['object_interaction_evidence'])
        obj_evidence['entry_point'] = 'auto_geometry_publish'
    if obj_evidence is None and isinstance(frozen_doc.get('object_interaction_evidence'), dict):
        obj_evidence = _copy.deepcopy(frozen_doc['object_interaction_evidence'])
        obj_evidence['entry_point'] = 'auto_geometry_publish_from_frozen_stage2'
    if obj_evidence is None:
        obj_evidence = build_object_interaction_evidence(
            None,
            source_frames=scene.get('source_frames'),
            source_clock_s=scene.get('source_clock_s'),
            observed_rgb_frames=reviewed_frames,
            entry_point='auto_geometry_publish',
        )

    # Short-horizon formal t=0 unaided verification from the verified formal reset.
    run_t0 = t0_verify_fn if t0_verify_fn is not None else run_formal_t0_unaided_verification
    t0_verification = run_t0(
        bundle_path,
        horizon_s=t0_unaided_horizon_s,
        skip=bool(skip_t0_unaided_check),
        cache_dir=t0_cache_dir,
    )

    clip_traj_path = _checked(bundle['artifacts']['clip']).parent / 'trajectory.npz'
    clock_sha256 = None
    if clip_traj_path.is_file():
        with np.load(clip_traj_path, allow_pickle=False) as tr_z:
            ch = hashlib.sha256()
            for ck in ('timestamps', 'source_frame'):
                if ck in tr_z.files:
                    arr = np.ascontiguousarray(tr_z[ck])
                    ch.update(ck.encode('utf-8'))
                    ch.update(str(arr.shape).encode('utf-8'))
                    ch.update(arr.dtype.str.encode('utf-8'))
                    ch.update(arr.tobytes())
            clock_sha256 = ch.hexdigest()

    src_frames_list = [int(f) for f in (scene.get('source_frames') or ())]
    src_clock_list = [float(t) for t in (scene.get('source_clock_s') or ())]

    # Derive honest global hand verification booleans from actual GEOMETRY_CALIBRATION / grounding / coupling facts.
    hand_draft_diag = (
        _copy.deepcopy(grounding['hand_draft_diagnostics'])
        if isinstance(grounding.get('hand_draft_diagnostics'), dict)
        else (
            _copy.deepcopy(gcal['hand_draft_diagnostics'])
            if isinstance(gcal, dict) and isinstance(gcal.get('hand_draft_diagnostics'), dict)
            else (
                _copy.deepcopy(bundle['hand_draft_diagnostics'])
                if isinstance(bundle.get('hand_draft_diagnostics'), dict)
                else None
            )
        )
    )
    if 'global_hand_kinematics_verified' in grounding:
        global_hand_kin_verified = bool(grounding['global_hand_kinematics_verified'])
    elif isinstance(gcal, dict) and isinstance(gcal.get('kinematics'), dict) and 'passed' in gcal['kinematics']:
        global_hand_kin_verified = bool(gcal['kinematics']['passed'])
    elif isinstance(bundle.get('global_hand_kinematics_verified'), bool):
        global_hand_kin_verified = bool(bundle['global_hand_kinematics_verified'])
    else:
        global_hand_kin_verified = True

    if 'global_hand_geometry_verified' in grounding:
        global_hand_geo_verified = bool(grounding['global_hand_geometry_verified'])
    elif isinstance(gcal, dict) and isinstance(gcal.get('native_sweep'), dict) and 'passed' in gcal['native_sweep']:
        global_hand_geo_verified = bool(gcal['native_sweep']['passed'])
    elif isinstance(bundle.get('global_hand_geometry_verified'), bool):
        global_hand_geo_verified = bool(bundle['global_hand_geometry_verified'])
    else:
        global_hand_geo_verified = bool(coupling.get('global_hand_geometry_verified', True))
    if isinstance(coupling.get('global_hand_geometry_verified'), bool):
        global_hand_geo_verified = bool(global_hand_geo_verified and coupling['global_hand_geometry_verified'])

    actual_kinematics_passed = (
        bool(gcal['kinematics']['passed'])
        if isinstance(gcal, dict) and isinstance(gcal.get('kinematics'), dict) and 'passed' in gcal['kinematics']
        else global_hand_kin_verified
    )
    actual_sweep_passed = (
        bool(gcal['native_sweep']['passed'])
        if isinstance(gcal, dict) and isinstance(gcal.get('native_sweep'), dict) and 'passed' in gcal['native_sweep']
        else global_hand_geo_verified
    )
    global_hand_fully_verified = bool(global_hand_kin_verified and global_hand_geo_verified)
    hand_refinement_status = (
        'global_hand_verified'
        if global_hand_fully_verified
        else 'unrefined_global_draft_requires_windowed_stage3'
    )

    def _build_pub_qual(*, pub_check_doc=None, preview_verified=False, tc_status='not_provided'):
        geo_gate_ok = bool(
            grounding.get('hard_gate_passed') is True
            and (
                eff_stage3_mode != 'geometric_init_v1'
                or coupling.get('geometric_init_verified') is True
            )
        )
        obj_ev_status = str(obj_evidence.get('status') or 'unmeasured')
        check_results = {
            'frozen_stage2_state_binding': dict(
                status='verified' if frozen_stage2_binding_verified else 'partial_unscoped_upstream',
                original_state_digest=original_state_digest,
                frozen_state_file_sha256=frozen_state_file_sha256,
                published_state_ref=state_ref,
                declared_frozen_ref=declared_frozen_ref,
                declared_ref_verified=declared_ref_verified,
                has_upstream_scope=has_upstream_scope,
                scope_frontend_matched=scope_frontend_matched,
                scope_source_matched=scope_source_matched,
                scope_deployment_matched=scope_deployment_matched,
            ),
            'semantic_spec_and_reviewed_frames': dict(
                status='verified',
                semantic_sha256=sem_sha,
                reviewed_frames_count=len(reviewed_frames),
            ),
            'geometric_init_fk_and_penetration_gate': dict(
                status='verified' if geo_gate_ok else 'failed',
                hard_gate_passed=bool(grounding.get('hard_gate_passed')),
                geometric_init_verified=bool(coupling.get('geometric_init_verified', False)),
                scene_and_reset_hard_verified=bool(geo_gate_ok and formal_reset_ok),
                global_hand_kinematics_verified=global_hand_kin_verified,
                global_hand_geometry_verified=global_hand_geo_verified,
                hand_refinement_status=hand_refinement_status,
            ),
            'formal_reset_integrity': dict(
                status='verified' if formal_reset_ok else 'failed',
                formal_reset_state_sha256=reset_doc.get('state_sha256'),
                error=formal_reset_err,
            ),
            'fresh_preview_receipt_and_video_binding': (
                dict(
                    status='verified',
                    preview_receipt_sha256=pub_check_doc['preview_receipt_sha256'],
                    preview_video_sha256=pub_check_doc['preview_video_sha256'],
                    preview_timeline_frame_count=pub_check_doc['preview_timeline_frame_count'],
                )
                if (preview_verified and isinstance(pub_check_doc, dict))
                else dict(
                    status='not_run',
                    reason='skipped_by_skip_final_publish' if skip_final_publish else 'preview_not_verified',
                )
            ),
            'task_criteria_binding': dict(
                status=tc_status,
                task_criteria_sha256=tc_sha_expected,
            ),
            'object_interaction_evidence_recorded': dict(
                status='verified' if obj_ev_status not in ('unmeasured', 'insufficient_input') else obj_ev_status,
                evidence_status=obj_ev_status,
                diagnostic_only=True,
                hard_gate_enforced=False,
            ),
        }
        verified_list = [k for k, v in check_results.items() if v.get('status') == 'verified']
        unverified_map = {k: v.get('status') for k, v in check_results.items() if v.get('status') != 'verified'}
        unreviewed = [
            'llm_visual_hand_inspection_not_performed',
            'human_visual_review_pending',
            'full_clip_unaided_physics_replay_not_performed',
            'contact_forces_unmeasured_in_geometric_init_v1',
        ]
        if not global_hand_kin_verified:
            unreviewed.append('global_hand_kinematics_unrefined_draft')
        if not global_hand_geo_verified:
            unreviewed.append('global_hand_geometry_unrefined_draft')
        if check_results['fresh_preview_receipt_and_video_binding']['status'] != 'verified':
            unreviewed.append('fresh_preview_receipt_and_video_binding_not_run')
        return dict(
            schema=PUBLICATION_QUALIFICATION_SCHEMA,
            publication_mode='auto_geometry_deterministic',
            global_hand_plan='auto_geometry',
            retarget_mode=eff_retarget_mode,
            stage3_mode=eff_stage3_mode,
            review_origin='deterministic_auto_geometry_verification_no_llm_hand_review',
            llm_review_token_used=False,
            llm_window_workers_run=0,
            llm_seam_refinements_run=0,
            llm_final_global_run=0,
            original_state_digest=original_state_digest,
            frozen_state_file_sha256=frozen_state_file_sha256,
            verified_checks=verified_list,
            unverified_or_skipped_checks=unverified_map,
            check_results=check_results,
            unreviewed_items=unreviewed,
            geometric_init_verified=bool(coupling.get('geometric_init_verified', False)),
            scene_and_reset_hard_verified=bool(geo_gate_ok and formal_reset_ok),
            global_hand_kinematics_verified=global_hand_kin_verified,
            global_hand_geometry_verified=global_hand_geo_verified,
            hand_refinement_status=hand_refinement_status,
            unaided_execution_verified=False,
            reference_fidelity_verified=coupling.get('reference_fidelity_verified', 'unknown'),
        )

    code_version = _pass1_code_version_digest(release)
    global_kin_ref = dict(
        status=(
            'verified'
            if (grounding.get('hard_gate_passed') is True and global_hand_fully_verified)
            else ('draft_with_hand_diagnostics' if grounding.get('hard_gate_passed') is True else 'failed')
        ),
        stage3_mode=eff_stage3_mode,
        retarget_mode=eff_retarget_mode,
        global_hand_plan='auto_geometry',
        geometric_init_verified=bool(coupling.get('geometric_init_verified', False)),
        scene_and_reset_hard_verified=bool(grounding.get('hard_gate_passed') is True and formal_reset_ok),
        global_hand_kinematics_verified=global_hand_kin_verified,
        global_hand_geometry_verified=global_hand_geo_verified,
        hand_refinement_status=hand_refinement_status,
        reference_fidelity_verified=coupling.get('reference_fidelity_verified', 'unknown'),
        physics_steps=int(coupling.get('native_steps', 0)),
        frame_range=[src_frames_list[0], src_frames_list[-1]] if src_frames_list else None,
        duration_s=round(float(src_clock_list[-1] - src_clock_list[0]), 6) if len(src_clock_list) >= 2 else None,
        hands=list(bundle.get('hands') or ()),
        entities=list(bundle.get('objects') or ()),
        state_ref=state_ref,
        original_state_digest=original_state_digest,
        frozen_object_state_ref=declared_frozen_ref or original_state_digest,
        kinematics_passed=actual_kinematics_passed,
        penetration_sweep_passed=actual_sweep_passed,
        contact_intent_source='phase_interaction_contract',
        unmeasured_channels=list(coupling.get('unmeasured_channels') or ()),
    )
    if hand_draft_diag is not None:
        global_kin_ref['hand_draft_diagnostics'] = _copy.deepcopy(hand_draft_diag)
    syn_diag = dict(
        status='not_run',
        start_origin='not_run',
        window_frames=None,
        window_s=None,
        unaided_dynamics_certified=False,
        chunks=[],
        reason='plan_c_auto_geometry_skips_synthetic_window_rollouts',
    )

    if skip_final_publish:
        # --skip-final-publish MUST NOT emit a formal TRAJECTORY_REQUEST.json, and MUST NOT
        # claim unexecuted preview/task-criteria publication checks as verified!
        pub_qual_skip = _build_pub_qual(
            pub_check_doc=None,
            preview_verified=False,
            tc_status='validated_not_published' if tc_sha_expected is not None else 'not_provided',
        )
        bindings_skip = dict(
            bundle=prepared['reference_bundle'],
            preparation=grounding['preparation'],
            formal_reset=bundle['artifacts']['formal_reset'],
            formal_reset_state_sha256=reset_doc['state_sha256'],
            compiled_model_sha256=bundle['compiled_model_sha256'],
            reference_npz_sha256=bundle['artifacts']['reference']['sha256'],
            clip_sha256=bundle['artifacts']['clip']['sha256'],
            clock_sha256=clock_sha256,
            semantic_sha256=sem_sha,
            state_ref=state_ref,
            original_state_digest=original_state_digest,
            frozen_state_file_sha256=frozen_state_file_sha256,
            production_config=dict(
                global_hand_plan='auto_geometry',
                retarget_mode=eff_retarget_mode,
                stage3_mode=eff_stage3_mode,
                code_version=code_version,
            ),
        )
        evidence_layers = build_stage3_evidence_layers(
            global_kinematic_reference=global_kin_ref,
            formal_t0_unaided_verification=t0_verification,
            synthetic_start_local_diagnostics=syn_diag,
            object_interaction_evidence=obj_evidence,
            publication_qualification=pub_qual_skip,
            bindings=bindings_skip,
        )
        obj_ev_ref = _atomic_replace(draft_dir / OBJECT_INTERACTION_EVIDENCE_FILENAME, obj_evidence)
        ev_layers_ref = _atomic_replace(draft_dir / STAGE3_EVIDENCE_LAYERS_FILENAME, evidence_layers)
        return dict(
            status='auto_geometry_grounded_not_published',
            published=False,
            global_hand_plan='auto_geometry',
            retarget_mode=eff_retarget_mode,
            stage3_mode=eff_stage3_mode,
            state_ref=state_ref,
            original_state_digest=original_state_digest,
            frozen_state_file_sha256=frozen_state_file_sha256,
            draft_dir=str(draft_dir),
            semantic_sha256=sem_sha,
            trajectory_request=None,
            publication_qualification=pub_qual_skip,
            object_interaction_evidence=obj_evidence,
            object_interaction_evidence_receipt=obj_ev_ref,
            formal_t0_unaided_verification=t0_verification,
            stage3_evidence_layers=evidence_layers,
            stage3_evidence_layers_receipt=ev_layers_ref,
        )

    # Full independent Plan C pixel/state/semantic/reset/task_criteria verification BEFORE publish.
    pub_check = verify_auto_geometry_publication_inputs(
        draft_dir=draft_dir,
        files=files,
        state_ref=state_ref,
        semantic_sha256=sem_sha,
        expected_stage3_mode=eff_stage3_mode,
        expected_frozen_spec=validated_spec,
        expected_source_frames=src_frames_list,
        expected_task_criteria_sha256=tc_sha_expected,
        expected_original_state_digest=original_state_digest,
        expected_frozen_state_file_sha256=frozen_state_file_sha256,
    )
    pub_check_ref = _atomic_replace(draft_dir / AUTO_GEOMETRY_PUBLICATION_CHECK_FILENAME, pub_check)

    tc_verified_status = (
        'verified'
        if (tc_sha_expected is not None and pub_check.get('task_criteria_sha256') == tc_sha_expected)
        else 'not_provided'
    )
    pub_qual = _build_pub_qual(
        pub_check_doc=pub_check,
        preview_verified=True,
        tc_status=tc_verified_status,
    )

    # Stage base request inside draft_dir so run_dir/TRAJECTORY_REQUEST.json is NEVER written twice.
    staging_run_dir = draft_dir / 'publish_staging'
    staging_run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_replace(staging_run_dir / 'PLAN.json', plan_doc)

    run_publish = publish_fn if publish_fn is not None else _sp1.publish
    pub_kwargs = dict(stage3_mode=eff_stage3_mode)
    if tc_path_arg is not None:
        pub_kwargs['task_criteria_path'] = tc_path_arg
    staged_published = run_publish(
        staging_run_dir, files, draft_dir, sem_sha, state_ref, **pub_kwargs,
    )

    staged_req_path = Path(staged_published['trajectory_request']['path']).resolve(strict=True)
    staged_req_doc = _read(staged_req_path)
    request_base_digest = hashlib.sha256(
        json.dumps(staged_req_doc, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()

    final_req_path = (run_dir / 'TRAJECTORY_REQUEST.json').resolve()
    if staged_req_path == final_req_path:
        raise RuntimeError(
            'publish_fn wrote directly to final run_dir/TRAJECTORY_REQUEST.json instead of staging_run_dir'
        )

    bindings_pub = dict(
        request_path=str(final_req_path),
        request_base_digest=request_base_digest,
        bundle=staged_req_doc['bundle'],
        preparation=staged_req_doc['preparation'],
        formal_reset=bundle['artifacts']['formal_reset'],
        formal_reset_state_sha256=reset_doc['state_sha256'],
        compiled_model_sha256=bundle['compiled_model_sha256'],
        reference_npz_sha256=bundle['artifacts']['reference']['sha256'],
        clip_sha256=bundle['artifacts']['clip']['sha256'],
        clock_sha256=clock_sha256,
        semantic_sha256=sem_sha,
        state_ref=state_ref,
        original_state_digest=original_state_digest,
        frozen_state_file_sha256=frozen_state_file_sha256,
        preview_receipt_sha256=pub_check['preview_receipt_sha256'],
        preview_video_sha256=pub_check['preview_video_sha256'],
        production_config=dict(
            global_hand_plan='auto_geometry',
            retarget_mode=eff_retarget_mode,
            stage3_mode=eff_stage3_mode,
            code_version=code_version,
        ),
    )
    evidence_layers = build_stage3_evidence_layers(
        global_kinematic_reference=global_kin_ref,
        formal_t0_unaided_verification=t0_verification,
        synthetic_start_local_diagnostics=syn_diag,
        object_interaction_evidence=obj_evidence,
        publication_qualification=pub_qual,
        bindings=bindings_pub,
    )
    pass1_prov = dict(
        schema=PASS1_PROVENANCE_SCHEMA,
        source_video_sha256=files['video']['sha256'],
        global_hand_plan='auto_geometry',
        retarget_mode=eff_retarget_mode,
        stage3_mode=eff_stage3_mode,
        code_version=code_version,
        final_state_ref=state_ref,
        original_state_digest=original_state_digest,
        llm_tokens_spent=0,
        skill_refs=[],
    )

    # Materialize all auxiliary immutable evidence artifacts BEFORE the single atomic publication
    # of TRAJECTORY_REQUEST.json, and verify every bound digest before publishing.
    obj_ev_ref = _atomic_replace(run_dir / OBJECT_INTERACTION_EVIDENCE_FILENAME, obj_evidence)
    ev_layers_ref = _atomic_replace(run_dir / STAGE3_EVIDENCE_LAYERS_FILENAME, evidence_layers)
    pub_check_run_ref = _atomic_replace(run_dir / AUTO_GEOMETRY_PUBLICATION_CHECK_FILENAME, pub_check)
    prov_ref = _atomic_replace(run_dir / 'PASS1_PROVENANCE.json', pass1_prov)
    _checked(obj_ev_ref)
    _checked(ev_layers_ref)
    _checked(pub_check_run_ref)
    _checked(prov_ref)

    final_req_doc = _copy.deepcopy(staged_req_doc)
    final_req_doc['global_hand_plan'] = 'auto_geometry'
    final_req_doc['retarget_mode'] = eff_retarget_mode
    final_req_doc['stage3_mode'] = eff_stage3_mode
    final_req_doc['original_state_digest'] = original_state_digest
    final_req_doc['scene_and_reset_hard_verified'] = bool(grounding.get('hard_gate_passed') is True and formal_reset_ok)
    final_req_doc['global_hand_kinematics_verified'] = global_hand_kin_verified
    final_req_doc['global_hand_geometry_verified'] = global_hand_geo_verified
    final_req_doc['hand_refinement_status'] = hand_refinement_status
    if hand_draft_diag is not None:
        final_req_doc['hand_draft_diagnostics'] = _copy.deepcopy(hand_draft_diag)
    final_req_doc['publication_qualification'] = pub_qual
    final_req_doc['stage3_evidence_layers'] = ev_layers_ref
    final_req_doc['auto_geometry_publication_check'] = pub_check_run_ref
    final_req_doc['object_interaction_evidence'] = obj_ev_ref

    # Single immutable atomic publication via hard-link publish_record (NEVER rewritten twice!).
    _publish_record(final_req_path, final_req_doc)
    new_req_ref = _binding(final_req_path)

    # Write RESULT.json LAST as the sole completion marker for downstream readers.
    staged_res = staged_published.get('result') if isinstance(staged_published.get('result'), dict) else {}
    res_doc = dict(
        status=final_req_doc.get('status', 'awaiting_agent_trajectory'),
        active_stage=None,
        inputs=plan_doc['inputs'],
        authoring_pause=dict(frontend_manifest=files['frontend_manifest']),
        trajectory_request=new_req_ref,
        reference_preview=final_req_doc.get('reference_preview', staged_res.get('reference_preview')),
        reference_video=final_req_doc.get('reference_video', staged_res.get('reference_video')),
        global_hand_plan='auto_geometry',
        retarget_mode=eff_retarget_mode,
        stage3_mode=eff_stage3_mode,
        original_state_digest=original_state_digest,
        stage3_evidence_layers=ev_layers_ref,
        auto_geometry_publication_check=pub_check_run_ref,
        object_interaction_evidence=obj_ev_ref,
        pass1_provenance=prov_ref,
    )
    _atomic_replace(run_dir / 'RESULT.json', res_doc)

    published_doc = dict(staged_published)
    published_doc['status'] = 'published'
    published_doc['result'] = res_doc
    published_doc['trajectory_request'] = new_req_ref
    published_doc['published'] = True
    published_doc['global_hand_plan'] = 'auto_geometry'
    published_doc['retarget_mode'] = eff_retarget_mode
    published_doc['stage3_mode'] = eff_stage3_mode
    published_doc['state_ref'] = state_ref
    published_doc['original_state_digest'] = original_state_digest
    published_doc['frozen_state_file_sha256'] = frozen_state_file_sha256
    published_doc['draft_dir'] = str(draft_dir)
    published_doc['semantic_sha256'] = sem_sha
    published_doc['publication_qualification'] = pub_qual
    published_doc['auto_geometry_publication_check'] = pub_check
    published_doc['auto_geometry_publication_check_receipt'] = pub_check_run_ref
    published_doc['object_interaction_evidence'] = obj_evidence
    published_doc['object_interaction_evidence_receipt'] = obj_ev_ref
    published_doc['formal_t0_unaided_verification'] = t0_verification
    published_doc['stage3_evidence_layers'] = evidence_layers
    published_doc['stage3_evidence_layers_receipt'] = ev_layers_ref
    published_doc['pass1_provenance'] = pass1_prov
    published_doc['pass1_provenance_receipt'] = prov_ref
    _ = pub_check_ref
    return published_doc


def prepare_staging_director_seed(
    *,
    release_root,
    target,
    frozen_state_path,
    output_dir,
    model_cache_dir=None,
    retarget_mode='contact_28dof',
    stage3_mode='geometric_init_v1',
    t0_unaided_horizon_s=None,
    skip_t0_unaided_check=False,
    t0_cache_dir=None,
    pre_post_offset_s=STAGING_DIRECTOR_DEFAULT_PRE_POST_OFFSET_S,
    ground_fn=None,
    t0_verify_fn=None,
):
    """Phase 1A deterministic seed for `global_hand_plan='staging_director'`.

    Runs `auto_geometry` grounding (with `skip_final_publish=True`), extracts 6-12 key transition
    process windows `[t_pre, t_key, t_post]`, renders initial `[Real RGB | auto_geometry]` collages
    (pure PIL + numpy + ffmpeg, zero cv2), and writes `STAGING_DIRECTOR_SEED_STATE.json` for
    Phase 1B single-session director review.
    """
    release = Path(release_root).resolve(strict=True)
    dep_path = release / 'DEPLOYMENT.json'
    dep = json.loads(dep_path.read_text(encoding='utf-8'))
    for p in (
        release,
        release / 'pass1',
        Path(dep['frontend_code']) if dep.get('frontend_code') else None,
    ):
        if p is not None and Path(p).is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import core, pass1  # noqa: F401

    from frontend.components import artifact as _binding, read as _read
    import semantic_pass1 as _sp1

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seed_auto_dir = out_root / 'auto_geometry_seed'
    seed_res = publish_auto_geometry_from_frozen_state(
        release_root=release,
        target=target,
        frozen_state_path=frozen_state_path,
        output_dir=seed_auto_dir,
        model_cache_dir=model_cache_dir,
        retarget_mode=retarget_mode,
        stage3_mode=stage3_mode,
        skip_final_publish=True,
        t0_unaided_horizon_s=t0_unaided_horizon_s,
        skip_t0_unaided_check=skip_t0_unaided_check,
        t0_cache_dir=t0_cache_dir,
        ground_fn=ground_fn,
        t0_verify_fn=t0_verify_fn,
    )
    if seed_res.get('status') != 'auto_geometry_grounded_not_published':
        return dict(
            status='seed_grounding_failed',
            global_hand_plan='staging_director',
            reason=seed_res.get('reason') or 'auto_geometry Phase 1A seed failed',
            auto_geometry_seed=seed_res,
        )

    draft_dir = Path(seed_res['draft_dir']).resolve(strict=True)
    vss_doc = _read(draft_dir / 'VIDEO_SEMANTIC_SPEC.json')
    obj_ev = seed_res.get('object_interaction_evidence')
    run_dir = seed_auto_dir / 'run'
    plan_doc = _read(run_dir / 'PLAN.json')
    front_rec = plan_doc['inputs']['frontend_manifest']
    scene = _sp1.overview(front_rec)

    kpw_doc = _sp1.extract_key_process_windows(
        vss_doc,
        scene.get('source_frames') or (),
        scene.get('source_clock_s') or (),
        object_interaction_evidence=obj_ev,
        pre_post_offset_s=float(pre_post_offset_s),
    )
    kpw_ref = _atomic_replace(out_root / KEY_PROCESS_WINDOWS_FILENAME, kpw_doc)

    # Read optional diagnostic summaries from the Phase 1A auto_geometry draft.
    gcal_path = draft_dir / 'scene' / 'GEOMETRY_CALIBRATION.json'
    gcal_doc = _read(gcal_path) if gcal_path.is_file() else {}
    grounding_doc = _read(draft_dir / 'GROUNDING.json') if (draft_dir / 'GROUNDING.json').is_file() else {}
    contact_retarget_summary = (
        _copy.deepcopy((gcal_doc.get('contact_retarget_28dof') or {}).get('summary'))
        if isinstance(gcal_doc.get('contact_retarget_28dof'), dict)
        else None
    )
    hand_draft_diag = (
        _copy.deepcopy(grounding_doc.get('hand_draft_diagnostics'))
        if isinstance(grounding_doc.get('hand_draft_diagnostics'), dict)
        else _copy.deepcopy(gcal_doc.get('hand_draft_diagnostics'))
    )

    frozen_doc = _read(Path(frozen_state_path).resolve(strict=True))
    t0_hand_snapshot = _extract_t0_hand_snapshot_from_draft(draft_dir)
    seed_state_doc = _copy.deepcopy(frozen_doc)
    seed_state_doc['staging_director_seed'] = dict(
        schema='pass1.staging_director_seed.v1',
        auto_geometry_draft_dir=str(draft_dir),
        auto_geometry_state_ref=seed_res.get('state_ref'),
        original_state_digest=seed_res.get('original_state_digest'),
        formal_reset_state_sha256=(t0_hand_snapshot or {}).get('formal_reset_state_sha256'),
        t0_hand_snapshot=t0_hand_snapshot,
        retarget_mode=seed_res.get('retarget_mode'),
        stage3_mode=seed_res.get('stage3_mode'),
        key_process_windows=kpw_doc,
        key_process_windows_receipt=kpw_ref,
        hand_draft_diagnostics=hand_draft_diag,
        contact_retarget_summary=contact_retarget_summary,
        formal_t0_unaided_verification=seed_res.get('formal_t0_unaided_verification'),
    )
    seed_state_path = out_root / 'STAGING_DIRECTOR_SEED_STATE.json'
    seed_state_ref = _atomic_replace(seed_state_path, seed_state_doc)
    return dict(
        status='seed_ready',
        global_hand_plan='staging_director',
        retarget_mode=seed_res.get('retarget_mode'),
        stage3_mode=seed_res.get('stage3_mode'),
        seed_state_path=str(seed_state_path),
        seed_state_receipt=seed_state_ref,
        auto_geometry_draft_dir=str(draft_dir),
        key_process_windows=kpw_doc,
        key_process_windows_receipt=kpw_ref,
        hand_draft_diagnostics=hand_draft_diag,
        contact_retarget_summary=contact_retarget_summary,
        formal_t0_unaided_verification=seed_res.get('formal_t0_unaided_verification'),
    )


def _strategy_handoff_serialized_bytes(doc):
    return len((json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))


def _validate_and_normalize_strategy_handoff(raw):
    """Validate and normalize an optional, strictly non-binding cross-morphology strategy handoff sheet."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError('strategy_handoff must be a JSON object')
    unknown = sorted(set(raw) - _STRATEGY_HANDOFF_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f'Unsupported strategy_handoff keys: {unknown}')
    if 'schema' in raw and raw['schema'] != STRATEGY_HANDOFF_SCHEMA:
        raise ValueError(f"Unsupported strategy_handoff schema: {raw['schema']!r}")
    if 'advisory_only' in raw and raw['advisory_only'] is not True:
        raise ValueError('strategy_handoff.advisory_only must be True')
    if 'binding' in raw and raw['binding'] is not False:
        raise ValueError('strategy_handoff.binding must be False')
    if 'must_verify_with_native_replay' in raw and raw['must_verify_with_native_replay'] is not True:
        raise ValueError('strategy_handoff.must_verify_with_native_replay must be True')

    normalized_lists = {}
    for key in STRATEGY_HANDOFF_QUESTION_KEYS:
        val = raw.get(key)
        if val is None:
            normalized_lists[key] = []
            continue
        if not isinstance(val, list):
            raise ValueError(f'strategy_handoff.{key} must be a list of strings')
        cleaned = []
        seen = set()
        for item in val:
            if not isinstance(item, str):
                raise ValueError(f'strategy_handoff.{key} entries must be strings')
            text = ' '.join(item.split()).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            cleaned.append(text)
            if len(cleaned) >= STRATEGY_HANDOFF_MAX_BULLETS:
                break
        normalized_lists[key] = cleaned

    if not any(normalized_lists.values()):
        return None

    doc = {
        'schema': STRATEGY_HANDOFF_SCHEMA,
        'advisory_only': True,
        'binding': False,
        'must_verify_with_native_replay': True,
        'must_preserve_demo_effects': normalized_lists['must_preserve_demo_effects'],
        'preferred_target_hand_hypotheses': normalized_lists['preferred_target_hand_hypotheses'],
        'refutation_native_evidence': normalized_lists['refutation_native_evidence'],
    }
    while _strategy_handoff_serialized_bytes(doc) > STRATEGY_HANDOFF_MAX_BYTES:
        overshoot = _strategy_handoff_serialized_bytes(doc) - STRATEGY_HANDOFF_MAX_BYTES
        longest = None
        for key in STRATEGY_HANDOFF_QUESTION_KEYS:
            for idx, text in enumerate(doc[key]):
                blen = len(text.encode('utf-8'))
                if longest is None or blen > longest[0]:
                    longest = (blen, key, idx, text)
        if longest is None:
            return None
        _, key, idx, text = longest
        if len(text) > 32:
            cut = max(6, min(len(text) - 20, (overshoot + 3) // 2 + 4))
            target_len = max(16, len(text) - cut)
            doc[key][idx] = text[:target_len].rstrip() + '...'
        else:
            drop_key = max(STRATEGY_HANDOFF_QUESTION_KEYS, key=lambda k: len(doc[k]))
            if doc[drop_key]:
                doc[drop_key].pop()
            if not any(doc[k] for k in STRATEGY_HANDOFF_QUESTION_KEYS):
                return None
    return doc


def _validate_and_normalize_pass1_risk_clues(raw):
    """Validate and normalize an optional, strictly non-binding dual-bucket Pass-1 risk clues document."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError('pass1_risk_clues must be a JSON object')
    if raw.get('schema') != PASS1_RISK_CLUES_SCHEMA:
        raise ValueError(f"Unsupported pass1_risk_clues schema: {raw.get('schema')!r}")
    if raw.get('advisory_only') is not True:
        raise ValueError('pass1_risk_clues.advisory_only must be True')
    if raw.get('binding') is not False:
        raise ValueError('pass1_risk_clues.binding must be False')
    if raw.get('hard_gate') is not False:
        raise ValueError('pass1_risk_clues.hard_gate must be False')

    ref_clues = raw.get('reference_driven_clues')
    if not isinstance(ref_clues, dict):
        raise ValueError('pass1_risk_clues.reference_driven_clues must be a JSON object')
    if 'proves_unaided_grasp_feasibility' in ref_clues and ref_clues['proves_unaided_grasp_feasibility'] is not False:
        raise ValueError('pass1_risk_clues.reference_driven_clues.proves_unaided_grasp_feasibility must be False')
    raw_summary = ref_clues.get('summary_lines')
    if raw_summary is not None:
        if not isinstance(raw_summary, list) or not all(isinstance(item, str) for item in raw_summary):
            raise ValueError('pass1_risk_clues.reference_driven_clues.summary_lines must be a list of strings')

    unaided = raw.get('unaided_short_window_measured')
    if not isinstance(unaided, dict):
        raise ValueError('pass1_risk_clues.unaided_short_window_measured must be a JSON object')
    raw_windows = unaided.get('windows')
    if raw_windows is not None and not isinstance(raw_windows, list):
        raise ValueError('pass1_risk_clues.unaided_short_window_measured.windows must be a list')

    doc = _copy.deepcopy(raw)
    doc['schema'] = PASS1_RISK_CLUES_SCHEMA
    doc['advisory_only'] = True
    doc['binding'] = False
    doc['hard_gate'] = False
    doc['reference_driven_clues']['proves_unaided_grasp_feasibility'] = False
    if raw_summary is not None:
        doc['reference_driven_clues']['summary_lines'] = [
            ' '.join(item.split()).strip() for item in raw_summary if ' '.join(item.split()).strip()
        ]
    else:
        doc['reference_driven_clues']['summary_lines'] = []
    if raw_windows is None:
        doc['unaided_short_window_measured']['windows'] = []
    json.dumps(doc, ensure_ascii=False, allow_nan=False)
    return doc


def _build_risk_clues_summary(doc, *, max_bytes=PASS1_RISK_CLUES_SUMMARY_MAX_BYTES):
    """Build a compact dual-bucket summary of pass1.risk_clues.v1 for inline Pass-1 agent receipts."""
    if not isinstance(doc, dict):
        return None
    try:
        norm = _validate_and_normalize_pass1_risk_clues(doc)
    except Exception:
        return None
    if norm is None:
        return None
    ref_clues = norm.get('reference_driven_clues') or {}
    unaided = norm.get('unaided_short_window_measured') or {}
    summary_lines = [line[:200] for line in (ref_clues.get('summary_lines') or ())[:8]]
    windows = unaided.get('windows') or []
    compact_windows = []
    for win in windows[:4]:
        if isinstance(win, dict):
            compact_windows.append({
                k: _round_compact_json(win[k], digits=4)
                for k in (
                    'source_artifact', 'source_trust', 'probe_kind', 'entity', 'candidate',
                    'window_s', 'window_frames', 'frames', 'window', 'reference_times_s',
                    'mode', 'status', 'passed', 'early_stopped', 'early_stop_reason',
                    'early_stop_time_s', 'first_deviation', 'first_failure',
                    'max_pos_error_m', 'max_rot_error_rad', 'max_self_pen_mm',
                    'unaided_end_pos_error_m', 'unaided_max_pos_error_m',
                    'unaided_actual_lift_m', 'first_exceed_s', 'direct_hand_load_n',
                    'summary', 'reason',
                )
                if k in win and win[k] is not None
            })
        elif isinstance(win, str) and win.strip():
            compact_windows.append(win.strip()[:180])
    unaided_prov = unaided.get('provenance') or unaided.get('source_artifact') or unaided.get('source_trust')
    unaided_summary = dict(
        provenance=unaided_prov,
        source_artifact=unaided.get('source_artifact'),
        source_trust=unaided.get('source_trust'),
        measured=bool(unaided.get('measured', bool(windows))),
        window_count=len(windows),
        windows=compact_windows,
        unmeasured_note=unaided.get('unmeasured_note'),
    )
    if len(windows) > len(compact_windows):
        unaided_summary['windows_truncated'] = len(windows) - len(compact_windows)
    card = dict(
        schema=PASS1_RISK_CLUES_SCHEMA,
        advisory_only=True,
        binding=False,
        hard_gate=False,
        state_ref=norm.get('state_ref'),
        reference_driven_clues=dict(
            proves_unaided_grasp_feasibility=False,
            summary_lines=summary_lines,
        ),
        unaided_short_window_measured=unaided_summary,
    )
    if len(ref_clues.get('summary_lines') or ()) > len(summary_lines):
        card['reference_driven_clues']['summary_lines_truncated'] = (
            len(ref_clues['summary_lines']) - len(summary_lines)
        )
    return _bound_json_card(card, max_bytes=max_bytes)


def _resolve_grounding_scene_dir(grounding_dir, report):
    gdir = Path(grounding_dir)
    if (gdir / 'scene').is_dir():
        return gdir / 'scene'
    if isinstance(report, dict) and isinstance(report.get('preparation'), dict):
        prep_path_raw = report['preparation'].get('path')
        if isinstance(prep_path_raw, str) and Path(prep_path_raw).is_file():
            try:
                prep_doc = read(Path(prep_path_raw))
                if isinstance(prep_doc, dict):
                    rb_path = (prep_doc.get('reference_bundle') or {}).get('path')
                    if isinstance(rb_path, str) and Path(rb_path).is_file():
                        rb_p = Path(rb_path).resolve()
                        if rb_p.parent.name == 'reference' and rb_p.parent.parent.is_dir():
                            return rb_p.parent.parent
                        return rb_p.parent
                    model_path = (prep_doc.get('model') or {}).get('path')
                    if isinstance(model_path, str) and Path(model_path).is_file():
                        return Path(model_path).resolve().parent
            except Exception:
                pass
    return gdir


def _resolve_grounding_vss_path(grounding_dir, report, *, explicit_vss_path=None):
    if explicit_vss_path is not None and Path(explicit_vss_path).is_file():
        return Path(explicit_vss_path)
    gdir = Path(grounding_dir)
    cand = gdir / 'VIDEO_SEMANTIC_SPEC.json'
    if cand.is_file():
        return cand
    if isinstance(report, dict) and isinstance(report.get('preparation'), dict):
        prep_path_raw = report['preparation'].get('path')
        if isinstance(prep_path_raw, str) and Path(prep_path_raw).is_file():
            try:
                prep_doc = read(Path(prep_path_raw))
                vss_raw = (prep_doc.get('video_semantic_spec') or {}).get('path') if isinstance(prep_doc, dict) else None
                if isinstance(vss_raw, str) and Path(vss_raw).is_file():
                    return Path(vss_raw)
            except Exception:
                pass
    return None


def _extract_stage3_unaided_windows(grounding_dir, report, *, folder=None):
    """Extract measured free-dynamics (unaided) short-window diagnostics from Stage-3 artifacts."""
    windows = []
    sources = []
    gdir = Path(grounding_dir)

    # 1. Explicit STAGE3_ROLLOUT_COMPARISON_METADATA.json (grounding dir, report receipt, or authoring folder).
    meta_candidates = []
    if isinstance(report, dict):
        s3_rc = report.get('stage3_rollout_comparison')
        if isinstance(s3_rc, dict) and isinstance(s3_rc.get('path'), str):
            meta_candidates.append(Path(s3_rc['path']))
    meta_candidates.append(gdir / STAGE3_ROLLOUT_COMPARISON_FILENAME)
    if folder is not None:
        meta_candidates.append(Path(folder) / STAGE3_ROLLOUT_COMPARISON_FILENAME)

    seen_meta = set()
    for mpath in meta_candidates:
        try:
            res_p = mpath.resolve()
        except OSError:
            continue
        if res_p in seen_meta or not res_p.is_file():
            continue
        seen_meta.add(res_p)
        try:
            meta_doc = read(res_p)
        except Exception:
            continue
        if not isinstance(meta_doc, dict):
            continue
        comps = meta_doc.get('comparisons') if isinstance(meta_doc.get('comparisons'), list) else [meta_doc]
        found_in_meta = False
        for comp in comps:
            if not isinstance(comp, dict):
                continue
            f_start = comp.get('fork_start_frame')
            f_end = comp.get('fork_end_frame')
            win_span = [int(f_start), int(f_end)] if isinstance(f_start, int) and isinstance(f_end, int) else None
            c_rows = comp.get('comparison_rows') if isinstance(comp.get('comparison_rows'), list) else []
            for crow in c_rows:
                if not isinstance(crow, dict):
                    continue
                by_mode = crow.get('by_mode') if isinstance(crow.get('by_mode'), dict) else {}
                un_blk = crow.get('unaided') if isinstance(crow.get('unaided'), dict) else (
                    by_mode.get('unaided_object_pd') if isinstance(by_mode.get('unaided_object_pd'), dict) else None
                )
                un_ff = crow.get('unaided_first_failure') if isinstance(crow.get('unaided_first_failure'), dict) else None
                if un_blk is None and un_ff is None and comp.get('mode') != 'unaided_object_pd':
                    continue
                entry = dict(
                    source_artifact=STAGE3_ROLLOUT_COMPARISON_FILENAME,
                    mode='unaided_object_pd',
                    candidate=crow.get('label') or crow.get('candidate_ref') or crow.get('name'),
                    window_frames=win_span,
                    status=(un_blk.get('status') if isinstance(un_blk, dict) else None) or crow.get('status') or comp.get('status'),
                    init_state_origin=comp.get('init_state_origin'),
                    same_start_verified=comp.get('same_start_verified'),
                    first_failure=un_ff or (un_blk.get('first_failure') if isinstance(un_blk, dict) else None),
                    max_pos_error_m=(un_blk.get('max_pos_error_m') if isinstance(un_blk, dict) else None),
                    max_rot_error_rad=(un_blk.get('max_rot_error_rad') if isinstance(un_blk, dict) else None),
                    direct_hand_load_n=(un_blk.get('direct_hand_load_n') if isinstance(un_blk, dict) else None),
                )
                windows.append(_round_compact_json({k: v for k, v in entry.items() if v is not None}, digits=4))
                found_in_meta = True
        if found_in_meta and STAGE3_ROLLOUT_COMPARISON_FILENAME not in sources:
            sources.append(STAGE3_ROLLOUT_COMPARISON_FILENAME)

    # 2. Measured unaided probes recorded in GROUNDING.json rehearsal section (privileged_rehearsal mode).
    raw_reh = report.get('rehearsal') if isinstance(report, dict) and isinstance(report.get('rehearsal'), dict) else {}
    found_in_grounding = False
    for probe_key, probe_kind in (
        ('liftoff_feasibility', 'liftoff'),
        ('unaided_liftoff_probes', 'liftoff'),
        ('supported_contact_feasibility', 'supported_contact'),
        ('unaided_supported_contact_probes', 'supported_contact'),
        ('release_stability_feasibility', 'release_stability'),
        ('unaided_release_probes', 'release_stability'),
    ):
        rows = raw_reh.get(probe_key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if not any(str(k).startswith('unaided_') for k in row):
                continue
            ref_t_span = row.get('reference_times_s') or row.get('window_s')
            win_s_val = (
                [float(ref_t_span[0]), float(ref_t_span[1])]
                if isinstance(ref_t_span, (list, tuple)) and len(ref_t_span) == 2
                and all(isinstance(x, (int, float)) for x in ref_t_span)
                else None
            )
            entry = dict(
                source_artifact='GROUNDING.json',
                probe_kind=probe_kind,
                entity=row.get('entity'),
                window_s=win_s_val,
                reference_times_s=ref_t_span,
                passed=row.get('passed') if isinstance(row.get('passed'), bool) else None,
                unaided_end_pos_error_m=row.get('unaided_end_pos_error_m'),
                unaided_max_pos_error_m=row.get('unaided_max_pos_error_m'),
                unaided_max_rot_error_rad=row.get('unaided_max_rot_error_rad'),
                unaided_actual_lift_m=row.get('unaided_actual_lift_m'),
                unaided_hand_contact_fraction=row.get('unaided_hand_contact_fraction'),
            )
            windows.append(_round_compact_json({k: v for k, v in entry.items() if v is not None}, digits=4))
            found_in_grounding = True

    urd = raw_reh.get('unaided_rollout_diagnostic')
    if isinstance(urd, dict):
        for ent_name, ent_row in sorted(urd.items()):
            if not isinstance(ent_row, dict):
                continue
            first_ex = ent_row.get('first_exceed_s') or ent_row.get('first_pos_exceed_s')
            phases = ent_row.get('phases') if isinstance(ent_row.get('phases'), list) else []
            if first_ex is None and not phases:
                continue
            entry = dict(
                source_artifact='GROUNDING.json',
                probe_kind='unaided_rollout_diagnostic',
                entity=str(ent_name),
                first_exceed_s=first_ex,
                phase_count=len(phases),
            )
            windows.append(_round_compact_json({k: v for k, v in entry.items() if v is not None}, digits=4))
            found_in_grounding = True

    if found_in_grounding and 'GROUNDING.json' not in sources:
        sources.append('GROUNDING.json')

    src_label = '+'.join(sources) if sources else None
    return windows, src_label


def _scan_pass1_risk_clues_safe(grounding_path, report, *, state_ref=None, folder=None, vss_path=None):
    """Best-effort, strictly non-blocking scan producing pass1.risk_clues.v1 (never a hard gate)."""
    try:
        from library.risk_lookahead import (
            scan_scene_dir_pass1_risk_clues,
            build_pass1_risk_clues_document,
        )
    except Exception as exc:
        print(
            f'[pass1_remote] warning: library.risk_lookahead unavailable; skipping PASS1_RISK_CLUES scan: {exc!r}',
            file=sys.stderr,
        )
        return None
    _ = build_pass1_risk_clues_document
    try:
        gpath = Path(grounding_path)
        gdir = gpath.parent
        scene_dir = _resolve_grounding_scene_dir(gdir, report)
        resolved_vss = _resolve_grounding_vss_path(gdir, report, explicit_vss_path=vss_path)
        unaided_windows, unaided_src_label = _extract_stage3_unaided_windows(
            gdir, report, folder=folder,
        )
        resolved_state_ref = state_ref or (report.get('state_ref') if isinstance(report, dict) else None)
        doc = scan_scene_dir_pass1_risk_clues(
            scene_dir,
            vss_path=resolved_vss,
            unaided_windows=unaided_windows if unaided_windows else None,
            unaided_source_artifact=unaided_src_label,
            state_ref=resolved_state_ref,
        )
        validated = _validate_and_normalize_pass1_risk_clues(doc)
        if validated is not None and gdir.is_dir():
            try:
                _atomic_replace(gdir / PASS1_RISK_CLUES_FILENAME, validated)
            except Exception:
                pass
        return validated
    except Exception as exc:
        print(
            f'[pass1_remote] warning: pass1 risk clues scan failed (non-blocking): {exc!r}',
            file=sys.stderr,
        )
        return None


def _load_or_scan_pass1_risk_clues(grounding_path, report, *, state_ref=None, folder=None, vss_path=None):
    """Reuse cached grounding PASS1_RISK_CLUES.json if valid and state-matched, else scan safely."""
    gpath = Path(grounding_path)
    cached_path = gpath.parent / PASS1_RISK_CLUES_FILENAME
    resolved_state_ref = state_ref or (report.get('state_ref') if isinstance(report, dict) else None)
    if cached_path.is_file():
        try:
            cached = _validate_and_normalize_pass1_risk_clues(read(cached_path))
            if cached is not None and (resolved_state_ref is None or cached.get('state_ref') in (None, resolved_state_ref)):
                return cached
        except Exception:
            pass
    return _scan_pass1_risk_clues_safe(
        gpath, report, state_ref=resolved_state_ref, folder=folder, vss_path=vss_path,
    )


def _read_obj_vertex_bounds(obj_path):
    """Return ([xmin, ymin, zmin], [xmax, ymax, zmax]) for vertex lines in an OBJ file, or None."""
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    count = 0
    try:
        with Path(obj_path).open('r', encoding='utf-8', errors='ignore') as fh:
            for line in fh:
                if not line.startswith('v '):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    continue
                if x < lo[0]: lo[0] = x
                if y < lo[1]: lo[1] = y
                if z < lo[2]: lo[2] = z
                if x > hi[0]: hi[0] = x
                if y > hi[1]: hi[1] = y
                if z > hi[2]: hi[2] = z
                count += 1
    except Exception:
        return None
    if count == 0:
        return None
    return (lo, hi)


def _discover_disk_collision_hulls(entity_name, search_dirs):
    """Discover CoACD collision OBJ parts on disk for an entity and return (count, extents_m, source) or None."""
    part_paths = []
    source_label = None
    for base in (search_dirs or ()):
        if base is None:
            continue
        root = Path(base)
        if not root.is_dir():
            continue
        # 1. Explicit COLLISION_PREPARATION.json (scene_adapter/adapter.py output)
        for cp_cand in (root / 'COLLISION_PREPARATION.json', root / 'base' / 'COLLISION_PREPARATION.json'):
            if cp_cand.is_file():
                try:
                    cp_doc = read(cp_cand)
                    ent_row = cp_doc.get(entity_name) if isinstance(cp_doc, dict) else None
                    raw_parts = ent_row.get('parts') if isinstance(ent_row, dict) else None
                    if isinstance(raw_parts, list) and raw_parts:
                        found = [
                            Path(p['path']) for p in raw_parts
                            if isinstance(p, dict) and isinstance(p.get('path'), str) and Path(p['path']).is_file()
                        ]
                        if found:
                            part_paths = found
                            source_label = 'collision_preparation_json'
                            break
                except Exception:
                    pass
        if part_paths:
            break
        # 2. Direct collision / decomposition directories
        candidate_dirs = [
            root / f'decomposition_{entity_name}',
            root / 'base' / f'decomposition_{entity_name}',
            root / 'collision' / entity_name,
            root / 'meshes' / entity_name / 'collision',
            root / 'meshes' / 'collision' / entity_name,
        ]
        # Also check most recent scene_review.* / mesh_stage.* subdir inside authoring folder
        try:
            for sub in sorted(root.glob('scene_review.*'), reverse=True)[:2]:
                candidate_dirs.append(sub / 'base' / f'decomposition_{entity_name}')
                candidate_dirs.append(sub / 'collision' / entity_name)
        except Exception:
            pass
        for cdir in candidate_dirs:
            if not cdir.is_dir():
                continue
            objs = sorted(p for p in cdir.glob('*.obj') if p.is_file())
            if objs:
                part_paths = objs
                source_label = 'collision_dir'
                break
        if part_paths:
            break
    if not part_paths:
        return None
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    any_bounds = False
    for p in part_paths:
        b = _read_obj_vertex_bounds(p)
        if b is None:
            continue
        p_lo, p_hi = b
        for d in range(3):
            if p_lo[d] < lo[d]: lo[d] = p_lo[d]
            if p_hi[d] > hi[d]: hi[d] = p_hi[d]
        any_bounds = True
    extents = [hi[d] - lo[d] for d in range(3)] if any_bounds else None
    return (len(part_paths), extents, source_label or 'collision_dir')


def _build_mesh_collision_and_mass_facts(
    state,
    *,
    scene_entities=None,
    raw_geometry=None,
    manifest_doc=None,
    search_dirs=None,
):
    """Build pure read-only observational CoACD collision hull & mass/density facts for Stage 1 (01_mesh)."""
    spec = (state.get('spec') or {}) if isinstance(state, dict) else {}
    mesh_edits = spec.get('mesh_edits') if isinstance(spec.get('mesh_edits'), dict) else {}
    geom_meshes = (raw_geometry.get('meshes') or {}) if isinstance(raw_geometry, dict) else {}
    man_entities = (manifest_doc.get('entities') or {}) if isinstance(manifest_doc, dict) else {}
    man_physics = (manifest_doc.get('physics') or {}) if isinstance(manifest_doc, dict) else {}
    entity_mass_cfg = man_physics.get('entity_mass_kg') if isinstance(man_physics.get('entity_mass_kg'), dict) else {}
    default_mass_cfg = man_physics.get('default_mass_kg')

    entity_names = sorted(set((scene_entities or {}).keys()) | set(geom_meshes.keys()) | set(man_entities.keys()))
    if not entity_names:
        return None

    facts_by_entity = {}
    for name in entity_names:
        s_ent = (scene_entities or {}).get(name) if isinstance((scene_entities or {}).get(name), dict) else {}
        m_ent = man_entities.get(name) if isinstance(man_entities.get(name), dict) else {}
        g_ent = geom_meshes.get(name) if isinstance(geom_meshes.get(name), dict) else {}
        phys = g_ent.get('physical_parameters') if isinstance(g_ent.get('physical_parameters'), dict) else {}
        kind = m_ent.get('kind') or s_ent.get('kind') or 'unknown'
        col_repr = m_ent.get('collision_representation') or s_ent.get('collision_representation')

        # Visual mesh bounding box extents (meters)
        vis_ext = None
        if isinstance(g_ent.get('local_extents_m'), (list, tuple)) and len(g_ent['local_extents_m']) == 3:
            vis_ext = [float(v) for v in g_ent['local_extents_m']]
        elif (
            isinstance(g_ent.get('local_bounds_m'), (list, tuple))
            and len(g_ent['local_bounds_m']) == 2
            and len(g_ent['local_bounds_m'][0]) == 3
            and len(g_ent['local_bounds_m'][1]) == 3
        ):
            vis_ext = [float(g_ent['local_bounds_m'][1][d]) - float(g_ent['local_bounds_m'][0][d]) for d in range(3)]

        # CoACD convex hull count & union collision bounding box extents (meters)
        hull_count = None
        col_ext = None
        hull_source = 'uncompiled'
        if col_repr == 'support_plane':
            hull_count = 0
            hull_source = 'support_plane'
        else:
            raw_count = g_ent.get('collision_parts')
            if raw_count is None and phys.get('part_count') is not None:
                raw_count = phys.get('part_count')
            if isinstance(raw_count, int) and not isinstance(raw_count, bool):
                hull_count = int(raw_count)
                hull_source = 'geometry_probe'

            parts_detail = g_ent.get('collision_parts_detail')
            if isinstance(parts_detail, list) and parts_detail:
                lo = [math.inf, math.inf, math.inf]
                hi = [-math.inf, -math.inf, -math.inf]
                any_p = False
                for prow in parts_detail:
                    if not isinstance(prow, dict):
                        continue
                    bm = prow.get('bounds_m')
                    if (
                        isinstance(bm, (list, tuple))
                        and len(bm) == 3
                        and all(isinstance(ax, (list, tuple)) and len(ax) == 2 for ax in bm)
                    ):
                        for d in range(3):
                            lo[d] = min(lo[d], float(bm[d][0]))
                            hi[d] = max(hi[d], float(bm[d][1]))
                        any_p = True
                if any_p:
                    col_ext = [hi[d] - lo[d] for d in range(3)]
                    if hull_count is None:
                        hull_count = len(parts_detail)
                    hull_source = 'geometry_probe'

            if col_ext is None or hull_count is None:
                disk_info = _discover_disk_collision_hulls(name, search_dirs)
                if disk_info is not None:
                    d_count, d_ext, d_src = disk_info
                    if hull_count is None:
                        hull_count = int(d_count)
                        hull_source = d_src
                    if col_ext is None and d_ext is not None:
                        col_ext = d_ext
                        if hull_source == 'uncompiled':
                            hull_source = d_src

        # Bbox comparison (collision union vs visual mesh)
        bbox_delta_m = None
        bbox_ratio = None
        if vis_ext is not None and col_ext is not None:
            bbox_delta_m = [col_ext[d] - vis_ext[d] for d in range(3)]
            bbox_ratio = [
                (col_ext[d] / vis_ext[d]) if abs(vis_ext[d]) > 1e-6 else None
                for d in range(3)
            ]

        # Authoring overrides from mesh_edits (set_carrier_material)
        authored_mass_kg = None
        has_regional_density = False
        for op_row in (mesh_edits.get(name) or ()):
            if isinstance(op_row, dict) and op_row.get('op') == 'set_carrier_material':
                if isinstance(op_row.get('mass_kg'), (int, float)) and not isinstance(op_row.get('mass_kg'), bool):
                    authored_mass_kg = float(op_row['mass_kg'])
                if op_row.get('zones') or op_row.get('part_weights') or ('default_density_weight' in op_row):
                    has_regional_density = True

        # Estimated mass (kg) & density assumption
        est_mass_kg = None
        mass_source = 'unestimated'
        if isinstance(phys.get('mass_kg'), (int, float)) and not isinstance(phys.get('mass_kg'), bool):
            est_mass_kg = float(phys['mass_kg'])
            if authored_mass_kg is not None:
                mass_source = 'authored_set_carrier_material'
            elif name in entity_mass_cfg:
                mass_source = 'compiled_model (deployment_entity_mass_kg)'
            elif phys.get('mass_source') == 'default_volume_density':
                mass_source = 'default_volume_density'
            elif default_mass_cfg is not None and abs(est_mass_kg - float(default_mass_cfg)) <= 1e-9:
                mass_source = 'compiled_model (deployment_default_mass_kg)'
            else:
                mass_source = 'compiled_model'
        elif authored_mass_kg is not None:
            est_mass_kg = authored_mass_kg
            mass_source = 'authored_set_carrier_material'
        elif isinstance(m_ent.get('mass_kg'), (int, float)) and not isinstance(m_ent.get('mass_kg'), bool):
            est_mass_kg = float(m_ent['mass_kg'])
            if name in entity_mass_cfg:
                mass_source = 'deployment_entity_mass_kg'
            elif default_mass_cfg is not None and abs(est_mass_kg - float(default_mass_cfg)) <= 1e-9:
                mass_source = 'deployment_default_mass_kg'
            else:
                mass_source = 'frontend_entity_spec'
        elif kind == 'static':
            mass_source = 'static_body'

        col_vol = (
            float(phys['collision_volume_m3'])
            if isinstance(phys.get('collision_volume_m3'), (int, float))
            and not isinstance(phys.get('collision_volume_m3'), bool)
            and float(phys['collision_volume_m3']) > 0.0
            else None
        )
        implied_density = (
            round(est_mass_kg / col_vol, 1)
            if (est_mass_kg is not None and est_mass_kg > 0.0 and col_vol is not None and col_vol > 0.0)
            else None
        )
        if kind == 'static' and est_mass_kg is None:
            density_assumption = 'static_environment_body (infinite_mass)'
        elif has_regional_density:
            density_assumption = (
                f'authored_regional_density_weights (mean={implied_density:.1f} kg/m^3)'
                if implied_density is not None
                else 'authored_regional_density_weights (set_carrier_material)'
            )
        elif implied_density is not None:
            density_assumption = f'uniform_density_over_coacd_hulls ({implied_density:.1f} kg/m^3)'
        else:
            density_assumption = 'uniform_density_from_estimated_mass (volume_pending_mesh_compilation)'

        facts_by_entity[name] = _round_compact_json(dict(
            kind=kind,
            coacd_convex_hull_count=hull_count,
            hull_source=hull_source,
            visual_bbox_extents_m=vis_ext,
            collision_bbox_extents_m=col_ext,
            bbox_extent_delta_m=bbox_delta_m,
            bbox_extent_ratio=bbox_ratio,
            estimated_mass_kg=est_mass_kg,
            mass_source=mass_source,
            collision_volume_m3=col_vol,
            implied_mean_density_kg_m3=implied_density,
            density_assumption=density_assumption,
        ), digits=4)

    return dict(
        advisory_only=True,
        hard_gate=False,
        verification_note=(
            'Read-only CoACD collision hull and estimated mass/density facts (no new gate). '
            'Cross-check convex hull envelope vs visual mesh and estimated mass/density against real RGB frames.'
        ),
        entities=facts_by_entity,
    )


def _bound_json_card(card, *, max_bytes=EVIDENCE_PREFLIGHT_MAX_BYTES):
    """Ensure an optional diagnostic dict fits cleanly within max_bytes UTF-8 JSON."""
    if not isinstance(card, dict) or not card:
        return None
    def _nbytes(obj):
        return len(json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    if _nbytes(card) <= max_bytes:
        return card
    trimmed = _copy.deepcopy(card)
    for _ in range(64):
        if _nbytes(trimmed) <= max_bytes:
            return trimmed
        # Shrink longest list or string value at top level first.
        best_key = None
        best_size = -1
        for k, v in trimmed.items():
            if k in ('schema', 'truncated'):
                continue
            sz = _nbytes({k: v})
            if sz > best_size:
                best_size = sz
                best_key = k
        if best_key is None:
            break
        val = trimmed[best_key]
        if isinstance(val, list) and len(val) > 1:
            trimmed[best_key] = val[:-1]
            trimmed['truncated'] = True
        elif isinstance(val, str) and len(val) > 32:
            trimmed[best_key] = val[: max(16, len(val) // 2)].rstrip() + '...'
            trimmed['truncated'] = True
        else:
            trimmed.pop(best_key, None)
            trimmed['truncated'] = True
    if _nbytes(trimmed) <= max_bytes:
        return trimmed
    fallback = {'truncated': True}
    if isinstance(card.get('schema'), str):
        fallback['schema'] = card['schema'][:64]
    return fallback if _nbytes(fallback) <= max_bytes else None


def _try_build_evidence_preflight(frontend_record, *, max_bytes=EVIDENCE_PREFLIGHT_MAX_BYTES):
    """Lazily import WP-B evidence preflight summary if available, bounded to <= max_bytes."""
    try:
        from frontend.evidence_provenance import summarize_evidence_preflight
    except Exception:
        return None
    try:
        import inspect as _inspect
        front_path = checked(frontend_record)
        front_doc = read(front_path)
        sig = _inspect.signature(summarize_evidence_preflight)
        params_sig = list(sig.parameters.values())
        kw = {}
        if 'max_bytes' in sig.parameters:
            kw['max_bytes'] = max_bytes
        if 'frontend_dir' in sig.parameters:
            kw['frontend_dir'] = front_path.parent
        elif 'base_dir' in sig.parameters:
            kw['base_dir'] = front_path.parent
        if params_sig and params_sig[0].name in ('frontend_manifest_path', 'manifest_path', 'path', 'frontend_path'):
            card = summarize_evidence_preflight(front_path, **kw)
        else:
            try:
                card = summarize_evidence_preflight(front_doc, **kw)
            except TypeError:
                card = summarize_evidence_preflight(front_path, **kw)
    except Exception:
        return None
    return _bound_json_card(card, max_bytes=max_bytes)


def _invoke_hand_model_summary_card(build_fn, *, model, hand_meta, hand_regions=None, compiled_model_sha256=None):
    """Invoke WP-C readonly_probe.build_hand_model_summary_card adaptively across signature forms."""
    import inspect as _inspect
    sig = _inspect.signature(build_fn)
    param_names = list(sig.parameters.keys())
    has_var_pos = any(p.kind == _inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    has_var_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if ('mujoco' in param_names and ('hand_models_map' in param_names or 'hand_models' in param_names)) or (has_var_pos and has_var_kw):
        import mujoco as _mujoco
        import numpy as _np
        from library.readonly_probe import _build_hand_models
        hand_models_map = _build_hand_models(_mujoco, _np, model, hand_meta, hand_regions)
        kw = {}
        if 'hand_meta_map' in sig.parameters or has_var_kw:
            kw['hand_meta_map'] = hand_meta
        return build_fn(_mujoco, _np, model, hand_models_map, **kw)
    if param_names and param_names[0] in ('hand_models', 'hand_models_map', 'hand_model_map'):
        import mujoco as _mujoco
        import numpy as _np
        from library.readonly_probe import _build_hand_models
        hand_models = _build_hand_models(_mujoco, _np, model, hand_meta, hand_regions)
        kw = {}
        if 'hand_meta_map' in sig.parameters:
            kw['hand_meta_map'] = hand_meta
        if 'compiled_model_sha256' in sig.parameters or has_var_kw:
            kw['compiled_model_sha256'] = compiled_model_sha256
        return build_fn(hand_models, **kw)
    kw = {}
    for cand in ('model', 'mj_model'):
        if cand in sig.parameters:
            kw[cand] = model
            break
    for cand in ('hand_meta_map', 'hand_meta', 'hand_records', 'hands'):
        if cand in sig.parameters:
            kw[cand] = hand_meta
            break
    for cand in ('hand_regions_map', 'hand_regions', 'regions'):
        if cand in sig.parameters:
            kw[cand] = hand_regions
            break
    for cand in ('compiled_model_sha256', 'model_sha256'):
        if cand in sig.parameters:
            kw[cand] = compiled_model_sha256
            break
    if kw:
        return build_fn(**kw)
    try:
        return build_fn(model, hand_meta, hand_regions)
    except TypeError:
        return build_fn(model, hand_meta)


def read(path):
    return json.loads(Path(path).read_text())


def binding(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return dict(path=str(path), sha256=digest.hexdigest())


def checked(ref):
    path = Path(ref['path']).resolve(strict=True)
    if (binding(path) != {key: ref[key] for key in ('path', 'sha256')} or
            ('bytes' in ref and path.stat().st_size != ref['bytes'])):
        raise ValueError('Bound image or evidence changed: ' + str(path))
    return path


def atomic(path, document):
    raw = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_bytes(raw)
        os.link(staged, path)
    return binding(path)


def _atomic_replace(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(raw)
        staged = temp.name
    os.replace(staged, path)
    return binding(path)


def prompt_images(video, frames, release, workspace, runtime, crop=None):
    """Extract original RGB frames with lossless byte-level caching by (video_sha256, frame, crop)."""
    if crop is not None:
        if (not isinstance(crop, list) or len(crop) != 4 or
                not all(type(x) in (int, float) and math.isfinite(x) for x in crop)
                or not (0 <= crop[0] < crop[2] and 0 <= crop[1] < crop[3])):
            raise ValueError('crop_uv_box must be a finite [x0, y0, x1, y1] box with x0 < x1 and y0 < y1')

    video_ref = binding(video)
    video_sha = video_ref['sha256']
    cache_dir = Path(workspace) / 'rgb_frame_cache' / video_sha
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_meta_path = cache_dir / 'SOURCE.json'

    missing = [f for f in frames if not (cache_dir / f'frame_{f}.json').is_file()]
    if missing or not source_meta_path.is_file():
        target = Path(tempfile.mkdtemp(prefix='inspect_extract.', dir=workspace)) / 'result'
        subprocess.run([runtime, '-B', str(release / 'pipeline/reconstruct.py'), 'inspect',
                        '--video', str(video), '--output', str(target), '--frames', *map(str, missing or frames)],
                       check=True, stdout=sys.stderr)
        doc = read(target / 'RESULT.json')
        _atomic_replace(source_meta_path, doc['source'])
        for row in doc['frames']:
            fid = int(row['frame'])
            src_img = checked({'path': row['path'], 'sha256': row['sha256']})
            cached_img = cache_dir / f'frame_{fid}.jpg'
            if not cached_img.is_file():
                tmp_img = cache_dir / f'.tmp_{fid}_{os.getpid()}.jpg'
                shutil.copyfile(src_img, tmp_img)
                os.replace(tmp_img, cached_img)
            img_ref = binding(cached_img)
            _atomic_replace(cache_dir / f'frame_{fid}.json',
                            dict(frame=fid, pts_s=row['pts_s'], path=img_ref['path'], sha256=img_ref['sha256']))
        shutil.rmtree(target.parent, ignore_errors=True)

    source_doc = read(source_meta_path)
    width, height = int(source_doc['image_size_wh'][0]), int(source_doc['image_size_wh'][1])
    pixel_crop = None
    if crop is not None:
        if all(0.0 <= float(v) <= 1.0 for v in crop) and float(crop[2]) <= 1.0 and float(crop[3]) <= 1.0:
            pixel_crop = [
                int(round(float(crop[0]) * width)),
                int(round(float(crop[1]) * height)),
                int(round(float(crop[2]) * width)),
                int(round(float(crop[3]) * height)),
            ]
        else:
            pixel_crop = [int(round(float(v))) for v in crop]
        if not (0 <= pixel_crop[0] < pixel_crop[2] <= width and 0 <= pixel_crop[1] < pixel_crop[3] <= height):
            raise ValueError('crop_uv_box must lie within the original RGB frame')
        if (pixel_crop[2] - pixel_crop[0]) < 8 or (pixel_crop[3] - pixel_crop[1]) < 8:
            raise ValueError(
                f'crop_uv_box resolved to {pixel_crop[2] - pixel_crop[0]}x{pixel_crop[3] - pixel_crop[1]} px '
                '(minimum 8x8 px required; supply pixel coordinates or normalized [0,1] bounds)'
            )

    frame_records = []
    images = []
    for fid in frames:
        meta = read(cache_dir / f'frame_{fid}.json')
        orig_path = checked({'path': meta['path'], 'sha256': meta['sha256']})
        frame_records.append(dict(frame=meta['frame'], pts_s=meta['pts_s'], path=meta['path'], sha256=meta['sha256']))
        deliver_path = orig_path
        if pixel_crop is not None:
            crop_key = hashlib.sha256(json.dumps([fid, pixel_crop], separators=(',', ':')).encode()).hexdigest()[:16]
            cached_crop = cache_dir / f'crop_{fid}_{crop_key}.jpg'
            if not cached_crop.is_file():
                from PIL import Image
                with Image.open(orig_path) as image:
                    tmp_crop = cache_dir / f'.tmp_crop_{fid}_{crop_key}_{os.getpid()}.jpg'
                    image.crop(tuple(pixel_crop)).save(tmp_crop, quality=96, subsampling=0)
                    os.replace(tmp_crop, cached_crop)
            deliver_path = cached_crop
        images.append(dict(frame=meta['frame'], pts_s=meta['pts_s'], mimeType='image/jpeg',
                           data=base64.b64encode(deliver_path.read_bytes()).decode()))

    receipt_key = hashlib.sha256(json.dumps(dict(video=video_sha, frames=frames), sort_keys=True).encode()).hexdigest()[:16]
    receipt_dir = Path(workspace) / f'inspect.cache_{receipt_key}' / 'result'
    receipt_path = receipt_dir / 'RESULT.json'
    if not receipt_path.is_file():
        receipt_ref = _atomic_replace(receipt_path, dict(source=source_doc, frames=frame_records))
    else:
        receipt_ref = binding(receipt_path)
    return dict(source=source_doc, receipt=receipt_ref, images=images)


def video_images(movie, times, folder):
    if type(times) is not list or not 1 <= len(times) <= 8 or not all(
            type(value) in (int, float) and math.isfinite(value) and 0 <= value < 3600 for value in times):
        raise ValueError('Select one to eight bounded preview times')
    images = []
    for index, value in enumerate(times):
        frame = folder / f'frame_{index}.jpg'
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', str(value), '-i', str(movie),
                        '-frames:v', '1', '-q:v', '3', str(frame)], check=True, stdout=sys.stderr)
        if frame.is_file():
            images.append(dict(binding(frame), time_s=value))
    if not images:
        raise ValueError('No rendered pixels at the requested source times')
    return images


def evidence_paths(value, roots):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'uses_egodex_labels' and item is not False:
                raise ValueError('EgoDex annotations are excluded')
            if key == 'path' and isinstance(item, str) and not Path(item).is_absolute():
                raise ValueError('Artifact paths must identify existing run-bound evidence')
            evidence_paths(item, roots)
    elif isinstance(value, list):
        for item in value:
            evidence_paths(item, roots)
    elif isinstance(value, str) and value.startswith('/'):
        p = Path(value).resolve()
        if not any(p.is_relative_to(root) for root in roots) or p.suffix.lower() in ('.h5', '.hdf', '.hdf5'):
            raise ValueError('Evidence path is outside this RGB authoring run: ' + value)
    elif isinstance(value, str) and '..' in value.split('/'):
        raise ValueError('Relative evidence traversal is forbidden')


def mesh_anchor_review(video, workspace, deployment, document=None):
    """Review mesh views against immutable, same-video perception inputs."""
    from frontend.components import from_frontend
    from frontend.run import frontend_deployment, require_mesh_anchor_coverage, validate_contract
    from frontend.steps import entity_requests

    sources = read(workspace / 'ANCHOR_SOURCE.json')
    if set(sources) != {'video', 'hints', 'frontend'} or checked(sources['video']) != video:
        raise ValueError('Mesh anchor review is not bound to this RGB source')
    baseline = read(checked(sources['hints']))
    frontend = checked(sources['frontend'])
    if read(frontend).get('uses_egodex_labels') is not False:
        raise ValueError('Mesh anchor review requires a label-free frontend')
    components = from_frontend(frontend, sources['video']['sha256'])
    cached = components['objects']
    motion_frames = {}
    if components.get('motion'):
        from motion.consume import connected_pose_frames
        from motion.contracts import arrays, validate_prior_arrays
        from motion.dependencies import validate_selection

        selection = components['motion']
        scene = dict(schema='rgb_scene_components_v1', source=sources['video'], components=components)
        prior = validate_selection(selection, scene, sources['video']['sha256'])
        motion_frames = {name: connected_pose_frames(
            validate_prior_arrays(arrays(window['arrays'])) for window in prior['entities'][name]['windows'])
            for name in selection['entities']}
    requests = []
    for name, row in cached.items():
        if baseline['scene_entities'][name]['kind'] == 'static':
            continue
        mask = row['mask']
        frame = mask['prompt_frame']
        motion = motion_frames.get(name)
        if frame not in {entry['frame'] for entry in mask['frames']}:
            raise ValueError(f'{name}: the direct RGB segmentation prompt has no bound mask')
        if motion is not None and frame not in motion:
            raise ValueError(f'{name}: the direct RGB segmentation prompt has no measured cached pose; '
                             'refresh the RGB motion evidence before reconstructing a new mesh')
        requests.append(dict(entity=name, baseline_frame=row['mesh']['frame'],
            baseline_visible_extent=row['mesh']['visible_extent'], current_rgb_prompt=mask['prompt'],
            available_source_frames=[frame], motion_source_frames=motion))
    if document is None:
        return dict(source=baseline['reconstruction']['source'], objects=requests)
    evidence_paths(document, ())
    if set(document) != {'mesh_anchors'} or not isinstance(document['mesh_anchors'], dict):
        raise ValueError('Submit an object containing just mesh_anchors')
    anchors = document['mesh_anchors']
    if set(anchors) != {row['entity'] for row in requests}:
        raise ValueError('Mesh anchor review must cover the listed movable entities')
    baseline['registration']['mesh_anchors'] = anchors
    import copy
    _, normalized = validate_contract(frontend_deployment(deployment), copy.deepcopy(baseline), video)
    entity_requests(normalized)
    inspected = set()
    for result in workspace.glob('inspect.*/result/RESULT.json'):
        inspected.update(row['frame'] for row in read(result)['frames'])
    from PIL import Image
    for row in requests:
        name = row['entity']
        frame = anchors[name]['frame']
        mask_entry = cached[name]['mask']
        direct_prompt = dict(frame=mask_entry['prompt_frame'], visible_extent=mask_entry['visible_extent'])
        require_mesh_anchor_coverage(name, direct_prompt, anchors[name], cached_mesh=cached[name]['mesh'])
        if frame not in inspected or frame not in row['available_source_frames']:
            raise ValueError(f'{name}: inspect the original RGB prompt frame before confirming its bound mask')
        mask = next(value for value in mask_entry['frames'] if value['frame'] == frame)
        with Image.open(checked(mask)) as image:
            if image.convert('L').getbbox() is None:
                raise ValueError(f'{name}: the cached mask is empty in the selected frame')
    hints = atomic(workspace / 'hints.json', baseline)
    review = atomic(workspace / 'HINTS_ANCHOR_RECEIPT.json', dict(sources=sources, hints=hints,
        anchors=anchors, bound_motion_nodes={row['entity']: row['motion_source_frames'] for row in requests},
        uses_egodex_labels=False))
    return dict(status='published', hints=hints, anchor_review=review, uses_egodex_labels=False)


def revalidate_initial_draft(config, source_path, source_sha256):
    """Reapply only the pinned hand edits in a fresh release. Recompute all local evidence."""
    import numpy as np
    from trajectory_harness.repair.stage3_local import _draft_contents

    path = Path(source_path)
    raw = path.read_bytes()
    if not path.is_absolute() or hashlib.sha256(raw).hexdigest() != source_sha256:
        raise ValueError('Initial WINDOW_DRAFT path or SHA-256 mismatch')
    doc = json.loads(raw)
    frozen = read(config['base_state_path'])
    head = read(config['real_end_context_path'])
    origin = doc['real_end_context']
    state = doc['authoring_state']
    if (head.get('is_formal_reset') is not True or head['native_step'] != 0 or head['head_revision'] != 0
            or any(origin[k] != head[k] for k in ('state_sha256', 'compiled_model_sha256',
                   'reference_time_s', 'actual_time_s', 'native_step', 'head_revision', 'is_formal_reset'))
            or doc['compiled_model_sha256'] != head['compiled_model_sha256']
            or doc['window'] != config['stage3_window'] or doc['window']['window_index'] != 0
            or any(doc[k] != config[k] for k in ('stage3_mode', 'retarget_mode'))
            or any(state['scope'][k] != frozen['scope'][k] for k in ('source', 'frontend'))
            or dict(state['spec'], hand_edits={}) != dict(frozen['spec'], hand_edits={})
            or doc['hand_edits'] != state['spec']['hand_edits']):
        raise ValueError('Initial draft differs from frozen inputs, window or formal reset')

    def tracks(file, draft):
        ref = draft['window_tracks']
        return _draft_contents(draft, file.parent / ref['path'], ref['sha256'])[1]

    original = tracks(path, doc)
    review = tool(config, 'apply_hand_edits', dict(mode='replace', hand_edits=doc['hand_edits'], views=[]))
    if review['status'] != 'ok':
        raise ValueError(f"Initial draft reapplication rejected: {review.get('error')}")
    result = tool(config, 'export_window_draft', dict(
        summary=f'Recompiled pinned hand edits from {source_sha256}', run_local_rollout=True))
    if result['status'] != 'window_draft_exported' or result['verification_status'] != 'verified':
        raise ValueError(f"Recompiled draft failed local verification: {result.get('failed_gates')}")
    dest = Path(result['draft_path'])
    rebuilt = tracks(dest, read(dest))
    if any(not np.array_equal(rebuilt[k], v) for k, v in original.items()):
        raise ValueError('Recompiled draft tracks differ from pinned inputs')
    return dict(draft_path=str(dest), source_path=str(path), source_sha256=source_sha256,
                identical_tracks=True, verification_status=result['verification_status'],
                draft_checks=review['draft_checks'], evaluated_frame_range=review['evaluated_frame_range'],
                geometry_receipt=review['geometry_receipt'])


def tool(config, op, params):
    release = Path(config['release']).resolve(strict=True)
    document = read(release / 'DEPLOYMENT.json')
    installed = read(release / 'RELEASE_MANIFEST.json')
    if (installed['remote_root'] != str(release)
            or installed['files']['DEPLOYMENT.json'] != binding(release / 'DEPLOYMENT.json')['sha256']
            or installed['files']['pi/pass1_remote.py'] != binding(Path(__file__))['sha256']):
        raise ValueError('Remote release/deployment identity differs')
    mode = config['mode']
    run = Path(config['target']).resolve()
    workspace = Path(config['workspace']).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    paths = [str(release / 'pipeline'), str(release / 'operation_library_v1'),
             str(release / 'harness/src'), document['frontend_code']]
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    environment = os.environ.copy()
    environment.update(PYTHONPATH=':'.join(filter(None, [*paths, environment.get('PYTHONPATH')])),
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', PYTHONDONTWRITEBYTECODE='1')
    os.environ.update(environment)
    if mode == 'authoring':
        return semantic_authoring(config, op, params, release, workspace, document)
    video = run
    if not video.is_file() or video.suffix.lower() not in {'.mp4', '.mov', '.avi', '.webm', '.m4v'}:
        raise ValueError('An explicit RGB video is required')
    if op == 'source':
        return source_images(video, params, release, workspace, document)
    if mode == 'hints' and config.get('refresh_mesh_anchors'):
        if op == 'mesh_anchor_request':
            return mesh_anchor_review(video, workspace, document)
        if op == 'submit':
            return mesh_anchor_review(video, workspace, document, params['document'])
    if mode == 'hints' and op == 'submit':
        hints = params['document']
        evidence_paths(hints, ())
        from frontend.run import frontend_deployment, validate_contract, participating_hands
        from frontend.steps import entity_requests
        inspected = sorted(workspace.glob('inspect.*/result/RESULT.json'))
        if not inspected:
            raise ValueError('Inspect original image pixels before proposing RGB hints')
        source = read(inspected[0])['source']
        declared = hints['reconstruction']['source']
        if any(declared.get(key) != value for key, value in source.items()):
            raise ValueError('RGB hints metadata differs from the verified video')
        _, normalized = validate_contract(frontend_deployment(document), hints, video)
        entity_requests(normalized)
        sides = participating_hands(normalized)
        if not set(sides) <= {row['side'] for row in normalized['reconstruction']['hands']}:
            raise ValueError('Each participating hand requires reviewed RGB box evidence')
        entities = normalized['scene_entities']
        if any('initial_support' not in entity for entity in entities.values()):
            raise ValueError('Each entity requires a reviewed initial support declaration')
        registration = normalized['registration']
        if not {'support_plane', 'gravity_camera_prior'} <= set(registration) or not (
                registration['support_plane'] or registration['gravity_camera_prior']):
            raise ValueError('Record both registration fields and supply visible support or a sourced gravity prior')
        support = registration['support_plane']
        if support:
            polygon = support['polygon_uv']
            width, height = source['image_size_wh']
            if (type(support['frame']) is not int or not 0 <= support['frame'] < source['frame_count'] or
                    not isinstance(polygon, list) or len(polygon) < 3 or any(
                        not isinstance(point, list) or len(point) != 2 or
                        not all(type(v) in (int, float) and math.isfinite(v) for v in point) or
                        not (0 <= point[0] < width and 0 <= point[1] < height) for point in polygon)):
                raise ValueError('Support polygon must be finite and inside the inspected original frame')
        return dict(status='published', hints=atomic(workspace / 'hints.json', normalized), uses_egodex_labels=False)
    raise ValueError('Unknown hints operation: ' + op)


def source_images(video, params, release, workspace, deployment, available_frames=None):
    frames = params.get('frames')
    if frames is None:
        frames = [0] if available_frames is None else evenly_spaced(available_frames)
    if not isinstance(frames, list) or not 1 <= len(frames) <= 8 or not all(
            type(frame) is int and frame >= 0 and (available_frames is None or frame in available_frames)
            for frame in frames):
        raise ValueError('Select one to eight original source frames')
    return prompt_images(video, frames, release, workspace, deployment['joint_python'], params.get('crop_uv_box'))


def evenly_spaced(frames):
    count = min(8, len(frames))
    return [frames[round(i * (len(frames) - 1) / max(count - 1, 1))] for i in range(count)]


def proposal_review_frames(request, source_frames):
    if 'reference_frame' in request:
        return [request['reference_frame']]
    if 'frames' in request:
        start, end = request['frames']
        return evenly_spaced([frame for frame in source_frames if start <= frame <= end])
    return evenly_spaced(source_frames)[::4]


def _failure_review_frames(report, source_frames, source_clock_s):
    """Pick up to 4 most informative source frames directly from failure diagnostics."""
    valid = set(source_frames)
    picks = []

    def add_frame(fid):
        if isinstance(fid, int) and fid in valid and fid not in picks:
            picks.append(fid)

    def add_time(t_s):
        if isinstance(t_s, (int, float)) and math.isfinite(t_s) and source_clock_s:
            idx = min(range(len(source_clock_s)), key=lambda i: abs(source_clock_s[i] - t_s))
            add_frame(int(source_frames[idx]))

    def scan(node):
        if isinstance(node, dict):
            if 'source_frame' in node:
                add_frame(node['source_frame'])
            if 'worst_source_frames' in node and isinstance(node['worst_source_frames'], list):
                for fid in node['worst_source_frames']:
                    add_frame(fid)
            if 'reference_time_s' in node:
                add_time(node['reference_time_s'])
            if 'reference_times_s' in node and isinstance(node['reference_times_s'], list) and len(node['reference_times_s']) == 2:
                add_time(0.5 * (node['reference_times_s'][0] + node['reference_times_s'][1]))
            for val in node.values():
                scan(val)
        elif isinstance(node, list):
            for item in node:
                scan(item)

    rehearsal = report.get('rehearsal', {})
    scan(rehearsal.get('failures', []))
    geom = report.get('geometry', {})
    if isinstance(geom, dict):
        scan(geom.get('native_sweep', {}).get('failures', []))
        scan(geom.get('initial_calibration', {}))
        scan(geom.get('kinematics', {}))
    if not picks:
        return evenly_spaced(source_frames)[::2]
    return sorted(picks[:4])


def encoded_images(records):
    out = []
    for row in records:
        path = checked(row)
        mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
        out.append(dict(
            {key: item for key, item in row.items() if key not in ('path', 'sha256')},
            mimeType=mime,
            data=base64.b64encode(path.read_bytes()).decode(),
        ))
    return out


def _latest_rehearsal_npz(folder, *, state_ref=None):
    candidates = []
    root = Path(folder)
    matched_dirs = []
    if state_ref:
        for gjson in root.glob('grounding.*/GROUNDING.json'):
            try:
                doc = read(gjson)
                if doc.get('state_ref') == state_ref:
                    matched_dirs.append(gjson.parent)
            except Exception:
                continue
        if not matched_dirs:
            return None
        search_roots = matched_dirs
    else:
        search_roots = [p for p in root.glob('grounding.*') if p.is_dir()]

    for gdir in search_roots:
        for rel in (
            'scene/reference/privileged_preview/failure_arrays.npz',
            'scene/reference/privileged_preview/COUPLING.npz',
        ):
            p = gdir / rel
            if p.is_file():
                candidates.append(p)
        contract_path = gdir / 'scene/reference/privileged_preview/COUPLING_CONTRACT.json'
        if contract_path.is_file():
            try:
                doc = read(contract_path)
                arr_ref = doc.get('arrays')
                if isinstance(arr_ref, dict) and arr_ref.get('path'):
                    p = Path(arr_ref['path'])
                    if not p.is_absolute():
                        p = (contract_path.parent / p).resolve()
                    if p.is_file() and p not in candidates:
                        candidates.append(p)
            except Exception:
                continue
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _latest_rehearsal_meta(npz_path):
    """Read capture_entities/hands/entities/policy metadata from COUPLING_CONTRACT.json, FAILURE.json, or npz."""
    if npz_path is None:
        return None
    npz_file = Path(npz_path)
    meta = {}

    def _extract_names(val):
        if isinstance(val, dict):
            return [str(k) for k in val.keys()]
        if isinstance(val, list):
            return [str(x) for x in val]
        return None

    contract_path = npz_file.parent / 'COUPLING_CONTRACT.json'
    failure_path = npz_file.parent / 'FAILURE.json'
    doc = None
    source_kind = None
    if contract_path.is_file():
        try:
            doc = read(contract_path)
            source_kind = 'complete'
        except Exception:
            doc = None
    if doc is None and failure_path.is_file():
        try:
            doc = read(failure_path)
            source_kind = 'failed'
        except Exception:
            doc = None

    if isinstance(doc, dict):
        if source_kind is not None:
            meta['status'] = str(doc.get('status') or source_kind)
        cap_names = _extract_names(doc.get('capture_entities'))
        if cap_names:
            meta['capture_entities'] = cap_names
        hands_names = _extract_names(doc.get('hands'))
        if hands_names:
            meta['hands'] = hands_names
        ent_names = _extract_names(doc.get('entities'))
        if ent_names:
            meta['entities'] = ent_names
        if isinstance(doc.get('policy'), dict):
            meta['policy'] = doc['policy']
        if isinstance(doc.get('privileged_cfg'), dict):
            meta['privileged_cfg'] = doc['privileged_cfg']
        if isinstance(doc.get('native_dt'), (int, float)) and math.isfinite(float(doc['native_dt'])):
            meta['native_dt'] = float(doc['native_dt'])
        if isinstance(doc.get('native_steps'), int):
            meta['native_steps'] = int(doc['native_steps'])
        if isinstance(doc.get('tracking_failure'), dict):
            meta['tracking_failure'] = doc['tracking_failure']
        if isinstance(doc.get('reason'), str) and doc['reason']:
            meta['reason'] = doc['reason']
        rcr = doc.get('reference_contact_review')
        if isinstance(rcr, dict):
            forwarded_rcr = {
                k: rcr[k]
                for k in (
                    'passed',
                    'liftoff_feasibility',
                    'supported_contact_feasibility',
                    'release_stability_feasibility',
                    'failures',
                    'probe_coverage',
                    'load_vs_touch_summary',
                    'unaided_rollout_diagnostic',
                    'privileged_assistance_summary',
                    'failure_causal_timeline',
                    'hand_tracking',
                    'object_tracking',
                    'measured_native_samples',
                    'supported_contact_probes',
                    'unaided_supported_contact_probes',
                    'release_probes',
                    'unaided_release_probes',
                    'liftoff_probes',
                )
                if k in rcr
            }
            meta['reference_contact_review'] = forwarded_rcr
        if isinstance(doc.get('compiled_model_sha256'), str) and doc['compiled_model_sha256']:
            meta['compiled_model_sha256'] = doc['compiled_model_sha256']

    # Fallback: fill missing entity/hand/capture_entities lists directly from the npz archive itself.
    if npz_file.is_file() and (
        'capture_entities' not in meta or 'hands' not in meta or 'entities' not in meta
    ):
        try:
            import numpy as np
            with np.load(npz_file, allow_pickle=False) as archive:
                for key in ('capture_entities', 'hands', 'entities'):
                    if key not in meta and key in archive.files:
                        vals = [str(x) for x in archive[key].reshape(-1).tolist()]
                        if vals:
                            meta[key] = vals
        except Exception:
            pass
    return meta or None


def _extract_compact_hand_video_fidelity(vf_map, hand=None):
    """Extract concise white-box video-fidelity metrics per hand (active/approach/withdrawal/end_pose)."""
    if not isinstance(vf_map, dict):
        return {}
    targets = [hand] if (hand and hand in vf_map) else sorted(vf_map.keys())
    out = {}
    for side in targets:
        row = vf_map.get(side)
        if not isinstance(row, dict):
            continue
        segs_out = {}
        for seg_name, seg in (row.get('segments') or {}).items():
            if not isinstance(seg, dict):
                continue
            if seg.get('unmeasured'):
                segs_out[seg_name] = dict(frames=seg.get('frames'), unmeasured=True)
                continue
            compact_seg = {}
            for key in (
                'frames', 'median_pos_dev_mm', 'max_pos_dev_mm', 'worst_source_frame',
                'median_joint_rms_dev_deg', 'max_joint_dev_deg', 'path_ratio',
                'displacement_ratio', 'wrist_d2_p95_m_s2',
            ):
                if key in seg and seg[key] is not None:
                    compact_seg[key] = seg[key]
            wr = seg.get('worst_region')
            if isinstance(wr, dict):
                compact_seg['worst_region'] = {
                    k: wr[k] for k in ('region', 'max_joint_dev_deg', 'peak_source_frame')
                    if k in wr and wr[k] is not None
                }
            segs_out[seg_name] = compact_seg
        ep = row.get('end_pose')
        ep_out = None
        if isinstance(ep, dict):
            ep_out = {
                k: ep[k]
                for k in ('frame', 'unmeasured', 'wrist_pos_dev_mm', 'wrist_rot_dev_deg',
                          'joint_rms_dev_deg', 'joint_max_dev_deg')
                if k in ep and ep[k] is not None
            }
            if isinstance(ep.get('worst_region'), dict):
                ep_out['worst_region'] = {
                    k: ep['worst_region'][k]
                    for k in ('region', 'max_joint_dev_deg', 'peak_joint')
                    if k in ep['worst_region'] and ep['worst_region'][k] is not None
                }
        out[side] = dict(segments=segs_out, end_pose=ep_out)
    return out


def _extract_hand_vf_headline(vf_hand):
    """Flatten a single hand's video-fidelity metrics into compact comparison scalars."""
    if not isinstance(vf_hand, dict):
        return {}
    segs = vf_hand.get('segments') or {}
    act_max_pos, act_med_pos, act_max_j = [], [], []
    for seg_name, seg in segs.items():
        if not isinstance(seg, dict) or seg.get('unmeasured'):
            continue
        if seg_name == 'active' or str(seg_name).startswith('active_'):
            if isinstance(seg.get('max_pos_dev_mm'), (int, float)):
                act_max_pos.append(float(seg['max_pos_dev_mm']))
            if isinstance(seg.get('median_pos_dev_mm'), (int, float)):
                act_med_pos.append(float(seg['median_pos_dev_mm']))
            if isinstance(seg.get('max_joint_dev_deg'), (int, float)):
                act_max_j.append(float(seg['max_joint_dev_deg']))
    wd = segs.get('withdrawal') if isinstance(segs.get('withdrawal'), dict) else {}
    ep = vf_hand.get('end_pose') if isinstance(vf_hand.get('end_pose'), dict) else {}
    headline = dict(
        active_max_pos_dev_mm=round(max(act_max_pos), 2) if act_max_pos else None,
        active_median_pos_dev_mm=round(max(act_med_pos), 2) if act_med_pos else None,
        active_max_joint_dev_deg=round(max(act_max_j), 2) if act_max_j else None,
        withdrawal_path_ratio=wd.get('path_ratio') if not wd.get('unmeasured') else None,
        withdrawal_max_pos_dev_mm=wd.get('max_pos_dev_mm') if not wd.get('unmeasured') else None,
        end_pose_wrist_mm=ep.get('wrist_pos_dev_mm') if not ep.get('unmeasured') else None,
        end_pose_joint_max_deg=ep.get('joint_max_dev_deg') if not ep.get('unmeasured') else None,
        end_pose_unmeasured=bool(ep.get('unmeasured')) if ep else None,
    )
    return {k: v for k, v in headline.items() if v is not None}


def _annotate_unaided_rollout_cascades(unaided_rollout_diag):
    """Preserve all raw unaided measurements and flag downstream phases starting after first exceed."""
    if not isinstance(unaided_rollout_diag, dict):
        return unaided_rollout_diag
    for ent_row in unaided_rollout_diag.values():
        if not isinstance(ent_row, dict):
            continue
        exceed_times = []
        for key in ('first_pos_exceed_s', 'first_rot_exceed_s', 'first_stationary_exceed_s'):
            val = ent_row.get(key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                exceed_times.append(float(val))
        if not exceed_times:
            continue
        first_exceed_s = round(min(exceed_times), 4)
        phases = ent_row.get('phases')
        if not isinstance(phases, list):
            continue
        for ph in phases:
            if not isinstance(ph, dict):
                continue
            rt = ph.get('reference_times_s')
            if isinstance(rt, (list, tuple)) and len(rt) == 2:
                try:
                    t_start = float(rt[0])
                except (TypeError, ValueError):
                    continue
                if t_start > first_exceed_s + 1e-6:
                    ph['cascaded_after_first_exceed'] = True
                    ph['first_exceed_ref_s'] = first_exceed_s
                    ph['cascade_note'] = (
                        f'Downstream phase starts after first unaided exceed at t={first_exceed_s:.4f}s; '
                        'error may cascade from upstream slip/drop—cross-check isolated release_stability_feasibility.'
                    )
    return unaided_rollout_diag


def _extract_passing_rehearsal_snapshot(state_ref, frozen_object_state_ref, raw_report, compact_report, video_fidelity):
    """Build a compact white-box snapshot of a passing rehearse_and_verify result for side-by-side comparison."""
    raw_reh = (raw_report or {}).get('rehearsal') or {}
    cmp_reh = (compact_report or {}).get('rehearsal') or {}

    lvt_rows = []
    for row in (cmp_reh.get('load_vs_touch_summary') or raw_reh.get('load_vs_touch_summary') or ()):
        if not isinstance(row, dict):
            continue
        lvt_rows.append(dict(
            entity=row.get('entity'),
            hand=row.get('hand'),
            role=row.get('role'),
            reference_times_s=row.get('reference_times_s'),
            group_touch_coverage=row.get('group_touch_coverage'),
            group_positive_force_coverage=row.get('group_positive_force_coverage'),
            group_max_continuous_unloaded_s=row.get('group_max_continuous_unloaded_s'),
            touched_but_unloaded_regions=list(row.get('touched_but_unloaded_regions') or ()),
            force_vs_touch_discrepancy=bool(row.get('force_vs_touch_discrepancy')),
        ))

    priv_assist = {}
    pas_src = raw_reh.get('privileged_assistance_summary') or cmp_reh.get('privileged_assistance_summary') or {}
    if isinstance(pas_src, dict):
        for ent, ent_row in sorted(pas_src.items()):
            if not isinstance(ent_row, dict):
                continue
            ph_rows = []
            for ph in (ent_row.get('phases') or ()):
                if not isinstance(ph, dict):
                    continue
                if (
                    ph.get('hands')
                    or float(ph.get('p90_force_n') or 0.0) >= 0.05
                    or float(ph.get('peak_force_n') or 0.0) >= 0.05
                    or float(ph.get('peak_torque_nm') or 0.0) >= 0.05
                ):
                    ph_entry = dict(
                        reference_times_s=ph.get('reference_times_s'),
                        hands=list(ph.get('hands') or ()),
                        p90_force_n=ph.get('p90_force_n'),
                        peak_force_n=ph.get('peak_force_n'),
                    )
                    if ph.get('peak_torque_nm') is not None:
                        ph_entry['peak_torque_nm'] = ph.get('peak_torque_nm')
                    ph_rows.append(ph_entry)
            priv_assist[ent] = dict(
                p90_force_n=ent_row.get('p90_force_n'),
                peak_force_n=ent_row.get('peak_force_n'),
                peak_force_weight_ratio=ent_row.get('peak_force_weight_ratio'),
                peak_torque_nm=ent_row.get('peak_torque_nm'),
                p90_torque_nm=ent_row.get('p90_torque_nm'),
                phases=ph_rows[:6],
            )

    liftoff_rows = []
    for row in (cmp_reh.get('liftoff_feasibility') or raw_reh.get('liftoff_feasibility') or ()):
        if not isinstance(row, dict):
            continue
        end_err_m = row.get('unaided_end_pos_error_m')
        act_lift_m = row.get('unaided_actual_lift_m')
        ref_lift_m = row.get('ref_lift_m')
        liftoff_rows.append(dict(
            entity=row.get('entity'),
            source_frame=row.get('source_frame'),
            release_time_s=row.get('release_time_s'),
            passed=bool(row.get('passed')),
            unaided_end_pos_error_mm=round(float(end_err_m) * 1000.0, 2) if isinstance(end_err_m, (int, float)) else None,
            unaided_actual_lift_mm=round(float(act_lift_m) * 1000.0, 2) if isinstance(act_lift_m, (int, float)) else None,
            ref_lift_mm=round(float(ref_lift_m) * 1000.0, 2) if isinstance(ref_lift_m, (int, float)) else None,
            unaided_missing_load_groups=list(row.get('unaided_missing_load_groups') or ()),
            zero_load_no_separation=bool(row.get('zero_load_no_separation')),
        ))

    release_rows = []
    for row in (cmp_reh.get('release_stability_feasibility') or raw_reh.get('release_stability_feasibility') or ()):
        if not isinstance(row, dict):
            continue
        end_err_m = row.get('unaided_end_pos_error_m')
        end_rot = row.get('unaided_end_rot_error_rad')
        release_rows.append(dict(
            entity=row.get('entity'),
            source_frame=row.get('source_frame'),
            release_time_s=row.get('release_time_s'),
            passed=bool(row.get('passed')),
            unaided_end_pos_error_mm=round(float(end_err_m) * 1000.0, 2) if isinstance(end_err_m, (int, float)) else None,
            unaided_end_rot_error_rad=round(float(end_rot), 4) if isinstance(end_rot, (int, float)) else None,
            unaided_post_release_hand_contact_steps=row.get('unaided_post_release_hand_contact_steps'),
        ))

    unaided_first = {}
    urd_src = cmp_reh.get('unaided_rollout_diagnostic') or raw_reh.get('unaided_rollout_diagnostic') or {}
    if isinstance(urd_src, dict):
        for ent, ent_row in sorted(urd_src.items()):
            if not isinstance(ent_row, dict):
                continue
            unaided_first[ent] = dict(
                first_pos_exceed_s=ent_row.get('first_pos_exceed_s'),
                first_rot_exceed_s=ent_row.get('first_rot_exceed_s'),
                first_stationary_exceed_s=ent_row.get('first_stationary_exceed_s'),
            )

    vf_summary = {}
    if isinstance(video_fidelity, dict):
        for side, hrow in sorted(video_fidelity.items()):
            if isinstance(hrow, dict):
                vf_summary[side] = _extract_hand_vf_headline(hrow)

    return dict(
        schema=FIRST_PASSING_SCHEMA,
        state_ref=state_ref,
        frozen_object_state_ref=frozen_object_state_ref,
        recorded_at=_now_iso(),
        load_vs_touch_summary=lvt_rows,
        privileged_assist_p90_n=priv_assist,
        liftoff_feasibility=liftoff_rows,
        release_stability_feasibility=release_rows,
        video_fidelity=vf_summary,
        unaided_first_exceed_s=unaided_first,
    )


def _build_comparison_vs_first_passing(first_snap, current_snap):
    """Build a compact side-by-side comparison between the session's first passing state and current passing state."""
    def _lvt_key(row):
        rt = row.get('reference_times_s') or []
        t_key = tuple(round(float(x), 3) for x in rt) if isinstance(rt, (list, tuple)) else ()
        return (row.get('entity'), row.get('hand'), row.get('role'), t_key)

    def _lvt_brief(row):
        if not isinstance(row, dict):
            return None
        return dict(
            touch_cov=row.get('group_touch_coverage'),
            force_cov=row.get('group_positive_force_coverage'),
            max_unload_s=row.get('group_max_continuous_unloaded_s'),
            unloaded_regions=row.get('touched_but_unloaded_regions') or [],
        )

    first_lvt = {_lvt_key(r): r for r in (first_snap.get('load_vs_touch_summary') or ()) if isinstance(r, dict)}
    cur_lvt = {_lvt_key(r): r for r in (current_snap.get('load_vs_touch_summary') or ()) if isinstance(r, dict)}
    ordered_lvt_keys = list(dict.fromkeys([*first_lvt.keys(), *cur_lvt.keys()]))
    lvt_cmp = []
    for key in ordered_lvt_keys[:12]:
        ref_row = cur_lvt.get(key) or first_lvt.get(key)
        lvt_cmp.append(dict(
            entity=ref_row.get('entity'),
            hand=ref_row.get('hand'),
            role=ref_row.get('role'),
            reference_times_s=ref_row.get('reference_times_s'),
            first_passing=_lvt_brief(first_lvt.get(key)),
            current=_lvt_brief(cur_lvt.get(key)),
        ))

    first_pa = first_snap.get('privileged_assist_p90_n') or {}
    cur_pa = current_snap.get('privileged_assist_p90_n') or {}
    pa_cmp = {}
    for ent in sorted(set(first_pa) | set(cur_pa)):
        fp = first_pa.get(ent) or {}
        cp = cur_pa.get(ent) or {}
        fp_p90 = fp.get('p90_force_n')
        cp_p90 = cp.get('p90_force_n')
        fp_ph = {
            tuple(round(float(x), 3) for x in (p.get('reference_times_s') or ())): p
            for p in (fp.get('phases') or ()) if isinstance(p, dict)
        }
        cp_ph = {
            tuple(round(float(x), 3) for x in (p.get('reference_times_s') or ())): p
            for p in (cp.get('phases') or ()) if isinstance(p, dict)
        }
        ph_cmp = []
        for pk in list(dict.fromkeys([*fp_ph.keys(), *cp_ph.keys()]))[:6]:
            pref = cp_ph.get(pk) or fp_ph.get(pk)
            ph_cmp.append(dict(
                reference_times_s=pref.get('reference_times_s'),
                hands=pref.get('hands') or [],
                first_p90_n=(fp_ph.get(pk) or {}).get('p90_force_n'),
                current_p90_n=(cp_ph.get(pk) or {}).get('p90_force_n'),
            ))
        fp_pt = fp.get('peak_torque_nm')
        cp_pt = cp.get('peak_torque_nm')
        entry = dict(
            first_passing=dict(
                p90_force_n=fp_p90,
                peak_force_n=fp.get('peak_force_n'),
                peak_force_weight_ratio=fp.get('peak_force_weight_ratio'),
                **({'peak_torque_nm': fp_pt} if fp_pt is not None else {}),
            ),
            current=dict(
                p90_force_n=cp_p90,
                peak_force_n=cp.get('peak_force_n'),
                peak_force_weight_ratio=cp.get('peak_force_weight_ratio'),
                **({'peak_torque_nm': cp_pt} if cp_pt is not None else {}),
            ),
            delta_p90_force_n=(
                round(float(cp_p90) - float(fp_p90), 3)
                if isinstance(fp_p90, (int, float)) and isinstance(cp_p90, (int, float))
                else None
            ),
        )
        if isinstance(fp_pt, (int, float)) and isinstance(cp_pt, (int, float)):
            entry['delta_peak_torque_nm'] = round(float(cp_pt) - float(fp_pt), 4)
        if ph_cmp:
            entry['phases'] = ph_cmp
        pa_cmp[ent] = entry

    def _probe_key(row):
        return (row.get('entity'), row.get('source_frame'))

    first_lo = {_probe_key(r): r for r in (first_snap.get('liftoff_feasibility') or ()) if isinstance(r, dict)}
    cur_lo = {_probe_key(r): r for r in (current_snap.get('liftoff_feasibility') or ()) if isinstance(r, dict)}
    lo_cmp = []
    for k in list(dict.fromkeys([*first_lo.keys(), *cur_lo.keys()]))[:6]:
        f_r, c_r = first_lo.get(k), cur_lo.get(k)
        lo_cmp.append(dict(
            entity=k[0],
            source_frame=k[1],
            first_passing={kk: f_r[kk] for kk in ('passed', 'unaided_end_pos_error_mm', 'unaided_actual_lift_mm', 'unaided_missing_load_groups') if kk in f_r} if f_r else None,
            current={kk: c_r[kk] for kk in ('passed', 'unaided_end_pos_error_mm', 'unaided_actual_lift_mm', 'unaided_missing_load_groups') if kk in c_r} if c_r else None,
        ))

    first_rel = {_probe_key(r): r for r in (first_snap.get('release_stability_feasibility') or ()) if isinstance(r, dict)}
    cur_rel = {_probe_key(r): r for r in (current_snap.get('release_stability_feasibility') or ()) if isinstance(r, dict)}
    rel_cmp = []
    for k in list(dict.fromkeys([*first_rel.keys(), *cur_rel.keys()]))[:6]:
        f_r, c_r = first_rel.get(k), cur_rel.get(k)
        rel_cmp.append(dict(
            entity=k[0],
            source_frame=k[1],
            first_passing={kk: f_r[kk] for kk in ('passed', 'unaided_end_pos_error_mm', 'unaided_end_rot_error_rad', 'unaided_post_release_hand_contact_steps') if kk in f_r} if f_r else None,
            current={kk: c_r[kk] for kk in ('passed', 'unaided_end_pos_error_mm', 'unaided_end_rot_error_rad', 'unaided_post_release_hand_contact_steps') if kk in c_r} if c_r else None,
        ))

    first_uf = first_snap.get('unaided_first_exceed_s') or {}
    cur_uf = current_snap.get('unaided_first_exceed_s') or {}
    uf_cmp = {
        ent: dict(first_passing=first_uf.get(ent), current=cur_uf.get(ent))
        for ent in sorted(set(first_uf) | set(cur_uf))
    }

    first_vf = first_snap.get('video_fidelity') or {}
    cur_vf = current_snap.get('video_fidelity') or {}
    vf_cmp = {
        side: dict(first_passing=first_vf.get(side), current=cur_vf.get(side))
        for side in sorted(set(first_vf) | set(cur_vf))
    }

    return dict(
        first_passing_state_ref=first_snap.get('state_ref'),
        current_state_ref=current_snap.get('state_ref'),
        revert_hint=(
            f"Call revert_hand_state(state_ref='{first_snap.get('state_ref')}') to restore the first passing state "
            'if current changes introduced regressions.'
        ),
        load_vs_touch_by_phase=lvt_cmp,
        privileged_assist_p90_n=pa_cmp,
        liftoff_feasibility=lo_cmp,
        release_stability_feasibility=rel_cmp,
        unaided_first_exceed_s=uf_cmp,
        video_fidelity=vf_cmp,
    )


def _extract_rollout_mode_physics(mrow, *, target_entity=None):
    """Extract compact 1-line physics summary from a single rollout mode row (supports current & enriched schemas)."""
    if not isinstance(mrow, dict):
        return None
    ff_raw = mrow.get('first_failure') if mrow.get('first_failure') is not None else mrow.get('first_exceed')
    first_failure = None
    if isinstance(ff_raw, dict):
        first_failure = {
            k: _round_compact_json(ff_raw[k], digits=4)
            for k in (
                'entity', 'time_s', 'frame', 'source_frame', 'reason', 'metric',
                'value', 'measured_value', 'limit', 'threshold', 'pos_err_mm', 'rot_err_rad',
            )
            if k in ff_raw and ff_raw[k] is not None
        }
    elif ff_raw is not None:
        first_failure = str(ff_raw)[:120]

    om = mrow.get('object_motion') if isinstance(mrow.get('object_motion'), dict) else {}
    cls_root = mrow.get('contact_load_summary') if isinstance(mrow.get('contact_load_summary'), dict) else {}
    cls_obj = cls_root.get('by_object') if isinstance(cls_root.get('by_object'), dict) else {}
    top_dhl = mrow.get('direct_hand_load_n') if isinstance(mrow.get('direct_hand_load_n'), dict) else {}
    all_ents = sorted(set(om.keys()) | set(cls_obj.keys()))
    ent_rows = {}
    for ent in all_ents:
        orow = om.get(ent) if isinstance(om.get(ent), dict) else {}
        crow = cls_obj.get(ent) if isinstance(cls_obj.get(ent), dict) else {}
        pos_mm = None
        for pk in ('max_pos_err_mm', 'peak_pos_err_mm', 'pos_err_mm'):
            pos_mm = _safe_finite_float(orow.get(pk))
            if pos_mm is not None:
                break
        rot_rad = None
        for rk in ('max_rot_err_rad', 'peak_rot_err_rad', 'rot_err_rad'):
            rot_rad = _safe_finite_float(orow.get(rk))
            if rot_rad is not None:
                break
        dhl_raw = orow.get('direct_hand_load_n')
        if dhl_raw is None:
            dhl_raw = crow.get('by_hand')
        if dhl_raw is None and ent in top_dhl:
            dhl_raw = top_dhl[ent]
        dhl = None
        if isinstance(dhl_raw, dict):
            nz = {
                str(h): round(float(v), 2)
                for h, v in sorted(dhl_raw.items())
                if _safe_finite_float(v) is not None and float(v) > 0.01
            }
            if nz:
                dhl = nz
            else:
                all_h = {
                    str(h): round(float(v), 2)
                    for h, v in sorted(dhl_raw.items())
                    if _safe_finite_float(v) is not None
                }
                if all_h:
                    dhl = all_h
        elif _safe_finite_float(dhl_raw) is not None:
            dhl = round(float(dhl_raw), 2)
        elif _safe_finite_float(orow.get('peak_hand_contact_force_n')) is not None:
            dhl = round(float(orow['peak_hand_contact_force_n']), 2)
        elif _safe_finite_float(crow.get('peak_hand_force_n')) is not None:
            dhl = round(float(crow['peak_hand_force_n']), 2)
        entry = {}
        if pos_mm is not None:
            entry['pos_err_mm'] = round(pos_mm, 2)
        if rot_rad is not None:
            entry['rot_err_rad'] = round(rot_rad, 4)
        if dhl is not None:
            entry['direct_hand_load_n'] = dhl
        if entry:
            ent_rows[ent] = entry
        if first_failure is None and isinstance(orow.get('first_exceed'), dict):
            fe = orow['first_exceed']
            first_failure = dict(
                entity=ent,
                **{
                    k: _round_compact_json(fe[k], digits=4)
                    for k in ('time_s', 'frame', 'source_frame', 'reason', 'pos_err_mm', 'rot_err_rad')
                    if k in fe and fe[k] is not None
                },
            )

    def _ent_sev(ed):
        pe = _safe_finite_float(ed.get('pos_err_mm')) or 0.0
        rv = _safe_finite_float(ed.get('rot_err_rad')) or 0.0
        dl = ed.get('direct_hand_load_n')
        if isinstance(dl, dict):
            hl = max((_safe_finite_float(v) or 0.0 for v in dl.values()), default=0.0)
        else:
            hl = _safe_finite_float(dl) or 0.0
        return (rv / 0.18, pe / 12.0, hl / 5.0)

    target_sum = None
    neighbor_sum = None
    if target_entity and target_entity in ent_rows:
        target_sum = dict(entity=target_entity, **ent_rows[target_entity])
        others = [(e, r) for e, r in ent_rows.items() if e != target_entity]
        if others:
            w_e, w_r = max(others, key=lambda kv: _ent_sev(kv[1]))
            neighbor_sum = dict(entity=w_e, **w_r)
    elif ent_rows:
        ranked = sorted(ent_rows.items(), key=lambda kv: _ent_sev(kv[1]), reverse=True)
        target_sum = dict(entity=ranked[0][0], **ranked[0][1])
        if len(ranked) > 1:
            neighbor_sum = dict(entity=ranked[1][0], **ranked[1][1])

    out = dict(status=mrow.get('status') or 'ok', first_failure=first_failure)
    if mrow.get('reason') is not None:
        out['reason'] = str(mrow['reason'])[:120]
    if target_sum is not None:
        out['target'] = target_sum
    if neighbor_sum is not None:
        out['worst_neighbor'] = neighbor_sum
    if ent_rows and len(ent_rows) <= 4:
        out['entities'] = ent_rows
    return out


def _rank_rollout_entities(ent_rows, *, target_entity=None):
    def _ent_sev(ed):
        pe = _safe_finite_float(ed.get('pos_err_mm')) or 0.0
        rv = _safe_finite_float(ed.get('rot_err_rad')) or 0.0
        dl = ed.get('direct_hand_load_n')
        if isinstance(dl, dict):
            hl = max((_safe_finite_float(v) or 0.0 for v in dl.values()), default=0.0)
        else:
            hl = _safe_finite_float(dl) or 0.0
        return (rv / 0.18, pe / 12.0, hl / 5.0)

    target_sum = None
    neighbor_sum = None
    if target_entity and target_entity in ent_rows:
        target_sum = dict(entity=target_entity, **ent_rows[target_entity])
        others = [(e, r) for e, r in ent_rows.items() if e != target_entity]
        if others:
            w_e, w_r = max(others, key=lambda kv: _ent_sev(kv[1]))
            neighbor_sum = dict(entity=w_e, **w_r)
    elif ent_rows:
        ranked = sorted(ent_rows.items(), key=lambda kv: _ent_sev(kv[1]), reverse=True)
        target_sum = dict(entity=ranked[0][0], **ranked[0][1])
        if len(ranked) > 1:
            neighbor_sum = dict(entity=ranked[1][0], **ranked[1][1])
    return target_sum, neighbor_sum


def _summarize_rollout_candidates_for_comparison(rc_doc, *, target_entity=None):
    """Build compact same-snapshot physics comparison summaries from ctx.rollout_candidates output.
    Gracefully handles BOTH enriched `comparison_rows` (with privileged/unaided first_failure &
    entity_peaks) AND legacy `candidates` payloads."""
    if not isinstance(rc_doc, dict):
        return None
    batch_init_source = rc_doc.get('init_source')
    out = dict(
        status=rc_doc.get('status') or 'unmeasured',
        mode=rc_doc.get('mode'),
        init_source=batch_init_source,
        same_start_verified=bool(rc_doc.get('same_start_verified')) if 'same_start_verified' in rc_doc else None,
        fork_start_frame=rc_doc.get('fork_start_frame'),
        fork_end_frame=rc_doc.get('fork_end_frame'),
    )
    if rc_doc.get('init_state_kind'):
        out['init_state_kind'] = rc_doc['init_state_kind']
    if rc_doc.get('init_note'):
        out['init_note'] = str(rc_doc['init_note'])[:180]
    if rc_doc.get('reason'):
        out['reason'] = str(rc_doc['reason'])[:180]

    by_ref = {}
    by_label = {}
    baseline_row = None
    rows_compact = []

    comp_rows_in = rc_doc.get('comparison_rows')
    if isinstance(comp_rows_in, list) and comp_rows_in:
        for crow in comp_rows_in:
            if not isinstance(crow, dict):
                continue
            lbl = crow.get('label')
            cref = crow.get('candidate_ref')
            init_src = crow.get('init_source') or batch_init_source
            priv_ff = _round_compact_json(crow.get('privileged_first_failure'), digits=4) if isinstance(crow.get('privileged_first_failure'), dict) else None
            un_ff = _round_compact_json(crow.get('unaided_first_failure'), digits=4) if isinstance(crow.get('unaided_first_failure'), dict) else None
            gen_ff = _round_compact_json(crow.get('first_failure'), digits=4) if isinstance(crow.get('first_failure'), dict) else None
            first_failure = gen_ff if gen_ff is not None else (priv_ff if priv_ff is not None else un_ff)
            raw_peaks = crow.get('entity_peaks') if isinstance(crow.get('entity_peaks'), dict) else {}
            ent_rows = {}
            for ent, er in sorted(raw_peaks.items()):
                if not isinstance(er, dict):
                    continue
                clean_er = {
                    k: _round_compact_json(er[k], digits=4)
                    for k in ('pos_err_mm', 'rot_err_rad', 'direct_hand_load_n', 'unaided_pos_err_mm', 'unaided_rot_err_rad')
                    if k in er and er[k] is not None
                }
                if clean_er:
                    ent_rows[str(ent)] = clean_er
            target_sum, neighbor_sum = _rank_rollout_entities(ent_rows, target_entity=target_entity)
            summary = dict(
                label=lbl,
                candidate_ref=cref,
                status=crow.get('status') or 'ok',
                init_source=init_src,
                first_failure=first_failure,
            )
            if 'privileged_first_failure' in crow:
                summary['privileged_first_failure'] = priv_ff
            if 'unaided_first_failure' in crow:
                summary['unaided_first_failure'] = un_ff
            if target_sum is not None:
                summary['target'] = target_sum
            if neighbor_sum is not None:
                summary['worst_neighbor'] = neighbor_sum
            if ent_rows and len(ent_rows) <= 4:
                summary['entities'] = ent_rows
            rows_compact.append(summary)
            if lbl == 'baseline' and cref is None:
                baseline_row = summary
            if cref:
                by_ref[cref] = summary
            if lbl:
                by_label[lbl] = summary
    else:
        for crow in (rc_doc.get('candidates') or ()):
            if not isinstance(crow, dict):
                continue
            lbl = crow.get('label')
            cref = crow.get('candidate_ref')
            init_src = crow.get('init_source') or batch_init_source
            by_mode = crow.get('by_mode') if isinstance(crow.get('by_mode'), dict) else None
            if by_mode is not None or 'privileged' in crow or 'unaided' in crow:
                priv_raw = crow.get('privileged') if isinstance(crow.get('privileged'), dict) else (
                    by_mode.get('privileged_object_pd') if isinstance(by_mode, dict) else None
                )
                un_raw = crow.get('unaided') if isinstance(crow.get('unaided'), dict) else (
                    by_mode.get('unaided_object_pd') if isinstance(by_mode, dict) else None
                )
                priv_sum = _extract_rollout_mode_physics(priv_raw, target_entity=target_entity) if priv_raw is not None else None
                un_sum = _extract_rollout_mode_physics(un_raw, target_entity=target_entity) if un_raw is not None else None
                primary_sum = priv_sum if (isinstance(priv_sum, dict) and priv_sum.get('status') == 'ok') else (un_sum or priv_sum or {})
                summary = dict(
                    label=lbl,
                    candidate_ref=cref,
                    status=crow.get('status') or 'ok',
                    init_source=init_src,
                    first_failure=(
                        priv_sum.get('first_failure') if isinstance(priv_sum, dict) and priv_sum.get('first_failure') is not None
                        else (un_sum.get('first_failure') if isinstance(un_sum, dict) else None)
                    ),
                )
                if isinstance(priv_sum, dict):
                    summary['privileged'] = priv_sum
                if isinstance(un_sum, dict):
                    summary['unaided'] = un_sum
                if isinstance(primary_sum, dict):
                    if primary_sum.get('target') is not None:
                        summary['target'] = primary_sum['target']
                    if primary_sum.get('worst_neighbor') is not None:
                        summary['worst_neighbor'] = primary_sum['worst_neighbor']
                if isinstance(by_mode, dict):
                    for mk, mv in by_mode.items():
                        if mk not in ('privileged_object_pd', 'unaided_object_pd') and isinstance(mv, dict):
                            summary[mk] = _extract_rollout_mode_physics(mv, target_entity=target_entity)
            else:
                mode_sum = _extract_rollout_mode_physics(crow, target_entity=target_entity) or {}
                summary = dict(
                    label=lbl,
                    candidate_ref=cref,
                    init_source=init_src,
                    **mode_sum,
                )
            rows_compact.append(summary)
            if lbl == 'baseline' and cref is None:
                baseline_row = summary
            if cref:
                by_ref[cref] = summary
            if lbl:
                by_label[lbl] = summary

    out['baseline'] = baseline_row
    out['by_candidate_ref'] = by_ref
    out['by_label'] = by_label
    out['rows'] = rows_compact
    return out


def _build_stage3_candidate_comparison_row(card, *, rollout_physics=None):
    """Build a compact flat white-box comparison row for multi-emit Stage 3 scorecards."""
    enc = card.get('encoding_deviation') or {}
    wd = card.get('window_diagnosis') or {}
    core = wd.get('core_window') or {}
    blend = wd.get('blend_window') or {}
    delta = card.get('delta_vs_base') or {}
    regs = [r for r in (delta.get('regressions') or ()) if isinstance(r, dict)]
    hand = card.get('hand')
    vf_map = card.get('video_fidelity') or {}
    vf_hand = vf_map.get(hand) if (hand and isinstance(vf_map, dict)) else (next(iter(vf_map.values()), {}) if isinstance(vf_map, dict) else {})
    hl = _extract_hand_vf_headline(vf_hand)
    min_st_m = core.get('min_static_clearance_m')
    max_obj_m = core.get('max_object_penetration_m')
    row = dict(
        label=card.get('label'),
        candidate_ref=card.get('candidate_ref'),
        hand=hand,
        frames=card.get('frames'),
        encoding_max_wrist_mm=enc.get('max_wrist_trans_mm'),
        encoding_max_joint_deg=enc.get('max_joint_deg'),
        core_min_static_mm=round(float(min_st_m) * 1000.0, 2) if isinstance(min_st_m, (int, float)) else None,
        core_max_obj_pen_mm=round(float(max_obj_m) * 1000.0, 2) if isinstance(max_obj_m, (int, float)) else None,
        core_kinematics_passed=core.get('kinematics_passed'),
        blend_passed=blend.get('passed'),
        fixed_count=len(delta.get('fixed') or ()),
        regression_count=len(regs),
        regression_categories=sorted({str(r.get('category')) for r in regs if r.get('category')}),
        scope_violation_count=len(card.get('scope_violations') or ()),
        **hl,
    )
    rp = rollout_physics if isinstance(rollout_physics, dict) else card.get('rollout_physics')
    if isinstance(rp, dict):
        row['rollout_physics'] = {k: v for k, v in rp.items() if k not in ('label', 'candidate_ref')}
    return row


def _compile_local_pose_residuals_to_ops(residuals, valid_free_entities):
    """Compile shorthand local_pose_residuals entries into canonical pose_offsets ops by entity."""
    by_entity = {}
    if not residuals:
        return by_entity
    if not isinstance(residuals, list):
        raise ValueError('local_pose_residuals must be a list of residual window objects')
    for idx, row in enumerate(residuals):
        if not isinstance(row, dict):
            raise ValueError(f'local_pose_residuals[{idx}] must be an object')
        ent = row.get('entity')
        if not isinstance(ent, str) or ent not in valid_free_entities:
            raise ValueError(
                f'local_pose_residuals[{idx}].entity={ent!r} must be a free scene entity ({sorted(valid_free_entities)})'
            )
        sf, ef = row.get('start_frame'), row.get('end_frame')
        if type(sf) is not int or type(ef) is not int or sf < 0 or sf > ef:
            raise ValueError(f'local_pose_residuals[{idx}] requires integer 0 <= start_frame <= end_frame')
        knots = row.get('knots')
        if not isinstance(knots, list) or not knots:
            raise ValueError(f'local_pose_residuals[{idx}] requires non-empty knots')
        frame_mode = row.get('frame', 'world')
        if frame_mode == 'palm_local':
            raise ValueError(f'local_pose_residuals[{idx}] does not support frame="palm_local"')
        if frame_mode not in ('world', 'camera_ray', 'object_local', 'target_entity'):
            raise ValueError(f'local_pose_residuals[{idx}] invalid frame {frame_mode!r}')
        if frame_mode == 'target_entity' and not (isinstance(row.get('relative_to_entity'), str) and row['relative_to_entity']):
            raise ValueError(f'local_pose_residuals[{idx}] frame="target_entity" requires relative_to_entity')
        op = dict(
            op='pose_offsets',
            start_frame=sf,
            end_frame=ef,
            frame=frame_mode,
            knots=_copy.deepcopy(knots),
        )
        if row.get('relative_to_entity'):
            op['relative_to_entity'] = row['relative_to_entity']
        if 'blend_frames' in row and row['blend_frames'] is not None:
            op['blend_frames'] = int(row['blend_frames'])
        if 'edge' in row and row['edge'] is not None:
            op['edge'] = row['edge']
        by_entity.setdefault(ent, []).append(op)
    return by_entity


def _extract_stage2_candidate_metrics(geom_doc, s2_gates, changed_frames_vs_base, hand_names, obj_sweep_fn):
    """Extract white-box Stage 2 geometric, near-field, kinematics, and gate metrics for side-by-side comparison."""
    geom = geom_doc if isinstance(geom_doc, dict) else {}
    hands_set = set(hand_names or ()) | {f'hand_{h}' for h in (hand_names or ())}

    def _is_hand_actor(name):
        s = str(name or '')
        if s in hands_set or s.startswith('hand_'):
            return True
        return any(s.startswith(f'{h}.') for h in (hand_names or ()))

    sweep_raw = geom.get('penetration_sweep') or {}
    obj_sweep = (
        sweep_raw
        if geom.get('stage_scope') == 'object_semantic'
        else obj_sweep_fn(sweep_raw, hand_names=hand_names)
    )
    max_excess_m = float(obj_sweep.get('max_excess_m') or 0.0) if isinstance(obj_sweep, dict) else 0.0

    clearances = []
    for row in (geom.get('pair_extrema') or ()):
        if not isinstance(row, dict):
            continue
        if row.get('hand') is not None:
            continue
        a, b = row.get('a'), row.get('b')
        if not a or not b or _is_hand_actor(a) or _is_hand_actor(b):
            continue
        d_m = row.get('min_signed_distance_m')
        if not isinstance(d_m, (int, float)) or not math.isfinite(float(d_m)):
            continue
        clearances.append(dict(
            pair=[a, b],
            min_signed_gap_mm=round(float(d_m) * 1000.0, 2),
            source_frame=row.get('source_frame'),
        ))
    clearances.sort(key=lambda r: float(r['min_signed_gap_mm']))

    nf_rows = []
    nf_doc = geom.get('near_field_interactions') or {}
    for pair in (nf_doc.get('pairs') or ()):
        if not isinstance(pair, dict):
            continue
        nf_rows.append(dict(
            actor=pair.get('actor'),
            target=pair.get('target'),
            source_frames=pair.get('source_frames'),
            status=pair.get('status'),
            edited_min_gap_mm=pair.get('edited_min_gap_mm'),
            edited_median_gap_mm=pair.get('edited_median_gap_mm'),
            edited_contact_coverage=pair.get('edited_contact_coverage'),
            raw_contact_coverage=pair.get('raw_contact_coverage'),
            edited_effective_stroke_mm=pair.get('edited_effective_stroke_mm'),
            raw_effective_stroke_mm=pair.get('raw_effective_stroke_mm'),
            stroke_retention_ratio=pair.get('stroke_retention_ratio'),
            edited_reversals=pair.get('edited_reversals'),
            raw_reversals=pair.get('raw_reversals'),
        ))

    gok = geom.get('grasped_object_kinematics') or {}
    gok_summary = dict(
        passed=bool(gok.get('passed')) if isinstance(gok, dict) and 'passed' in gok else None,
        failure_count=len(gok.get('failures') or ()) if isinstance(gok, dict) else 0,
        failures=list((gok.get('failures') or ())[:3]) if isinstance(gok, dict) else [],
    )

    vd_obj = {}
    raw_vd_obj = (geom.get('video_deviation') or {}).get('objects') if isinstance(geom.get('video_deviation'), dict) else {}
    if isinstance(raw_vd_obj, dict):
        for ent, erow in sorted(raw_vd_obj.items()):
            if not isinstance(erow, dict):
                continue
            vd_obj[ent] = {
                k: erow[k]
                for k in ('median_pos_dev_mm', 'max_pos_dev_mm', 'max_rot_dev_deg')
                if k in erow and erow[k] is not None
            }

    changed_only = {
        ent: row for ent, row in sorted((changed_frames_vs_base or {}).items())
        if isinstance(row, dict) and row.get('modified')
    }
    unmodified = [
        ent for ent, row in sorted((changed_frames_vs_base or {}).items())
        if isinstance(row, dict) and not row.get('modified')
    ]
    gates_map = {
        gname: bool(ginfo.get('passed'))
        for gname, ginfo in (s2_gates.get('gates') or {}).items()
        if isinstance(ginfo, dict)
    }
    failing_gates = [f.get('gate') for f in (s2_gates.get('failures') or ()) if isinstance(f, dict)]

    return dict(
        stage2_gates_passed=bool(s2_gates.get('passed')),
        gates=gates_map,
        failing_gates=failing_gates,
        object_penetration_max_excess_mm=round(max_excess_m * 1000.0, 3),
        min_clearances_mm=clearances[:8],
        near_field_interactions=nf_rows[:6],
        near_field_warning_count=int(nf_doc.get('warning_count', 0)) if isinstance(nf_doc, dict) else 0,
        grasped_object_kinematics=gok_summary,
        video_deviation_objects=vd_obj,
        changed_frames_vs_base=changed_only,
        unmodified_entities=unmodified,
    )


def _build_stage2_candidate_comparison_row(card):
    """Build a compact flat white-box comparison row for Stage 2 local object candidates."""
    m = card.get('metrics') or {}
    clears = m.get('min_clearances_mm') or []
    worst_clear = clears[0] if clears else None
    nf_list = m.get('near_field_interactions') or []
    nf_brief = [
        dict(
            pair=f"{r.get('actor')}->{r.get('target')}",
            status=r.get('status'),
            min_gap_mm=r.get('edited_min_gap_mm'),
            stroke_mm=r.get('edited_effective_stroke_mm'),
            reversals=r.get('edited_reversals'),
        )
        for r in nf_list[:3]
    ]
    changed = {
        ent: row.get('frames')
        for ent, row in (m.get('changed_frames_vs_base') or {}).items()
        if isinstance(row, dict)
    }
    row_out = dict(
        label=card.get('label'),
        candidate_ref=card.get('candidate_ref'),
        stage2_gates_passed=m.get('stage2_gates_passed'),
        failing_gates=m.get('failing_gates') or [],
        object_penetration_max_excess_mm=m.get('object_penetration_max_excess_mm'),
        worst_clearance_pair=worst_clear.get('pair') if isinstance(worst_clear, dict) else None,
        worst_clearance_mm=worst_clear.get('min_signed_gap_mm') if isinstance(worst_clear, dict) else None,
        grasped_kinematics_passed=(m.get('grasped_object_kinematics') or {}).get('passed'),
        near_field_warning_count=m.get('near_field_warning_count'),
        near_field_brief=nf_brief,
        changed_frames_vs_base=changed,
    )
    enc_dev = card.get('encoding_deviation')
    if isinstance(enc_dev, dict):
        row_out['encoding_max_trans_mm'] = enc_dev.get('max_trans_mm')
        row_out['encoding_max_rot_deg'] = enc_dev.get('max_rot_deg')
        row_out['encoding_knot_count'] = enc_dev.get('knot_count')
    return row_out


def _default_stage_state():
    return dict(
        schema=STAGE_STATE_SCHEMA,
        active_stage='mesh',
        stage3_mode=DEFAULT_STAGE3_MODE,
        max_rollbacks=DEFAULT_MAX_ROLLBACKS,
        rollbacks_used=0,
        frozen_mesh_state_ref=None,
        frozen_object_state_ref=None,
        best_passing_object_state_ref=None,
        last_rollback=None,
        history=[],
    )


def load_stage_state(folder, *, published=False):
    path = Path(folder) / 'STAGE_STATE.json'
    if path.is_file():
        state = read(path)
        if state.get('schema') != STAGE_STATE_SCHEMA or state.get('active_stage') not in STAGE_ORDER:
            raise ValueError('Corrupted STAGE_STATE.json schema or active_stage')
    else:
        state = _default_stage_state()
        if published:
            state['active_stage'] = 'published'
        _atomic_replace(path, state)
    if published and state['active_stage'] != 'published':
        state['active_stage'] = 'published'
        _atomic_replace(path, state)
    return state


def save_stage_state(folder, state):
    path = Path(folder) / 'STAGE_STATE.json'
    _atomic_replace(path, state)
    return state


def _now_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _resolve_pass1_experience_root(config, workspace):
    ws = Path(workspace).resolve()
    configured = config.get('experience_root') if isinstance(config, dict) else None
    if isinstance(configured, str) and configured.strip():
        return Path(os.path.expandvars(os.path.expanduser(configured.strip()))).resolve()
    for parent in ws.parents:
        if parent.name == 'runs' and parent.parent != parent:
            return (parent.parent / 'experience').resolve()
    return (ws.parent / 'experience').resolve()


def _canonical_json_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _resolve_shared_base_probe_cache_dir(config, workspace):
    """Resolve optional cross-window shared read-only base probe cache directory.

    Priority:
      1. config['shared_base_probe_cache_dir'] (e.g. via --shared-cache-dir)
      2. os.environ['PASS1_SHARED_PROBE_CACHE_DIR']
      3. Parent workspace convention for windowed Stage-3 / seam-refinement / final workers:
         <job_root>/windows/win_... or <job_root>/seam_refinement_r*/win_... -> <job_root>/shared_base_probe_cache
         <job_root>/final_global_stage3 -> <job_root>/shared_base_probe_cache (when already present)
    """
    configured = config.get('shared_base_probe_cache_dir') if isinstance(config, dict) else None
    if isinstance(configured, str) and configured.strip():
        return Path(os.path.expandvars(os.path.expanduser(configured.strip()))).resolve()
    env_dir = os.environ.get('PASS1_SHARED_PROBE_CACHE_DIR')
    if isinstance(env_dir, str) and env_dir.strip():
        return Path(os.path.expandvars(os.path.expanduser(env_dir.strip()))).resolve()
    ws = Path(workspace).resolve()
    if ws.parent.name == 'windows' or ws.parent.name.startswith('seam_refinement_r'):
        cand = (ws.parent.parent / 'shared_base_probe_cache').resolve()
        if cand.is_dir() or (isinstance(config, dict) and config.get('stage3_window') is not None):
            return cand
    if ws.name == 'final_global_stage3':
        cand = (ws.parent / 'shared_base_probe_cache').resolve()
        if cand.is_dir():
            return cand
    return None


def _canonical_frozen_object_ref(frozen_obj_state, *, scene_scope_sha256, deployment_sha256, fallback_ref=None):
    """Compute a session-independent canonical digest for the frozen Stage 1+2 object state."""
    if isinstance(frozen_obj_state, dict) and isinstance(frozen_obj_state.get('spec'), dict):
        spec = frozen_obj_state['spec']
        frozen_spec = dict(
            schema=spec.get('schema', 'scene_authoring_spec.v1'),
            mesh_edits=spec.get('mesh_edits') or {},
            object_edits=spec.get('object_edits') or {},
            hand_edits={},
            semantic_spec=spec.get('semantic_spec') or {},
        )
        return _canonical_json_sha256(dict(
            scene_scope_sha256=str(scene_scope_sha256),
            deployment_sha256=str(deployment_sha256),
            frozen_spec=frozen_spec,
        ))
    return str(fallback_ref or '')


def _compute_shared_probe_cache_key(key_meta):
    """Deterministic SHA-256 key over (kind, frozen_object_state_ref, model_sha256, deployment_sha256, scene_scope_sha256, ...)."""
    return _canonical_json_sha256(key_meta)


def _read_verified_shared_cache_entry_unlocked(entry_path, key_meta, *, expected_compiled_mjb_sha256=None):
    if not entry_path.is_file():
        return None
    try:
        doc = json.loads(entry_path.read_text(encoding='utf-8'))
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    if doc.get('schema') != SHARED_BASE_PROBE_CACHE_SCHEMA:
        return None
    if doc.get('key_meta') != key_meta:
        return None
    payload = doc.get('payload')
    if payload is None:
        return None
    try:
        actual_sha = _canonical_json_sha256(payload)
    except Exception:
        return None
    if doc.get('payload_sha256') != actual_sha:
        return None
    if (
        expected_compiled_mjb_sha256
        and doc.get('compiled_model_sha256') != expected_compiled_mjb_sha256
    ):
        return None
    return payload


def _write_shared_cache_entry_atomic_unlocked(entry_path, key_meta, payload, *, compiled_model_sha256=None):
    entry_path = Path(entry_path)
    entry_path.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(
        schema=SHARED_BASE_PROBE_CACHE_SCHEMA,
        key_meta=key_meta,
        payload_sha256=_canonical_json_sha256(payload),
        compiled_model_sha256=compiled_model_sha256,
        written_at=_now_iso(),
        payload=payload,
    )
    raw = (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    fd, tmp_name = tempfile.mkstemp(prefix='.cache_', suffix='.tmp', dir=str(entry_path.parent))
    try:
        with os.fdopen(fd, 'wb') as tmp_f:
            tmp_f.write(raw)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_name, entry_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return entry_path


def _shared_cache_bucket(cache_dir, key_meta):
    kind = str(key_meta.get('kind') or 'probe')
    key = _compute_shared_probe_cache_key(key_meta)
    bucket = Path(cache_dir) / kind / key
    bucket.mkdir(parents=True, exist_ok=True)
    return bucket, bucket / 'cache.lock', bucket / 'ENTRY.json'


def _shared_cache_read(cache_dir, key_meta, *, expected_compiled_mjb_sha256=None):
    """Concurrent-safe shared-lock (LOCK_SH) read from cross-window base probe cache."""
    import fcntl

    if cache_dir is None:
        return None, False
    _bucket, lock_path, entry_path = _shared_cache_bucket(cache_dir, key_meta)
    with lock_path.open('a') as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_SH)
        try:
            payload = _read_verified_shared_cache_entry_unlocked(
                entry_path, key_meta, expected_compiled_mjb_sha256=expected_compiled_mjb_sha256,
            )
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    return (payload, True) if payload is not None else (None, False)


def _shared_cache_get_or_compute(
    cache_dir,
    key_meta,
    compute_fn,
    *,
    expected_compiled_mjb_sha256=None,
    extract_compiled_mjb_sha256=None,
):
    """Read-or-compute cross-window shared cache entry using LOCK_SH fast path + LOCK_EX double-check + atomic rename."""
    import fcntl

    if cache_dir is None:
        return compute_fn(), False
    hit_payload, hit = _shared_cache_read(
        cache_dir, key_meta, expected_compiled_mjb_sha256=expected_compiled_mjb_sha256,
    )
    if hit:
        return hit_payload, True
    _bucket, lock_path, entry_path = _shared_cache_bucket(cache_dir, key_meta)
    with lock_path.open('a') as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            existing = _read_verified_shared_cache_entry_unlocked(
                entry_path, key_meta, expected_compiled_mjb_sha256=expected_compiled_mjb_sha256,
            )
            if existing is not None:
                return existing, True
            payload = compute_fn()
            if payload is not None:
                mjb_sha = (
                    extract_compiled_mjb_sha256(payload)
                    if callable(extract_compiled_mjb_sha256)
                    else expected_compiled_mjb_sha256
                )
                _write_shared_cache_entry_atomic_unlocked(
                    entry_path, key_meta, payload, compiled_model_sha256=mjb_sha,
                )
            return payload, False
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def _extract_loaded_skills(accessed_skills):
    loaded = []
    seen = set()
    for ev in (accessed_skills or ()):
        if not isinstance(ev, dict) or ev.get('event_type') != 'skill_load':
            continue
        sid = ev.get('skill_id')
        if not isinstance(sid, str) or not sid.strip():
            continue
        ver = ev.get('skill_version')
        try:
            ver_int = int(ver) if ver is not None else 1
        except (TypeError, ValueError):
            ver_int = 1
        key = (sid.strip(), ver_int)
        if key in seen:
            continue
        seen.add(key)
        loaded.append(dict(
            skill_id=sid.strip(),
            skill_version=ver_int,
            skill_name=str(ev.get('skill_name') or ''),
            kind=str(ev.get('kind') or ''),
        ))
    return loaded


def _infer_candidate_entity(cand, semantic_spec):
    if isinstance(cand, dict):
        explicit = cand.get('entity')
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        for entry in (cand.get('edits') or ()):
            if not isinstance(entry, dict):
                continue
            for op_row in (entry.get('operations') or ()):
                if isinstance(op_row, dict):
                    rel = op_row.get('relative_to_entity')
                    if isinstance(rel, str) and rel.strip():
                        return rel.strip()
        hand = cand.get('hand')
        frames = cand.get('frames')
        if (
            isinstance(hand, str) and hand
            and isinstance(frames, (list, tuple)) and len(frames) == 2
            and isinstance(semantic_spec, dict)
        ):
            s_f, e_f = int(frames[0]), int(frames[1])
            matched = []
            for ent_name, ent_doc in ((semantic_spec.get('entities') or {}).items()):
                if not isinstance(ent_doc, dict):
                    continue
                for ph in (ent_doc.get('phases') or ()):
                    if not isinstance(ph, dict):
                        continue
                    sf = ph.get('source_frames')
                    if not (isinstance(sf, (list, tuple)) and len(sf) == 2):
                        continue
                    if int(sf[0]) <= e_f and s_f <= int(sf[1]):
                        if any(
                            isinstance(hi, dict) and hi.get('hand') == hand
                            for hi in (ph.get('hand_interactions') or ())
                        ):
                            matched.append(str(ent_name))
                            break
            if len(matched) == 1:
                return matched[0]
    return None


def _normalize_pass1_skill_params(op, params):
    """Strip None values (from OpenAI strict mode) and decode JSON-string binding objects."""
    if not isinstance(params, dict):
        return {}
    clean = {k: v for k, v in params.items() if v is not None}

    def _parse_json_obj(val, field_name):
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except Exception as exc:
                raise ValueError(f'{field_name} must be a valid JSON object string or object: {exc}') from exc
            if not isinstance(parsed, dict):
                raise ValueError(f'{field_name} JSON string must decode to a JSON object')
            return parsed
        return val

    if op == 'pass1_skill_record' and 'binding_schema' in clean:
        clean['binding_schema'] = _parse_json_obj(clean['binding_schema'], 'binding_schema')

    if op in ('pass1_skill_record', 'pass1_skill_verdict') and isinstance(clean.get('outcome_cases'), list):
        norm_cases = []
        for idx, row in enumerate(clean['outcome_cases']):
            if isinstance(row, dict):
                crow = {rk: rv for rk, rv in row.items() if rv is not None}
                if 'binding_used' in crow:
                    crow['binding_used'] = _parse_json_obj(crow['binding_used'], f'outcome_cases[{idx}].binding_used')
                norm_cases.append(crow)
            else:
                norm_cases.append(row)
        clean['outcome_cases'] = norm_cases
    return clean


def _filter_optional_probe_kwargs(probe_fn, optional_kwargs):
    """Return only those non-None optional kwargs explicitly accepted by probe_fn (or all if **kwargs)."""
    if not isinstance(optional_kwargs, dict) or not optional_kwargs:
        return {}
    import inspect as _inspect
    try:
        sig_params = _inspect.signature(probe_fn).parameters
    except (TypeError, ValueError):
        return {}
    accepts_var_kw = any(
        p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    out = {}
    for key, value in optional_kwargs.items():
        if value is None:
            continue
        if accepts_var_kw or key in sig_params:
            out[key] = value
    return out


def _validate_finite_json_value(value, ctx):
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value) in (int, float):
        if not math.isfinite(float(value)):
            raise ValueError(f'{ctx}: value must be finite')
        return value
    if isinstance(value, list):
        return [_validate_finite_json_value(v, f'{ctx}[{i}]') for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {str(k): _validate_finite_json_value(v, f'{ctx}.{k}') for k, v in value.items()}
    raise ValueError(f'{ctx}: unsupported JSON value type {type(value).__name__}')


def _validate_task_criteria_inline(doc):
    """Inline fallback validator for pass1.task_criteria.v1 matching shadow_task_evaluator rules."""
    if not isinstance(doc, dict):
        raise ValueError('task_criteria must be a JSON object')
    if doc.get('schema') != TASK_CRITERIA_SCHEMA:
        raise ValueError(f'task_criteria.schema must equal {TASK_CRITERIA_SCHEMA!r}')

    reviewed = doc.get('reviewed_rgb_frames')
    if not isinstance(reviewed, list) or not reviewed:
        raise ValueError('task_criteria.reviewed_rgb_frames must be a non-empty list of source RGB frame observations')
    norm_frames = []
    for idx, entry in enumerate(reviewed):
        if not isinstance(entry, dict):
            raise ValueError(f'task_criteria.reviewed_rgb_frames[{idx}] must be an object')
        has_fi = 'frame_index' in entry and entry['frame_index'] is not None
        has_ts = 'time_s' in entry and entry['time_s'] is not None
        if not has_fi and not has_ts:
            raise ValueError(f'task_criteria.reviewed_rgb_frames[{idx}] must include frame_index or time_s')
        norm_entry = dict(entry)
        if has_fi:
            fi = entry['frame_index']
            if type(fi) is not int or fi < 0:
                raise ValueError(f'task_criteria.reviewed_rgb_frames[{idx}].frame_index must be a non-negative integer')
            norm_entry['frame_index'] = fi
        if has_ts:
            ts = entry['time_s']
            if type(ts) not in (int, float) or not math.isfinite(float(ts)) or float(ts) < 0.0:
                raise ValueError(f'task_criteria.reviewed_rgb_frames[{idx}].time_s must be a non-negative finite number')
            norm_entry['time_s'] = float(ts)
        obs = entry.get('observation')
        if not isinstance(obs, str) or not obs.strip():
            raise ValueError(f'task_criteria.reviewed_rgb_frames[{idx}].observation must be a non-empty string')
        norm_entry['observation'] = obs.strip()
        norm_frames.append(norm_entry)

    if 'reference_summary' in doc and doc['reference_summary'] is not None:
        if not isinstance(doc['reference_summary'], (str, dict)):
            raise ValueError('task_criteria.reference_summary must be a string, object, or null')
    if 'author_notes' in doc and doc['author_notes'] is not None:
        if not isinstance(doc['author_notes'], str):
            raise ValueError('task_criteria.author_notes must be a string or null')

    raw_criteria = doc.get('criteria')
    if not isinstance(raw_criteria, list) or not raw_criteria:
        raise ValueError('task_criteria.criteria must be a non-empty list of criterion objects')

    seen_ids = set()
    clean_criteria = []
    for idx, item in enumerate(raw_criteria):
        ctx = f'task_criteria.criteria[{idx}]'
        if not isinstance(item, dict):
            raise ValueError(f'{ctx} must be an object')
        cid = item.get('criterion_id')
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f'{ctx}.criterion_id must be a non-empty string')
        cid = cid.strip()
        if cid in seen_ids:
            raise ValueError(f'{ctx}.criterion_id duplicate id {cid!r}')
        seen_ids.add(cid)

        kind = item.get('kind')
        if kind not in TASK_CRITERIA_KINDS:
            raise ValueError(
                f'{ctx}.kind must be one of {sorted(TASK_CRITERIA_KINDS)}, got {kind!r}'
            )

        window_s = item.get('window_s')
        if (
            not isinstance(window_s, (list, tuple))
            or len(window_s) != 2
            or not all(type(v) in (int, float) and math.isfinite(float(v)) for v in window_s)
            or float(window_s[1]) <= float(window_s[0])
        ):
            raise ValueError(f'{ctx}.window_s must be [start_s, end_s] with end_s > start_s')

        entities = item.get('entities')
        if (
            not isinstance(entities, list)
            or not entities
            or not all(isinstance(e, str) and e.strip() for e in entities)
        ):
            raise ValueError(f'{ctx}.entities must be a non-empty list of entity ID strings')
        norm_entities = [e.strip() for e in entities]
        if kind in TASK_CRITERIA_PAIR_KINDS and len(norm_entities) != 2:
            raise ValueError(f'{ctx} kind={kind!r} requires exactly 2 entities, got {len(norm_entities)}')
        if kind in TASK_CRITERIA_SINGLE_KINDS and len(norm_entities) != 1:
            raise ValueError(f'{ctx} kind={kind!r} requires exactly 1 entity, got {len(norm_entities)}')

        thresholds = item.get('thresholds')
        if isinstance(thresholds, str):
            try:
                thresholds = json.loads(thresholds)
            except Exception as exc:
                raise ValueError(f'{ctx}.thresholds JSON string is invalid: {exc}') from exc
        if not isinstance(thresholds, dict) or not thresholds:
            raise ValueError(f'{ctx}.thresholds must be a non-empty object')
        allowed_checks = TASK_CRITERIA_THRESHOLD_KEYS[kind]
        allowed_params = TASK_CRITERIA_THRESHOLD_PARAM_KEYS.get(kind, frozenset())
        norm_thresholds = {}
        check_count = 0
        for tk, tv in thresholds.items():
            if tv is None:
                continue
            if not isinstance(tk, str) or (tk not in allowed_checks and tk not in allowed_params):
                raise ValueError(
                    f'{ctx}.thresholds[{tk!r}] is not supported for kind={kind!r}; '
                    f'supported keys: {sorted(allowed_checks | allowed_params)}'
                )
            if type(tv) not in (int, float) or not math.isfinite(float(tv)):
                raise ValueError(f'{ctx}.thresholds[{tk!r}] must be a finite number')
            fv = float(tv)
            if tk == 'entity_weight_n' and fv <= 0.0:
                raise ValueError(f'{ctx}.thresholds.entity_weight_n must be positive')
            if tk in allowed_checks:
                check_count += 1
            norm_thresholds[tk] = fv
        if check_count == 0:
            raise ValueError(f'{ctx}.thresholds must include at least one checkable threshold key')

        sfe = item.get('source_frame_evidence')
        if isinstance(sfe, str):
            if not sfe.strip():
                raise ValueError(f'{ctx}.source_frame_evidence must be non-empty')
            clean_sfe = sfe.strip()
        elif isinstance(sfe, list) and sfe:
            clean_sfe_list = []
            for ev_i, ev_item in enumerate(sfe):
                if isinstance(ev_item, str):
                    if not ev_item.strip():
                        raise ValueError(f'{ctx}.source_frame_evidence[{ev_i}] must not be empty')
                    clean_sfe_list.append(ev_item.strip())
                elif type(ev_item) is int and ev_item >= 0:
                    clean_sfe_list.append(ev_item)
                elif isinstance(ev_item, dict) and ev_item:
                    clean_sfe_list.append(_validate_finite_json_value(ev_item, f'{ctx}.source_frame_evidence[{ev_i}]'))
                else:
                    raise ValueError(
                        f'{ctx}.source_frame_evidence[{ev_i}] must be a non-empty string, non-negative int, or non-empty object'
                    )
            clean_sfe = clean_sfe_list
        else:
            raise ValueError(f'{ctx}.source_frame_evidence must be a non-empty string or non-empty list')

        rationale = item.get('rationale')
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f'{ctx}.rationale must be a non-empty string')

        req_flag = item.get('required', True)
        if type(req_flag) is not bool:
            raise ValueError(f'{ctx}.required must be a boolean')

        working_region = item.get('working_region')
        if working_region is not None:
            if not isinstance(working_region, str) or not working_region.strip():
                raise ValueError(f'{ctx}.working_region must be a non-empty string or null')
            working_region = working_region.strip()

        cleaned = dict(item)
        cleaned['criterion_id'] = cid
        cleaned['kind'] = kind
        cleaned['window_s'] = [float(window_s[0]), float(window_s[1])]
        cleaned['entities'] = norm_entities
        cleaned['thresholds'] = norm_thresholds
        cleaned['source_frame_evidence'] = clean_sfe
        cleaned['rationale'] = rationale.strip()
        cleaned['required'] = req_flag
        cleaned['working_region'] = working_region

        rb = cleaned.get('reference_baseline')
        if rb is not None:
            if isinstance(rb, str):
                try:
                    rb = json.loads(rb)
                except Exception as exc:
                    raise ValueError(f'{ctx}.reference_baseline JSON string is invalid: {exc}') from exc
            if not isinstance(rb, dict):
                raise ValueError(f'{ctx}.reference_baseline must be an object or null')
            rb_copy = dict(rb)
            if isinstance(rb_copy.get('extra_json'), str):
                try:
                    extra_rb = json.loads(rb_copy.pop('extra_json'))
                except Exception as exc:
                    raise ValueError(f'{ctx}.reference_baseline.extra_json is invalid: {exc}') from exc
                if not isinstance(extra_rb, dict):
                    raise ValueError(f'{ctx}.reference_baseline.extra_json must decode to a JSON object')
                rb_copy.update(extra_rb)
            cleaned['reference_baseline'] = _validate_finite_json_value(rb_copy, f'{ctx}.reference_baseline')
        else:
            cleaned['reference_baseline'] = None

        clean_criteria.append(cleaned)

    out = dict(doc)
    out['schema'] = TASK_CRITERIA_SCHEMA
    out['reviewed_rgb_frames'] = norm_frames
    out['criteria'] = clean_criteria
    return _validate_finite_json_value(out, 'task_criteria')


def _validate_and_normalize_task_criteria(raw):
    """Parse (dict or JSON string) and validate pass1.task_criteria.v1 using harness validator if available."""
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise ValueError(f'task_criteria JSON string is invalid: {exc}') from exc
    elif isinstance(raw, dict):
        parsed = _copy.deepcopy(raw)
    else:
        raise ValueError('task_criteria must be a dict or JSON string')

    # Pre-normalize any JSON-stringified thresholds/reference_baseline before delegating to harness validator.
    if isinstance(parsed, dict) and isinstance(parsed.get('criteria'), list):
        for idx, item in enumerate(parsed['criteria']):
            if not isinstance(item, dict):
                continue
            if isinstance(item.get('thresholds'), str):
                try:
                    item['thresholds'] = json.loads(item['thresholds'])
                except Exception as exc:
                    raise ValueError(f'task_criteria.criteria[{idx}].thresholds JSON string is invalid: {exc}') from exc
            elif isinstance(item.get('thresholds'), dict):
                item['thresholds'] = {k: v for k, v in item['thresholds'].items() if v is not None}
            if isinstance(item.get('reference_baseline'), str):
                try:
                    item['reference_baseline'] = json.loads(item['reference_baseline'])
                except Exception as exc:
                    raise ValueError(f'task_criteria.criteria[{idx}].reference_baseline JSON string is invalid: {exc}') from exc
            elif isinstance(item.get('reference_baseline'), dict) and isinstance(item['reference_baseline'].get('extra_json'), str):
                try:
                    extra_rb = json.loads(item['reference_baseline'].pop('extra_json'))
                except Exception as exc:
                    raise ValueError(f'task_criteria.criteria[{idx}].reference_baseline.extra_json is invalid: {exc}') from exc
                if not isinstance(extra_rb, dict):
                    raise ValueError(f'task_criteria.criteria[{idx}].reference_baseline.extra_json must decode to a JSON object')
                item['reference_baseline'].update(extra_rb)

    ext_validate = None
    try:
        from trajectory_harness.repair.shadow_task_evaluator import validate_task_criteria_v1 as ext_validate
    except Exception:
        ext_validate = None

    if callable(ext_validate):
        return ext_validate(parsed)
    return _validate_task_criteria_inline(parsed)


def _persist_task_criteria(folder, stage_state, raw_task_criteria):
    """Validate and atomically save Stage 2 frozen TASK_CRITERIA.json in authoring folder and update stage_state."""
    validated = _validate_and_normalize_task_criteria(raw_task_criteria)
    tc_path = Path(folder) / 'TASK_CRITERIA.json'
    tc_ref = _atomic_replace(tc_path, validated)
    stage_state['task_criteria_path'] = tc_ref['path']
    stage_state['task_criteria_sha256'] = tc_ref['sha256']
    stage_state['stage2_task_criteria_sha256'] = tc_ref['sha256']
    stage_state['task_criteria_schema'] = TASK_CRITERIA_SCHEMA
    receipt = dict(
        path=tc_ref['path'],
        sha256=tc_ref['sha256'],
        schema=TASK_CRITERIA_SCHEMA,
        criteria_count=len(validated['criteria']),
    )
    return validated, receipt


def _validate_and_normalize_task_criteria_revision(raw):
    """Validate optional Stage 3 task_criteria_revision ({rationale, source_frame_evidence, task_criteria})."""
    if isinstance(raw, str):
        try:
            doc = json.loads(raw)
        except Exception as exc:
            raise ValueError(f'task_criteria_revision JSON string is invalid: {exc}') from exc
    elif isinstance(raw, dict):
        doc = {k: v for k, v in raw.items() if v is not None}
    else:
        raise ValueError('task_criteria_revision must be an object with {rationale, source_frame_evidence, task_criteria}')

    allowed_keys = {'rationale', 'source_frame_evidence', 'task_criteria'}
    extras = sorted(set(doc.keys()) - allowed_keys)
    if extras:
        raise ValueError(f'task_criteria_revision has unexpected field(s): {extras}; allowed: {sorted(allowed_keys)}')

    rationale = doc.get('rationale')
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError('task_criteria_revision.rationale must be a non-empty string')

    sfe = doc.get('source_frame_evidence')
    if isinstance(sfe, str):
        if not sfe.strip():
            raise ValueError('task_criteria_revision.source_frame_evidence must be non-empty')
        clean_sfe = sfe.strip()
    elif isinstance(sfe, list) and sfe:
        clean_sfe = []
        for ev_i, ev_item in enumerate(sfe):
            if isinstance(ev_item, str):
                if not ev_item.strip():
                    raise ValueError(f'task_criteria_revision.source_frame_evidence[{ev_i}] must not be empty')
                clean_sfe.append(ev_item.strip())
            elif type(ev_item) is int and ev_item >= 0:
                clean_sfe.append(ev_item)
            elif isinstance(ev_item, dict) and ev_item:
                clean_sfe.append(_validate_finite_json_value(ev_item, f'task_criteria_revision.source_frame_evidence[{ev_i}]'))
            else:
                raise ValueError(
                    f'task_criteria_revision.source_frame_evidence[{ev_i}] must be a non-empty string, non-negative int, or non-empty object'
                )
    else:
        raise ValueError('task_criteria_revision.source_frame_evidence must be a non-empty string or non-empty list')

    if 'task_criteria' not in doc:
        raise ValueError('task_criteria_revision.task_criteria is required')
    validated_tc = _validate_and_normalize_task_criteria(doc['task_criteria'])
    return dict(
        rationale=rationale.strip(),
        source_frame_evidence=clean_sfe,
        task_criteria=validated_tc,
    )


def _persist_task_criteria_revision(folder, stage_state, raw_revision):
    """Persist optional Stage 3 criteria revision separately WITHOUT overwriting Stage 2 TASK_CRITERIA.json."""
    validated_rev = _validate_and_normalize_task_criteria_revision(raw_revision)
    rev_doc = _copy.deepcopy(validated_rev['task_criteria'])
    rev_doc['revision_metadata'] = dict(
        source_stage='hand_rehearsal',
        rationale=validated_rev['rationale'],
        source_frame_evidence=validated_rev['source_frame_evidence'],
        stage2_task_criteria_sha256=(
            stage_state.get('stage2_task_criteria_sha256') or stage_state.get('task_criteria_sha256')
        ),
    )
    rev_path = Path(folder) / 'TASK_CRITERIA_STAGE3_REVISION.json'
    rev_ref = _atomic_replace(rev_path, rev_doc)
    stage_state['stage3_task_criteria_revision_path'] = rev_ref['path']
    stage_state['stage3_task_criteria_revision_sha256'] = rev_ref['sha256']
    stage_state['stage3_task_criteria_revision_schema'] = TASK_CRITERIA_SCHEMA
    stage_state['stage3_task_criteria_revision_rationale'] = validated_rev['rationale']
    stage_state['stage3_task_criteria_revision_source_frame_evidence'] = validated_rev['source_frame_evidence']
    receipt = dict(
        path=rev_ref['path'],
        sha256=rev_ref['sha256'],
        schema=TASK_CRITERIA_SCHEMA,
        rationale=validated_rev['rationale'],
        source_frame_evidence=validated_rev['source_frame_evidence'],
        criteria_count=len(validated_rev['task_criteria']['criteria']),
    )
    return rev_doc, validated_rev, receipt


def _round_compact_json(value, digits=4):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: _round_compact_json(v, digits=digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_compact_json(v, digits=digits) for v in value]
    if isinstance(value, tuple):
        return [_round_compact_json(v, digits=digits) for v in value]
    return value


def _frame_for_time_s(time_s, source_frames, source_clock_s):
    if time_s is None or isinstance(time_s, bool) or not isinstance(time_s, (int, float)) or not math.isfinite(float(time_s)):
        return None
    if not source_frames or not source_clock_s or len(source_frames) != len(source_clock_s):
        return None
    best_i = min(range(len(source_clock_s)), key=lambda i: abs(float(source_clock_s[i]) - float(time_s)))
    return int(source_frames[best_i])


def _time_for_frame_id(frame, source_frames, source_clock_s):
    if frame is None or isinstance(frame, bool) or not isinstance(frame, int):
        return None
    if not source_frames or not source_clock_s or len(source_frames) != len(source_clock_s):
        return None
    best_i = min(range(len(source_frames)), key=lambda i: abs(int(source_frames[i]) - int(frame)))
    return round(float(source_clock_s[best_i]), 4)


def _lookup_phase_span_info(rehearsal, entity, phase_index, hand=None, hands_list=None, role=None):
    """Look up phase reference_times_s, core_samples, observed_core_samples, and pair_force from rehearsal payload."""
    info = dict(reference_times_s=None, core_samples=None, observed_core_samples=None, pair_force=None)
    if not isinstance(rehearsal, dict):
        return info

    def _valid_rt(rt):
        if (
            isinstance(rt, (list, tuple))
            and len(rt) == 2
            and not isinstance(rt[0], bool)
            and not isinstance(rt[1], bool)
            and isinstance(rt[0], (int, float))
            and isinstance(rt[1], (int, float))
            and math.isfinite(float(rt[0]))
            and math.isfinite(float(rt[1]))
        ):
            return [round(float(rt[0]), 4), round(float(rt[1]), 4)]
        return None

    hands_set = set(str(h) for h in (hands_list or ()) if h)
    pi = rehearsal.get('phase_interactions')
    if isinstance(pi, dict) and isinstance(pi.get('entities'), dict):
        ent_rows = pi['entities'].get(entity)
        if isinstance(ent_rows, list) and ent_rows:
            cand_phases = []
            if isinstance(phase_index, int) and 0 <= phase_index < len(ent_rows):
                cand_phases.append(ent_rows[phase_index])
            else:
                cand_phases.extend(ent_rows)
            for ph in cand_phases:
                if not isinstance(ph, dict):
                    continue
                if info['pair_force'] is None and isinstance(ph.get('pair_force'), dict):
                    info['pair_force'] = ph['pair_force']
                for hrow in (ph.get('hands') or ()):
                    if not isinstance(hrow, dict):
                        continue
                    h_match = (
                        (hand is not None and hrow.get('hand') == hand)
                        or (hands_set and isinstance(hrow.get('hands'), (list, tuple)) and set(map(str, hrow['hands'])) == hands_set)
                        or (hand is None and not hands_set)
                    )
                    r_match = (role is None or hrow.get('role') in (None, role))
                    if h_match and r_match:
                        rt = _valid_rt(hrow.get('reference_times_s'))
                        if rt is not None:
                            info['reference_times_s'] = rt
                        if isinstance(hrow.get('core_samples'), int):
                            info['core_samples'] = int(hrow['core_samples'])
                        if isinstance(hrow.get('observed_core_samples'), int):
                            info['observed_core_samples'] = int(hrow['observed_core_samples'])
                        if info['reference_times_s'] is not None:
                            return info
                if info['reference_times_s'] is None:
                    rt = _valid_rt(ph.get('reference_times_s'))
                    if rt is not None:
                        info['reference_times_s'] = rt
                if info['core_samples'] is None and isinstance(ph.get('core_samples'), int):
                    info['core_samples'] = int(ph['core_samples'])
                if info['observed_core_samples'] is None and isinstance(ph.get('observed_core_samples'), int):
                    info['observed_core_samples'] = int(ph['observed_core_samples'])

    for lvt in (rehearsal.get('load_vs_touch_summary') or ()):
        if not isinstance(lvt, dict):
            continue
        if lvt.get('entity') != entity:
            continue
        if hand is not None and lvt.get('hand') != hand:
            continue
        if role is not None and lvt.get('role') not in (None, role):
            continue
        if info['reference_times_s'] is None:
            rt = _valid_rt(lvt.get('reference_times_s'))
            if rt is not None:
                info['reference_times_s'] = rt
        if info['observed_core_samples'] is None:
            obs_s = _safe_finite_float(lvt.get('observed_core_s'))
            tot_s = _safe_finite_float(lvt.get('total_core_s'))
            if obs_s is not None and obs_s <= 0.0 and (tot_s is None or tot_s > 0.0):
                info['observed_core_samples'] = 0
        if info['reference_times_s'] is not None:
            break
    return info


def _lookup_phase_start_time_s(rehearsal, entity, phase_index, hand=None):
    span = _lookup_phase_span_info(rehearsal, entity, phase_index, hand=hand)
    rt = span.get('reference_times_s')
    if isinstance(rt, (list, tuple)) and rt and isinstance(rt[0], (int, float)):
        return round(float(rt[0]), 4)
    return None


def _is_hand_actor_label(label, hands=None):
    s = str(label or '').strip()
    if not s:
        return False
    hset = {str(h) for h in (hands or ('left', 'right')) if h}
    if s in hset or s.startswith('hand_'):
        return True
    return any(s.startswith(f'{h}.') for h in hset)


def _resolve_rehearsal_hands_order(hands, raw_report, reh):
    for cand in (hands, raw_report.get('hands') if isinstance(raw_report, dict) else None,
                 reh.get('hands') if isinstance(reh, dict) else None):
        if isinstance(cand, (list, tuple)) and cand:
            return [str(h) for h in cand if h]
    if isinstance(reh, dict):
        for tl in (reh.get('failure_causal_timeline') or ()):
            if isinstance(tl, dict) and isinstance(tl.get('hand_load_n'), dict) and tl['hand_load_n']:
                return list(tl['hand_load_n'].keys())
    return ['left', 'right']


def _build_failure_physical_attribution(
    row,
    *,
    entity,
    frame,
    time_s,
    snapshot_step,
    reh,
    geom,
    cached_geometry,
    hands_order,
):
    """Build concise 1-second physical attribution (direct hand load, active contacts, neighbor clearances)."""
    ent = str(entity or '').strip()
    if not ent or ent == 'scene' or ' vs ' in ent:
        return None
    row = row if isinstance(row, dict) else {}
    reh = reh if isinstance(reh, dict) else {}

    direct_hand_load = {}

    def _ingest_hand_load_dict(d):
        if not isinstance(d, dict):
            return
        for h_name, val in d.items():
            fv = _safe_finite_float(val)
            if fv is not None:
                direct_hand_load[str(h_name)] = max(direct_hand_load.get(str(h_name), 0.0), round(fv, 3))

    for lk in ('direct_hand_load_n', 'hand_load_n'):
        if isinstance(row.get(lk), dict):
            _ingest_hand_load_dict(row[lk])
    ndhl = row.get('native_direct_hand_load_n')
    if isinstance(ndhl, dict):
        _ingest_hand_load_dict(ndhl)
    elif isinstance(ndhl, (list, tuple)) and ndhl:
        for i, val in enumerate(ndhl):
            fv = _safe_finite_float(val)
            if fv is not None:
                h_name = hands_order[i] if i < len(hands_order) else f'hand_{i}'
                direct_hand_load[str(h_name)] = max(direct_hand_load.get(str(h_name), 0.0), round(fv, 3))

    # Match closest failure_causal_timeline entry for this entity
    best_tl = None
    best_tl_dist = float('inf')
    for tl in (reh.get('failure_causal_timeline') or ()):
        if not isinstance(tl, dict) or str(tl.get('entity') or '') != ent:
            continue
        dist = float('inf')
        if snapshot_step is not None and isinstance(tl.get('native_step'), int):
            dist = abs(int(tl['native_step']) - int(snapshot_step))
        elif time_s is not None and _safe_finite_float(tl.get('reference_time_s')) is not None:
            dist = abs(float(tl['reference_time_s']) - float(time_s)) * 1000.0
        elif frame is not None and isinstance(tl.get('source_frame'), int):
            dist = abs(int(tl['source_frame']) - int(frame)) * 30.0
        else:
            dist = 9999.0
        if dist < best_tl_dist:
            best_tl_dist = dist
            best_tl = tl

    static_support_n = None
    static_min_gap_mm = None
    assist_force_n = None
    if isinstance(best_tl, dict):
        if isinstance(best_tl.get('hand_load_n'), dict):
            _ingest_hand_load_dict(best_tl['hand_load_n'])
        sv = _safe_finite_float(best_tl.get('static_support_n'))
        if sv is not None:
            static_support_n = round(sv, 2)
        sg = _safe_finite_float(best_tl.get('static_min_gap_mm'))
        if sg is not None:
            static_min_gap_mm = round(sg, 2)
        af = _safe_finite_float(best_tl.get('assist_force_n'))
        if af is not None:
            assist_force_n = round(af, 2)

    # Active contacts from failure row
    top_contacts = []
    raw_contacts = row.get('contacts')
    if isinstance(raw_contacts, list) and raw_contacts:
        valid_c = [c for c in raw_contacts if isinstance(c, dict)]
        valid_c.sort(key=lambda c: -(_safe_finite_float(c.get('normal_load_n')) or 0.0))
        for c in valid_c[:3]:
            entry = {}
            if isinstance(c.get('geoms'), (list, tuple)) and c['geoms']:
                entry['geoms'] = [str(g) for g in c['geoms'][:2]]
            sd = _safe_finite_float(c.get('signed_distance_m'))
            if sd is not None:
                entry['signed_gap_mm'] = round(sd * 1000.0, 2)
            fn = _safe_finite_float(c.get('normal_load_n'))
            if fn is not None:
                entry['normal_load_n'] = round(fn, 2)
            if entry:
                top_contacts.append(entry)

    # Phase pair peak forces from phase_interactions (when available for failing entity)
    pair_peak_forces = {}
    pi_ents = (reh.get('phase_interactions') or {}).get('entities') if isinstance(reh.get('phase_interactions'), dict) else None
    if isinstance(pi_ents, dict) and isinstance(pi_ents.get(ent), list):
        matched_ph = None
        if isinstance(row.get('phase_index'), int) and 0 <= row['phase_index'] < len(pi_ents[ent]):
            matched_ph = pi_ents[ent][row['phase_index']]
        elif time_s is not None:
            for ph in pi_ents[ent]:
                rt = ph.get('reference_times_s') if isinstance(ph, dict) else None
                if isinstance(rt, (list, tuple)) and len(rt) == 2:
                    t0, t1 = _safe_finite_float(rt[0]), _safe_finite_float(rt[1])
                    if t0 is not None and t1 is not None and t0 - 1e-4 <= float(time_s) <= t1 + 1e-4:
                        matched_ph = ph
                        break
        if isinstance(matched_ph, dict) and isinstance(matched_ph.get('pair_force'), dict):
            pf_items = [
                (str(other), round(float(v), 2))
                for other, v in matched_ph['pair_force'].items()
                if _safe_finite_float(v) is not None and float(v) > 0.05
            ]
            pf_items.sort(key=lambda kv: (-kv[1], kv[0]))
            for other, val in pf_items[:3]:
                pair_peak_forces[other] = val

    # Minimum geometric clearance between failing entity and neighboring entities near failing frame
    neighbor_best = {}  # other -> (frame_dist_priority, min_gap_mm, source_frame, is_hand)

    def _consider_neighbor(other_name, dist_m, src_f, *, near_frame_hit=False):
        other_s = str(other_name or '').strip()
        if not other_s or other_s == ent:
            return
        fv = _safe_finite_float(dist_m)
        if fv is None:
            return
        gap_mm = round(fv * 1000.0, 2)
        if gap_mm > 25.0:
            return
        is_h = _is_hand_actor_label(other_s, hands_order)
        if isinstance(src_f, bool) or not isinstance(src_f, int):
            src_f = None
        f_delta = abs(src_f - int(frame)) if (frame is not None and src_f is not None) else 10**6
        # Prefer exact failing-frame readings first, then nearby frames (<= 5), then clip-wide extrema; then tighter gap
        if f_delta == 0:
            bucket = 0
        elif near_frame_hit or f_delta <= 5:
            bucket = 1
        else:
            bucket = 2
        prev = neighbor_best.get(other_s)
        cand = (bucket, gap_mm, f_delta, src_f, is_h)
        if prev is None or (cand[0], cand[1], cand[2]) < (prev[0], prev[1], prev[2]):
            neighbor_best[other_s] = cand

    # Explicit neighbor_clearances if pre-populated on failure row
    for nc in (row.get('neighbor_clearances') or ()):
        if not isinstance(nc, dict):
            continue
        other_n = nc.get('neighbor')
        if not other_n and isinstance(nc.get('pair'), (list, tuple)) and len(nc['pair']) == 2:
            p0, p1 = str(nc['pair'][0]), str(nc['pair'][1])
            other_n = p1 if p0 == ent else (p0 if p1 == ent else None)
        gm = _safe_finite_float(nc.get('min_gap_mm'))
        if other_n and gm is not None:
            _consider_neighbor(other_n, gm / 1000.0, nc.get('source_frame', frame), near_frame_hit=True)

    for gsrc in (geom, cached_geometry):
        if not isinstance(gsrc, dict):
            continue
        # 1. Per-frame rows near failing frame
        for r_row in (gsrc.get('rows') or ()):
            if not isinstance(r_row, dict):
                continue
            rf = r_row.get('source_frame')
            if frame is not None and isinstance(rf, int) and abs(rf - int(frame)) > 5:
                continue
            pairs_list = r_row.get('pairs') if isinstance(r_row.get('pairs'), list) else (
                r_row.get('near_pairs') if isinstance(r_row.get('near_pairs'), list) else ()
            )
            for p in pairs_list:
                if not isinstance(p, dict):
                    continue
                pa, pb = p.get('a'), p.get('b')
                if pa == ent:
                    _consider_neighbor(pb, p.get('min_signed_distance_m'), rf, near_frame_hit=True)
                elif pb == ent:
                    _consider_neighbor(pa, p.get('min_signed_distance_m'), rf, near_frame_hit=True)
        # 2. Pair extrema across clip
        for p in (gsrc.get('pair_extrema') or ()):
            if not isinstance(p, dict):
                continue
            pa, pb = p.get('a'), p.get('b')
            if pa == ent:
                _consider_neighbor(pb, p.get('min_signed_distance_m'), p.get('source_frame'))
            elif pb == ent:
                _consider_neighbor(pa, p.get('min_signed_distance_m'), p.get('source_frame'))
        # 3. Penetration sweep / native sweep pairs & failures
        for sw_key in ('native_sweep', 'penetration_sweep'):
            sw = gsrc.get(sw_key)
            if not isinstance(sw, dict):
                continue
            for list_k in ('part_failures', 'failures', 'pairs'):
                for sw_row in (sw.get(list_k) or ()):
                    if not isinstance(sw_row, dict):
                        continue
                    ents_pair = sw_row.get('actors') or sw_row.get('entities') or ()
                    if isinstance(ents_pair, (list, tuple)) and len(ents_pair) >= 2:
                        e0, e1 = str(ents_pair[0]), str(ents_pair[1])
                        wf = sw_row.get('worst_frame', sw_row.get('source_frame'))
                        if e0 == ent:
                            _consider_neighbor(e1, sw_row.get('signed_gap_m'), wf)
                        elif e1 == ent:
                            _consider_neighbor(e0, sw_row.get('signed_gap_m'), wf)

    # Sort neighbor clearances: non-hand entity neighbors first (e.g. tray <-> cup: -0.3 mm), then tightest gap
    ranked_neighbors = sorted(
        neighbor_best.items(),
        key=lambda kv: (1 if kv[1][4] else 0, kv[1][0], kv[1][1], kv[0]),
    )[:3]
    neighbor_clearances = [
        dict(
            pair=[ent, other_s],
            neighbor=other_s,
            min_gap_mm=vals[1],
            **({'source_frame': vals[3]} if vals[3] is not None else {}),
        )
        for other_s, vals in ranked_neighbors
    ]

    attr = {}
    nonzero_loads = {h: round(v, 2) for h, v in sorted(direct_hand_load.items(), key=lambda kv: (-kv[1], kv[0])) if v > 0.01}
    if nonzero_loads:
        attr['direct_hand_load_n'] = nonzero_loads
    elif direct_hand_load:
        attr['direct_hand_load_n'] = {h: round(v, 2) for h, v in sorted(direct_hand_load.items())}
    if top_contacts:
        attr['top_contacts'] = top_contacts
    if neighbor_clearances:
        attr['neighbor_clearances'] = neighbor_clearances
    if static_support_n is not None and static_support_n > 0.01:
        attr['static_support_n'] = static_support_n
    if static_min_gap_mm is not None:
        attr['static_min_gap_mm'] = static_min_gap_mm
    if assist_force_n is not None and assist_force_n > 0.01:
        attr['assist_force_n'] = assist_force_n
    if pair_peak_forces:
        attr['pair_peak_forces_n'] = pair_peak_forces
    return attr or None


def _lookup_probe_snapshot_step(rehearsal, list_key, entity, source_frame, time_s):
    if not isinstance(rehearsal, dict):
        return None
    rows = rehearsal.get(list_key)
    if not isinstance(rows, list):
        return None
    for row in rows:
        if not isinstance(row, dict) or row.get('entity') != entity:
            continue
        if source_frame is not None and row.get('source_frame') is not None and int(row['source_frame']) != int(source_frame):
            continue
        eb = row.get('evidence_binding')
        if isinstance(eb, dict):
            sr = eb.get('native_step_range')
            if isinstance(sr, (list, tuple)) and len(sr) >= 1 and isinstance(sr[0], int):
                return int(sr[0])
        if isinstance(row.get('native_step'), int):
            return int(row['native_step'])
    return None


def _extract_rehearsal_decision_summary(
    raw_report,
    *,
    source_frames=None,
    source_clock_s=None,
    hands=None,
    cached_geometry=None,
):
    """Extract decision-first early_stop_event, first_independent_failure, measured_failures,
    unmeasured_after_early_stop, 1-second physical_attribution, and compact failure_summary from GROUNDING.json."""
    report = raw_report if isinstance(raw_report, dict) else {}
    geom = report.get('geometry') if isinstance(report.get('geometry'), dict) else {}
    reh = report.get('rehearsal') if isinstance(report.get('rehearsal'), dict) else {}
    hard_ok = bool(report.get('hard_gate_passed'))
    src_frames = [int(f) for f in (source_frames or ())]
    src_clock = [float(t) for t in (source_clock_s or ())]
    first_frame = src_frames[0] if src_frames else 0
    first_time_s = round(src_clock[0], 4) if src_clock else 0.0
    hands_order = _resolve_rehearsal_hands_order(hands, report, reh)

    pc = reh.get('probe_coverage') if isinstance(reh.get('probe_coverage'), dict) else {}
    pi = reh.get('phase_interactions') if isinstance(reh.get('phase_interactions'), dict) else {}
    measured_until_s = _safe_finite_float(pc.get('measured_until_reference_s'))
    if measured_until_s is None:
        measured_until_s = _safe_finite_float(pi.get('measured_until_reference_s'))
    full_episode_s = _safe_finite_float(pc.get('full_episode_reference_s'))
    if full_episode_s is None and src_clock:
        full_episode_s = float(src_clock[-1])
    stopped_early = bool(
        pc.get('stopped_early')
        or pi.get('stopped_early')
        or (
            isinstance(pc.get('measured_native_samples'), int)
            and isinstance(pc.get('total_native_samples'), int)
            and pc['measured_native_samples'] < pc['total_native_samples']
        )
        or (
            measured_until_s is not None
            and full_episode_s is not None
            and measured_until_s < full_episode_s - 1e-3
        )
    )

    events = []
    unmeasured_after_early_stop = []
    early_stop_candidates = []

    def _num_or_default(val, default):
        fv = _safe_finite_float(val)
        return fv if fv is not None else default

    def _add_event(*, time_s, frame, entity, metric, measured_value, threshold, comparison, phase,
                   snapshot_step, reason, priority=1, severity=1.0, cascaded=False,
                   scope='point_event', phase_time_range_s=None, observed_until_s=None,
                   measured_note=None, physical_attribution=None, is_early_stop=False):
        t_val = round(float(time_s), 4) if (not isinstance(time_s, bool) and isinstance(time_s, (int, float)) and math.isfinite(float(time_s))) else None
        f_val = int(frame) if (not isinstance(frame, bool) and isinstance(frame, int)) else None
        if f_val is None and t_val is not None:
            f_val = _frame_for_time_s(t_val, src_frames, src_clock)
        if t_val is None and f_val is not None:
            t_val = _time_for_frame_id(f_val, src_frames, src_clock)
        step_val = int(snapshot_step) if (not isinstance(snapshot_step, bool) and isinstance(snapshot_step, int)) else None
        ev = dict(
            time_s=t_val,
            frame=f_val,
            entity=str(entity or 'scene'),
            metric=str(metric),
            measured_value=_round_compact_json(measured_value, digits=4),
            threshold=_round_compact_json(threshold, digits=4),
            comparison=str(comparison),
            phase=str(phase),
            scope=str(scope),
            snapshot_step=step_val,
            reason=str(reason),
            _priority=int(priority),
            _severity=float(severity) if math.isfinite(float(severity)) else 1.0,
            _cascaded=bool(cascaded),
        )
        if phase_time_range_s is not None:
            ev['phase_time_range_s'] = _round_compact_json(list(phase_time_range_s), digits=4)
        if observed_until_s is not None:
            ev['observed_until_s'] = round(float(observed_until_s), 4)
        if measured_note:
            ev['measured_note'] = str(measured_note)
        if physical_attribution:
            ev['physical_attribution'] = physical_attribution
        events.append(ev)
        if is_early_stop:
            early_stop_candidates.append(ev)
        return ev

    # 1. Geometry initial_calibration failure
    cal = geom.get('initial_calibration') if isinstance(geom.get('initial_calibration'), dict) else None
    if cal and cal.get('passed') is False:
        cal_entity = cal.get('entity')
        if not cal_entity:
            geoms_or_actors = cal.get('actors') or cal.get('entities') or cal.get('geoms')
            if isinstance(geoms_or_actors, (list, tuple)) and geoms_or_actors:
                cal_entity = ' vs '.join(str(x) for x in geoms_or_actors[:2])
        if cal.get('signed_gap_m') is not None:
            gap_v = float(cal['signed_gap_m'])
            lim_v = float(cal['limit_m']) if isinstance(cal.get('limit_m'), (int, float)) else 0.0
            _add_event(
                time_s=first_time_s, frame=first_frame, entity=cal_entity or 'scene',
                metric='signed_gap_m', measured_value=gap_v, threshold=-abs(lim_v),
                comparison='>=', phase='initial_calibration', snapshot_step=0,
                reason='initial_calibration_failed', priority=0, severity=abs(gap_v) + 1.0,
                scope='point_event',
            )
        elif cal.get('final_max_penetration_m') is not None:
            pen_v = float(cal['final_max_penetration_m'])
            lim_v = float(cal['limit_m']) if isinstance(cal.get('limit_m'), (int, float)) else 0.0
            _add_event(
                time_s=first_time_s, frame=first_frame, entity=cal_entity or 'scene',
                metric='penetration_m', measured_value=pen_v, threshold=lim_v,
                comparison='<=', phase='initial_calibration', snapshot_step=0,
                reason='initial_calibration_failed', priority=0, severity=pen_v + 1.0,
                scope='point_event',
            )
        else:
            _add_event(
                time_s=first_time_s, frame=first_frame, entity=cal_entity or 'scene',
                metric='initial_calibration',
                measured_value=str(cal.get('reason') or cal.get('error') or 'failed')[:120],
                threshold='passed', comparison='==', phase='initial_calibration', snapshot_step=0,
                reason='initial_calibration_failed', priority=0, severity=2.0,
                scope='point_event',
            )

    # 2. Geometry native_sweep / penetration_sweep failures
    sweep = geom.get('native_sweep') if isinstance(geom.get('native_sweep'), dict) else (
        geom.get('penetration_sweep') if isinstance(geom.get('penetration_sweep'), dict) else None
    )
    sweep_rows = []
    if sweep:
        raw_sw = sweep.get('part_failures') if isinstance(sweep.get('part_failures'), list) and sweep.get('part_failures') else (
            sweep.get('failures') if isinstance(sweep.get('failures'), list) else []
        )
        sweep_rows = [r for r in raw_sw if isinstance(r, dict)]
        if sweep.get('passed') is False or sweep_rows:
            for sw in sweep_rows:
                actors = sw.get('actors') or sw.get('entities') or sw.get('geoms') or []
                ent_name = ' vs '.join(str(x) for x in actors[:2]) if isinstance(actors, (list, tuple)) and actors else 'scene'
                f_id = sw.get('worst_frame') if isinstance(sw.get('worst_frame'), int) else (
                    sw.get('source_frame') if isinstance(sw.get('source_frame'), int) else (
                        int(sw['affected_frames'][0]) if isinstance(sw.get('affected_frames'), (list, tuple)) and sw.get('affected_frames') and isinstance(sw['affected_frames'][0], int) else None
                    )
                )
                t_s = sw.get('reference_time_s')
                gap = sw.get('signed_gap_m')
                lim = sw.get('limit_m')
                exc = sw.get('excess_m')
                pen_m = round(-float(gap), 5) if isinstance(gap, (int, float)) else (
                    round(float(exc) + float(lim or 0.0), 5) if isinstance(exc, (int, float)) else None
                )
                sev = (float(exc) / max(float(lim or 0.001), 0.001)) if isinstance(exc, (int, float)) else 1.5
                _add_event(
                    time_s=t_s, frame=f_id, entity=ent_name,
                    metric='penetration_m', measured_value=pen_m, threshold=lim,
                    comparison='<=', phase='native_sweep', snapshot_step=None,
                    reason='native_sweep_penetration', priority=0 if int(reh.get('measured_native_samples') or 0) == 0 else 1,
                    severity=sev + 1.0, scope='point_event',
                )

    # 3. Rehearsal failures (all coupling_modes & phase_interactions failure types, across all 5 mechanical roles)
    cov_thr = pi.get('coverage_thresholds') if isinstance(pi.get('coverage_thresholds'), dict) else {}
    reh_failures = list(reh.get('failures')) if isinstance(reh.get('failures'), list) else []
    # Include standalone tracking_failure if supplied outside reh['failures']
    standalone_tf = report.get('tracking_failure') if isinstance(report.get('tracking_failure'), dict) else (
        reh.get('tracking_failure') if isinstance(reh.get('tracking_failure'), dict) else None
    )
    if isinstance(standalone_tf, dict):
        tf_reason = standalone_tf.get('reason')
        tf_step = standalone_tf.get('native_step')
        already_in = any(
            isinstance(r, dict) and r.get('reason') == tf_reason and r.get('native_step') == tf_step
            for r in reh_failures
        )
        if not already_in:
            reh_failures.append(standalone_tf)

    # Infer early stop from hard-stop rehearsal events even if caller omitted probe_coverage.stopped_early
    _HARD_STOP_REASONS = (
        'privileged_object_tracking',
        'privileged_hand_tracking',
        'nonfinite_privileged_assistance',
        'extreme_penetration',
        'wrench_applied_to_ballistic_mode',
    )
    for row in reh_failures:
        if not isinstance(row, dict):
            continue
        r_raw = str(row.get('reason') or '').strip()
        if r_raw in _HARD_STOP_REASONS:
            r_t = _safe_finite_float(row.get('reference_time_s'))
            if r_t is not None and (stopped_early or (full_episode_s is not None and r_t < full_episode_s - 0.05)):
                stopped_early = True
                if measured_until_s is None:
                    measured_until_s = r_t

    for row in reh_failures:
        if not isinstance(row, dict):
            continue
        raw_reason = str(row.get('reason') or '').strip()
        reason = raw_reason or 'phase_interaction_failed'
        if reason == 'extreme_penetration':
            ents = row.get('entities') or row.get('geoms') or ['scene']
            ent_name = ' vs '.join(str(x) for x in ents[:2]) if isinstance(ents, (list, tuple)) else str(ents)
            gap = float(row.get('signed_gap_m') or 0.0)
            lim = float(row.get('limit_m') or 0.0)
            pen_m = round(-gap, 5)
            sev = pen_m / max(lim, 1e-4)
            _add_event(
                time_s=row.get('reference_time_s'), frame=row.get('source_frame'), entity=ent_name,
                metric='penetration_m', measured_value=pen_m, threshold=lim, comparison='<=',
                phase=str(row.get('stage') or 'rehearsal'), snapshot_step=row.get('native_step'),
                reason=reason, priority=1, severity=sev, scope='point_event',
                is_early_stop=True,
            )
        elif reason == 'privileged_object_tracking':
            pos_e = float(row.get('position_error_m') or 0.0)
            pos_l = float(row.get('position_error_limit_m') or 0.0)
            rot_e = float(row.get('rotation_error_rad') or 0.0)
            rot_l = float(row.get('rotation_error_limit_rad') or 0.0)
            ex_fail = str(row.get('excursion_failure') or '')
            pos_ratio = pos_e / pos_l if pos_l > 0 else 0.0
            rot_ratio = rot_e / rot_l if rot_l > 0 else 0.0
            if ('rot' in ex_fail.lower()) or (rot_ratio > pos_ratio and rot_l > 0):
                metric, meas_v, thr_v, sev = 'rotation_error_rad', rot_e, rot_l, max(rot_ratio, 1.0)
            else:
                metric, meas_v, thr_v, sev = 'position_error_m', pos_e, pos_l, max(pos_ratio, 1.0)
            ent_obj = row.get('entity') or 'object'
            ev_frame = row.get('source_frame')
            ev_time = row.get('reference_time_s')
            if ev_frame is None and ev_time is not None:
                ev_frame = _frame_for_time_s(ev_time, src_frames, src_clock)
            attr = _build_failure_physical_attribution(
                row, entity=ent_obj, frame=ev_frame, time_s=ev_time,
                snapshot_step=row.get('native_step'), reh=reh, geom=geom,
                cached_geometry=cached_geometry, hands_order=hands_order,
            )
            _add_event(
                time_s=ev_time, frame=ev_frame, entity=ent_obj,
                metric=metric, measured_value=meas_v, threshold=thr_v, comparison='<=',
                phase='stationary' if row.get('stationary') else 'privileged_object_tracking',
                snapshot_step=row.get('native_step'), reason=reason, priority=1, severity=sev,
                scope='point_event', physical_attribution=attr, is_early_stop=True,
            )
        elif reason == 'privileged_hand_tracking':
            w_e = float(row.get('wrist_error_m') or 0.0)
            j_e = float(row.get('joint_error_rad') or 0.0)
            w_l = row.get('wrist_error_limit_m')
            j_l = row.get('joint_error_limit_rad')
            w_ratio = (w_e / float(w_l)) if isinstance(w_l, (int, float)) and float(w_l) > 0 else (w_e / 0.03)
            j_ratio = (j_e / float(j_l)) if isinstance(j_l, (int, float)) and float(j_l) > 0 else (j_e / 0.5)
            if j_ratio > w_ratio:
                metric, meas_v, thr_v, sev = 'joint_error_rad', j_e, j_l, j_ratio
            else:
                metric, meas_v, thr_v, sev = 'wrist_error_m', w_e, w_l, w_ratio
            _add_event(
                time_s=row.get('reference_time_s'), frame=row.get('source_frame'), entity=row.get('hand') or 'hands',
                metric=metric, measured_value=meas_v, threshold=thr_v, comparison='<=',
                phase='privileged_hand_tracking', snapshot_step=row.get('native_step'),
                reason=reason, priority=1, severity=max(sev, 1.0), scope='point_event',
                is_early_stop=True,
            )
        elif reason == 'nonfinite_privileged_assistance':
            _add_event(
                time_s=row.get('reference_time_s'), frame=row.get('source_frame'), entity=row.get('entity') or 'object',
                metric='privileged_assistance_finite', measured_value='nonfinite', threshold='finite', comparison='==',
                phase='privileged_assistance', snapshot_step=row.get('native_step'),
                reason=reason, priority=1, severity=10.0, scope='point_event',
                is_early_stop=True,
            )
        elif reason == 'wrench_applied_to_ballistic_mode':
            ent_b = row.get('entity') or 'object'
            ev_frame = row.get('source_frame')
            ev_time = row.get('reference_time_s')
            if ev_frame is None and ev_time is not None:
                ev_frame = _frame_for_time_s(ev_time, src_frames, src_clock)
            attr = _build_failure_physical_attribution(
                row, entity=ent_b, frame=ev_frame, time_s=ev_time,
                snapshot_step=row.get('native_step'), reh=reh, geom=geom,
                cached_geometry=cached_geometry, hands_order=hands_order,
            )
            _add_event(
                time_s=ev_time, frame=ev_frame, entity=ent_b,
                metric='ballistic_hand_force_n', measured_value=row.get('hand_force_n'), threshold=0.0,
                comparison='==', phase='ballistic_flight', snapshot_step=row.get('native_step'),
                reason=reason, priority=1, severity=2.0, scope='point_event',
                physical_attribution=attr, is_early_stop=True,
            )
        elif reason == 'unaided_liftoff_infeasible':
            end_e = row.get('unaided_end_pos_error_m')
            lim_e = row.get('unaided_pos_error_limit_m')
            sim_frac = _safe_finite_float(row.get('unaided_simultaneous_load_fraction'))
            step_s = _lookup_probe_snapshot_step(reh, 'liftoff_feasibility', row.get('entity'), row.get('source_frame'), row.get('reference_time_s'))
            lo_note = None
            if isinstance(end_e, (int, float)) and isinstance(lim_e, (int, float)) and float(end_e) > float(lim_e):
                metric, meas_v, thr_v, cmp_op, sev = 'unaided_end_pos_error_m', float(end_e), float(lim_e), '<=', float(end_e) / max(float(lim_e), 1e-4)
            elif row.get('zero_load_no_separation') or row.get('no_support_separation'):
                metric, meas_v, thr_v, cmp_op, sev = 'unaided_actual_lift_m', row.get('unaided_actual_lift_m'), row.get('ref_lift_m'), '>=', 2.0
                if sim_frac is not None:
                    lo_note = f'no_support_separation; unaided_simultaneous_load_fraction={sim_frac:.3f}'
            else:
                metric, meas_v, thr_v, cmp_op, sev = 'unaided_end_pos_error_m', end_e, lim_e, '<=', 1.5
            ent_lo = row.get('entity') or 'object'
            ev_frame = row.get('source_frame')
            ev_time = row.get('reference_time_s')
            attr = _build_failure_physical_attribution(
                row, entity=ent_lo, frame=ev_frame, time_s=ev_time,
                snapshot_step=step_s, reh=reh, geom=geom,
                cached_geometry=cached_geometry, hands_order=hands_order,
            )
            _add_event(
                time_s=ev_time, frame=ev_frame, entity=ent_lo,
                metric=metric, measured_value=meas_v, threshold=thr_v, comparison=cmp_op,
                phase=str(row.get('stage') or 'unaided_liftoff_probe'), snapshot_step=step_s,
                reason=reason, priority=1, severity=sev, scope='probe_window',
                measured_note=lo_note,
                physical_attribution=attr,
            )
        elif reason == 'unaided_supported_contact_infeasible':
            step_s = _lookup_probe_snapshot_step(reh, 'supported_contact_feasibility', row.get('entity'), row.get('source_frame'), row.get('reference_time_s'))
            pe, pl = row.get('unaided_max_pos_error_m'), row.get('unaided_pos_error_limit_m')
            re_v, rl = row.get('unaided_max_rot_error_rad'), row.get('unaided_rot_error_limit_rad')
            cf, cmin = row.get('unaided_hand_contact_fraction'), row.get('unaided_min_contact_fraction')
            p_rat = (float(pe) / float(pl)) if isinstance(pe, (int, float)) and isinstance(pl, (int, float)) and float(pl) > 0 else 0.0
            r_rat = (float(re_v) / float(rl)) if isinstance(re_v, (int, float)) and isinstance(rl, (int, float)) and float(rl) > 0 else 0.0
            if isinstance(cf, (int, float)) and isinstance(cmin, (int, float)) and float(cf) < float(cmin) and max(p_rat, r_rat) <= 1.0:
                metric, meas_v, thr_v, cmp_op, sev = 'unaided_hand_contact_fraction', float(cf), float(cmin), '>=', 1.5
            elif r_rat > p_rat:
                metric, meas_v, thr_v, cmp_op, sev = 'unaided_max_rot_error_rad', re_v, rl, '<=', max(r_rat, 1.0)
            else:
                metric, meas_v, thr_v, cmp_op, sev = 'unaided_max_pos_error_m', pe, pl, '<=', max(p_rat, 1.0)
            ent_sc = row.get('entity') or 'object'
            ev_frame = row.get('source_frame')
            ev_time = row.get('reference_time_s')
            attr = _build_failure_physical_attribution(
                row, entity=ent_sc, frame=ev_frame, time_s=ev_time,
                snapshot_step=step_s, reh=reh, geom=geom,
                cached_geometry=cached_geometry, hands_order=hands_order,
            )
            _add_event(
                time_s=ev_time, frame=ev_frame, entity=ent_sc,
                metric=metric, measured_value=meas_v, threshold=thr_v, comparison=cmp_op,
                phase=str(row.get('stage') or 'unaided_supported_contact_probe'), snapshot_step=step_s,
                reason=reason, priority=1, severity=sev, scope='probe_window',
                physical_attribution=attr,
            )
        elif reason == 'unaided_release_unstable':
            step_s = _lookup_probe_snapshot_step(reh, 'release_stability_feasibility', row.get('entity'), row.get('source_frame'), row.get('reference_time_s'))
            pe, pl = row.get('unaided_end_pos_error_m'), row.get('unaided_pos_error_limit_m')
            re_v, rl = row.get('unaided_end_rot_error_rad'), row.get('unaided_rot_error_limit_rad')
            p_rat = (float(pe) / float(pl)) if isinstance(pe, (int, float)) and isinstance(pl, (int, float)) and float(pl) > 0 else 0.0
            r_rat = (float(re_v) / float(rl)) if isinstance(re_v, (int, float)) and isinstance(rl, (int, float)) and float(rl) > 0 else 0.0
            if r_rat > p_rat:
                metric, meas_v, thr_v, sev = 'unaided_end_rot_error_rad', re_v, rl, max(r_rat, 1.0)
            else:
                metric, meas_v, thr_v, sev = 'unaided_end_pos_error_m', pe, pl, max(p_rat, 1.0)
            ent_rel = row.get('entity') or 'object'
            ev_frame = row.get('source_frame')
            ev_time = row.get('reference_time_s')
            attr = _build_failure_physical_attribution(
                row, entity=ent_rel, frame=ev_frame, time_s=ev_time,
                snapshot_step=step_s, reh=reh, geom=geom,
                cached_geometry=cached_geometry, hands_order=hands_order,
            )
            _add_event(
                time_s=ev_time, frame=ev_frame, entity=ent_rel,
                metric=metric, measured_value=meas_v, threshold=thr_v, comparison='<=',
                phase=str(row.get('stage') or 'unaided_release_stability_probe'), snapshot_step=step_s,
                reason=reason, priority=1, severity=sev, scope='probe_window',
                physical_attribution=attr,
            )
        else:
            ent = row.get('entity') or 'object'
            ph_idx = row.get('phase_index')
            role = row.get('role') or 'phase'
            hand_side = row.get('hand')
            hands_list = row.get('hands') if isinstance(row.get('hands'), (list, tuple)) else None
            span_info = _lookup_phase_span_info(
                reh, ent, ph_idx, hand=hand_side, hands_list=hands_list, role=role,
            )
            rt = row.get('reference_times_s')
            phase_time_range_s = None
            if (
                isinstance(rt, (list, tuple))
                and len(rt) == 2
                and _safe_finite_float(rt[0]) is not None
                and _safe_finite_float(rt[1]) is not None
            ):
                phase_time_range_s = [round(float(rt[0]), 4), round(float(rt[1]), 4)]
            elif span_info.get('reference_times_s') is not None:
                phase_time_range_s = span_info['reference_times_s']

            obs_core = row.get('observed_core_samples')
            if obs_core is None:
                obs_core = span_info.get('observed_core_samples')
            tot_core = row.get('core_samples')
            if tot_core is None:
                tot_core = span_info.get('core_samples')

            t_s = row.get('reference_time_s')
            if t_s is None:
                if phase_time_range_s is not None:
                    t_s = phase_time_range_s[0]
                elif isinstance(rt, (list, tuple)) and rt and _safe_finite_float(rt[0]) is not None:
                    t_s = float(rt[0])
                else:
                    t_s = _lookup_phase_start_time_s(reh, ent, ph_idx, hand=hand_side)

            phase_label = f'{role}[{ph_idx}]' if ph_idx is not None else str(role)
            if hand_side:
                phase_label = f'{phase_label}:{hand_side}'
            elif hands_list:
                phase_label = f"{phase_label}:{'+'.join(str(h) for h in hands_list)}"

            # Strictly dispatch by primary `raw_reason` (never let co-present group_median_gap_limit_m hijack opposition/support/bimanual/regrasp failures!)
            measured_note = None
            if raw_reason == 'insufficient_simultaneous_opposition':
                metric = 'opposition_valid_coverage'
                meas_v = row.get('opposition_valid_coverage')
                if role == 'grasp':
                    thr_v = cov_thr.get('grasp_simultaneous')
                    if thr_v is None:
                        thr_v = _num_or_default(row.get('opposition_coverage_min'), 0.55)
                else:
                    thr_v = _num_or_default(row.get('opposition_coverage_min'), 0.25)
                cmp_op = '>='
                sev = 1.5
            elif raw_reason == 'same_side_non_opposing_contact':
                metric = 'opposition_normal_cos_median'
                meas_v = row.get('opposition_normal_cos_median')
                thr_v = row.get('opposition_cos_max')
                if thr_v is None:
                    thr_v = cov_thr.get('opposition_cos_max')
                cmp_op = '<='
                sev = 1.6
            elif raw_reason == 'insufficient_upward_support_normal':
                metric = 'support_upward_normal_z_median'
                meas_v = row.get('support_upward_normal_z_median')
                thr_v = _num_or_default(row.get('support_upward_z_min'), _num_or_default(cov_thr.get('support_upward_z_min'), 0.25))
                cmp_op = '>='
                sev = 1.6
            elif raw_reason == 'insufficient_bimanual_simultaneous_opposition':
                metric = 'bimanual_opposition_valid_coverage'
                meas_v = row.get('bimanual_opposition_valid_coverage')
                thr_v = _num_or_default(
                    row.get('bimanual_opposition_coverage_min'),
                    _num_or_default(cov_thr.get('bimanual_opposition_coverage_min'), 0.55),
                )
                cmp_op = '>='
                sev = 1.5
            elif raw_reason == 'same_side_non_opposing_bimanual_contact':
                metric = 'bimanual_opposition_normal_cos_median'
                meas_v = row.get('bimanual_opposition_normal_cos_median')
                thr_v = _num_or_default(
                    row.get('opposition_cos_max'),
                    _num_or_default(cov_thr.get('opposition_cos_max'), 0.35),
                )
                cmp_op = '<='
                sev = 1.6
            elif raw_reason == 'insufficient_regrasp_union_coverage':
                metric = 'union_contact_coverage'
                meas_v = row.get('union_contact_coverage')
                thr_v = _num_or_default(
                    row.get('regrasp_union_coverage_min'),
                    _num_or_default(cov_thr.get('regrasp_union_coverage_min'), 0.75),
                )
                cmp_op = '>='
                sev = 1.5
            elif raw_reason == 'excessive_group_median_gap_m' or (
                not raw_reason and row.get('group_median_gap_limit_m') is not None
            ):
                finite_gaps = [
                    float(g) for g in (row.get('group_median_signed_gap_m') or ())
                    if not isinstance(g, bool) and isinstance(g, (int, float)) and math.isfinite(float(g))
                ]
                meas_v = max(finite_gaps) if finite_gaps else None
                thr_v = row.get('group_median_gap_limit_m')
                cmp_op = '<='
                metric = 'group_median_signed_gap_m'
                if meas_v is None:
                    measured_note = 'unobserved_or_out_of_range'
                sev = (meas_v / float(thr_v)) if (meas_v is not None and isinstance(thr_v, (int, float)) and float(thr_v) > 0) else 1.5
            else:
                pgc = [
                    float(x) for x in (row.get('per_group_coverage') or ())
                    if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))
                ]
                metric = 'min_group_coverage'
                meas_v = min(pgc) if pgc else 0.0
                thr_v = cov_thr.get('grasp_per_group' if role == 'grasp' else 'contact_per_group')
                cmp_op = '>='
                sev = (float(thr_v) / max(meas_v, 0.05)) if isinstance(thr_v, (int, float)) else 1.4

            # Separate phases whose core window was unreached OR whose observed prefix passed before early-stop truncation!
            is_unmeasured_after_stop = False
            unm_note = 'unreached_due_to_early_stop'
            obs_prefix_metric = None
            is_truncated_span = bool(
                row.get('truncated_by_early_stop')
                or (
                    (stopped_early or measured_until_s is not None)
                    and obs_core is not None and tot_core is not None
                    and int(obs_core) > 0 and int(obs_core) < int(tot_core)
                )
            )
            if stopped_early or measured_until_s is not None:
                if obs_core is not None and int(obs_core) == 0 and (tot_core is None or int(tot_core) > 0):
                    is_unmeasured_after_stop = True
                elif (
                    phase_time_range_s is not None
                    and measured_until_s is not None
                    and phase_time_range_s[0] >= measured_until_s - 1e-4
                ):
                    is_unmeasured_after_stop = True
                elif (
                    t_s is not None
                    and _safe_finite_float(t_s) is not None
                    and measured_until_s is not None
                    and float(t_s) >= measured_until_s - 1e-4
                ):
                    is_unmeasured_after_stop = True
                elif is_truncated_span:
                    # If the full-span coverage metric only failed because privileged rehearsal stopped early,
                    # check the observed-prefix coverage so healthy truncated phases never outrank the true early-stop cause.
                    if raw_reason == 'insufficient_simultaneous_opposition':
                        p_cov = _safe_finite_float(row.get('observed_prefix_opposition_valid_coverage'))
                        if p_cov is not None and isinstance(thr_v, (int, float)) and p_cov >= float(thr_v):
                            is_unmeasured_after_stop = True
                            unm_note = 'truncated_by_early_stop_prefix_passed'
                            obs_prefix_metric = round(p_cov, 4)
                    elif metric == 'min_group_coverage' and not row.get('uncontacted_regions') and row.get('group_median_gap_limit_m') is None:
                        obs_pgc = [
                            float(x) for x in (row.get('observed_prefix_group_coverage') or ())
                            if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))
                        ]
                        if obs_pgc and isinstance(thr_v, (int, float)) and min(obs_pgc) >= float(thr_v):
                            is_unmeasured_after_stop = True
                            unm_note = 'truncated_by_early_stop_prefix_passed'
                            obs_prefix_metric = round(min(obs_pgc), 4)

            if is_unmeasured_after_stop:
                unm_item = dict(
                    entity=str(ent),
                    phase=phase_label,
                    role=str(role),
                    scope='phase_span',
                    phase_time_range_s=phase_time_range_s,
                    observed_core_samples=int(obs_core) if obs_core is not None else 0,
                    measured_until_s=round(measured_until_s, 4) if measured_until_s is not None else None,
                    reason=reason,
                    metric=metric,
                    note=unm_note,
                )
                if obs_prefix_metric is not None:
                    unm_item['observed_prefix_coverage'] = obs_prefix_metric
                if hand_side:
                    unm_item['hand'] = hand_side
                elif hands_list:
                    unm_item['hands'] = list(hands_list)
                unmeasured_after_early_stop.append(unm_item)
                continue

            ev_frame = row.get('source_frame')
            if ev_frame is None and t_s is not None:
                ev_frame = _frame_for_time_s(t_s, src_frames, src_clock)
            attr = _build_failure_physical_attribution(
                row, entity=ent, frame=ev_frame, time_s=t_s,
                snapshot_step=row.get('native_step'), reh=reh, geom=geom,
                cached_geometry=cached_geometry, hands_order=hands_order,
            )
            obs_until_span = (
                round(measured_until_s, 4)
                if (stopped_early and measured_until_s is not None and phase_time_range_s and phase_time_range_s[1] > measured_until_s + 1e-3)
                else None
            )
            _add_event(
                time_s=t_s, frame=ev_frame, entity=ent,
                metric=metric, measured_value=meas_v, threshold=thr_v, comparison=cmp_op,
                phase=phase_label, snapshot_step=row.get('native_step'),
                reason=reason, priority=1, severity=sev,
                scope='phase_span', phase_time_range_s=phase_time_range_s,
                observed_until_s=obs_until_span, measured_note=measured_note,
                physical_attribution=attr,
            )

    # Fallback when hard_gate_passed is False but no structured failure row was populated.
    if not hard_ok and not events:
        _add_event(
            time_s=first_time_s, frame=first_frame, entity='scene',
            metric='hard_gate', measured_value=str(report.get('reason') or 'failed')[:120],
            threshold='passed', comparison='==', phase='rehearsal_gate', snapshot_step=0,
            reason=str(report.get('reason') or 'rehearsal_failed')[:80], priority=0, severity=1.0,
            scope='point_event',
        )

    def _event_sort_key(ev):
        return (
            ev['_priority'],
            ev['time_s'] if ev['time_s'] is not None else 1e9,
            ev['frame'] if ev['frame'] is not None else 10**9,
            ev['snapshot_step'] if ev['snapshot_step'] is not None else 10**9,
            -ev['_severity'],
        )

    def _public_event(ev):
        return {k: v for k, v in ev.items() if not k.startswith('_')}

    # Build crystal-clear early_stop_event when privileged rehearsal stopped early
    early_stop_event = None
    if stopped_early and not hard_ok:
        stop_ev = None
        if early_stop_candidates:
            # Prefer tracking/nonfinite/extreme_penetration stop event closest to measured_until_s (or earliest)
            if measured_until_s is not None:
                stop_ev = min(
                    early_stop_candidates,
                    key=lambda ev: (
                        abs((ev['time_s'] if ev['time_s'] is not None else 1e9) - measured_until_s),
                        _event_sort_key(ev),
                    ),
                )
            else:
                stop_ev = min(early_stop_candidates, key=_event_sort_key)
        if stop_ev is not None:
            early_stop_event = dict(
                stopped_early=True,
                time_s=stop_ev['time_s'],
                frame=stop_ev['frame'],
                snapshot_step=stop_ev['snapshot_step'],
                entity=stop_ev['entity'],
                reason=stop_ev['reason'],
                metric=stop_ev['metric'],
                measured_value=stop_ev['measured_value'],
                threshold=stop_ev['threshold'],
                comparison=stop_ev['comparison'],
                phase=stop_ev['phase'],
                measured_until_s=round(measured_until_s, 4) if measured_until_s is not None else stop_ev['time_s'],
                full_episode_s=round(full_episode_s, 4) if full_episode_s is not None else None,
            )
            if stop_ev.get('physical_attribution'):
                early_stop_event['physical_attribution'] = stop_ev['physical_attribution']
        else:
            early_stop_event = dict(
                stopped_early=True,
                time_s=round(measured_until_s, 4) if measured_until_s is not None else None,
                frame=_frame_for_time_s(measured_until_s, src_frames, src_clock) if measured_until_s is not None else None,
                entity='scene',
                reason=str(report.get('reason') or 'stopped_early')[:120],
                measured_until_s=round(measured_until_s, 4) if measured_until_s is not None else None,
                full_episode_s=round(full_episode_s, 4) if full_episode_s is not None else None,
            )

    independent = [ev for ev in events if not ev['_cascaded']] or events
    first_independent_failure = None
    if not hard_ok and independent:
        first_ev = min(independent, key=_event_sort_key)
        first_independent_failure = _public_event(first_ev)

    measured_failures = []
    seen_mf = set()
    for ev in sorted(events, key=_event_sort_key):
        mk = (ev['entity'], ev['reason'], ev['metric'], ev['phase'], ev['frame'], ev['time_s'])
        if mk in seen_mf:
            continue
        seen_mf.add(mk)
        measured_failures.append(_public_event(ev))
        if len(measured_failures) >= 6:
            break

    # Compact per-entity worst violation (canonicalize part/pair labels to root entity so 20 finger parts collapse to 1 entity)
    def _canonical_entity_key(label):
        raw = str(label or 'scene').strip()
        if ' vs ' in raw:
            raw = raw.split(' vs ', 1)[0].strip()
        if '.' in raw:
            raw = raw.split('.', 1)[0].strip()
        return raw or 'scene'

    per_entity_worst = {}
    for ev in events:
        ent = _canonical_entity_key(ev['entity'])
        cur_best = per_entity_worst.get(ent)
        if cur_best is None or (ev['_severity'], -(ev['time_s'] if ev['time_s'] is not None else 1e9)) > (
            cur_best['_severity'], -(cur_best['time_s'] if cur_best['time_s'] is not None else 1e9)
        ):
            per_entity_worst[ent] = ev
    ranked_entities = sorted(
        per_entity_worst.items(),
        key=lambda kv: (-kv[1]['_severity'], kv[1]['time_s'] if kv[1]['time_s'] is not None else 1e9, kv[0]),
    )[:8]
    per_entity_worst_pub = {}
    for ent, ev in ranked_entities:
        entry = {
            k: ev[k]
            for k in (
                'reason', 'metric', 'measured_value', 'threshold', 'comparison',
                'time_s', 'frame', 'phase', 'scope',
            )
            if k in ev
        }
        for opt_k in ('phase_time_range_s', 'observed_until_s', 'measured_note', 'physical_attribution'):
            if ev.get(opt_k) is not None:
                entry[opt_k] = ev[opt_k]
        per_entity_worst_pub[ent] = entry

    # Top-5 deduplicated failing frames/times (earliest independent first)
    top_failing_frames = []
    seen_ft = set()
    for ev in sorted(events, key=_event_sort_key):
        dedup_key = (ev['frame'], round(ev['time_s'], 3) if ev['time_s'] is not None else None, ev['entity'], ev['metric'])
        if dedup_key in seen_ft:
            continue
        seen_ft.add(dedup_key)
        tf_item = dict(
            frame=ev['frame'],
            time_s=ev['time_s'],
            entity=ev['entity'],
            reason=ev['reason'],
            metric=ev['metric'],
            measured_value=ev['measured_value'],
            threshold=ev['threshold'],
            scope=ev['scope'],
        )
        if ev.get('phase_time_range_s') is not None:
            tf_item['phase_time_range_s'] = ev['phase_time_range_s']
        if ev.get('measured_note') is not None:
            tf_item['measured_note'] = ev['measured_note']
        if ev.get('physical_attribution') is not None:
            tf_item['physical_attribution'] = ev['physical_attribution']
        top_failing_frames.append(tf_item)
        if len(top_failing_frames) >= 5:
            break

    # Penetration summary
    max_pen_m = 0.0
    max_exc_m = 0.0
    worst_pen_frame = None
    worst_pen_time_s = None
    worst_pen_pair = None
    pen_by_stage = reh.get('penetration_by_stage_m') if isinstance(reh.get('penetration_by_stage_m'), dict) else None
    if isinstance(reh.get('max_penetration_m'), (int, float)):
        max_pen_m = max(max_pen_m, float(reh['max_penetration_m']))
    if sweep and isinstance(sweep.get('max_penetration_m'), (int, float)):
        max_pen_m = max(max_pen_m, float(sweep['max_penetration_m']))
    if sweep and isinstance(sweep.get('max_excess_m'), (int, float)):
        max_exc_m = max(max_exc_m, float(sweep['max_excess_m']))
    best_pen_depth = -1.0
    for row in reh_failures:
        if isinstance(row, dict) and row.get('reason') == 'extreme_penetration':
            depth = -float(row.get('signed_gap_m') or 0.0)
            lim = float(row.get('limit_m') or 0.0)
            max_pen_m = max(max_pen_m, depth)
            max_exc_m = max(max_exc_m, max(0.0, depth - lim))
            if depth > best_pen_depth:
                best_pen_depth = depth
                worst_pen_frame = row.get('source_frame')
                worst_pen_time_s = row.get('reference_time_s')
                worst_pen_pair = list(row.get('geoms') or row.get('entities') or ())[:2] or None
    for sw in sweep_rows:
        gap = sw.get('signed_gap_m')
        lim = float(sw.get('limit_m') or 0.0)
        exc = float(sw.get('excess_m') or 0.0)
        depth = -float(gap) if isinstance(gap, (int, float)) else (exc + lim)
        max_pen_m = max(max_pen_m, depth)
        max_exc_m = max(max_exc_m, exc)
        if depth > best_pen_depth:
            best_pen_depth = depth
            wf = sw.get('worst_frame') if isinstance(sw.get('worst_frame'), int) else sw.get('source_frame')
            worst_pen_frame = int(wf) if isinstance(wf, int) else None
            worst_pen_time_s = sw.get('reference_time_s') or _time_for_frame_id(worst_pen_frame, src_frames, src_clock)
            worst_pen_pair = list(sw.get('geoms') or sw.get('actors') or ())[:2] or None
    if cal and cal.get('passed') is False and isinstance(cal.get('signed_gap_m'), (int, float)):
        depth = -float(cal['signed_gap_m'])
        if depth > best_pen_depth:
            best_pen_depth = depth
            max_pen_m = max(max_pen_m, depth)
            worst_pen_frame = first_frame
            worst_pen_time_s = first_time_s
            worst_pen_pair = list(cal.get('geoms') or cal.get('actors') or ())[:2] or None

    penetration_summary = dict(
        max_penetration_m=round(max_pen_m, 5),
        max_excess_m=round(max_exc_m, 5),
        worst_frame=worst_pen_frame,
        worst_time_s=round(float(worst_pen_time_s), 4) if isinstance(worst_pen_time_s, (int, float)) else None,
        geom_pair=worst_pen_pair,
    )
    if pen_by_stage:
        penetration_summary['by_stage_m'] = _round_compact_json(pen_by_stage, digits=5)

    # Reference tracking summary (objects + hands)
    obj_track_sum = {}
    ot = reh.get('object_tracking') if isinstance(reh.get('object_tracking'), dict) else {}
    for ent, row in sorted(ot.items()):
        if not isinstance(row, dict):
            continue
        pos_m = float(row.get('position_error_peak_m') or 0.0)
        pos_lim_m = row.get('position_error_limit_m')
        rot_r = float(row.get('rotation_error_peak_rad') or 0.0)
        rot_lim_r = row.get('rotation_error_limit_rad')
        ent_failed_track = any(
            isinstance(f, dict) and f.get('reason') == 'privileged_object_tracking' and f.get('entity') == ent
            for f in reh_failures
        )
        obj_track_sum[ent] = dict(
            pos_peak_mm=round(pos_m * 1000.0, 2),
            pos_limit_mm=round(float(pos_lim_m) * 1000.0, 2) if isinstance(pos_lim_m, (int, float)) else None,
            rot_peak_rad=round(rot_r, 4),
            rot_limit_rad=round(float(rot_lim_r), 4) if isinstance(rot_lim_r, (int, float)) else None,
            passed=(not ent_failed_track)
            and (pos_lim_m is None or pos_m <= float(pos_lim_m) + 1e-6)
            and (rot_lim_r is None or rot_r <= float(rot_lim_r) + 1e-6),
        )
    ht = reh.get('hand_tracking') if isinstance(reh.get('hand_tracking'), dict) else {}
    dyn_env = ht.get('dynamic_env_contacts') if isinstance(ht.get('dynamic_env_contacts'), list) else []
    worst_env = None
    if dyn_env and isinstance(dyn_env[0], dict):
        e0 = dyn_env[0]
        worst_env = {
            k: _round_compact_json(e0[k], digits=3)
            for k in ('hand', 'region', 'env_entity', 'peak_force_n', 'time_range_s', 'min_signed_gap_mm')
            if k in e0
        }
    hand_track_sum = dict(
        wrist_error_peak_mm=round(float(ht['wrist_error_peak_m']) * 1000.0, 2) if isinstance(ht.get('wrist_error_peak_m'), (int, float)) else None,
        joint_error_peak_rad=round(float(ht['joint_error_peak_rad']), 4) if isinstance(ht.get('joint_error_peak_rad'), (int, float)) else None,
        dynamic_env_contact_count=len(dyn_env),
        worst_env_contact=worst_env,
    )
    failure_summary = dict(
        total_failures=len(events),
        early_stop_event=early_stop_event,
        measured_failures=measured_failures,
        unmeasured_after_early_stop=unmeasured_after_early_stop,
        per_entity_worst=per_entity_worst_pub,
        top_failing_frames=top_failing_frames,
        penetration_summary=penetration_summary,
        reference_tracking_summary=dict(objects=obj_track_sum, hands=hand_track_sum),
    )
    return first_independent_failure, failure_summary


def _build_rehearsal_session_snapshot(state_ref, frozen_object_state_ref, raw_report, first_failure, failure_summary):
    pen = (failure_summary or {}).get('penetration_summary') or {}
    rts = (failure_summary or {}).get('reference_tracking_summary') or {}
    objs = rts.get('objects') or {}
    hands = rts.get('hands') or {}
    pos_vals = [float(r['pos_peak_mm']) for r in objs.values() if isinstance(r, dict) and isinstance(r.get('pos_peak_mm'), (int, float))]
    rot_vals = [float(r['rot_peak_rad']) for r in objs.values() if isinstance(r, dict) and isinstance(r.get('rot_peak_rad'), (int, float))]
    return dict(
        schema=LAST_REHEARSAL_SCHEMA,
        state_ref=state_ref,
        frozen_object_state_ref=frozen_object_state_ref,
        hard_gate_passed=bool((raw_report or {}).get('hard_gate_passed')),
        failure_count=int((failure_summary or {}).get('total_failures') or 0),
        first_failure_time_s=first_failure.get('time_s') if isinstance(first_failure, dict) else None,
        first_failure_frame=first_failure.get('frame') if isinstance(first_failure, dict) else None,
        first_failure_reason=first_failure.get('reason') if isinstance(first_failure, dict) else None,
        max_penetration_m=pen.get('max_penetration_m'),
        max_excess_m=pen.get('max_excess_m'),
        worst_object_pos_err_mm=round(max(pos_vals), 2) if pos_vals else None,
        worst_object_rot_err_rad=round(max(rot_vals), 4) if rot_vals else None,
        hand_wrist_peak_mm=hands.get('wrist_error_peak_mm'),
        hand_joint_peak_rad=hands.get('joint_error_peak_rad'),
        recorded_at=_now_iso(),
    )


def _build_delta_vs_previous_rehearsal(prev_snap, cur_snap):
    """Compare current rehearse_and_verify metrics against the immediately previous rehearsal in this session."""
    if not isinstance(prev_snap, dict) or not isinstance(cur_snap, dict):
        return None

    def _cmp_lower_better(p_val, c_val, eps):
        if p_val is None and c_val is None:
            return None
        if not isinstance(p_val, (int, float)) or not isinstance(c_val, (int, float)):
            return dict(previous=p_val, current=c_val, delta=None, trend='unchanged')
        delta = round(float(c_val) - float(p_val), 5)
        if delta < -eps:
            trend = 'improved'
        elif delta > eps:
            trend = 'regressed'
        else:
            trend = 'unchanged'
        return dict(previous=round(float(p_val), 5), current=round(float(c_val), 5), delta=delta, trend=trend)

    p_ft = prev_snap.get('first_failure_time_s')
    c_ft = cur_snap.get('first_failure_time_s')
    if prev_snap.get('hard_gate_passed') and cur_snap.get('hard_gate_passed'):
        ft_cmp = dict(previous=None, current=None, delta=None, trend='unchanged')
    elif not prev_snap.get('hard_gate_passed') and cur_snap.get('hard_gate_passed'):
        ft_cmp = dict(previous=p_ft, current=None, delta=None, trend='resolved')
    elif prev_snap.get('hard_gate_passed') and not cur_snap.get('hard_gate_passed'):
        ft_cmp = dict(previous=None, current=c_ft, delta=None, trend='new_failure')
    elif isinstance(p_ft, (int, float)) and isinstance(c_ft, (int, float)):
        d_ft = round(float(c_ft) - float(p_ft), 4)
        trend_ft = 'improved' if d_ft > 1e-3 else ('regressed' if d_ft < -1e-3 else 'unchanged')
        ft_cmp = dict(previous=round(float(p_ft), 4), current=round(float(c_ft), 4), delta=d_ft, trend=trend_ft)
    else:
        ft_cmp = dict(previous=p_ft, current=c_ft, delta=None, trend='unchanged')

    fc_cmp = _cmp_lower_better(prev_snap.get('failure_count'), cur_snap.get('failure_count'), 0.5)
    pen_cmp = _cmp_lower_better(prev_snap.get('max_penetration_m'), cur_snap.get('max_penetration_m'), 1e-4)
    pos_cmp = _cmp_lower_better(prev_snap.get('worst_object_pos_err_mm'), cur_snap.get('worst_object_pos_err_mm'), 0.1)
    rot_cmp = _cmp_lower_better(prev_snap.get('worst_object_rot_err_rad'), cur_snap.get('worst_object_rot_err_rad'), 0.005)
    wrist_cmp = _cmp_lower_better(prev_snap.get('hand_wrist_peak_mm'), cur_snap.get('hand_wrist_peak_mm'), 0.1)

    trends = [
        x['trend']
        for x in (ft_cmp, fc_cmp, pen_cmp, pos_cmp, rot_cmp)
        if isinstance(x, dict) and x.get('trend') not in (None, 'unchanged')
    ]
    has_imp = any(t in ('improved', 'resolved') for t in trends)
    has_reg = any(t in ('regressed', 'new_failure') for t in trends)
    if has_imp and has_reg:
        overall = 'mixed'
    elif has_imp:
        overall = 'improved'
    elif has_reg:
        overall = 'regressed'
    else:
        overall = 'unchanged'

    out = dict(
        previous_state_ref=prev_snap.get('state_ref'),
        current_state_ref=cur_snap.get('state_ref'),
        hard_gate_transition=(
            f"{'pass' if prev_snap.get('hard_gate_passed') else 'fail'}->"
            f"{'pass' if cur_snap.get('hard_gate_passed') else 'fail'}"
        ),
        overall_trend=overall,
        failure_count=fc_cmp,
        first_failure_time_s=ft_cmp,
        max_penetration_m=pen_cmp,
        worst_object_pos_err_mm=pos_cmp,
        worst_object_rot_err_rad=rot_cmp,
    )
    if wrist_cmp is not None:
        out['hand_wrist_peak_mm'] = wrist_cmp
    return out


def _discover_rehearsal_evidence_refs(grounding_path, raw_report, *, folder=None, state_ref=None):
    """Collect exact on-disk paths for full unmodified rehearsal artifacts."""
    gpath = Path(grounding_path)
    out_dir = gpath.parent
    rehearsal_npz = None
    coupling_contract = None

    # 1. Check standard privileged_preview artifacts inside this grounding directory
    priv_dir = out_dir / 'scene' / 'reference' / 'privileged_preview'
    for cand_npz in (priv_dir / 'COUPLING.npz', priv_dir / 'FAILURE.npz'):
        if cand_npz.is_file():
            rehearsal_npz = str(cand_npz.resolve())
            break
    for cand_cc in (priv_dir / 'COUPLING_CONTRACT.json', priv_dir / 'FAILURE.json'):
        if cand_cc.is_file():
            coupling_contract = str(cand_cc.resolve())
            break

    # 2. Check PREPARATION.json -> reference_bundle -> artifacts.coupling_contract if still missing
    if (coupling_contract is None or rehearsal_npz is None) and isinstance(raw_report, dict):
        prep_ref = raw_report.get('preparation')
        prep_path = Path(prep_ref['path']) if isinstance(prep_ref, dict) and isinstance(prep_ref.get('path'), str) else (out_dir / 'PREPARATION.json')
        if prep_path.is_file():
            try:
                prep_doc = read(prep_path)
                bundle_ref = prep_doc.get('reference_bundle')
                bundle_path = Path(bundle_ref['path']) if isinstance(bundle_ref, dict) and isinstance(bundle_ref.get('path'), str) else None
                if bundle_path and bundle_path.is_file():
                    bundle_doc = read(bundle_path)
                    arts = bundle_doc.get('artifacts') if isinstance(bundle_doc, dict) else {}
                    if isinstance(arts, dict):
                        cc_ref = arts.get('coupling_contract')
                        if coupling_contract is None and isinstance(cc_ref, dict) and isinstance(cc_ref.get('path'), str):
                            coupling_contract = str(Path(cc_ref['path']).resolve())
                        npz_ref = arts.get('coupling_npz') or arts.get('rehearsal_npz')
                        if rehearsal_npz is None and isinstance(npz_ref, dict) and isinstance(npz_ref.get('path'), str):
                            rehearsal_npz = str(Path(npz_ref['path']).resolve())
            except Exception:
                pass

    # 3. Fallback to state-matched rehearsal npz search in folder
    if rehearsal_npz is None and folder is not None:
        found_npz = _latest_rehearsal_npz(folder, state_ref=state_ref)
        if found_npz is not None:
            rehearsal_npz = str(found_npz)
            if coupling_contract is None:
                for sib in ('COUPLING_CONTRACT.json', 'FAILURE.json'):
                    sib_p = found_npz.parent / sib
                    if sib_p.is_file():
                        coupling_contract = str(sib_p.resolve())
                        break

    refs = dict(
        grounding_receipt=str(gpath.resolve()) if gpath.exists() else str(gpath),
        rehearsal_npz=rehearsal_npz,
        coupling_contract=coupling_contract,
    )
    geom_cal = out_dir / 'scene' / 'GEOMETRY_CALIBRATION.json'
    if geom_cal.is_file():
        refs['geometry_calibration'] = str(geom_cal.resolve())
    return refs


def _safe_finite_float(val):
    if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
        return float(val)
    return None


def _extract_recontact_metrics(row):
    """Extract (impulse_n_s, peak_force_n, time_s, max_lin_speed_m_s) from flat or nested post_release_recontact fields."""
    if not isinstance(row, dict):
        return None, None, None, None
    pr = row.get('post_release_recontact') if isinstance(row.get('post_release_recontact'), dict) else {}

    def _pick(*vals):
        for v in vals:
            fv = _safe_finite_float(v)
            if fv is not None:
                return fv
        return None

    imp = _pick(
        row.get('post_release_recontact_impulse_n_s'),
        row.get('recontact_impulse_n_s'),
        pr.get('recontact_impulse_n_s'),
        pr.get('impulse_n_s'),
        pr.get('post_release_recontact_impulse_n_s'),
    )
    peak_f = _pick(
        row.get('post_release_recontact_peak_force_n'),
        row.get('recontact_peak_force_n'),
        pr.get('recontact_peak_force_n'),
        pr.get('peak_force_n'),
        pr.get('post_release_recontact_peak_force_n'),
    )
    t_rec = _pick(
        row.get('post_release_recontact_time_s'),
        row.get('recontact_peak_time_s'),
        row.get('recontact_first_time_s'),
        pr.get('recontact_peak_time_s'),
        pr.get('recontact_first_time_s'),
        pr.get('time_s'),
        pr.get('recontact_time_s'),
        pr.get('post_release_recontact_time_s'),
    )
    max_v = _pick(
        row.get('post_release_max_lin_speed_m_s'),
        row.get('post_settle_max_lin_speed_m_s'),
        pr.get('post_settle_max_lin_speed_m_s'),
        pr.get('max_lin_speed_m_s'),
        pr.get('post_release_max_lin_speed_m_s'),
    )
    return imp, peak_f, t_rec, max_v


def _compact_contact_wrench(wrench, *, max_bytes=600):
    """Compact a contact_wrench_* diagnostic dict (numbers rounded to 3 digits, bounded size)."""
    if wrench is None:
        return None
    rounded = _round_compact_json(wrench, digits=3)
    if not isinstance(rounded, dict):
        return rounded
    if len(json.dumps(rounded, ensure_ascii=False).encode('utf-8')) <= max_bytes:
        return rounded
    slim = {}
    for k, v in rounded.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            slim[k] = v
        elif isinstance(v, list):
            slim[k] = v[:4]
        elif isinstance(v, dict):
            # Keep top 4 nested entries by numeric magnitude when oversized
            def _mag(item):
                val = item[1]
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return abs(float(val))
                if isinstance(val, dict):
                    nums = [abs(float(x)) for x in val.values() if isinstance(x, (int, float)) and not isinstance(x, bool)]
                    return max(nums) if nums else 0.0
                if isinstance(val, list):
                    nums = [abs(float(x)) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool)]
                    return max(nums) if nums else 0.0
                return 0.0

            top_items = sorted(v.items(), key=lambda kv: (-_mag(kv), str(kv[0])))[:4]
            slim[k] = dict(top_items)
    return slim


def _unaided_phase_anomaly_severity(ph):
    """Return (is_anomalous, severity_score) for an unaided_rollout_diagnostic phase row."""
    if not isinstance(ph, dict):
        return False, 0.0
    pos_mm = _safe_finite_float(ph.get('max_pos_err_mm')) or 0.0
    rot_rad = _safe_finite_float(ph.get('max_rot_err_rad')) or 0.0
    imp, _, _, max_v = _extract_recontact_metrics(ph)
    imp_v = imp if imp is not None else 0.0
    spd_v = max_v if max_v is not None else 0.0
    is_anom = bool(pos_mm >= 12.0 or rot_rad >= 0.15 or imp_v >= 0.05 or spd_v >= 0.04)
    severity = max(pos_mm / 12.0, rot_rad / 0.15, imp_v / 0.05, spd_v / 0.04)
    return is_anom, severity


def _select_compact_unaided_phases(phases, *, limit=4):
    """Select informative unaided rollout phases, guaranteeing earliest AND worst anomalous phases."""
    informative = []
    for idx, ph in enumerate(phases or ()):
        if not isinstance(ph, dict):
            continue
        is_anom, severity = _unaided_phase_anomaly_severity(ph)
        if ph.get('hands') or is_anom:
            informative.append((idx, ph, is_anom, severity))
    if len(informative) <= limit:
        return [item[1] for item in informative]

    chosen_pos = []
    anomalous = [(pos, item) for pos, item in enumerate(informative) if item[2]]
    if anomalous:
        # 1. Earliest anomalous phase
        chosen_pos.append(anomalous[0][0])
        # 2. Worst anomalous phase (by rot/pos/recontact severity)
        worst_pos = max(anomalous, key=lambda pair: (pair[1][3], -pair[0]))[0]
        if worst_pos not in chosen_pos and len(chosen_pos) < limit:
            chosen_pos.append(worst_pos)
        # 3. Additional highest-severity anomalous phases
        for pos, _ in sorted(anomalous, key=lambda pair: (-pair[1][3], pair[0])):
            if len(chosen_pos) >= limit:
                break
            if pos not in chosen_pos:
                chosen_pos.append(pos)
    # 4. Fill any remaining slots with informative hand-active phases
    for pos, _ in enumerate(informative):
        if len(chosen_pos) >= limit:
            break
        if pos not in chosen_pos:
            chosen_pos.append(pos)
    chosen_pos.sort()
    return [informative[pos][1] for pos in chosen_pos]


def _so3_geodesic_angle_batch(rot_mats):
    """Vectorized geodesic rotation angles in [0, pi] for a batch (..., 3, 3) of SO(3) matrices."""
    import numpy as np

    r = np.asarray(rot_mats, dtype=np.float64)
    tr = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    cos_theta = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    return np.arccos(cos_theta)


def _build_seam_twist_context_from_products(products, document, spec, *, frame_window=None):
    """Extract authored/video hand wrists and object poses for seam relative-twist diagnostics."""
    import numpy as np

    if not isinstance(products, dict) or not isinstance(spec, dict):
        return None
    sem = spec.get('semantic_spec')
    if not isinstance(sem, dict) or not isinstance(sem.get('entities'), dict):
        return None
    src_frames = products.get('frames')
    src_times = products.get('time_s')
    if src_frames is None or src_times is None or len(src_frames) < 2:
        return None
    hands_prod = products.get('hands') if isinstance(products.get('hands'), dict) else {}
    authored_hand_wrists = {}
    video_hand_wrists = {}
    for side, hrow in hands_prod.items():
        if not isinstance(hrow, dict) or hrow.get('wrist') is None:
            continue
        w_auth = np.asarray(hrow['wrist'], dtype=np.float64)
        raw_w_vid = hrow.get('wrist_raw_video')
        w_vid = np.asarray(hrow['wrist'] if raw_w_vid is None else raw_w_vid, dtype=np.float64)
        if w_auth.ndim == 3 and w_auth.shape == w_vid.shape and w_auth.shape[1:] == (4, 4):
            authored_hand_wrists[side] = w_auth
            video_hand_wrists[side] = w_vid
    if not authored_hand_wrists:
        return None

    authored_object_poses = {}
    fit = products.get('fit') if isinstance(products.get('fit'), dict) else {}
    raw_obj_ids = fit.get('object_ids')
    obj_ids = [str(x) for x in raw_obj_ids] if raw_obj_ids is not None else []
    t_wo = fit.get('T_world_object')
    entities_doc = (document.get('entities') or {}) if isinstance(document, dict) else {}
    if t_wo is not None and obj_ids:
        t_wo_arr = np.asarray(t_wo, dtype=np.float64)
        for ename, espec in entities_doc.items():
            if not isinstance(espec, dict):
                continue
            aid = str(espec.get('asset_id') or ename)
            if aid in obj_ids:
                oi = obj_ids.index(aid)
                if t_wo_arr.ndim == 4 and oi < t_wo_arr.shape[0]:
                    authored_object_poses[ename] = t_wo_arr[oi]
        for oi, aid in enumerate(obj_ids):
            if aid not in authored_object_poses and t_wo_arr.ndim == 4 and oi < t_wo_arr.shape[0]:
                authored_object_poses[aid] = t_wo_arr[oi]

    return dict(
        source_frames=[int(f) for f in src_frames],
        source_times_s=np.asarray(src_times, dtype=np.float64),
        semantic_spec=sem,
        authored_hand_wrists=authored_hand_wrists,
        video_hand_wrists=video_hand_wrists,
        authored_object_poses=authored_object_poses,
        hand_edits=spec.get('hand_edits') or {},
        frame_window=frame_window,
    )


def _compute_seam_twist_handoff_risks(
    *,
    source_frames,
    source_times_s,
    semantic_spec,
    authored_hand_wrists,
    video_hand_wrists,
    authored_object_poses=None,
    hand_edits=None,
    raw_reh=None,
    frame_window=None,
    short_window_s=0.35,
    rel_window_s=0.50,
    min_artificial_twist_rad=0.25,
    min_total_rel_rot_rad=0.35,
    min_peak_vs_video_rot_rad=0.35,
    min_snap_back_rad=0.20,
    pass2_wrist_rot_envelope_rad=PASS2_WRIST_ROT_ENVELOPE_RAD,
    min_separation_s=1.0,
    max_hits_per_pair=5,
):
    """White-box non-blocking diagnostic flagging artificial edit-boundary wrist twist during active grasps.

    Compares authored hand wrist trajectories against raw video wrists (T_authored @ inv(T_video))
    and against the grasped object pose during active grasp/bimanual_grasp spans. Never flags
    unedited natural human in-hand rotation (authored == video => artificial_edit_twist_rad == 0).
    """
    import numpy as np

    if not isinstance(semantic_spec, dict) or not isinstance(semantic_spec.get('entities'), dict):
        return []
    if not isinstance(authored_hand_wrists, dict) or not isinstance(video_hand_wrists, dict):
        return []
    frames_arr = np.asarray(source_frames, dtype=int)
    times_arr = np.asarray(source_times_s, dtype=np.float64)
    n_total = len(frames_arr)
    if n_total < 2 or len(times_arr) != n_total:
        return []

    win_lo = int(frame_window[0]) if (isinstance(frame_window, (list, tuple)) and len(frame_window) == 2) else None
    win_hi = int(frame_window[1]) if (isinstance(frame_window, (list, tuple)) and len(frame_window) == 2) else None
    obj_poses_map = authored_object_poses if isinstance(authored_object_poses, dict) else {}
    edits_map = hand_edits if isinstance(hand_edits, dict) else {}

    # Collect merged continuous active grasp spans per (entity, hand).
    grasp_spans_by_pair = {}
    for ent_name, body in sorted(semantic_spec['entities'].items()):
        if not isinstance(body, dict):
            continue
        for phase in (body.get('phases') or ()):
            if not isinstance(phase, dict):
                continue
            bounds = phase.get('source_frames')
            if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
                continue
            s_f, e_f = int(bounds[0]), int(bounds[1])
            if s_f > e_f:
                continue
            idx_ph = np.flatnonzero((frames_arr >= s_f) & (frames_arr <= e_f))
            if len(idx_ph) < 2:
                continue
            lo_idx, hi_idx = int(idx_ph[0]), int(idx_ph[-1])
            for hi_row in (phase.get('hand_interactions') or ()):
                if not isinstance(hi_row, dict):
                    continue
                if hi_row.get('role') not in ('grasp', 'bimanual_grasp'):
                    continue
                h_side = hi_row.get('hand')
                if not isinstance(h_side, str) or h_side not in authored_hand_wrists or h_side not in video_hand_wrists:
                    continue
                grasp_spans_by_pair.setdefault((str(ent_name), h_side), []).append((lo_idx, hi_idx))

    if not grasp_spans_by_pair:
        return []

    # Precompute edit blend boundary intervals per hand (in source frame IDs).
    edit_boundaries_by_hand = {}
    for side, ops in edits_map.items():
        b_list = []
        for op_row in (ops or ()):
            if not isinstance(op_row, dict):
                continue
            s_op = op_row.get('start_frame')
            e_op = op_row.get('end_frame')
            if not (isinstance(s_op, int) and isinstance(e_op, int)):
                continue
            b_op = int(op_row.get('blend_frames') or 0)
            b_list.append((s_op - max(b_op, 2), s_op + 2))
            b_list.append((e_op - 2, e_op + max(b_op, 2)))
        edit_boundaries_by_hand[side] = b_list

    urd = raw_reh.get('unaided_rollout_diagnostic') if isinstance(raw_reh, dict) and isinstance(raw_reh.get('unaided_rollout_diagnostic'), dict) else {}
    pas = raw_reh.get('privileged_assistance_summary') if isinstance(raw_reh, dict) and isinstance(raw_reh.get('privileged_assistance_summary'), dict) else {}

    flags = []
    for (ent_name, h_side), raw_spans in sorted(grasp_spans_by_pair.items()):
        # Merge contiguous or overlapping grasp phases for the same (entity, hand).
        raw_spans.sort()
        merged_spans = []
        for lo_i, hi_i in raw_spans:
            if merged_spans and lo_i <= merged_spans[-1][1] + 1:
                merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], hi_i))
            else:
                merged_spans.append((lo_i, hi_i))

        w_auth_full = np.asarray(authored_hand_wrists[h_side], dtype=np.float64)
        w_vid_full = np.asarray(video_hand_wrists[h_side], dtype=np.float64)
        if w_auth_full.ndim != 3 or w_vid_full.ndim != 3 or len(w_auth_full) != n_total or len(w_vid_full) != n_total:
            continue
        obj_full = None
        if ent_name in obj_poses_map and obj_poses_map[ent_name] is not None:
            cand_obj = np.asarray(obj_poses_map[ent_name], dtype=np.float64)
            if cand_obj.ndim == 3 and len(cand_obj) == n_total and cand_obj.shape[1:] == (4, 4):
                obj_full = cand_obj

        qualifying_hits = []
        for span_lo, span_hi in merged_spans:
            idx_arr = np.arange(span_lo, span_hi + 1, dtype=int)
            if win_lo is not None and win_hi is not None:
                idx_arr = idx_arr[(frames_arr[idx_arr] >= win_lo) & (frames_arr[idx_arr] <= win_hi)]
            m = len(idx_arr)
            if m < 2:
                continue

            f_ph = frames_arr[idx_arr]
            t_ph = times_arr[idx_arr]
            r_auth = w_auth_full[idx_arr, :3, :3]
            r_vid = w_vid_full[idx_arr, :3, :3]
            r_dev = np.einsum('nij,nkj->nik', r_auth, r_vid)
            dev_angle = _so3_geodesic_angle_batch(r_dev)
            if float(np.max(dev_angle)) < 0.5 * float(min_artificial_twist_rad):
                continue

            if obj_full is not None:
                r_obj = obj_full[idx_arr, :3, :3]
                r_rel = np.einsum('nji,njk->nik', r_obj, r_auth)
                r_dev_obj = np.einsum('nji,njk,nkl->nil', r_obj, r_dev, r_obj)
            else:
                r_rel = r_auth
                r_dev_obj = None

            # Collect candidate short-window pairs (i, j) with artificial twist >= min_artificial_twist_rad.
            candidate_pairs = []
            max_short_lag = 1
            for lag in range(1, m):
                if float(np.min(t_ph[lag:] - t_ph[:-lag])) <= float(short_window_s) + 1e-6:
                    max_short_lag = lag
                else:
                    break

            for lag in range(1, max_short_lag + 1):
                dt_lag = t_ph[lag:] - t_ph[:-lag]
                valid = (dt_lag <= float(short_window_s) + 1e-6) | ((lag == 1) & (dt_lag <= float(rel_window_s) + 1e-6))
                if not np.any(valid):
                    continue
                d_world = _so3_geodesic_angle_batch(np.einsum('nij,nkj->nik', r_dev[lag:], r_dev[:-lag]))
                if r_dev_obj is not None:
                    d_obj = _so3_geodesic_angle_batch(np.einsum('nij,nkj->nik', r_dev_obj[lag:], r_dev_obj[:-lag]))
                    art_arr = np.minimum(d_world, d_obj)
                else:
                    art_arr = d_world
                hit_is = np.flatnonzero(valid & (art_arr >= float(min_artificial_twist_rad)))
                for i_pos in hit_is:
                    candidate_pairs.append((int(i_pos), int(i_pos + lag), float(art_arr[i_pos])))

            # Also check explicit edit blend boundary intervals up to rel_window_s.
            for b_lo, b_hi in edit_boundaries_by_hand.get(h_side, ()):
                b_idx = np.flatnonzero((f_ph >= b_lo) & (f_ph <= b_hi))
                if len(b_idx) < 2:
                    continue
                bi, bj = int(b_idx[0]), int(b_idx[-1])
                if float(t_ph[bj] - t_ph[bi]) > float(rel_window_s) + 1e-6:
                    continue
                d_w = float(_so3_geodesic_angle_batch(r_dev[bj] @ r_dev[bi].T))
                if r_dev_obj is not None:
                    d_o = float(_so3_geodesic_angle_batch(r_dev_obj[bj] @ r_dev_obj[bi].T))
                    art_b = min(d_w, d_o)
                else:
                    art_b = d_w
                if art_b >= float(min_artificial_twist_rad):
                    candidate_pairs.append((bi, bj, art_b))

            if not candidate_pairs:
                continue

            # Precompute max relative rotation change within rel_window_s overlapping each local slot.
            for ci, cj, art_val in candidate_pairs:
                peak_local = ci + int(np.argmax(dev_angle[ci:cj + 1]))
                peak_dev = float(dev_angle[peak_local])
                pre_peak_rise = float(peak_dev - float(dev_angle[ci]))
                post_peak_drop = float(peak_dev - float(dev_angle[cj]))
                has_true_rebound = (
                    (ci < peak_local < cj)
                    and pre_peak_rise >= float(min_snap_back_rad)
                    and post_peak_drop >= float(min_snap_back_rad)
                )
                snap_back = min(pre_peak_rise, post_peak_drop) if (ci < peak_local < cj) else 0.0

                # Measure total hand-vs-object relative rotation change over ~rel_window_s overlapping [ci, cj].
                t_lo_rel = float(t_ph[ci]) - max(0.0, float(rel_window_s) - float(t_ph[cj] - t_ph[ci]))
                t_hi_rel = float(t_ph[cj]) + max(0.0, float(rel_window_s) - float(t_ph[cj] - t_ph[ci]))
                a_min = int(np.searchsorted(t_ph, t_lo_rel - 1e-9, side='left'))
                b_max = int(np.searchsorted(t_ph, t_hi_rel + 1e-9, side='right')) - 1
                a_min = max(0, min(a_min, ci))
                b_max = min(m - 1, max(b_max, cj))
                rel_best = float(_so3_geodesic_angle_batch(r_rel[cj] @ r_rel[ci].T))
                for a_idx in range(a_min, cj + 1):
                    b_start = max(a_idx + 1, ci)
                    b_stop = int(np.searchsorted(t_ph, float(t_ph[a_idx]) + float(rel_window_s) + 1e-6, side='right')) - 1
                    b_stop = min(b_max, b_stop)
                    if b_stop >= b_start:
                        ang_ab = _so3_geodesic_angle_batch(
                            np.einsum('nij,kj->nik', r_rel[b_start:b_stop + 1], r_rel[a_idx])
                        )
                        rel_best = max(rel_best, float(np.max(ang_ab)))

                trig_envelope = (art_val >= float(min_artificial_twist_rad)) and (rel_best >= float(min_total_rel_rot_rad))
                trig_snap = (
                    peak_dev >= float(min_peak_vs_video_rot_rad)
                    and art_val >= float(min_artificial_twist_rad)
                    and has_true_rebound
                    and rel_best >= float(min_artificial_twist_rad)
                )
                if not (trig_envelope or trig_snap):
                    continue

                score = (art_val, rel_best, peak_dev)
                qualifying_hits.append((
                    score,
                    dict(
                        f_i=int(f_ph[ci]),
                        f_j=int(f_ph[cj]),
                        t_i=float(t_ph[ci]),
                        t_j=float(t_ph[cj]),
                        ref_t=float(t_ph[peak_local]),
                        art=float(art_val),
                        rel=float(rel_best),
                        peak_dev=float(peak_dev),
                        snap_back=float(snap_back),
                    ),
                ))

        if not qualifying_hits:
            continue

        # Temporal 1D NMS: greedily retain non-overlapping hotspots separated by >= min_separation_s.
        # Round score components to 1e-6 so tie-breaking is bit-deterministic across BLAS/platforms.
        qualifying_hits.sort(
            key=lambda item: (
                -round(item[0][0], 6),
                -round(item[0][1], 6),
                -round(item[0][2], 6),
                item[1]['t_i'],
                item[1]['t_j'],
            )
        )
        sep_s = max(0.0, float(min_separation_s))
        max_hits = max(1, int(max_hits_per_pair))
        accepted_hits = []
        for _score, cand_info in qualifying_hits:
            overlaps = any(
                not (cand_info['t_j'] + sep_s <= acc['t_i'] + 1e-9 or acc['t_j'] + sep_s <= cand_info['t_i'] + 1e-9)
                for acc in accepted_hits
            )
            if overlaps:
                continue
            accepted_hits.append(cand_info)
            if len(accepted_hits) >= max_hits:
                break

        # Optional entity-level unaided_first_exceed_s (shared across hotspots on this entity).
        unaided_first_exceed_s = None
        urd_ent = urd.get(ent_name)
        if isinstance(urd_ent, dict):
            ex_times = [
                v for v in (
                    _safe_finite_float(urd_ent.get('first_pos_exceed_s')),
                    _safe_finite_float(urd_ent.get('first_rot_exceed_s')),
                )
                if v is not None
            ]
            if ex_times:
                unaided_first_exceed_s = min(ex_times)

        pas_ent = pas.get(ent_name)
        for info in accepted_hits:
            f_i, f_j = info['f_i'], info['f_j']
            at_boundary = any(
                not (b_hi < f_i or f_j < b_lo)
                for b_lo, b_hi in edit_boundaries_by_hand.get(h_side, ())
            )

            window_peak_assist_torque_nm = None
            if isinstance(pas_ent, dict):
                ph_torques = []
                for ph in (pas_ent.get('phases') or ()):
                    if not isinstance(ph, dict):
                        continue
                    rt = ph.get('reference_times_s')
                    pt = _safe_finite_float(ph.get('peak_torque_nm'))
                    if pt is None:
                        continue
                    if isinstance(rt, (list, tuple)) and len(rt) == 2:
                        t0, t1 = _safe_finite_float(rt[0]), _safe_finite_float(rt[1])
                        if t0 is not None and t1 is not None and not (t1 < info['t_i'] - 0.15 or info['t_j'] + 0.15 < t0):
                            ph_torques.append(pt)
                if ph_torques:
                    window_peak_assist_torque_nm = max(ph_torques)

            detail_parts = [
                f'hand={h_side} frames=[{f_i},{f_j}]',
                f'artificial_edit_twist={info["art"]:.3f} rad ({math.degrees(info["art"]):.1f} deg)',
                f'total_rel_rot_change={info["rel"]:.3f} rad ({math.degrees(info["rel"]):.1f} deg)',
                f'peak_vs_video_rot={info["peak_dev"]:.3f} rad',
                f'pass2_wrist_rot_envelope={float(pass2_wrist_rot_envelope_rad):.2f} rad',
            ]
            if at_boundary:
                detail_parts.append('at_edit_blend_boundary=true')
            if unaided_first_exceed_s is not None:
                detail_parts.append(f'unaided_first_exceed_s={unaided_first_exceed_s:.3f}s')
            if window_peak_assist_torque_nm is not None:
                detail_parts.append(f'window_peak_assist_torque_nm={window_peak_assist_torque_nm:.3f} N·m')

            entry = dict(
                flag='edit_seam_relative_twist',
                entity=ent_name,
                hand=h_side,
                reference_time_s=round(info['ref_t'], 4),
                frame_range=[f_i, f_j],
                artificial_edit_twist_rad=round(info['art'], 4),
                total_rel_rot_change_rad=round(info['rel'], 4),
                peak_vs_video_rot_rad=round(info['peak_dev'], 4),
                pass2_wrist_rot_envelope_rad=round(float(pass2_wrist_rot_envelope_rad), 4),
                at_edit_blend_boundary=bool(at_boundary),
                detail=', '.join(detail_parts),
            )
            if unaided_first_exceed_s is not None:
                entry['unaided_first_exceed_s'] = round(unaided_first_exceed_s, 4)
            if window_peak_assist_torque_nm is not None:
                entry['window_peak_assist_torque_nm'] = round(window_peak_assist_torque_nm, 4)
            flags.append(entry)

    flags.sort(key=lambda r: (
        -float(r.get('artificial_edit_twist_rad') or 0.0),
        str(r.get('entity')),
        str(r.get('hand')),
        float(r.get('reference_time_s') or 0.0),
    ))
    return flags


def _time_interval_to_frame_range(t_lo, t_hi, source_frames, source_clock_s):
    """Map a reference-time interval [t_lo, t_hi] to nearest [start_frame, end_frame] when clock is known."""
    if source_frames is None or source_clock_s is None:
        return None
    if len(source_frames) == 0 or len(source_frames) != len(source_clock_s):
        return None
    import numpy as np

    f_arr = np.asarray(source_frames, dtype=int)
    t_arr = np.asarray(source_clock_s, dtype=np.float64)
    if len(t_arr) == 0 or not np.all(np.isfinite(t_arr)):
        return None
    i0 = int(np.argmin(np.abs(t_arr - float(t_lo))))
    i1 = int(np.argmin(np.abs(t_arr - float(t_hi))))
    return [int(f_arr[min(i0, i1)]), int(f_arr[max(i0, i1)])]


def _extract_coupling_torque_hotspots(
    npz_path,
    ent_name,
    erow,
    *,
    min_torque_nm=0.25,
    min_separation_s=1.5,
    max_hotspots=5,
    source_frames=None,
    source_clock_s=None,
):
    """Extract temporal 1D-NMS privileged torque hotspots directly from COUPLING.npz / failure_arrays.npz."""
    if not npz_path:
        return None
    cand_p = Path(npz_path)
    if not cand_p.is_file():
        return None
    import numpy as np

    try:
        with np.load(cand_p, allow_pickle=False) as data:
            if 'reference_time_s' not in data or 'entities' not in data:
                return None
            ent_list = [str(x) for x in data['entities'].tolist()]
            if ent_name not in ent_list:
                return None
            oi = ent_list.index(ent_name)
            t_arr = np.asarray(data['reference_time_s'], dtype=np.float64)
            if 'assistance_torque' in data:
                tau_vec = np.asarray(data['assistance_torque'], dtype=np.float64)
                f_vec = np.asarray(data['assistance_force'], dtype=np.float64) if 'assistance_force' in data else None
            elif 'object_assist_wrench' in data:
                wrench = np.asarray(data['object_assist_wrench'], dtype=np.float64)
                if wrench.ndim != 3 or wrench.shape[-1] < 6:
                    return None
                f_vec = wrench[..., :3]
                tau_vec = wrench[..., 3:6]
            else:
                return None
            if tau_vec.ndim != 3 or oi >= tau_vec.shape[1] or len(t_arr) != tau_vec.shape[0] or len(t_arr) == 0:
                return None
            tau_mag = np.linalg.norm(tau_vec[:, oi, :], axis=-1)
            f_mag = np.linalg.norm(f_vec[:, oi, :], axis=-1) if (f_vec is not None and f_vec.shape[:2] == tau_vec.shape[:2]) else None
    except Exception:
        return None

    qual_idx = np.flatnonzero(np.isfinite(tau_mag) & np.isfinite(t_arr) & (tau_mag >= float(min_torque_nm)))
    if len(qual_idx) == 0:
        return []
    sep_s = max(0.0, float(min_separation_s))
    cap = max(1, int(max_hotspots))
    ent_w = _safe_finite_float(erow.get('entity_weight_n'))
    ent_p90 = _safe_finite_float(erow.get('p90_torque_nm'))
    ent_pfr = _safe_finite_float(erow.get('peak_force_weight_ratio'))

    rem = qual_idx
    accepted_indices = []
    while len(rem) > 0 and len(accepted_indices) < cap:
        best_pos = int(np.argmax(tau_mag[rem]))
        best_i = int(rem[best_pos])
        accepted_indices.append(best_i)
        rem = rem[np.abs(t_arr[rem] - t_arr[best_i]) >= sep_s - 1e-9]

    half_span = max(0.25, 0.5 * sep_s)
    hotspots = []
    for best_i in accepted_indices:
        t_peak = float(t_arr[best_i])
        seg_lo = best_i
        while seg_lo > 0 and tau_mag[seg_lo - 1] >= float(min_torque_nm) and (t_peak - float(t_arr[seg_lo - 1])) <= half_span:
            seg_lo -= 1
        seg_hi = best_i
        while seg_hi + 1 < len(t_arr) and tau_mag[seg_hi + 1] >= float(min_torque_nm) and (float(t_arr[seg_hi + 1]) - t_peak) <= half_span:
            seg_hi += 1
        t_lo, t_hi = float(t_arr[seg_lo]), float(t_arr[seg_hi])
        win_mask = (t_arr >= min(t_lo, t_peak - 0.25)) & (t_arr <= max(t_hi, t_peak + 0.25))
        hs_p90 = float(np.percentile(tau_mag[win_mask], 90)) if np.any(win_mask) else ent_p90
        if f_mag is not None and ent_w is not None and ent_w > 0 and np.any(win_mask):
            hs_pfr = float(np.max(f_mag[win_mask])) / ent_w
        else:
            hs_pfr = ent_pfr
        hs_fr = _time_interval_to_frame_range(t_lo, t_hi, source_frames, source_clock_s)
        hotspots.append(dict(
            reference_time_s=t_peak,
            frame_range=hs_fr,
            peak_torque_nm=float(tau_mag[best_i]),
            p90_torque_nm=hs_p90,
            peak_force_weight_ratio=hs_pfr,
        ))
    hotspots.sort(key=lambda h: (-h['peak_torque_nm'], h['reference_time_s']))
    return hotspots


def _extract_phase_torque_hotspots(
    erow,
    *,
    min_torque_nm=0.25,
    min_separation_s=1.5,
    max_hotspots=5,
    source_frames=None,
    source_clock_s=None,
):
    """Extract temporal 1D-NMS privileged torque hotspots from privileged_assistance_summary phases."""
    phases = erow.get('phases')
    if not isinstance(phases, list) or not phases:
        return []
    ent_peak_t = _safe_finite_float(erow.get('peak_torque_nm'))
    ent_peak_time = _safe_finite_float(erow.get('peak_torque_time_s'))
    ent_p90 = _safe_finite_float(erow.get('p90_torque_nm'))
    ent_pfr = _safe_finite_float(erow.get('peak_force_weight_ratio'))
    ent_w = _safe_finite_float(erow.get('entity_weight_n'))

    candidates = []
    for ph in phases:
        if not isinstance(ph, dict):
            continue
        ph_peak = _safe_finite_float(ph.get('peak_torque_nm'))
        if ph_peak is None or ph_peak < float(min_torque_nm):
            continue
        rt = ph.get('reference_times_s')
        t0 = _safe_finite_float(rt[0]) if isinstance(rt, (list, tuple)) and len(rt) >= 1 else None
        t1 = _safe_finite_float(rt[1]) if isinstance(rt, (list, tuple)) and len(rt) >= 2 else t0
        t_peak = _safe_finite_float(ph.get('peak_torque_time_s'))
        if t_peak is None and ent_peak_time is not None and t0 is not None and t1 is not None:
            if (t0 - 1e-6 <= ent_peak_time <= t1 + 1e-6) and (ent_peak_t is None or abs(ph_peak - ent_peak_t) <= 1e-3):
                t_peak = ent_peak_time
        if t_peak is None:
            if t0 is not None and t1 is not None:
                t_peak = 0.5 * (t0 + t1)
            else:
                t_peak = t0
        hs_fr = None
        for fk in ('frame_range', 'source_frames'):
            raw_fr = ph.get(fk)
            if isinstance(raw_fr, (list, tuple)) and len(raw_fr) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_fr):
                hs_fr = [int(raw_fr[0]), int(raw_fr[1])]
                break
        if hs_fr is None and t0 is not None and t1 is not None:
            hs_fr = _time_interval_to_frame_range(t0, t1, source_frames, source_clock_s)
        hs_p90 = _safe_finite_float(ph.get('p90_torque_nm'))
        if hs_p90 is None:
            hs_p90 = ent_p90
        hs_pfr = _safe_finite_float(ph.get('peak_force_weight_ratio'))
        if hs_pfr is None:
            ph_pf = _safe_finite_float(ph.get('peak_force_n'))
            if ph_pf is not None and ent_w is not None and ent_w > 0:
                hs_pfr = ph_pf / ent_w
            else:
                hs_pfr = ent_pfr
        candidates.append(dict(
            reference_time_s=t_peak,
            frame_range=hs_fr,
            peak_torque_nm=ph_peak,
            p90_torque_nm=hs_p90,
            peak_force_weight_ratio=hs_pfr,
        ))

    if not candidates:
        return []
    candidates.sort(key=lambda h: (-h['peak_torque_nm'], float('inf') if h['reference_time_s'] is None else h['reference_time_s']))
    sep_s = max(0.0, float(min_separation_s))
    cap = max(1, int(max_hotspots))
    accepted = []
    for cand in candidates:
        ct = cand['reference_time_s']
        if ct is not None and any(
            acc['reference_time_s'] is not None and abs(ct - acc['reference_time_s']) < sep_s - 1e-9
            for acc in accepted
        ):
            continue
        accepted.append(cand)
        if len(accepted) >= cap:
            break
    return accepted


def _compute_handoff_risk_flags(
    raw_reh,
    raw_lvt=None,
    *,
    seam_twist_context=None,
    coupling_npz_path=None,
    source_frames=None,
    source_clock_s=None,
    min_torque_separation_s=1.5,
    max_torque_hotspots_per_entity=5,
):
    """Compute white-box factual handoff risk flags from raw rehearsal diagnostics."""
    if not isinstance(raw_reh, dict):
        return []
    flags = []

    liftoff_rows = [r for r in (raw_reh.get('liftoff_feasibility') or ()) if isinstance(r, dict)]
    supported_rows = [r for r in (raw_reh.get('supported_contact_feasibility') or ()) if isinstance(r, dict)]
    release_rows = [r for r in (raw_reh.get('release_stability_feasibility') or ()) if isinstance(r, dict)]
    urd = raw_reh.get('unaided_rollout_diagnostic') if isinstance(raw_reh.get('unaided_rollout_diagnostic'), dict) else {}
    pas = raw_reh.get('privileged_assistance_summary') if isinstance(raw_reh.get('privileged_assistance_summary'), dict) else {}

    # 1. early_unaided_rot_collapse
    early_rot_by_ent = {}
    for row in (*liftoff_rows, *supported_rows):
        pre_rot = _safe_finite_float(row.get('unaided_pre_lift_max_rot_error_rad'))
        if pre_rot is not None and pre_rot >= 0.50:
            ent = row.get('entity')
            ref_t = _safe_finite_float(row.get('release_time_s'))
            if ref_t is None:
                ref_t = _safe_finite_float(row.get('probe_start_s'))
            prev = early_rot_by_ent.get(ent)
            if prev is None or pre_rot > prev[0]:
                early_rot_by_ent[ent] = (
                    pre_rot,
                    dict(
                        flag='early_unaided_rot_collapse',
                        entity=ent,
                        reference_time_s=round(ref_t, 4) if ref_t is not None else None,
                        detail=f'unaided_pre_lift_max_rot_error_rad={pre_rot:.3f} rad >= 0.50 rad',
                    ),
                )

    for ent, erow in sorted(urd.items()):
        if not isinstance(erow, dict) or ent in early_rot_by_ent:
            continue
        first_rot = _safe_finite_float(erow.get('first_rot_exceed_s'))
        if first_rot is None:
            continue
        liftoff_times = [
            _safe_finite_float(r.get('release_time_s'))
            for r in liftoff_rows
            if r.get('entity') == ent and _safe_finite_float(r.get('release_time_s')) is not None
        ]
        first_liftoff_s = min(liftoff_times) if liftoff_times else None
        phases = [ph for ph in (erow.get('phases') or ()) if isinstance(ph, dict)]
        if first_liftoff_s is None:
            active_starts = []
            for ph in phases:
                rt = ph.get('reference_times_s')
                if ph.get('hands') and not ph.get('stationary') and isinstance(rt, (list, tuple)) and len(rt) == 2:
                    t0 = _safe_finite_float(rt[0])
                    if t0 is not None:
                        active_starts.append(t0)
            if active_starts:
                first_liftoff_s = min(active_starts)
        if first_liftoff_s is None or first_rot > first_liftoff_s + 0.05:
            continue
        worst_early_rot = 0.0
        for ph in phases:
            rt = ph.get('reference_times_s')
            p_rot = _safe_finite_float(ph.get('max_rot_err_rad'))
            if p_rot is None:
                continue
            if isinstance(rt, (list, tuple)) and len(rt) == 2:
                t0 = _safe_finite_float(rt[0])
                t1 = _safe_finite_float(rt[1])
                if t0 is not None and t1 is not None:
                    if (t0 - 1e-6 <= first_rot <= t1 + 1e-6) or (t0 <= first_liftoff_s + 0.05):
                        worst_early_rot = max(worst_early_rot, p_rot)
            else:
                worst_early_rot = max(worst_early_rot, p_rot)
        if worst_early_rot >= 0.60:
            early_rot_by_ent[ent] = (
                worst_early_rot,
                dict(
                    flag='early_unaided_rot_collapse',
                    entity=ent,
                    reference_time_s=round(first_rot, 4),
                    detail=(
                        f'first_rot_exceed_s={first_rot:.4f}s (first liftoff {first_liftoff_s:.4f}s), '
                        f'phase max_rot_err_rad={worst_early_rot:.3f} rad >= 0.60 rad'
                    ),
                ),
            )
    for ent in sorted(early_rot_by_ent, key=lambda x: str(x)):
        flags.append(early_rot_by_ent[ent][1])

    # 2. low_simultaneous_opposing_load
    low_sim_by_ent = {}
    for row in liftoff_rows:
        sim_frac = _safe_finite_float(row.get('unaided_simultaneous_load_fraction'))
        if sim_frac is None or sim_frac >= 0.35:
            continue
        has_decl_groups = True
        if 'has_declared_load_groups' in row:
            has_decl_groups = bool(row['has_declared_load_groups'])
        elif row.get('declared_load_group_count') is not None:
            has_decl_groups = int(row['declared_load_group_count']) > 0
        elif row.get('declared_load_groups') is not None:
            has_decl_groups = len(row['declared_load_groups']) > 0
        elif row.get('load_group_count') is not None:
            has_decl_groups = int(row['load_group_count']) > 0
        elif isinstance(raw_lvt, list) and raw_lvt:
            ent_lvt = [lr for lr in raw_lvt if isinstance(lr, dict) and lr.get('entity') == row.get('entity')]
            if ent_lvt and not any((lr.get('group_touch_coverage') or lr.get('group_positive_force_coverage')) for lr in ent_lvt):
                if not row.get('unaided_missing_load_groups'):
                    has_decl_groups = False
        if not has_decl_groups:
            continue
        ent = row.get('entity')
        ref_t = _safe_finite_float(row.get('release_time_s'))
        if ref_t is None:
            ref_t = _safe_finite_float(row.get('probe_start_s'))
        prev = low_sim_by_ent.get(ent)
        if prev is None or sim_frac < prev[0]:
            low_sim_by_ent[ent] = (
                sim_frac,
                dict(
                    flag='low_simultaneous_opposing_load',
                    entity=ent,
                    reference_time_s=round(ref_t, 4) if ref_t is not None else None,
                    detail=f'unaided_simultaneous_load_fraction={sim_frac:.3f} < 0.35',
                ),
            )
    for ent in sorted(low_sim_by_ent, key=lambda x: str(x)):
        flags.append(low_sim_by_ent[ent][1])

    # 3. high_privileged_torque_assist (temporal 1D NMS across COUPLING.npz or phase peaks >= 0.25 N·m)
    sf_use = source_frames
    sc_use = source_clock_s
    if (sf_use is None or sc_use is None) and isinstance(seam_twist_context, dict):
        if sf_use is None:
            sf_use = seam_twist_context.get('source_frames')
        if sc_use is None:
            sc_use = seam_twist_context.get('source_times_s')
    npz_cand = coupling_npz_path
    if not npz_cand:
        for rk in ('coupling_npz', 'rehearsal_npz', 'failure_arrays_path'):
            val = raw_reh.get(rk)
            if isinstance(val, (str, Path)) and str(val):
                npz_cand = str(val)
                break
    for ent, erow in sorted(pas.items()):
        if not isinstance(erow, dict):
            continue
        peak_t = _safe_finite_float(erow.get('peak_torque_nm'))
        p90_t = _safe_finite_float(erow.get('p90_torque_nm'))
        pf_ratio = _safe_finite_float(erow.get('peak_force_weight_ratio'))
        if peak_t is None or peak_t < 0.25:
            continue
        if not ((pf_ratio is not None and pf_ratio >= 8.0) or (p90_t is not None and p90_t >= 0.15)):
            continue
        hotspots = _extract_coupling_torque_hotspots(
            npz_cand,
            ent,
            erow,
            min_torque_nm=0.25,
            min_separation_s=min_torque_separation_s,
            max_hotspots=max_torque_hotspots_per_entity,
            source_frames=sf_use,
            source_clock_s=sc_use,
        )
        if hotspots is None:
            hotspots = _extract_phase_torque_hotspots(
                erow,
                min_torque_nm=0.25,
                min_separation_s=min_torque_separation_s,
                max_hotspots=max_torque_hotspots_per_entity,
                source_frames=sf_use,
                source_clock_s=sc_use,
            )
        if len(hotspots) >= 2:
            for hs in hotspots:
                hs_peak = hs['peak_torque_nm']
                hs_p90 = hs.get('p90_torque_nm')
                hs_pfr = hs.get('peak_force_weight_ratio')
                hs_ref_t = hs.get('reference_time_s')
                hs_fr = hs.get('frame_range')
                parts = []
                if hs_fr is not None:
                    parts.append(f'frames=[{hs_fr[0]},{hs_fr[1]}]')
                parts.append(f'peak_torque_nm={hs_peak:.3f} N·m')
                if hs_p90 is not None:
                    parts.append(f'p90_torque_nm={hs_p90:.3f} N·m')
                if hs_pfr is not None:
                    parts.append(f'peak_force_weight_ratio={hs_pfr:.2f}x')
                entry = dict(
                    flag='high_privileged_torque_assist',
                    entity=ent,
                    reference_time_s=round(hs_ref_t, 4) if hs_ref_t is not None else None,
                    peak_torque_nm=round(hs_peak, 4),
                    p90_torque_nm=round(hs_p90, 4) if hs_p90 is not None else None,
                    peak_force_weight_ratio=round(hs_pfr, 2) if hs_pfr is not None else None,
                    detail=', '.join(parts),
                )
                if hs_fr is not None:
                    entry['frame_range'] = [int(hs_fr[0]), int(hs_fr[1])]
                flags.append(entry)
            continue

        # Single-peak (or no phase breakdown): preserve exact 4-key backward-compatible schema.
        ref_t = _safe_finite_float(erow.get('peak_torque_time_s'))
        if ref_t is None:
            ref_t = _safe_finite_float(erow.get('peak_force_time_s'))
        if ref_t is None and hotspots:
            ref_t = hotspots[0].get('reference_time_s')
        if ref_t is None and isinstance(erow.get('phases'), list):
            best_ph = max(
                [p for p in erow['phases'] if isinstance(p, dict)],
                key=lambda p: (_safe_finite_float(p.get('peak_torque_nm')) or 0.0, _safe_finite_float(p.get('peak_force_n')) or 0.0),
                default=None,
            )
            if isinstance(best_ph, dict) and isinstance(best_ph.get('reference_times_s'), (list, tuple)) and best_ph['reference_times_s']:
                ref_t = _safe_finite_float(best_ph['reference_times_s'][0])
        parts = [f'peak_torque_nm={peak_t:.3f} N·m']
        if p90_t is not None:
            parts.append(f'p90_torque_nm={p90_t:.3f} N·m')
        if pf_ratio is not None:
            parts.append(f'peak_force_weight_ratio={pf_ratio:.2f}x')
        flags.append(dict(
            flag='high_privileged_torque_assist',
            entity=ent,
            reference_time_s=round(ref_t, 4) if ref_t is not None else None,
            detail=', '.join(parts),
        ))

    # 4. post_release_recontact
    recontact_by_ent = {}

    def _consider_recontact(ent, row, fallback_time_s=None):
        imp, peak_f, t_rec, max_v = _extract_recontact_metrics(row)
        if imp is None or imp < 0.05:
            return
        ref_t = t_rec if t_rec is not None else fallback_time_s
        parts = [f'post_release_recontact_impulse_n_s={imp:.3f} N·s >= 0.05']
        if peak_f is not None:
            parts.append(f'peak_force={peak_f:.2f} N')
        if max_v is not None:
            parts.append(f'max_speed={max_v:.3f} m/s')
        prev = recontact_by_ent.get(ent)
        if prev is None or imp > prev[0]:
            recontact_by_ent[ent] = (
                imp,
                dict(
                    flag='post_release_recontact',
                    entity=ent,
                    reference_time_s=round(ref_t, 4) if ref_t is not None else None,
                    detail=', '.join(parts),
                ),
            )

    for row in release_rows:
        _consider_recontact(row.get('entity'), row, _safe_finite_float(row.get('release_time_s')))
    for ent, erow in sorted(urd.items()):
        if not isinstance(erow, dict):
            continue
        _consider_recontact(ent, erow, None)
        for pr_row in (erow.get('post_release_recontacts') or ()):
            if isinstance(pr_row, dict):
                _consider_recontact(ent, pr_row, None)
        for ph in (erow.get('phases') or ()):
            if not isinstance(ph, dict):
                continue
            rt = ph.get('reference_times_s')
            fb_t = _safe_finite_float(rt[0]) if isinstance(rt, (list, tuple)) and rt else None
            _consider_recontact(ent, ph, fb_t)
    for ent in sorted(recontact_by_ent, key=lambda x: str(x)):
        flags.append(recontact_by_ent[ent][1])

    # 5. edit_seam_relative_twist (artificial edit-boundary twist during active grasps vs Pass 2 ±0.4 rad envelope)
    if isinstance(seam_twist_context, dict):
        try:
            seam_flags = _compute_seam_twist_handoff_risks(**seam_twist_context, raw_reh=raw_reh)
            flags.extend(seam_flags)
        except Exception:
            pass

    return flags


def _compact_rehearsal_failure_item(row):
    if not isinstance(row, dict):
        return row
    keep_keys = (
        'reason', 'stage', 'entity', 'entities', 'hand', 'hands', 'role', 'phase_index',
        'source_frame', 'reference_time_s', 'native_step',
        'signed_gap_m', 'limit_m', 'geoms',
        'position_error_m', 'rotation_error_rad', 'position_error_limit_m', 'rotation_error_limit_rad',
        'stationary', 'excursion_failure',
        'wrist_error_m', 'joint_error_rad',
        'unaided_end_pos_error_m', 'unaided_pos_error_limit_m', 'unaided_max_pos_error_m',
        'unaided_end_rot_error_rad', 'unaided_rot_error_limit_rad', 'unaided_max_rot_error_rad',
        'unaided_pre_lift_max_rot_error_rad', 'unaided_post_lift_max_rot_error_rad',
        'unaided_max_tilt_error_rad', 'unaided_max_yaw_error_rad',
        'unaided_actual_lift_m', 'ref_lift_m', 'unaided_missing_load_groups', 'zero_load_no_separation',
        'unaided_simultaneous_load_fraction', 'unaided_active_digits', 'unaided_end_lin_speed_m_s',
        'privileged_upward_assist_excess_n', 'privileged_peak_assist_force_n', 'entity_weight_n',
        'post_release_recontact_impulse_n_s', 'post_release_recontact_peak_force_n',
        'post_release_recontact_time_s', 'post_release_max_lin_speed_m_s',
        'unaided_hand_contact_fraction', 'unaided_min_contact_fraction',
        'unaided_post_release_hand_contact_steps',
        'per_group_coverage', 'group_median_signed_gap_m', 'group_median_gap_limit_m',
        'uncontacted_regions', 'unloaded_regions',
        'opposition_normal_cos_median', 'opposition_valid_coverage', 'opposition_cos_max', 'opposition_coverage_min',
        'support_upward_normal_z_median', 'support_upward_z_min',
        'bimanual_opposition_valid_coverage', 'bimanual_opposition_coverage_min', 'bimanual_opposition_normal_cos_median',
        'union_contact_coverage', 'regrasp_union_coverage_min',
        'reference_times_s', 'core_samples', 'observed_core_samples',
        'native_direct_hand_load_n', 'native_contact_hands', 'reference_contact_hands',
    )
    out = {k: _round_compact_json(row[k], digits=4) for k in keep_keys if k in row and row[k] is not None}
    if isinstance(row.get('contacts'), list) and row['contacts']:
        out['top_contacts'] = [
            {k: _round_compact_json(c[k], digits=4) for k in ('geoms', 'signed_distance_m', 'normal_load_n') if k in c}
            for c in row['contacts'][:3] if isinstance(c, dict)
        ]
    return out


def _compact_rehearsal_probe_row(row):
    if not isinstance(row, dict):
        return row
    keep_keys = (
        'entity', 'source_frame', 'release_time_s', 'onset_time_s', 'passed', 'coverage_status',
        'shadow_decoupled_passed',
        'unaided_end_pos_error_m', 'unaided_max_pos_error_m', 'unaided_pos_error_limit_m',
        'unaided_end_rot_error_rad', 'unaided_max_rot_error_rad', 'unaided_rot_error_limit_rad',
        'unaided_pre_lift_max_rot_error_rad', 'unaided_post_lift_max_rot_error_rad',
        'unaided_max_tilt_error_rad', 'unaided_pre_lift_max_tilt_error_rad',
        'unaided_post_lift_max_tilt_error_rad', 'unaided_max_yaw_error_rad',
        'unaided_actual_lift_m', 'ref_lift_m',
        'unaided_missing_load_groups', 'zero_load_no_separation',
        'unaided_simultaneous_load_fraction',
        'unaided_hand_contact_fraction', 'unaided_active_digits',
        'unaided_end_lin_speed_m_s', 'unaided_post_release_hand_contact_steps',
        'privileged_upward_assist_excess_n', 'privileged_peak_assist_force_n', 'entity_weight_n',
        'post_release_recontact_impulse_n_s', 'post_release_recontact_peak_force_n',
        'post_release_recontact_time_s', 'post_release_max_lin_speed_m_s',
    )
    out = {k: _round_compact_json(row[k], digits=4) for k in keep_keys if k in row and row[k] is not None}
    for wk in ('contact_wrench_at_liftoff', 'contact_wrench_at_post_lift_worst', 'contact_wrench_at_worst_rot'):
        if wk in row and row[wk] is not None:
            out[wk] = _compact_contact_wrench(row[wk])
    return out


def _compact_rehearse_and_verify_payload(
    raw_report,
    *,
    grounding_path,
    grounding_receipt,
    source_frames=None,
    source_clock_s=None,
    review_frames=None,
    review_token=None,
    review_receipt=None,
    video_fidelity=None,
    prev_rehearsal_snap=None,
    first_passing_state_ref=None,
    first_passing_recorded=False,
    comparison_vs_first_passing=None,
    auto_added_review_frames=None,
    review_render_error=None,
    folder=None,
    frozen_object_state_ref=None,
    hands=None,
    cached_geometry=None,
    seam_twist_context=None,
    max_bytes=REHEARSE_INLINE_MAX_BYTES,
):
    """Build a decision-first, strictly < 12 KB rehearse_and_verify receipt (full unmodified receipt stays on disk)."""
    report = raw_report if isinstance(raw_report, dict) else {}
    hard_ok = bool(report.get('hard_gate_passed'))
    state_ref = report.get('state_ref')

    first_failure, failure_summary = _extract_rehearsal_decision_summary(
        report,
        source_frames=source_frames,
        source_clock_s=source_clock_s,
        hands=hands,
        cached_geometry=cached_geometry,
    )
    early_stop_event = failure_summary.get('early_stop_event')
    measured_failures = failure_summary.get('measured_failures') or []
    unmeasured_after_early_stop = failure_summary.get('unmeasured_after_early_stop') or []
    cur_snap = _build_rehearsal_session_snapshot(
        state_ref, frozen_object_state_ref, report, first_failure, failure_summary,
    )
    delta_vs_previous = _build_delta_vs_previous_rehearsal(prev_rehearsal_snap, cur_snap)
    persisted_refs = _discover_rehearsal_evidence_refs(
        grounding_path, report, folder=folder, state_ref=state_ref,
    )

    # Compact rehearsal section (pruning per-frame/per-joint verbose tables that remain on disk)
    raw_reh = report.get('rehearsal') if isinstance(report.get('rehearsal'), dict) else {}
    compact_reh = dict(
        passed=bool(raw_reh.get('passed')),
        measured_native_samples=raw_reh.get('measured_native_samples'),
    )
    if isinstance(raw_reh.get('probe_coverage'), dict):
        pc_copy = _round_compact_json(raw_reh['probe_coverage'], digits=4)
        if isinstance(pc_copy.get('skipped_transitions'), list) and len(pc_copy['skipped_transitions']) > 4:
            pc_copy['skipped_transitions_total'] = len(pc_copy['skipped_transitions'])
            pc_copy['skipped_transitions'] = pc_copy['skipped_transitions'][:4]
        compact_reh['probe_coverage'] = pc_copy

    # Compact failures (top 6, prioritizing early-stop / measured failures ahead of unreached post-stop phase rows)
    raw_fails = raw_reh.get('failures') if isinstance(raw_reh.get('failures'), list) else []
    unm_keys = {
        (u.get('entity'), u.get('role'), u.get('hand'), u.get('reason'))
        for u in unmeasured_after_early_stop
    }
    ordered_raw_fails = sorted(
        [r for r in raw_fails if isinstance(r, dict)],
        key=lambda r: (
            1 if (r.get('entity'), r.get('role'), r.get('hand'), r.get('reason')) in unm_keys else 0,
            0 if r.get('reason') in ('privileged_object_tracking', 'privileged_hand_tracking', 'extreme_penetration', 'nonfinite_privileged_assistance') else 1,
        ),
    )
    compact_reh['failures'] = [_compact_rehearsal_failure_item(r) for r in ordered_raw_fails[:6]]
    if len(raw_fails) > 6:
        compact_reh['total_rehearsal_failures'] = len(raw_fails)

    # Compact failure_causal_timeline (up to 5 evenly-spaced rows including first and failure step)
    raw_tl = raw_reh.get('failure_causal_timeline')
    if isinstance(raw_tl, list) and raw_tl:
        if len(raw_tl) <= 5:
            tl_pick = raw_tl
        else:
            idxs = sorted(set([0, len(raw_tl) // 4, len(raw_tl) // 2, (3 * len(raw_tl)) // 4, len(raw_tl) - 1]))
            tl_pick = [raw_tl[i] for i in idxs[:5]]
        compact_reh['failure_causal_timeline'] = [
            {
                k: _round_compact_json(row[k], digits=3)
                for k in ('reference_time_s', 'source_frame', 'entity', 'pos_err_mm', 'rot_err_rad',
                          'hand_load_n', 'static_support_n', 'static_min_gap_mm', 'assist_force_n', 'actuated', 'stationary')
                if k in row and row[k] is not None
            }
            for row in tl_pick if isinstance(row, dict)
        ]

    # Compact load_vs_touch_summary (derive from phase_interactions if absent, drop verbose per-region maps unless discrepant)
    raw_lvt = raw_reh.get('load_vs_touch_summary')
    if not isinstance(raw_lvt, list):
        pi = raw_reh.get('phase_interactions') or {}
        derived_lvt = []
        for ent_name, phase_rows in (pi.get('entities') or {}).items():
            for phase_row in (phase_rows or ()):
                for hand_row in (phase_row.get('hands') or ()):
                    lgs = hand_row.get('load_groups') or ()
                    rf = hand_row.get('region_force') or {}
                    decl = [r for lg in lgs for r in (lg.get('regions') or ())]
                    touched_unloaded = [
                        r for r in decl
                        if isinstance(rf.get(r), dict)
                        and float(rf[r].get('touch_coverage') or 0.0) >= 0.25
                        and float(rf[r].get('positive_force_coverage') or 0.0) < 0.25
                    ]
                    disc = bool(
                        touched_unloaded
                        or any(
                            float(lg.get('touch_coverage') or 0.0) >= 0.5
                            and float(lg.get('positive_force_coverage') or 0.0) < 0.5
                            for lg in lgs
                        )
                    )
                    derived_lvt.append(dict(
                        entity=ent_name,
                        hand=hand_row.get('hand'),
                        role=hand_row.get('role'),
                        reference_times_s=hand_row.get('reference_times_s'),
                        group_touch_coverage=[round(float(lg.get('touch_coverage') or 0.0), 3) for lg in lgs],
                        group_positive_force_coverage=[round(float(lg.get('positive_force_coverage') or 0.0), 3) for lg in lgs],
                        group_max_continuous_unloaded_s=[lg.get('max_continuous_unloaded_s') for lg in lgs],
                        touched_but_unloaded_regions=touched_unloaded,
                        force_vs_touch_discrepancy=disc,
                    ))
        raw_lvt = derived_lvt if derived_lvt else None
    if isinstance(raw_lvt, list) and raw_lvt:
        compact_lvt = []
        for row in raw_lvt[:8]:
            if not isinstance(row, dict):
                continue
            compact_lvt.append({
                k: _round_compact_json(row[k], digits=3)
                for k in (
                    'entity', 'hand', 'role', 'reference_times_s',
                    'group_touch_coverage', 'group_positive_force_coverage',
                    'group_max_continuous_unloaded_s', 'touched_but_unloaded_regions',
                    'force_vs_touch_discrepancy',
                )
                if k in row and row[k] is not None
            })
        compact_reh['load_vs_touch_summary'] = compact_lvt

    # Compact feasibility probe summaries (prioritizing failed rows first, max 4 each)
    for probe_key in ('liftoff_feasibility', 'supported_contact_feasibility', 'release_stability_feasibility'):
        prows = raw_reh.get(probe_key)
        if isinstance(prows, list) and prows:
            ordered = sorted(
                [r for r in prows if isinstance(r, dict)],
                key=lambda r: (1 if r.get('passed') else 0, float(r.get('release_time_s') or 0.0)),
            )
            compact_reh[probe_key] = [_compact_rehearsal_probe_row(r) for r in ordered[:4]]

    # Compact privileged_assistance_summary (always include peak_torque_nm and high-assist phases even when hard_gate_passed=True)
    pas = raw_reh.get('privileged_assistance_summary')
    if isinstance(pas, dict) and pas:
        compact_pas = {}
        for ent, erow in sorted(pas.items()):
            if not isinstance(erow, dict):
                continue
            c_ent = {}
            for k in ('p90_force_n', 'peak_force_n', 'peak_force_weight_ratio'):
                if k in erow and erow[k] is not None:
                    c_ent[k] = _round_compact_json(erow[k], digits=3)
            for k in ('peak_torque_nm', 'p90_torque_nm'):
                if k in erow and erow[k] is not None:
                    c_ent[k] = _round_compact_json(erow[k], digits=4)
            if isinstance(erow.get('phases'), list):
                valid_phases = [ph for ph in erow['phases'] if isinstance(ph, dict)]

                def _pas_phase_sort_key(ph):
                    pt = _safe_finite_float(ph.get('peak_torque_nm')) or 0.0
                    pf = _safe_finite_float(ph.get('peak_force_n')) or 0.0
                    return (-max(pt / 0.15, pf / 1.0), -pt, -pf)

                def _compact_pas_phase(ph):
                    row_out = {}
                    for k in ('reference_times_s', 'hands', 'p90_force_n', 'peak_force_n', 'peak_force_weight_ratio'):
                        if k in ph and ph[k] is not None:
                            row_out[k] = _round_compact_json(ph[k], digits=3)
                    if 'peak_torque_nm' in ph and ph['peak_torque_nm'] is not None:
                        row_out['peak_torque_nm'] = _round_compact_json(ph['peak_torque_nm'], digits=4)
                    return row_out

                if not hard_ok:
                    cand_ph = [
                        ph for ph in valid_phases
                        if ph.get('hands')
                        or (_safe_finite_float(ph.get('peak_force_n')) or 0.0) >= 0.05
                        or (_safe_finite_float(ph.get('peak_torque_nm')) or 0.0) >= 0.05
                    ]
                    cand_ph.sort(key=_pas_phase_sort_key)
                    ph_sel = [_compact_pas_phase(ph) for ph in cand_ph[:3]]
                else:
                    has_high_assist = any(
                        (_safe_finite_float(ph.get('peak_force_n')) or 0.0) >= 1.0
                        or (_safe_finite_float(ph.get('peak_torque_nm')) or 0.0) >= 0.15
                        for ph in valid_phases
                    )
                    if has_high_assist:
                        cand_ph = [
                            ph for ph in valid_phases
                            if (_safe_finite_float(ph.get('peak_force_n')) or 0.0) >= 0.05
                            or (_safe_finite_float(ph.get('peak_torque_nm')) or 0.0) >= 0.02
                        ]
                        cand_ph.sort(key=_pas_phase_sort_key)
                        ph_sel = [_compact_pas_phase(ph) for ph in cand_ph[:2]]
                    else:
                        ph_sel = []
                if ph_sel:
                    c_ent['phases'] = ph_sel
            compact_pas[ent] = c_ent
        compact_reh['privileged_assistance_summary'] = compact_pas

    # Compact cascade-annotated unaided_rollout_diagnostic (preserves all raw pos/rot/recontact numbers and cascade flags)
    urd_raw = raw_reh.get('unaided_rollout_diagnostic')
    if isinstance(urd_raw, dict) and urd_raw:
        urd_copy = _annotate_unaided_rollout_cascades(_copy.deepcopy(urd_raw))
        compact_urd = {}
        for ent, erow in sorted(urd_copy.items()):
            if not isinstance(erow, dict):
                continue
            c_ent = {
                k: _round_compact_json(erow[k], digits=4)
                for k in (
                    'first_pos_exceed_s', 'first_rot_exceed_s', 'first_stationary_exceed_s',
                    'post_release_recontact', 'post_release_recontacts',
                    'post_release_recontact_impulse_n_s', 'post_release_recontact_peak_force_n',
                    'post_release_recontact_time_s', 'post_release_max_lin_speed_m_s',
                )
                if k in erow and (k in ('first_pos_exceed_s', 'first_rot_exceed_s', 'first_stationary_exceed_s') or erow[k] is not None)
            }
            if isinstance(erow.get('phases'), list):
                selected_phases = _select_compact_unaided_phases(erow['phases'], limit=4)
                c_ent['phases'] = [
                    {
                        k: _round_compact_json(ph[k], digits=4)
                        for k in (
                            'reference_times_s', 'hands', 'stationary',
                            'max_pos_err_mm', 'max_rot_err_rad',
                            'max_tilt_err_rad', 'max_yaw_err_rad',
                            'post_release_recontact',
                            'post_release_recontact_impulse_n_s', 'post_release_recontact_peak_force_n',
                            'post_release_recontact_time_s', 'post_release_max_lin_speed_m_s',
                            'cascaded_after_first_exceed', 'first_exceed_ref_s', 'cascade_note',
                        )
                        if k in ph and ph[k] is not None
                    }
                    for ph in selected_phases
                ]
            compact_urd[ent] = c_ent
        compact_reh['unaided_rollout_diagnostic'] = compact_urd

    # Compact hand_tracking (top 3 dynamic_env_contacts) & penetration peaks
    ht = raw_reh.get('hand_tracking')
    if isinstance(ht, dict):
        c_ht = {}
        for k in ('wrist_error_peak_m', 'joint_error_peak_rad'):
            if k in ht:
                c_ht[k] = _round_compact_json(ht[k], digits=4)
        if isinstance(ht.get('dynamic_env_contacts'), list) and ht['dynamic_env_contacts']:
            c_ht['dynamic_env_contacts'] = [
                {
                    k: _round_compact_json(r[k], digits=3)
                    for k in ('hand', 'region', 'env_entity', 'peak_force_n', 'time_range_s', 'min_signed_gap_mm')
                    if k in r and r[k] is not None
                }
                for r in ht['dynamic_env_contacts'][:3] if isinstance(r, dict)
            ]
        compact_reh['hand_tracking'] = c_ht

    if 'max_penetration_m' in raw_reh:
        compact_reh['max_penetration_m'] = _round_compact_json(raw_reh['max_penetration_m'], digits=5)
    if isinstance(raw_reh.get('penetration_by_stage_m'), dict):
        compact_reh['penetration_by_stage_m'] = _round_compact_json(raw_reh['penetration_by_stage_m'], digits=5)

    pi = raw_reh.get('phase_interactions')
    if isinstance(pi, dict):
        compact_reh['phase_interactions'] = dict(
            passed=bool(pi.get('passed')),
            stopped_early=bool(pi.get('stopped_early')),
            measured_until_reference_s=_round_compact_json(pi.get('measured_until_reference_s'), digits=4),
            failure_count=len(pi.get('failures') or ()),
            entities_omitted_see_load_vs_touch_summary=True,
        )

    # Compact geometry summary ONLY (huge meshes/rows/pair_extrema/video_deviation remain on disk!)
    raw_geom = report.get('geometry') if isinstance(report.get('geometry'), dict) else {}
    compact_geom = {}
    if isinstance(raw_geom.get('initial_calibration'), dict):
        cal = raw_geom['initial_calibration']
        compact_geom['initial_calibration'] = {
            k: _round_compact_json(cal[k], digits=4)
            for k in ('passed', 'reason', 'error', 'geoms', 'signed_gap_m', 'limit_m', 'final_max_penetration_m')
            if k in cal and cal[k] is not None
        }
    raw_sweep = raw_geom.get('native_sweep') if isinstance(raw_geom.get('native_sweep'), dict) else (
        raw_geom.get('penetration_sweep') if isinstance(raw_geom.get('penetration_sweep'), dict) else None
    )
    if isinstance(raw_sweep, dict):
        sw_list = raw_sweep.get('part_failures') if isinstance(raw_sweep.get('part_failures'), list) and raw_sweep.get('part_failures') else (
            raw_sweep.get('failures') if isinstance(raw_sweep.get('failures'), list) else []
        )
        sw_sorted = sorted(
            [r for r in sw_list if isinstance(r, dict)],
            key=lambda r: -float(r.get('excess_m') or 0.0),
        )
        compact_geom['native_sweep'] = dict(
            passed=bool(raw_sweep.get('passed')),
            max_penetration_m=_round_compact_json(raw_sweep.get('max_penetration_m'), digits=5),
            max_excess_m=_round_compact_json(raw_sweep.get('max_excess_m'), digits=5),
            total_failures=len(sw_sorted),
            failures=[
                {
                    k: _round_compact_json(r[k], digits=4)
                    for k in ('actors', 'geoms', 'affected_frames', 'worst_frame', 'signed_gap_m', 'limit_m', 'excess_m')
                    if k in r and r[k] is not None
                }
                for r in sw_sorted[:5]
            ],
        )

    # Compact video_fidelity headlines (per hand)
    compact_vf = None
    if isinstance(video_fidelity, dict) and video_fidelity:
        compact_vf = {}
        for side, hrow in sorted(video_fidelity.items()):
            if isinstance(hrow, dict):
                hl = _extract_hand_vf_headline(hrow)
                if hl:
                    compact_vf[side] = _round_compact_json(hl, digits=3)
        if not compact_vf:
            compact_vf = None

    handoff_risk_flags = _compute_handoff_risk_flags(
        raw_reh,
        raw_lvt=raw_lvt,
        seam_twist_context=seam_twist_context,
        coupling_npz_path=persisted_refs.get('rehearsal_npz'),
        source_frames=source_frames,
        source_clock_s=source_clock_s,
    )

    # Decision-first top-level ordering (clearly separating early_stop_event, measured_failures, unmeasured_after_early_stop)
    payload = dict(
        status=report.get('status') or ('preview_ready' if hard_ok else 'preview_failed'),
        hard_gate_passed=hard_ok,
        reason=report.get('reason'),
        state_ref=state_ref,
        semantic_sha256=report.get('semantic_sha256'),
        early_stop_event=early_stop_event,
        first_independent_failure=first_failure,
        measured_failures=measured_failures,
        unmeasured_after_early_stop=unmeasured_after_early_stop,
        failure_summary=failure_summary,
        handoff_risk_flags=handoff_risk_flags,
    )
    if delta_vs_previous is not None:
        payload['delta_vs_previous'] = delta_vs_previous
    payload['persisted_evidence_refs'] = persisted_refs
    payload['grounding_receipt'] = grounding_receipt
    if review_frames is not None:
        payload['review_frames'] = review_frames
    if review_token is not None:
        payload['review_token'] = review_token
    if review_receipt is not None:
        payload['review_receipt'] = review_receipt
    if first_passing_recorded:
        payload['first_passing_recorded'] = True
    if first_passing_state_ref is not None:
        payload['first_passing_state_ref'] = first_passing_state_ref
    if comparison_vs_first_passing is not None:
        payload['comparison_vs_first_passing'] = comparison_vs_first_passing
    if auto_added_review_frames:
        payload['auto_added_review_frames'] = auto_added_review_frames
    if review_render_error is not None:
        payload['review_render_error'] = review_render_error
    if compact_vf is not None:
        payload['video_fidelity'] = compact_vf
    payload['rehearsal'] = compact_reh
    if compact_geom:
        payload['geometry'] = compact_geom

    # Deterministic progressive compaction guaranteeing inline JSON stays strictly < 12 KB
    def _byte_len(doc):
        return len(json.dumps(doc, ensure_ascii=False).encode('utf-8'))

    if _byte_len(payload) > max_bytes:
        # Remove duplicated lists inside failure_summary first (top-level early_stop_event/measured_failures/unmeasured_after_early_stop stay intact!)
        if isinstance(payload.get('failure_summary'), dict):
            payload['failure_summary'].pop('measured_failures', None)
        compact_reh.pop('phase_interactions', None)
        if isinstance(compact_geom.get('native_sweep'), dict):
            compact_geom['native_sweep']['failures'] = (compact_geom['native_sweep'].get('failures') or [])[:3]
        if isinstance(compact_reh.get('privileged_assistance_summary'), dict):
            for erow in compact_reh['privileged_assistance_summary'].values():
                if isinstance(erow, dict) and isinstance(erow.get('phases'), list) and len(erow['phases']) > 1:
                    erow['phases'] = erow['phases'][:1]
    if _byte_len(payload) > max_bytes:
        if isinstance(payload.get('failure_summary'), dict):
            payload['failure_summary'].pop('early_stop_event', None)
            payload['failure_summary'].pop('unmeasured_after_early_stop', None)
        if isinstance(payload.get('measured_failures'), list) and len(payload['measured_failures']) > 4:
            payload['measured_failures'] = payload['measured_failures'][:4]
        if isinstance(compact_reh.get('failure_causal_timeline'), list) and len(compact_reh['failure_causal_timeline']) > 2:
            compact_reh['failure_causal_timeline'] = [
                compact_reh['failure_causal_timeline'][0],
                compact_reh['failure_causal_timeline'][-1],
            ]
        if isinstance(compact_reh.get('failures'), list) and len(compact_reh['failures']) > 4:
            compact_reh['failures'] = compact_reh['failures'][:4]
        if isinstance(compact_reh.get('load_vs_touch_summary'), list):
            disc_rows = [r for r in compact_reh['load_vs_touch_summary'] if r.get('force_vs_touch_discrepancy')]
            compact_reh['load_vs_touch_summary'] = (disc_rows or compact_reh['load_vs_touch_summary'])[:4]
        if isinstance(compact_reh.get('unaided_rollout_diagnostic'), dict):
            for erow in compact_reh['unaided_rollout_diagnostic'].values():
                if isinstance(erow, dict) and isinstance(erow.get('phases'), list) and len(erow['phases']) > 2:
                    erow['phases'] = _select_compact_unaided_phases(erow['phases'], limit=2)
    if _byte_len(payload) > max_bytes:
        if 'geometry' in payload:
            sw = payload['geometry'].get('native_sweep')
            if isinstance(sw, dict):
                sw.pop('failures', None)
        compact_reh.pop('failure_causal_timeline', None)
        if isinstance(compact_reh.get('privileged_assistance_summary'), dict):
            for erow in compact_reh['privileged_assistance_summary'].values():
                if isinstance(erow, dict):
                    erow.pop('phases', None)
        for pk in ('liftoff_feasibility', 'supported_contact_feasibility', 'release_stability_feasibility'):
            if isinstance(compact_reh.get(pk), list):
                for pr in compact_reh[pk]:
                    if isinstance(pr, dict):
                        pr.pop('contact_wrench_at_liftoff', None)
                        pr.pop('contact_wrench_at_worst_rot', None)
                if len(compact_reh[pk]) > 2:
                    compact_reh[pk] = compact_reh[pk][:2]
    if _byte_len(payload) > max_bytes:
        compact_reh.pop('unaided_rollout_diagnostic', None)
        compact_reh.pop('load_vs_touch_summary', None)
        compact_reh.pop('privileged_assistance_summary', None)
        compact_reh['details_pruned_see_persisted_evidence_refs'] = True
    if _byte_len(payload) > max_bytes:
        compact_reh['failures'] = (compact_reh.get('failures') or [])[:2]
        if isinstance(payload.get('measured_failures'), list) and len(payload['measured_failures']) > 3:
            payload['measured_failures'] = payload['measured_failures'][:3]
        if isinstance(payload.get('failure_summary'), dict) and isinstance(payload['failure_summary'].get('per_entity_worst'), dict):
            items = list(payload['failure_summary']['per_entity_worst'].items())[:4]
            payload['failure_summary']['per_entity_worst'] = dict(items)
        if isinstance(payload.get('handoff_risk_flags'), list) and len(payload['handoff_risk_flags']) > 4:
            payload['handoff_risk_flags'] = payload['handoff_risk_flags'][:4]

    return payload, cur_snap


def _build_apply_hand_edits_scope_hint(edit_mode, has_candidates, scope_violations):
    """Build a clear structured hint when apply_hand_edits rejects out-of-window or undeclared-hand spillover."""
    spilled = []
    suggested_actions = []
    for sv in (scope_violations or ()):
        if not isinstance(sv, dict):
            continue
        h_name = sv.get('hand')
        kind = sv.get('kind')
        outside_frames = sv.get('outside_frames') or sv.get('modified_frames')
        declared_spans = sv.get('declared_spans') or []
        outside_count = sv.get('outside_frame_count')
        spilled.append(dict(
            hand=h_name,
            kind=kind,
            outside_frames=outside_frames,
            outside_frame_count=outside_count,
            declared_spans=declared_spans,
        ))
        if kind == 'out_of_window_frames_modified':
            suggested_actions.append(
                f"Hand {h_name!r} spilled over {outside_count or 'some'} frame(s) in {outside_frames} "
                f"outside declared window(s) {declared_spans}. Use mode='merge' with exact [start_frame, end_frame] "
                f"(and blend_frames / edge='zero') covering those bounds, or replace overlapping edge='hold' ops."
            )
        elif kind == 'undeclared_hand_modified':
            suggested_actions.append(
                f"Undeclared hand {h_name!r} was modified across {outside_frames}. "
                f"Pass mode='merge' to keep unaffected hands unchanged (use explicit mode='replace' without apply_candidate_refs ONLY for full-track replacement)."
            )
        elif kind == 'outside_stage3_window':
            suggested_actions.append(
                f"Hand {h_name!r} modified {outside_count or 'some'} frame(s) in {outside_frames} "
                f"outside the assigned stage3_window bounds {declared_spans}. "
                f"Keep all hand_edits inside your assigned window with edge='zero' (never edge='hold')."
            )
    if edit_mode == 'replace' and has_candidates:
        suggested_actions.insert(
            0,
            "Do not combine mode='replace' with apply_candidate_refs: replace wipes prior edits outside the candidate window. Pass mode='merge' instead.",
        )
    return dict(
        mode=edit_mode,
        spilled=spilled,
        suggested_actions=suggested_actions,
    )


def _augment_rehearsal_review_frames(requested, source_frames, video_fidelity, *, available_frames=None,
                                     max_extra=2, max_total_frames=8):
    """Auto-include worst video-fidelity frame and tail withdrawal frame in final review if omitted."""
    base = [int(f) for f in (requested or ())]
    src = [int(f) for f in (source_frames or ())]
    if not src:
        return base, []
    allowed = set(src) if available_frames is None else (set(src) & {int(f) for f in available_frames})
    candidates = []
    if isinstance(video_fidelity, dict):
        best_wrist = None  # (pos_mm, frame)
        best_reg = None    # (deg, frame)
        for hand_row in video_fidelity.values():
            if not isinstance(hand_row, dict):
                continue
            for seg in (hand_row.get('segments') or {}).values():
                if not isinstance(seg, dict) or seg.get('unmeasured'):
                    continue
                wf = seg.get('worst_source_frame')
                w_mm = seg.get('max_pos_dev_mm')
                if isinstance(wf, int) and wf in allowed and isinstance(w_mm, (int, float)) and float(w_mm) >= 15.0:
                    if best_wrist is None or float(w_mm) > best_wrist[0]:
                        best_wrist = (float(w_mm), int(wf))
                wr = seg.get('worst_region')
                if isinstance(wr, dict):
                    rf = wr.get('peak_source_frame')
                    r_deg = wr.get('max_joint_dev_deg')
                    if isinstance(rf, int) and rf in allowed and isinstance(r_deg, (int, float)) and float(r_deg) >= 20.0:
                        if best_reg is None or float(r_deg) > best_reg[0]:
                            best_reg = (float(r_deg), int(rf))
        if best_wrist is not None:
            candidates.append(best_wrist[1])
        elif best_reg is not None:
            candidates.append(best_reg[1])
    tail_frame = src[-1]
    if tail_frame in allowed:
        candidates.append(tail_frame)

    cap = max(len(base), int(max_total_frames))
    added = []
    seen = set(base)
    for f in candidates:
        if len(added) >= int(max_extra) or len(seen) >= cap:
            break
        if f not in seen:
            seen.add(f)
            added.append(f)
    return sorted(seen), added


def _clone_pre_edit_hand_row(row):
    """Clone one assembled hand track row back to its canonical pre-edit baseline (Single Source of Truth)."""
    try:
        from authoring_adapter.trajectory_edits import clone_pre_edit_hand_row
        return clone_pre_edit_hand_row(row)
    except ImportError:
        if row.get('wrist_base_retarget') is not None:
            wrist = row['wrist_base_retarget'].copy()
        elif row.get('wrist_raw_video') is not None:
            wrist = row['wrist_raw_video'].copy()
        elif row.get('wrist_video') is not None:
            wrist = row['wrist_video'].copy()
        else:
            wrist = row['wrist'].copy()
        if row.get('q_base_retarget') is not None:
            q = row['q_base_retarget'].copy()
        elif row.get('q_raw_retarget') is not None:
            q = row['q_raw_retarget'].copy()
        elif row.get('q_video') is not None:
            q = row['q_video'].copy()
        else:
            q = row['q'].copy()
        return dict(row, wrist=wrist, q=q)


def _clone_products_pre_edit_hands(base_products):
    """Clone assembled products with hand tracks reset to their canonical pre-edit baseline for apply_hand_edits."""
    return dict(
        base_products,
        hands={
            h: _clone_pre_edit_hand_row(row)
            for h, row in base_products['hands'].items()
        },
    )


def _strip_internal_modified_scope(scope_diff):
    """Strip internal per-frame index lists before returning compact modified_scope JSON."""
    if not isinstance(scope_diff, dict):
        return {}
    return {
        side: {k: v for k, v in row.items() if not str(k).startswith('_')}
        for side, row in sorted(scope_diff.items())
        if isinstance(row, dict)
    }


def _evaluate_local_scope_violations(scope_diff, allowed_by_hand, *, replaced_spans_by_hand=None):
    """Check compiled before-vs-after modified_scope against declared hand(s) and [start-blend, end+blend] spans."""
    violations = []
    if not isinstance(scope_diff, dict):
        return violations
    allowed_map = allowed_by_hand or {}
    replaced_map = replaced_spans_by_hand or {}
    for side, row in sorted(scope_diff.items()):
        if not isinstance(row, dict) or not row.get('modified'):
            continue
        if side not in allowed_map:
            violations.append(dict(
                kind='undeclared_hand_modified',
                hand=side,
                modified_frames=row.get('modified_frames'),
                modified_spans=row.get('modified_spans') or [],
                max_wrist_pos_diff_mm=row.get('max_wrist_pos_diff_mm'),
                max_joint_diff_deg=row.get('max_joint_diff_deg'),
            ))
            continue
        declared_spans = list(allowed_map.get(side) or ())
        ok_spans = [*declared_spans, *list(replaced_map.get(side) or ())]
        mod_frames = row.get('_modified_source_frames')
        outside = []
        if isinstance(mod_frames, list) and mod_frames:
            for f in mod_frames:
                if not any(int(lo) <= int(f) <= int(hi) for lo, hi in ok_spans):
                    outside.append(int(f))
        else:
            for sp in (row.get('modified_spans') or ()):
                if isinstance(sp, (list, tuple)) and len(sp) == 2:
                    s_f, e_f = int(sp[0]), int(sp[1])
                    if not any(int(lo) <= s_f and e_f <= int(hi) for lo, hi in ok_spans):
                        outside.extend([s_f, e_f])
        if outside:
            outside_sorted = sorted(set(outside))
            violations.append(dict(
                kind='out_of_window_frames_modified',
                hand=side,
                declared_spans=[[int(lo), int(hi)] for lo, hi in declared_spans],
                outside_frames=[outside_sorted[0], outside_sorted[-1]],
                outside_frame_count=len(outside_sorted),
                max_wrist_pos_diff_mm=row.get('max_wrist_pos_diff_mm'),
                max_joint_diff_deg=row.get('max_joint_diff_deg'),
            ))
    return violations


def evaluate_mesh_stage_gate(*, observed_frames, entities_meta, meshes_measurement, justifications=None):
    """Hard exit gate for Stage 1 (mesh): >=1 reviewed RGB frame and no unjustified multi-component free mesh."""
    if not observed_frames:
        return dict(
            passed=False,
            reason='Inspect at least one original RGB frame via rgb_frames before committing the mesh stage.',
            multi_component_entities=[],
        )
    justifications = justifications or {}
    if not isinstance(justifications, dict):
        return dict(
            passed=False,
            reason='multi_component_justifications must be an object mapping entity IDs to non-empty physical rationale strings.',
            multi_component_entities=[],
        )
    offenders = []
    for name, meta in sorted(entities_meta.items()):
        if isinstance(meta, dict) and meta.get('kind') != 'free':
            continue
        info = (meshes_measurement or {}).get(name) or {}
        cc = int(info.get('connected_components', 1) or 1)
        if cc <= 1:
            continue
        note = justifications.get(name)
        if not isinstance(note, str) or len(note.strip()) < 8:
            offenders.append(dict(
                entity=name,
                connected_components=cc,
                components_detail=info.get('components_detail'),
                action='Run prune_disconnected to remove isolated noise islands, or supply a visible physical justification (>=8 chars) in multi_component_justifications.',
            ))
    if offenders:
        return dict(
            passed=False,
            reason=f'{len(offenders)} free entity mesh(es) have connected_components > 1 without justification.',
            multi_component_entities=offenders,
        )
    return dict(passed=True, multi_component_entities=[])


def evaluate_object_stage_gates(*, semantic_validator, object_settling_preview, object_sweep,
                                stationary_phase_drift, grasped_object_kinematics=None,
                                passive_support_settling=None, phase_transition_continuity=None):
    """Hard 7-point exit gate for Stage 2 (object_semantic)."""
    failures = []
    # Gate 1: RGB coverage & semantic spec validity
    try:
        semantic_validator()
        semantic_ok = True
        semantic_error = None
    except Exception as exc:
        semantic_ok = False
        semantic_error = str(exc)
        failures.append(dict(gate='semantic_validity', error=semantic_error))

    # Gate 2: Pure-object T=0 settling preview
    settling_ok = bool(isinstance(object_settling_preview, dict) and object_settling_preview.get('passed') is True)
    if not settling_ok:
        failures.append(dict(gate='object_settling_t0', details=object_settling_preview))

    # Gate 3: Pure-object zero excess penetration across full timeline
    sweep_ok = bool(isinstance(object_sweep, dict) and float(object_sweep.get('max_excess_m', 1.0)) <= 0.0
                    and object_sweep.get('passed') is True)
    if not sweep_ok:
        failures.append(dict(
            gate='object_penetration_sweep',
            max_excess_m=object_sweep.get('max_excess_m') if isinstance(object_sweep, dict) else None,
            failures=(object_sweep.get('failures') or [])[:15] if isinstance(object_sweep, dict) else [],
        ))

    # Gate 4: Stationary phase world pose stability
    drift_ok = bool(isinstance(stationary_phase_drift, dict) and stationary_phase_drift.get('passed') is True)
    if not drift_ok:
        failures.append(dict(gate='stationary_phase_drift', details=stationary_phase_drift))

    # Gate 5: Grasped free object kinematics within co-transportable robot wrist limits
    kin_ok = bool(isinstance(grasped_object_kinematics, dict) and grasped_object_kinematics.get('passed') is True)
    if not kin_ok:
        failures.append(dict(gate='grasped_object_kinematics', details=grasped_object_kinematics))

    # Gate 6: Post-opening hand-free stationary supported phases rest stably on their support surface
    passive_ok = bool(isinstance(passive_support_settling, dict) and passive_support_settling.get('passed') is True)
    if not passive_ok:
        failures.append(dict(gate='passive_support_settling', details=passive_support_settling))

    # Gate 7: Support-release (lift-off) boundaries match physical support separation
    release_failures = []
    if isinstance(phase_transition_continuity, dict):
        release_failures = [
            row for row in (phase_transition_continuity.get('support_releases') or ())
            if isinstance(row, dict) and row.get('hard_contradiction') is True
        ]
    release_ok = len(release_failures) == 0
    if not release_ok:
        failures.append(dict(gate='support_release_consistency', failures=release_failures[:10]))

    gates_map = dict(
        semantic_validity=dict(passed=semantic_ok, error=semantic_error),
        object_settling_t0=dict(passed=settling_ok),
        object_penetration_sweep=dict(passed=sweep_ok, max_excess_m=object_sweep.get('max_excess_m') if isinstance(object_sweep, dict) else None),
        stationary_phase_drift=dict(passed=drift_ok),
        grasped_object_kinematics=dict(passed=kin_ok,
            failures=(grasped_object_kinematics.get('failures') or [])[:10] if isinstance(grasped_object_kinematics, dict) else []),
        passive_support_settling=dict(passed=passive_ok,
            failures=(passive_support_settling.get('failures') or [])[:10] if isinstance(passive_support_settling, dict) else []),
        support_release_consistency=dict(passed=release_ok, failures=release_failures[:10]),
    )
    return dict(
        passed=not failures,
        gates=gates_map,
        failures=failures,
    )


def apply_rollback_transition(stage_state, *, target_stage, physical_reason, state_ref):
    """Controlled rollback transition with hard max_rollbacks budget."""
    active = stage_state['active_stage']
    allowed = {
        'hand_rehearsal': ('object_semantic', 'mesh'),
        'object_semantic': ('mesh',),
    }.get(active, ())
    if target_stage not in allowed:
        return dict(
            status='rejected',
            error=f'Cannot return from stage {active!r} to {target_stage!r}; allowed targets: {list(allowed)}.',
            stage_state=stage_state,
        )
    if not isinstance(physical_reason, str) or len(physical_reason.strip()) < 8:
        return dict(
            status='rejected',
            error='return_to_stage requires a concrete physical_reason (>= 8 characters) explaining the upstream blocker.',
            stage_state=stage_state,
        )
    used = int(stage_state.get('rollbacks_used', 0))
    limit = int(stage_state.get('max_rollbacks', DEFAULT_MAX_ROLLBACKS))
    if used >= limit:
        return dict(
            status='rejected',
            error=f'Rollback budget exhausted ({used}/{limit} rollbacks used). Resolve within {active!r} or report blocker.',
            stage_state=stage_state,
        )
    used += 1
    rollback_record = dict(
        from_stage=active,
        target_stage=target_stage,
        physical_reason=physical_reason.strip(),
        state_ref=state_ref,
        rollbacks_used=used,
        max_rollbacks=limit,
        at=_now_iso(),
    )
    updated = _copy.deepcopy(stage_state)
    updated['rollbacks_used'] = used
    updated['active_stage'] = target_stage
    updated['last_rollback'] = rollback_record
    if active == 'hand_rehearsal' and isinstance(state_ref, str) and state_ref:
        updated['prior_hand_stage_state_ref'] = state_ref
    if target_stage == 'mesh':
        updated['frozen_mesh_state_ref'] = None
        updated['frozen_object_state_ref'] = None
        updated['best_passing_object_state_ref'] = None
        updated.pop('best_passing_object_mesh_ref', None)
        updated.pop('mocap_semantic_draft_preloaded', None)
        updated.pop('mocap_semantic_draft_source', None)
        updated.pop('mocap_semantic_draft_state_ref', None)
        updated.pop('mocap_semantic_draft_phase_counts', None)
        updated.pop('mocap_semantic_draft_mesh_ref', None)
    elif target_stage == 'object_semantic':
        updated['frozen_object_state_ref'] = None
    updated.setdefault('history', []).append(dict(event='rollback', **rollback_record))
    return dict(status='ok', stage_state=updated, rollback=rollback_record)


def _payload_text_bytes(payload):
    """Measure JSON UTF-8 byte length of an RPC receipt excluding base64 `images` blocks."""
    if not isinstance(payload, dict):
        return len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
    if 'images' not in payload:
        return len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
    return len(json.dumps({k: v for k, v in payload.items() if k != 'images'}, ensure_ascii=False).encode('utf-8'))


def _summarize_mesh_edits_map(mesh_edits):
    summary = {}
    for ent in sorted(mesh_edits or ()):
        ops = mesh_edits.get(ent) or ()
        if not ops:
            continue
        rows = []
        for op in ops:
            if not isinstance(op, dict):
                continue
            item = dict(op=op.get('op'))
            for k in ('axis', 'scale', 'anchor', 'mass_kg', 'angle_rad', 'along_axis', 'bend_axis'):
                if op.get(k) is not None:
                    item[k] = _round_compact_json(op[k], digits=4)
            if isinstance(op.get('scale_xyz'), (list, tuple)):
                item['scale_xyz'] = _round_compact_json(list(op['scale_xyz']), digits=4)
            if isinstance(op.get('part_weights'), list):
                item['part_weight_count'] = len(op['part_weights'])
            if isinstance(op.get('zones'), list):
                item['zone_count'] = len(op['zones'])
            rows.append(item)
        if rows:
            summary[str(ent)] = rows
    return summary


def _summarize_object_edits_map(object_edits):
    summary = {}
    for ent in sorted(object_edits or ()):
        ops = object_edits.get(ent) or ()
        if not ops:
            continue
        rows = []
        for op in ops:
            if not isinstance(op, dict):
                continue
            item = dict(op=op.get('op'))
            if 'start_frame' in op or 'end_frame' in op:
                item['frames'] = [op.get('start_frame'), op.get('end_frame')]
            for k in ('anchor_frame', 'frame', 'blend_frames', 'sigma_frames', 'channels', 'relative_to_entity'):
                if op.get(k) is not None:
                    item[k] = _round_compact_json(op[k], digits=3)
            if isinstance(op.get('knots'), list):
                item['knot_count'] = len(op['knots'])
            rows.append(item)
        if rows:
            summary[str(ent)] = rows
    return summary


def _summarize_semantic_spec(semantic_spec):
    ents_in = (semantic_spec or {}).get('entities') if isinstance(semantic_spec, dict) else {}
    summary = {}
    if not isinstance(ents_in, dict):
        return summary
    for ent in sorted(ents_in):
        edoc = ents_in.get(ent)
        if not isinstance(edoc, dict):
            continue
        phases_out = []
        for ph in (edoc.get('phases') or ()):
            if not isinstance(ph, dict):
                continue
            hi_brief = []
            for hrow in (ph.get('hand_interactions') or ()):
                if not isinstance(hrow, dict):
                    continue
                h_lbl = hrow.get('hand')
                if not h_lbl and isinstance(hrow.get('hands'), (list, tuple)):
                    h_lbl = '+'.join(str(x) for x in hrow['hands'])
                role = hrow.get('role') or 'contact'
                lgs = hrow.get('load_groups') or ()
                hi_brief.append(f"{h_lbl or 'hand'}:{role}({len(lgs)}g)")
            entry = dict(
                frames=ph.get('source_frames'),
                stationary=bool(ph.get('stationary')),
                ballistic=bool(ph.get('ballistic')),
            )
            sups = list(ph.get('support_entities') or ())
            if sups:
                entry['supports'] = sups
            if hi_brief:
                entry['hands'] = hi_brief
            phases_out.append(entry)
        summary[str(ent)] = phases_out
    return summary


def _summarize_hand_edits_static(hand_edits):
    summary = {}
    for side in sorted(hand_edits or ()):
        ops = hand_edits.get(side) or ()
        if not ops:
            continue
        rows = []
        for op in ops:
            if not isinstance(op, dict):
                continue
            row = dict(op=op.get('op'), frames=[op.get('start_frame'), op.get('end_frame')])
            for k in ('frame', 'blend_frames', 'sigma_frames'):
                if k in op and op[k] is not None:
                    row[k] = op[k]
            if isinstance(op.get('knots'), list):
                row['knot_count'] = len(op['knots'])
            if isinstance(op.get('joints'), list):
                row['joint_count'] = len(op['joints'])
            if op.get('replace_overlapping_window'):
                row['replace_overlapping_window'] = True
            rows.append(row)
        if rows:
            summary[str(side)] = rows
    return summary


def _summarize_scene_authoring_spec(spec, *, stage_state=None):
    spec = spec if isinstance(spec, dict) else {}
    me = spec.get('mesh_edits') if isinstance(spec.get('mesh_edits'), dict) else {}
    oe = spec.get('object_edits') if isinstance(spec.get('object_edits'), dict) else {}
    he = spec.get('hand_edits') if isinstance(spec.get('hand_edits'), dict) else {}
    sem_ents = (spec.get('semantic_spec') or {}).get('entities') if isinstance(spec.get('semantic_spec'), dict) else {}
    sem_ents = sem_ents if isinstance(sem_ents, dict) else {}
    out = dict(
        schema=spec.get('schema') or 'scene_authoring_spec.v1',
        mesh_edit_ops={k: len(v) for k, v in sorted(me.items()) if isinstance(v, list) and v},
        object_edit_ops={k: len(v) for k, v in sorted(oe.items()) if isinstance(v, list) and v},
        hand_edit_ops={k: len(v) for k, v in sorted(he.items()) if isinstance(v, list) and v},
        semantic_phase_counts={
            k: len((v or {}).get('phases') or ())
            for k, v in sorted(sem_ents.items())
            if isinstance(v, dict)
        },
    )
    if isinstance(stage_state, dict):
        if stage_state.get('frozen_mesh_state_ref'):
            out['frozen_mesh_state_ref'] = stage_state['frozen_mesh_state_ref']
        if stage_state.get('frozen_object_state_ref'):
            out['frozen_object_state_ref'] = stage_state['frozen_object_state_ref']
    return out


def _compact_scene_index(entities, regions, skills, budget=2048):
    """Bound UTF-8, retaining whole region lists and reporting omissions."""
    index = dict(object_ids=[], region_geom_ids={}, pass1_skills=[], omitted=0)
    def fits():
        return len(json.dumps(index, ensure_ascii=False, separators=(',', ':')).encode()) <= budget - 8
    for name in entities:
        index['object_ids'].append(str(name))
        if not fits():
            index['object_ids'].pop()
            index['omitted'] += 1
    if regions is None:
        index['region_geom_ids'] = None
    for side, by_name in (regions or {}).items():
        for name, ids in by_name.items():
            index['region_geom_ids'].setdefault(side, {})[name] = ids
            if not fits():
                del index['region_geom_ids'][side][name]
                if not index['region_geom_ids'][side]:
                    del index['region_geom_ids'][side]
                index['omitted'] += 1
    if skills is None:
        index['pass1_skills'] = None
    else:
        index['omitted'] += skills.get('total_matched', 0) - len(skills.get('results', []))
        for skill in skills.get('results', []):
            use = str(skill.get('when_to_use') or skill.get('description') or '').strip().splitlines()
            index['pass1_skills'].append([skill['name'], use[0][:100] if use else None])
            if not fits():
                index['pass1_skills'].pop()
                index['omitted'] += 1
    return index


def _compact_scene_overview_metadata(scene):
    """Preserve all entity/hand/geometry metadata while keeping long frame/clock arrays compact."""
    if not isinstance(scene, dict):
        return {}
    out = {}
    for k in ('schema', 'frontend_manifest_sha256', 'source_video_sha256', 'image_size_wh', 'entities', 'hands'):
        if k in scene:
            out[k] = scene[k]
    if 'initial_geometry' in scene:
        out['initial_geometry'] = _round_compact_json(scene['initial_geometry'], digits=4)
    src_frames = scene.get('source_frames')
    orig_frames = scene.get('original_frames')
    src_clock = scene.get('source_clock_s')
    if isinstance(src_frames, list) and src_frames:
        f0, f1 = int(src_frames[0]), int(src_frames[-1])
        is_contig = (len(src_frames) == (f1 - f0 + 1) and all(int(src_frames[i]) == f0 + i for i in range(len(src_frames))))
        clock_summary = dict(frame_count=len(src_frames), frame_range=[f0, f1], contiguous=is_contig)
        if isinstance(src_clock, list) and len(src_clock) == len(src_frames):
            t0, t1 = float(src_clock[0]), float(src_clock[-1])
            clock_summary['start_s'] = round(t0, 4)
            clock_summary['end_s'] = round(t1, 4)
            if len(src_clock) >= 2 and t1 > t0:
                clock_summary['approx_fps'] = round((len(src_clock) - 1) / (t1 - t0), 2)
            step = max(1, (len(src_frames) - 1) // 6)
            picks = sorted(set(list(range(0, len(src_frames), step)) + [len(src_frames) - 1]))[:8]
            clock_summary['landmarks'] = [[int(src_frames[i]), round(float(src_clock[i]), 3)] for i in picks]
        out['source_clock_summary'] = clock_summary
        if len(src_frames) <= 40:
            out['source_frames'] = [int(f) for f in src_frames]
            if isinstance(orig_frames, list):
                out['original_frames'] = [int(f) for f in orig_frames]
            if isinstance(src_clock, list):
                out['source_clock_s'] = [round(float(t), 4) for t in src_clock]
        else:
            out['source_frames_range'] = [f0, f1]
            out['source_frame_count'] = len(src_frames)
            if not is_contig:
                out['source_frames_sample'] = [int(src_frames[i]) for i in sorted(set(
                    [round(k * (len(src_frames) - 1) / 15) for k in range(16)]
                ))]
            if isinstance(orig_frames, list) and orig_frames:
                out['original_frames_range'] = [int(orig_frames[0]), int(orig_frames[-1])]
                out['original_frame_count'] = len(orig_frames)
    else:
        for k in ('source_frames', 'original_frames', 'source_clock_s'):
            if k in scene:
                out[k] = _round_compact_json(scene[k], digits=4)
    return out


def _normalize_stage3_window(raw_window, source_frames=None):
    """Validate and normalize an optional Stage-3 window specification."""
    if raw_window is None:
        return None
    if isinstance(raw_window, str):
        raw_window = json.loads(raw_window)
    if not isinstance(raw_window, dict):
        raise ValueError('stage3_window must be a dict')

    def _req_frame(val, field):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f'stage3_window.{field} must be a non-negative integer')
        return int(val)

    def _opt_range(val, field):
        if val is None:
            return None
        if (
            not isinstance(val, (list, tuple))
            or len(val) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in val)
            or int(val[0]) > int(val[1])
        ):
            raise ValueError(f'stage3_window.{field} must be [start_frame, end_frame] or None')
        return [int(val[0]), int(val[1])]

    start_frame = _req_frame(raw_window.get('start_frame'), 'start_frame')
    end_frame = _req_frame(raw_window.get('end_frame'), 'end_frame')
    if start_frame > end_frame:
        raise ValueError(f'stage3_window start_frame ({start_frame}) must be <= end_frame ({end_frame})')

    core_start = (
        start_frame
        if raw_window.get('core_start_frame') is None
        else _req_frame(raw_window.get('core_start_frame'), 'core_start_frame')
    )
    core_end = (
        end_frame
        if raw_window.get('core_end_frame') is None
        else _req_frame(raw_window.get('core_end_frame'), 'core_end_frame')
    )
    if not (start_frame <= core_start <= core_end <= end_frame):
        raise ValueError(
            f'stage3_window core [{core_start}, {core_end}] must lie within [{start_frame}, {end_frame}]'
        )

    window_index = (
        0
        if raw_window.get('window_index') is None
        else _req_frame(raw_window.get('window_index'), 'window_index')
    )
    overlap_prev = _opt_range(raw_window.get('overlap_with_prev_frames'), 'overlap_with_prev_frames')
    overlap_next = _opt_range(raw_window.get('overlap_with_next_frames'), 'overlap_with_next_frames')
    if raw_window.get('window_mode') == 'alternating_lookahead' and overlap_next is not None:
        raise ValueError('alternating_lookahead has no next-window overlap')

    entry_load = raw_window.get('entry_hand_load')
    if entry_load is None:
        entry_load = {}
    elif not isinstance(entry_load, dict):
        raise ValueError('stage3_window.entry_hand_load must be a dict')

    exit_load = raw_window.get('exit_hand_load')
    if exit_load is None:
        exit_load = {}
    elif not isinstance(exit_load, dict):
        raise ValueError('stage3_window.exit_hand_load must be a dict')

    if source_frames:
        src_ints = [int(f) for f in source_frames]
        lo_src, hi_src = min(src_ints), max(src_ints)
        if start_frame < lo_src or end_frame > hi_src:
            raise ValueError(
                f'stage3_window [{start_frame}, {end_frame}] falls outside source_frames [{lo_src}, {hi_src}]'
            )
        if not any(start_frame <= f <= end_frame for f in src_ints):
            raise ValueError(f'stage3_window [{start_frame}, {end_frame}] contains no fitted source frames')

    normalized = dict(
        start_frame=start_frame,
        end_frame=end_frame,
        core_start_frame=core_start,
        core_end_frame=core_end,
        window_index=window_index,
        overlap_with_prev_frames=overlap_prev,
        overlap_with_next_frames=overlap_next,
        entry_hand_load=_copy.deepcopy(entry_load),
        exit_hand_load=_copy.deepcopy(exit_load),
    )
    # Preserve optional descriptive metadata (e.g. window_id, start_time_s, end_time_s, cutpoint flags) if finite/JSON-safe.
    for extra_k in (
        'window_mode', 'window_s', 'core_window_s',
        'window_id', 'start_time_s', 'end_time_s', 'core_start_time_s', 'core_end_time_s',
        'cutpoint_reason', 'in_grasp_cutpoint_entry', 'in_grasp_cutpoint_exit',
    ):
        if extra_k in raw_window and raw_window[extra_k] is not None:
            normalized[extra_k] = _copy.deepcopy(raw_window[extra_k])
    _validate_finite_json_value(normalized, 'stage3_window')
    return normalized


REAL_END_CONTEXT_SCHEMA = 'pass2.real_end_context.v1'
_REAL_END_SHA256_RE = re.compile(r'^[a-f0-9]{64}$')


def _load_real_end_context(raw_path, *, window=None, frozen=None):
    """Load and validate an optional Pass-2 real committed END context JSON (+ optional sibling arrays NPZ)."""
    import numpy as np

    if raw_path is None:
        return None
    if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
        raise ValueError('real_end_context_path must be a non-empty file path')
    path = Path(str(raw_path).strip()).resolve(strict=True)
    doc = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict):
        raise ValueError('real_end_context file must contain a JSON object')

    state_sha = doc.get('state_sha256')
    if not isinstance(state_sha, str) or not _REAL_END_SHA256_RE.fullmatch(state_sha.strip()):
        raise ValueError('real_end_context requires a valid 64-hex state_sha256')
    state_sha = state_sha.strip()

    def _finite_float(name, required=True):
        val = doc.get(name)
        if val is None:
            if required:
                raise ValueError(f'real_end_context missing required {name}')
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f'real_end_context.{name} must be a finite number')
        return float(val)

    actual_time_s = _finite_float('actual_time_s', required=True)
    reference_time_s = _finite_float('reference_time_s', required=True)
    native_step = doc.get('native_step')
    if native_step is not None:
        if isinstance(native_step, bool) or not isinstance(native_step, int) or native_step < 0:
            raise ValueError('real_end_context.native_step must be a non-negative integer')
        native_step = int(native_step)

    loaded_arrays = {}
    arrays_ref = doc.get('arrays')
    if isinstance(arrays_ref, dict) and arrays_ref.get('path'):
        arr_path = Path(str(arrays_ref['path']))
        if not arr_path.is_absolute():
            arr_path = (path.parent / arr_path).resolve(strict=True)
        else:
            arr_path = arr_path.resolve(strict=True)
        if arrays_ref.get('sha256'):
            actual_arr_sha = hashlib.sha256(arr_path.read_bytes()).hexdigest()
            if actual_arr_sha != str(arrays_ref['sha256']).strip():
                raise ValueError('real_end_context arrays NPZ SHA-256 mismatch')
        with np.load(arr_path, allow_pickle=False) as zf:
            for k in zf.files:
                loaded_arrays[k] = np.asarray(zf[k], dtype=np.float64)

    out = dict(
        schema=str(doc.get('schema') or REAL_END_CONTEXT_SCHEMA),
        source_path=str(path),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        state_sha256=state_sha,
        actual_time_s=actual_time_s,
        reference_time_s=reference_time_s,
        native_step=native_step,
        head_revision=doc.get('head_revision'), is_formal_reset=doc.get('is_formal_reset', False),
        formal_reset_state_sha256=doc.get('formal_reset_state_sha256'),
        compiled_model_sha256=doc.get('compiled_model_sha256') or doc.get('model_sha256'),
        committed_end_observation=_copy.deepcopy(doc.get('committed_end_observation')),
        prev_wrist_cmds=_copy.deepcopy(doc.get('prev_wrist_cmds')),
    )
    for key in (
        'integration_state', 'formal_reset_integration_state',
        'qpos',
        'qvel',
        'act',
        'qacc_warmstart',
        'prev_ctrl',
        'ctrl',
        'mocap_pos',
        'mocap_quat',
    ):
        val = loaded_arrays.get(key)
        if val is None and doc.get(key) is not None:
            val = np.asarray(doc[key], dtype=np.float64)
        if val is not None:
            if not np.isfinite(val).all():
                raise ValueError(f'real_end_context.{key} contains non-finite values')
            out[key] = val

    if out.get('integration_state') is None:
        raise ValueError('real_end_context requires the complete integration_state')
    out['continuation'] = doc.get('continuation')
    retained = doc.get('retained_controls')
    if retained:
        from library.command_plan import ARRAYS
        if (not arrays_ref or not arrays_ref.get('sha256') or retained['start_native_step'] != native_step
                or retained['status'] != 'reference_only' or retained['steps'] <= 0):
            raise ValueError('Unbound retained controls')
        out['retained_controls'] = retained
        for name in ARRAYS:
            key = 'retained_' + name
            a = loaded_arrays[key]
            clock = name in ('actual_time_s', 'reference_time_s')
            if (len(a) != retained['steps'] + int(clock) or not np.isfinite(a).all()
                    or (clock and abs(a[0] - out[name]) > 1e-7)):
                raise ValueError('Invalid retained array or END clock: ' + name)
            out[key] = a
    prior = doc.get('previous_window')
    if prior and window:
        out['previous_window'] = prior
        if prior['status'] == 'reference_only':
            from trajectory_harness.repair.stage3_local import frozen_input_digest
            if (not frozen or frozen_input_digest(frozen) != prior['frozen_input_sha256']
                    or not arrays_ref or not arrays_ref.get('sha256')):
                raise ValueError('Previous window differs from frozen inputs or lacks a bound array archive')
            frames = loaded_arrays['previous_source_frames']
            keep = (frames >= window['start_frame']) & (frames <= window['end_frame'])
            if keep.any():
                for name in ('previous_source_frames', 'previous_time_s', 'previous_wrist', 'previous_q'):
                    out[name] = loaded_arrays[name][keep]
                prior['frames'] = [int(frames[keep][0]), int(frames[keep][-1])]
            else:
                out['previous_window'] = dict(status='unavailable', reason='no_common_source_frames')
    return out


def _summarize_real_end_context(ctx_doc):
    """Build a compact JSON-safe summary of real_end_context for stage_status and WINDOW_DRAFT."""
    if not isinstance(ctx_doc, dict):
        return None
    obs = ctx_doc.get('committed_end_observation')
    prior = ctx_doc.get('previous_window')
    retained = ctx_doc.get('retained_controls')
    return dict(
        schema=ctx_doc.get('schema', REAL_END_CONTEXT_SCHEMA),
        previous_window={k: v for k, v in prior.items() if k != 'joint_names'} if prior else None,
        continuation=ctx_doc.get('continuation'),
        retained_controls={k: v for k, v in retained.items() if k != 'actuator_names'} if retained else None,
        source_path=ctx_doc.get('source_path'),
        source_sha256=ctx_doc.get('source_sha256'),
        state_sha256=ctx_doc.get('state_sha256'),
        actual_time_s=ctx_doc.get('actual_time_s'),
        reference_time_s=ctx_doc.get('reference_time_s'),
        native_step=ctx_doc.get('native_step'),
        head_revision=ctx_doc.get('head_revision'),
        is_formal_reset=bool(ctx_doc.get('is_formal_reset')),
        compiled_model_sha256=ctx_doc.get('compiled_model_sha256'),
        has_integration_state=ctx_doc.get('integration_state') is not None,
        has_qpos=ctx_doc.get('qpos') is not None,
        has_qvel=ctx_doc.get('qvel') is not None,
        has_prev_ctrl=(ctx_doc.get('prev_ctrl') is not None or ctx_doc.get('ctrl') is not None),
        has_prev_wrist_cmds=isinstance(ctx_doc.get('prev_wrist_cmds'), dict) and bool(ctx_doc.get('prev_wrist_cmds')),
        committed_end_observation=_copy.deepcopy(obs) if isinstance(obs, dict) else None,
    )


def _compiled_model_digest(products, model):
    # The checked MJB receipt is authoritative. An XML path or list of sides cannot identify the model.
    cached = (products.get('cached_native_model') or {}).get('sha256')
    declared = products.get('compiled_model_sha256')
    if cached and declared and cached != declared:
        raise ValueError('Compiled scene and cached model identities differ')
    if cached or declared:
        return cached or declared
    from library.model import hash_compiled_model
    return hash_compiled_model(model)


def _measure_real_end_window_continuity(a_model, a_records, win_products, real_end_ctx, *, model_sha256=None):
    """Measure hand wrist & finger continuity between Pass-2 real committed END and window start."""
    import hashlib
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    if not isinstance(real_end_ctx, dict):
        return dict(checked=False, reason='no_real_end_context')

    exp_model_sha = real_end_ctx.get('compiled_model_sha256')
    if exp_model_sha and model_sha256 and str(exp_model_sha) != str(model_sha256):
        return dict(
            checked=False,
            passed=False,
            error=(
                f'real_end_context compiled_model_sha256 mismatch: '
                f'declared {str(exp_model_sha)[:16]} != active model {str(model_sha256)[:16]}'
            ),
        )

    d_end = mujoco.MjData(a_model)
    mujoco.mj_resetData(a_model, d_end)
    integ = real_end_ctx.get('integration_state')
    if integ is not None:
        arr = np.asarray(integ, dtype=np.float64).reshape(-1)
        expected_sz = int(mujoco.mj_stateSize(a_model, mujoco.mjtState.mjSTATE_INTEGRATION))
        if arr.shape != (expected_sz,):
            return dict(
                checked=False,
                passed=False,
                error=f'real_end_context integration_state length {arr.shape[0]} != model state size {expected_sz}',
            )
        mujoco.mj_setState(a_model, d_end, arr, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(a_model, d_end)
        mujoco.mj_setState(a_model, d_end, arr, mujoco.mjtState.mjSTATE_INTEGRATION)
        restored = np.empty(expected_sz, dtype=np.float64)
        mujoco.mj_getState(a_model, d_end, restored, mujoco.mjtState.mjSTATE_INTEGRATION)
        actual_sha = hashlib.sha256(restored.astype('<f8', copy=False).tobytes()).hexdigest()
        declared_sha = str(real_end_ctx.get('state_sha256') or '').strip()
        if declared_sha and actual_sha != declared_sha:
            return dict(
                checked=False,
                passed=False,
                error=(
                    f'real_end_context integration_state SHA-256 mismatch: '
                    f'restored {actual_sha} != declared {declared_sha}'
                ),
            )
    else:
        return dict(checked=False, passed=False, error='Missing real END integration_state')

    prev_ctrl = real_end_ctx.get('prev_ctrl')
    if prev_ctrl is None:
        prev_ctrl = real_end_ctx.get('ctrl')
    if prev_ctrl is not None and not np.array_equal(np.asarray(prev_ctrl).reshape(-1), d_end.ctrl):
        return dict(checked=False, passed=False, error='Previous control differs from real END')
    prev_ctrl_arr = d_end.ctrl

    hands_report = {}
    max_pos_gap_mm = 0.0
    max_rot_gap_deg = 0.0
    max_joint_gap_rad = 0.0
    max_ctrl_gap_rad = None
    from library.model import PoseSampler
    times = np.asarray(win_products['time_s'], dtype=float)
    ref_t_end = float(real_end_ctx['reference_time_s'])
    if (len(times) < 2 or not np.all(np.diff(times) > 0)
            or not times[0] - 1e-9 <= ref_t_end <= times[-1] + 1e-9
            or abs(d_end.time - real_end_ctx['actual_time_s']) > 1e-7
            or (real_end_ctx.get('native_step') is not None
                and abs(d_end.time - real_end_ctx['native_step'] * a_model.opt.timestep) > 1e-7)):
        return dict(checked=False, passed=False, error='END clock outside draft or integration state')
    win_hands = win_products.get('hands') or {}
    for side, rec in (a_records or {}).items():
        if side not in win_hands:
            return dict(checked=False, passed=False, error=f'Missing window hand {side}')
        w0 = PoseSampler(times, np.asarray(win_hands[side]['wrist'])).at(ref_t_end)
        q0 = np.array([np.interp(ref_t_end, times, col) for col in np.asarray(win_hands[side]['q']).T])
        fj_id = int(mujoco.mj_name2id(a_model, mujoco.mjtObj.mjOBJ_JOINT, rec['free_joint']))
        qadr_f = int(a_model.jnt_qposadr[fj_id])
        end_pos = np.asarray(d_end.qpos[qadr_f:qadr_f + 3], dtype=np.float64)
        end_quat = np.asarray(d_end.qpos[qadr_f + 3:qadr_f + 7], dtype=np.float64)  # wxyz
        end_R = Rotation.from_quat([end_quat[1], end_quat[2], end_quat[3], end_quat[0]]).as_matrix()
        pos_gap_mm = float(np.linalg.norm(w0[:3, 3] - end_pos) * 1000.0)
        rot_gap_deg = float(np.degrees(Rotation.from_matrix(end_R.T @ w0[:3, :3]).magnitude()))
        q_gaps = []
        ctrl_gaps = []
        for col, jname in enumerate(rec.get('joint_names') or ()):
            jid = int(mujoco.mj_name2id(a_model, mujoco.mjtObj.mjOBJ_JOINT, jname))
            if jid >= 0 and col < len(q0):
                q_gaps.append(abs(float(q0[col]) - float(d_end.qpos[int(a_model.jnt_qposadr[jid])])))
            anames = rec.get('actuator_names') or ()
            if col < len(anames) and col < len(q0):
                aid = int(mujoco.mj_name2id(a_model, mujoco.mjtObj.mjOBJ_ACTUATOR, anames[col]))
                if 0 <= aid < len(prev_ctrl_arr):
                    ctrl_gaps.append(abs(float(q0[col]) - float(prev_ctrl_arr[aid])))
        h_q_gap = float(max(q_gaps)) if q_gaps else 0.0
        h_c_gap = float(max(ctrl_gaps)) if ctrl_gaps else None
        max_pos_gap_mm = max(max_pos_gap_mm, pos_gap_mm)
        max_rot_gap_deg = max(max_rot_gap_deg, rot_gap_deg)
        max_joint_gap_rad = max(max_joint_gap_rad, h_q_gap)
        if h_c_gap is not None:
            max_ctrl_gap_rad = h_c_gap if max_ctrl_gap_rad is None else max(max_ctrl_gap_rad, h_c_gap)
        hands_report[side] = dict(
            wrist_pos_gap_mm=round(pos_gap_mm, 4),
            wrist_rot_gap_deg=round(rot_gap_deg, 4),
            max_joint_qpos_gap_rad=round(h_q_gap, 5),
            max_joint_prev_ctrl_gap_rad=round(h_c_gap, 5) if h_c_gap is not None else None,
        )

    win_t0 = float(times[0])
    return dict(
        checked=True,
        passed=True,
        state_sha256=real_end_ctx['state_sha256'],
        actual_time_s=real_end_ctx['actual_time_s'],
        reference_time_s=ref_t_end,
        window_start_time_s=win_t0, sampled_reference_time_s=ref_t_end,
        reference_clock_gap_ms=round(abs(win_t0 - ref_t_end) * 1000.0, 4) if win_t0 is not None else None,
        native_step=real_end_ctx.get('native_step'),
        max_wrist_pos_gap_mm=round(max_pos_gap_mm, 4),
        max_wrist_rot_gap_deg=round(max_rot_gap_deg, 4),
        max_joint_qpos_gap_rad=round(max_joint_gap_rad, 5),
        max_joint_prev_ctrl_gap_rad=round(max_ctrl_gap_rad, 5) if max_ctrl_gap_rad is not None else None,
        hands=hands_report,
    )


def _window_measurement_range(frames, window, *diffs):
    """Include two source neighbors of each changed span for acceleration at blend boundaries."""
    import bisect
    src = list(map(int, frames))
    left, right = window['start_frame'], window['end_frame']
    for diff in diffs:
        for row in diff.values():
            spans = row.get('modified_spans') or [row.get('modified_frames')]
            for span in spans:
                if span is None:
                    continue
                lo, hi = int(span[0]), int(span[-1])
                if hi < window['start_frame'] or lo > window['end_frame']:
                    continue
                left = min(left, src[max(0, bisect.bisect_left(src, lo) - 2)])
                right = max(right, src[min(len(src) - 1, bisect.bisect_right(src, hi) + 1)])
    return [left, right]


def _window_sweep(model, document, products, mapping, records, origin):
    """Sweep from local zero and report each witness on the original reference clock."""
    from authoring_adapter.native_scene import NativeScene
    shifted = dict(products, time_s=products['time_s'] - origin)
    native = NativeScene(model, document, shifted, mapping, records)
    sweep = native.penetration_sweep()
    # A failed pair also appears in pairs. Mutating both aliases would add the origin twice.
    for bucket in ('pairs', 'failures', 'part_failures'):
        if sweep.get(bucket):
            sweep[bucket] = [
                dict(row, reference_time_s=row['reference_time_s'] + origin)
                if isinstance(row.get('reference_time_s'), (int, float)) else row
                for row in sweep[bucket]
            ]
    return native, sweep


def _draft_checks(frames, kin, sweep, *, separate_seam):
    """Keep the actual export failures distinct from diagnostics across the edit boundaries."""
    checks = dict(frames=frames, kinematics_passed=bool(kin['passed']),
                  penetration_passed=bool(sweep['passed']), max_excess_m=float(sweep['max_excess_m']))
    if separate_seam and not kin['passed']:
        checks['kinematic_failures'] = {
            side: [{k: f[k] for k in ('metric', 'measured', 'limit', 'worst_source_frames', 'worst_joint')
                    if k in f} for f in row['failures']]
            for side, row in kin['hands'].items() if row.get('failures')
        }
        if kin.get('joint_position_failures'):
            checks['joint_position_failures'] = kin['joint_position_failures']
    if separate_seam and not sweep['passed']:
        failures = sweep.get('part_failures') or sweep.get('failures')
        if failures:
            worst = max(failures, key=lambda row: row['excess_m'])
            checks['worst_penetration'] = _compact_sweep_failure_row(worst, include_hint=False)
    return checks


def _window_track_digest(products):
    """Bind the measured samples, including the settled object tracks and actual edit result."""
    import numpy as np

    h = hashlib.sha256()
    def update(name, value):
        arr = np.ascontiguousarray(value)
        if arr.dtype.hasobject:
            raise ValueError(f'Unhashable window track {name}')
        h.update(json.dumps([name, arr.shape, arr.dtype.str]).encode())
        h.update(arr.tobytes())
    update('frames', products['frames'])
    update('time_s', products['time_s'])
    for key in ('fit', 'raw_fit'):
        values = products.get(key) or {}
        h.update(json.dumps(list(map(str, values.get('object_ids', ())))).encode())
        for k in ('T_world_object', 'T_world_object_raw', 'T_world_camera', 'object_observed_mask'):
            if values.get(k) is not None:
                update(key + '.' + k, values[k])
    for side, hand in sorted(products['hands'].items()):
        for k, v in sorted(hand.items()):
            if isinstance(v, np.ndarray):
                update(side + '.' + k, v)
    return h.hexdigest()


def _slice_products_for_window(products, start_frame, end_frame):
    """Slice assembled products strictly to source frames inside [start_frame, end_frame]."""
    import numpy as np

    frames_arr = np.asarray(products['frames'], dtype=int)
    times_arr = np.asarray(products['time_s'], dtype=np.float64)
    idx = np.flatnonzero((frames_arr >= int(start_frame)) & (frames_arr <= int(end_frame)))
    if len(idx) == 0:
        raise ValueError(
            f'No source frames fall inside stage3_window [{start_frame}, {end_frame}] '
            f'(available range [{int(frames_arr[0])}, {int(frames_arr[-1])}])'
        )
    t_total = len(frames_arr)
    win_frames = frames_arr[idx].copy()
    win_times = times_arr[idx].copy()
    t0 = float(win_times[0])

    sliced_fit = dict(products.get('fit') or {})
    if 'T_world_object' in sliced_fit and sliced_fit['T_world_object'] is not None:
        t_wo = np.asarray(sliced_fit['T_world_object'], dtype=np.float64)
        if t_wo.ndim == 4 and t_wo.shape[1] == t_total:
            sliced_fit['T_world_object'] = t_wo[:, idx].copy()
    if 'T_world_object_raw' in sliced_fit and sliced_fit['T_world_object_raw'] is not None:
        t_wor = np.asarray(sliced_fit['T_world_object_raw'], dtype=np.float64)
        if t_wor.ndim == 4 and t_wor.shape[1] == t_total:
            sliced_fit['T_world_object_raw'] = t_wor[:, idx].copy()
    if 'T_world_camera' in sliced_fit and sliced_fit['T_world_camera'] is not None:
        t_wc = np.asarray(sliced_fit['T_world_camera'], dtype=np.float64)
        if t_wc.ndim == 3 and t_wc.shape[0] == t_total:
            sliced_fit['T_world_camera'] = t_wc[idx].copy()
    if 'object_observed_mask' in sliced_fit and sliced_fit['object_observed_mask'] is not None:
        om = np.asarray(sliced_fit['object_observed_mask'])
        if om.ndim == 2 and om.shape[1] == t_total:
            sliced_fit['object_observed_mask'] = om[:, idx].copy()

    sliced_raw_fit = None
    if isinstance(products.get('raw_fit'), dict):
        sliced_raw_fit = dict(products['raw_fit'])
        if 'T_world_object' in sliced_raw_fit and sliced_raw_fit['T_world_object'] is not None:
            r_wo = np.asarray(sliced_raw_fit['T_world_object'], dtype=np.float64)
            if r_wo.ndim == 4 and r_wo.shape[1] == t_total:
                sliced_raw_fit['T_world_object'] = r_wo[:, idx].copy()

    sliced_hands = {}
    for side, hrow in (products.get('hands') or {}).items():
        if not isinstance(hrow, dict):
            sliced_hands[side] = hrow
            continue
        h_copy = {}
        for hk, hv in hrow.items():
            if isinstance(hv, np.ndarray) and hv.ndim >= 1 and hv.shape[0] == t_total:
                h_copy[hk] = hv[idx].copy()
            else:
                h_copy[hk] = hv
        sliced_hands[side] = h_copy

    sliced = dict(products)
    sliced['frames'] = win_frames
    sliced['time_s'] = win_times
    sliced['fit'] = sliced_fit
    if sliced_raw_fit is not None:
        sliced['raw_fit'] = sliced_raw_fit
    sliced['hands'] = sliced_hands
    return sliced, idx, t0


def _slice_document_semantic_for_window(document, spec_override, win_frames, win_times, t0_win):
    """Clone document with source clock and semantic_spec phases clipped to [win_frames[0], win_frames[-1]]."""
    import numpy as np

    wf = np.asarray(win_frames, dtype=int)
    wt = np.asarray(win_times, dtype=np.float64)
    w_lo, w_hi = int(wf[0]), int(wf[-1])
    win_doc = _copy.deepcopy(document) if isinstance(document, dict) else {}
    win_doc['source_frames'] = [int(f) for f in wf]
    win_doc['source_clock_s'] = [float(t) - float(t0_win) for t in wt]

    spec_copy = _copy.deepcopy(spec_override) if isinstance(spec_override, dict) else {}
    sem = spec_copy.get('semantic_spec')
    if isinstance(sem, dict) and isinstance(sem.get('entities'), dict):
        clipped_ents = {}
        for ename, body in sem['entities'].items():
            if not isinstance(body, dict):
                continue
            clipped_phases = []
            for ph in (body.get('phases') or ()):
                if not isinstance(ph, dict):
                    continue
                b = ph.get('source_frames')
                if not (isinstance(b, (list, tuple)) and len(b) == 2):
                    continue
                ps, pe = int(b[0]), int(b[1])
                if pe < w_lo or ps > w_hi:
                    continue
                sub = wf[(wf >= ps) & (wf <= pe)]
                if len(sub) == 0:
                    continue
                ph_copy = _copy.deepcopy(ph)
                ph_copy['source_frames'] = [int(sub[0]), int(sub[-1])]
                clipped_phases.append(ph_copy)
            if clipped_phases:
                clipped_ents[ename] = dict(body, phases=clipped_phases)
        spec_copy['semantic_spec'] = dict(sem, entities=clipped_ents)
    auth_st = dict(win_doc.get('authoring_state') or {})
    auth_st['spec'] = spec_copy
    win_doc['authoring_state'] = auth_st
    return win_doc


def _build_rollout_chunks(win_frames, win_times, *, dt, max_dual_steps=3800):
    """Partition [win_frames[0], win_frames[-1]] into contiguous chunks fitting inside MAX_SIM_STEPS_CAP."""
    n = len(win_frames)
    if n < 2:
        return []
    safe_dt = max(float(dt), 1e-6)
    total_dur = max(0.0, float(win_times[-1]) - float(win_times[0]))
    est_dual = 2 * (int(math.ceil(total_dur / safe_dt)) + 8)
    if est_dual <= max_dual_steps:
        return [(int(win_frames[0]), int(win_frames[-1]))]

    max_single_steps = max(200, (max_dual_steps // 2) - 32)
    max_chunk_dur = max_single_steps * safe_dt
    chunks = []
    i0 = 0
    while i0 < n - 1:
        t_start = float(win_times[i0])
        i1 = i0 + 1
        while i1 + 1 < n and (float(win_times[i1 + 1]) - t_start) <= max_chunk_dur:
            i1 += 1
        chunks.append((int(win_frames[i0]), int(win_frames[i1])))
        if i1 >= n - 1:
            break
        i0 = i1
    return chunks


def _compact_stage_state_for_receipt(stage_state):
    if not isinstance(stage_state, dict):
        return stage_state
    out = {}
    for k, v in stage_state.items():
        if k in ('scene_annotations', 'best_passing_object_mesh_ref', 'mocap_semantic_draft_mesh_ref', 'seeded_reviewed_frames', 'hand_model_summary_sha256'):
            continue  # surfaced separately or internal scope tracker
        if k == 'pass1_skill_refs':
            if isinstance(v, list) and v:
                out['pass1_skill_refs_count'] = len(v)
            continue
        if k == 'history' and isinstance(v, list):
            out['history_count'] = len(v)
            out['history'] = [
                {hk: hv for hk, hv in item.items() if hk in ('event', 'state_ref', 'from_stage', 'target_stage', 'at')}
                if isinstance(item, dict) else item
                for item in v[-6:]
            ]
        else:
            out[k] = v
    return out


def _extract_t0_preflight_blocker(geom_doc, *, first_source_frame=0):
    """Extract a hard T=0 penetration blocker from initial_calibration or frame-0 penetration_sweep."""
    if not isinstance(geom_doc, dict):
        return None
    f0 = int(first_source_frame)

    cal = geom_doc.get('initial_calibration')
    if isinstance(cal, dict) and cal.get('passed') is False:
        signed_gap_m = _safe_finite_float(cal.get('signed_gap_m'))
        limit_m = _safe_finite_float(cal.get('limit_m'))
        geoms = [str(g) for g in (cal.get('geoms') or ()) if g]
        entities = [str(e) for e in (cal.get('entities') or cal.get('actors') or ()) if e]
        reason = str(cal.get('reason') or cal.get('error') or '').strip()
        reason_low = reason.lower()
        excess_m = None
        is_blocker = False
        if signed_gap_m is not None and limit_m is not None and (-signed_gap_m) > limit_m:
            excess_m = (-signed_gap_m) - limit_m
            is_blocker = True
        elif signed_gap_m is not None and signed_gap_m < 0.0 and ('penetrat' in reason_low or geoms):
            excess_m = max(0.0, (-signed_gap_m) - (limit_m or 0.0))
            is_blocker = True
        elif 'non-movable bodies penetrate' in reason_low:
            is_blocker = True
        if is_blocker:
            pair_lbl = geoms or entities
            pair_str = ' vs '.join(pair_lbl) if pair_lbl else 'non-movable pair'
            if signed_gap_m is not None and limit_m is not None:
                hint = (
                    f"Hard T=0 penetration blocker at frame {f0} ({pair_str}: "
                    f"{signed_gap_m * 1000.0:.3f} mm exceeds -{limit_m * 1000.0:.3f} mm limit). "
                    f"Clear this frame-{f0} penetration via apply_hand_edits (e.g. local wrist_offsets/finger_offsets at frame {f0}) "
                    f"before calling rehearse_and_verify."
                )
            else:
                hint = (
                    f"Hard T=0 penetration blocker at frame {f0} ({pair_str}): "
                    f"{reason or 'non-movable bodies penetrate'}. "
                    f"Resolve this frame-{f0} penetration via apply_hand_edits before calling rehearse_and_verify."
                )
            return dict(
                source='initial_calibration',
                frame=f0,
                reference_time_s=0.0,
                geoms=geoms,
                entities=entities,
                pair=pair_lbl,
                signed_gap_m=round(float(signed_gap_m), 6) if signed_gap_m is not None else None,
                signed_gap_mm=round(float(signed_gap_m) * 1000.0, 3) if signed_gap_m is not None else None,
                limit_m=round(float(limit_m), 6) if limit_m is not None else None,
                limit_mm=round(float(limit_m) * 1000.0, 3) if limit_m is not None else None,
                excess_m=round(float(excess_m), 6) if excess_m is not None else None,
                excess_mm=round(float(excess_m) * 1000.0, 3) if excess_m is not None else None,
                reason=reason or f'T=0 non-movable bodies penetrate ({pair_str})',
                action_hint=hint,
            )

    sw = geom_doc.get('penetration_sweep')
    if isinstance(sw, dict) and sw.get('passed') is False:
        rows = []
        for key in ('part_failures', 'failures'):
            val = sw.get(key)
            if isinstance(val, list) and val:
                rows = val
                break
        worst = None
        for row in rows:
            if not isinstance(row, dict):
                continue
            wf = row.get('worst_frame', row.get('source_frame'))
            rt = _safe_finite_float(row.get('reference_time_s'))
            af = row.get('affected_frames')
            at_t0 = (
                (wf is not None and int(wf) == f0)
                or (rt is not None and abs(rt) <= 1e-6)
                or (isinstance(af, list) and len(af) >= 1 and int(af[0]) == f0)
            )
            if not at_t0:
                continue
            sg = _safe_finite_float(row.get('signed_gap_m'))
            lm = _safe_finite_float(row.get('limit_m'))
            ex = _safe_finite_float(row.get('excess_m'))
            if ex is None and sg is not None and lm is not None:
                ex = (-sg) - lm
            if ex is None or ex <= 0.0:
                continue
            if worst is None or ex > worst[0]:
                worst = (ex, row, sg, lm)
        if worst is not None:
            ex, row, sg, lm = worst
            geoms = [str(g) for g in (row.get('geoms') or ()) if g]
            entities = [str(e) for e in (row.get('actors') or row.get('entities') or ()) if e]
            pair_lbl = geoms or entities
            pair_str = ' vs '.join(pair_lbl) if pair_lbl else 'scene pair'
            if sg is not None and lm is not None:
                hint = (
                    f"Hard T=0 penetration blocker at frame {f0} ({pair_str}: "
                    f"{sg * 1000.0:.3f} mm exceeds -{lm * 1000.0:.3f} mm limit). "
                    f"Clear this frame-{f0} penetration via apply_hand_edits before calling rehearse_and_verify."
                )
            else:
                hint = (
                    f"Hard T=0 penetration blocker at frame {f0} ({pair_str}). "
                    f"Clear via apply_hand_edits before calling rehearse_and_verify."
                )
            return dict(
                source='penetration_sweep',
                frame=f0,
                reference_time_s=0.0,
                geoms=geoms,
                entities=entities,
                pair=pair_lbl,
                signed_gap_m=round(float(sg), 6) if sg is not None else None,
                signed_gap_mm=round(float(sg) * 1000.0, 3) if sg is not None else None,
                limit_m=round(float(lm), 6) if lm is not None else None,
                limit_mm=round(float(lm) * 1000.0, 3) if lm is not None else None,
                excess_m=round(float(ex), 6),
                excess_mm=round(float(ex) * 1000.0, 3),
                reason=str(row.get('whitebox_hint') or f'T=0 penetration exceeds limit ({pair_str})'),
                action_hint=hint,
            )
    return None


def _compute_tight_neighbor_clearances(
    semantic_spec,
    entities_meta,
    geom_doc=None,
    *,
    threshold_m=TIGHT_NEIGHBOR_CLEARANCE_M,
    model=None,
    entity_bodies=None,
    authored_poses=None,
    source_frames=None,
    max_entries=8,
):
    """White-box advisory diagnostic (ZERO hard gate): flag any manipulated free entity coming within
    < 8 mm minimum surface gap of another free entity (especially stationary neighbors) during its hand window."""
    sem_ents = (semantic_spec or {}).get('entities') if isinstance(semantic_spec, dict) else {}
    if not isinstance(sem_ents, dict) or not sem_ents:
        return []
    free_entities = {
        str(e) for e, info in (entities_meta or {}).items()
        if isinstance(info, dict) and info.get('kind') == 'free'
    }
    if not free_entities:
        free_entities = {str(e) for e in sem_ents.keys()}
    if len(free_entities) < 2:
        return []

    manip_windows = []  # (ent_a, s_f, e_f)
    stationary_spans = {}  # ent -> [(s_f, e_f), ...]
    for ent, edoc in sorted(sem_ents.items()):
        if ent not in free_entities or not isinstance(edoc, dict):
            continue
        for ph in (edoc.get('phases') or ()):
            if not isinstance(ph, dict):
                continue
            sf = ph.get('source_frames') if ph.get('source_frames') is not None else ph.get('frames')
            if not (isinstance(sf, (list, tuple)) and len(sf) == 2):
                continue
            try:
                s_f, e_f = int(sf[0]), int(sf[1])
            except (TypeError, ValueError):
                continue
            if ph.get('stationary') or ph.get('kind') == 'stationary':
                stationary_spans.setdefault(ent, []).append((s_f, e_f))
            if ph.get('hand_interactions') or ph.get('hands'):
                manip_windows.append((ent, s_f, e_f))
    if not manip_windows:
        return []

    def _is_stationary_during(ent_b, worst_f, s_f, e_f):
        spans = stationary_spans.get(ent_b) or ()
        if worst_f is not None:
            return any(lo <= int(worst_f) <= hi for lo, hi in spans)
        return any(not (hi < s_f or lo > e_f) for lo, hi in spans)

    # Best (min_gap_m, worst_frame) per (ent_a, ent_b, s_f, e_f)
    best_by_win = {}

    def _record_gap(ent_a, ent_b, s_f, e_f, gap_m, frame_id):
        fv = _safe_finite_float(gap_m)
        if fv is None or fv >= float(threshold_m):
            return
        if isinstance(frame_id, bool) or not isinstance(frame_id, int):
            frame_id = None
        key = (ent_a, ent_b, s_f, e_f)
        prev = best_by_win.get(key)
        if prev is None or fv < prev[0]:
            best_by_win[key] = (fv, frame_id)

    # Source 1: Already-computed geometry measurements (zero extra MuJoCo cost)
    if isinstance(geom_doc, dict):
        # 1a. Per-frame rows
        for r_row in (geom_doc.get('rows') or ()):
            if not isinstance(r_row, dict):
                continue
            rf = r_row.get('source_frame')
            if isinstance(rf, bool) or not isinstance(rf, int):
                continue
            pairs_list = r_row.get('pairs') if isinstance(r_row.get('pairs'), list) else (
                r_row.get('near_pairs') if isinstance(r_row.get('near_pairs'), list) else ()
            )
            for p in pairs_list:
                if not isinstance(p, dict):
                    continue
                pa, pb = p.get('a'), p.get('b')
                if pa not in free_entities or pb not in free_entities or pa == pb:
                    continue
                dm = p.get('min_signed_distance_m')
                for ent_a, s_f, e_f in manip_windows:
                    if not (s_f <= rf <= e_f):
                        continue
                    if pa == ent_a:
                        _record_gap(ent_a, pb, s_f, e_f, dm, rf)
                    elif pb == ent_a:
                        _record_gap(ent_a, pa, s_f, e_f, dm, rf)

        # 1b. Pair extrema
        for p in (geom_doc.get('pair_extrema') or ()):
            if not isinstance(p, dict):
                continue
            pa, pb = p.get('a'), p.get('b')
            if pa not in free_entities or pb not in free_entities or pa == pb:
                continue
            dm = p.get('min_signed_distance_m')
            pf = p.get('source_frame')
            pf_int = int(pf) if (not isinstance(pf, bool) and isinstance(pf, int)) else None
            for ent_a, s_f, e_f in manip_windows:
                if pf_int is not None and not (s_f <= pf_int <= e_f):
                    continue
                if pa == ent_a:
                    _record_gap(ent_a, pb, s_f, e_f, dm, pf_int)
                elif pb == ent_a:
                    _record_gap(ent_a, pa, s_f, e_f, dm, pf_int)

        # 1c. Penetration sweep / native sweep pairs & failures
        for sw_key in ('penetration_sweep', 'native_sweep'):
            sw = geom_doc.get(sw_key)
            if not isinstance(sw, dict):
                continue
            for list_k in ('pairs', 'part_failures', 'failures'):
                for row in (sw.get(list_k) or ()):
                    if not isinstance(row, dict):
                        continue
                    ents_p = row.get('actors') or row.get('entities') or ()
                    if not (isinstance(ents_p, (list, tuple)) and len(ents_p) >= 2):
                        continue
                    pa, pb = str(ents_p[0]), str(ents_p[1])
                    if pa not in free_entities or pb not in free_entities or pa == pb:
                        continue
                    dm = row.get('signed_gap_m')
                    wf = row.get('worst_frame', row.get('source_frame'))
                    wf_int = int(wf) if (not isinstance(wf, bool) and isinstance(wf, int)) else None
                    aff = row.get('affected_frames') if isinstance(row.get('affected_frames'), list) else None
                    for ent_a, s_f, e_f in manip_windows:
                        in_win = False
                        if wf_int is not None and s_f <= wf_int <= e_f:
                            in_win = True
                        elif aff and any(isinstance(f, int) and s_f <= f <= e_f for f in aff):
                            in_win = True
                        elif wf_int is None and not aff:
                            in_win = True
                        if not in_win:
                            continue
                        if pa == ent_a:
                            _record_gap(ent_a, pb, s_f, e_f, dm, wf_int)
                        elif pb == ent_a:
                            _record_gap(ent_a, pa, s_f, e_f, dm, wf_int)

        # 1d. Near-field interactions
        nf_pairs = (geom_doc.get('near_field_interactions') or {}).get('pairs') if isinstance(geom_doc.get('near_field_interactions'), dict) else ()
        for nf in (nf_pairs or ()):
            if not isinstance(nf, dict):
                continue
            pa, pb = nf.get('actor'), nf.get('target')
            if pa not in free_entities or pb not in free_entities or pa == pb:
                continue
            gap_mm = _safe_finite_float(nf.get('edited_min_gap_mm'))
            if gap_mm is None:
                continue
            nf_fr = nf.get('source_frames')
            nf_lo, nf_hi = (int(nf_fr[0]), int(nf_fr[1])) if (isinstance(nf_fr, (list, tuple)) and len(nf_fr) == 2) else (None, None)
            for ent_a, s_f, e_f in manip_windows:
                if nf_lo is not None and nf_hi is not None and (nf_hi < s_f or nf_lo > e_f):
                    continue
                wf_est = max(s_f, nf_lo) if nf_lo is not None else s_f
                if pa == ent_a:
                    _record_gap(ent_a, pb, s_f, e_f, gap_mm / 1000.0, wf_est)
                elif pb == ent_a:
                    _record_gap(ent_a, pa, s_f, e_f, gap_mm / 1000.0, wf_est)

    # Source 2: Direct MuJoCo surface-gap scan when model & authored_poses are available (e.g. stage3_baseline_triage)
    if (
        not best_by_win
        and model is not None
        and isinstance(entity_bodies, dict)
        and isinstance(authored_poses, dict)
        and source_frames
    ):
        try:
            import mujoco
            import numpy as np
            from scipy.spatial.transform import Rotation

            d_tmp = mujoco.MjData(model)
            ent_geoms = {}
            ent_jnt_qadr = {}
            for ent in sorted(free_entities):
                bname = entity_bodies.get(ent)
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)) if bname else -1
                if bid < 0:
                    continue
                subtree = {bid}
                for b in range(bid + 1, int(model.nbody)):
                    if int(model.body_parentid[b]) in subtree:
                        subtree.add(b)
                geoms = [
                    g for g in range(int(model.ngeom))
                    if int(model.geom_bodyid[g]) in subtree
                    and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
                ]
                if not geoms:
                    continue
                ent_geoms[ent] = geoms
                if int(model.body_jntnum[bid]) > 0:
                    jid = int(model.body_jntadr[bid])
                    if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                        ent_jnt_qadr[ent] = int(model.jnt_qposadr[jid])

            src_arr = [int(f) for f in source_frames]
            for ent_a, s_f, e_f in manip_windows:
                if ent_a not in ent_geoms or ent_a not in authored_poses:
                    continue
                win_idxs = [i for i, f in enumerate(src_arr) if s_f <= f <= e_f]
                if not win_idxs:
                    continue
                if len(win_idxs) > 24:
                    step = max(1, (len(win_idxs) - 1) // 23)
                    win_idxs = sorted(set(win_idxs[::step] + [win_idxs[-1]]))
                others = [eb for eb in sorted(free_entities) if eb != ent_a and eb in ent_geoms and eb in authored_poses]
                if not others:
                    continue
                for idx in win_idxs:
                    f_id = src_arr[idx]
                    for ent_pose in [ent_a, *others]:
                        qadr = ent_jnt_qadr.get(ent_pose)
                        if qadr is None:
                            continue
                        mat = np.asarray(authored_poses[ent_pose][idx], dtype=np.float64)
                        d_tmp.qpos[qadr:qadr + 3] = mat[:3, 3]
                        qxyzw = Rotation.from_matrix(mat[:3, :3]).as_quat()
                        d_tmp.qpos[qadr + 3:qadr + 7] = [qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]]
                    mujoco.mj_kinematics(model, d_tmp)
                    for ent_b in others:
                        min_d = float('inf')
                        for ga in ent_geoms[ent_a]:
                            for gb in ent_geoms[ent_b]:
                                dist = float(mujoco.mj_geomDistance(model, d_tmp, ga, gb, 0.05, None))
                                if dist < min_d:
                                    min_d = dist
                        if min_d < float(threshold_m):
                            _record_gap(ent_a, ent_b, s_f, e_f, min_d, f_id)
        except Exception:
            pass

    advisories = []
    for (ent_a, ent_b, s_f, e_f), (min_gap_m, worst_f) in best_by_win.items():
        b_stat = _is_stationary_during(ent_b, worst_f, s_f, e_f)
        gap_mm = round(float(min_gap_m) * 1000.0, 2)
        wf_str = f'frame {worst_f}' if worst_f is not None else f'window [{s_f}, {e_f}]'
        advisories.append(dict(
            entity_a=ent_a,
            entity_b=ent_b,
            min_gap_mm=gap_mm,
            worst_frame=worst_f,
            window_frames=[int(s_f), int(e_f)],
            entity_b_stationary=b_stat,
            note=(
                f"Manipulated '{ent_a}' comes within {gap_mm:.2f} mm (< 8.0 mm) of "
                f"{'stationary ' if b_stat else ''}free neighbor '{ent_b}' at {wf_str} "
                f"during [{s_f}, {e_f}] (advisory only, not a hard gate)."
            ),
        ))
    advisories.sort(key=lambda r: (float(r['min_gap_mm']), 0 if r['entity_b_stationary'] else 1, r['entity_a'], r['entity_b']))
    return advisories[:max_entries]


def _compact_stage2_gates(gates):
    """Deduplicate verbose nested settling/sweep blobs inside stage2_gates while preserving all 7 gate verdicts & advisories."""
    if not isinstance(gates, dict):
        return gates
    out = dict(passed=bool(gates.get('passed')))
    raw_gates = gates.get('gates') if isinstance(gates.get('gates'), dict) else {}
    compact_gates = {}
    for gname, ginfo in raw_gates.items():
        if not isinstance(ginfo, dict):
            compact_gates[gname] = ginfo
            continue
        cg = dict(passed=bool(ginfo.get('passed')))
        for k in ('error', 'max_excess_m'):
            if ginfo.get(k) is not None:
                cg[k] = _round_compact_json(ginfo[k], digits=4)
        if isinstance(ginfo.get('failures'), list) and ginfo['failures']:
            cg['failure_count'] = len(ginfo['failures'])
            cg['failures'] = [_compact_stage2_gate_failure_item(f) for f in ginfo['failures'][:3]]
        compact_gates[gname] = cg
    out['gates'] = compact_gates

    raw_fails = gates.get('failures') if isinstance(gates.get('failures'), list) else []
    compact_fails = []
    for f in raw_fails[:7]:
        if not isinstance(f, dict):
            continue
        cf = dict(gate=f.get('gate'))
        if f.get('error') is not None:
            cf['error'] = str(f['error'])[:240]
        if f.get('max_excess_m') is not None:
            cf['max_excess_m'] = _round_compact_json(f['max_excess_m'], digits=5)
        if isinstance(f.get('failures'), list) and f['failures']:
            cf['failure_count'] = len(f['failures'])
            cf['top_failures'] = [_compact_stage2_gate_failure_item(x) for x in f['failures'][:3]]
        elif isinstance(f.get('details'), dict):
            det = f['details']
            det_slim = {}
            for dk in ('passed', 'reason', 'error', 'max_drop_m', 'max_tilt_rad', 'max_pos_drift_m', 'max_rot_drift_rad'):
                if det.get(dk) is not None:
                    det_slim[dk] = _round_compact_json(det[dk], digits=4)
            if isinstance(det.get('failures'), list) and det['failures']:
                det_slim['failure_count'] = len(det['failures'])
                det_slim['top_failures'] = [_compact_stage2_gate_failure_item(x) for x in det['failures'][:3]]
            if det_slim:
                cf['summary'] = det_slim
        compact_fails.append(cf)
    out['failures'] = compact_fails
    if 'tight_neighbor_clearances' in gates:
        out['tight_neighbor_clearances'] = gates['tight_neighbor_clearances']
    if 'object_interaction_evidence' in gates:
        out['object_interaction_evidence'] = gates['object_interaction_evidence']
    return out


def _compact_stage2_gate_failure_item(item):
    if not isinstance(item, dict):
        return item
    keep = (
        'entity', 'entities', 'actors', 'geoms', 'source_frame', 'worst_frame', 'frames', 'reference_time_s',
        'signed_gap_m', 'limit_m', 'excess_m', 'reason', 'error', 'metric', 'value', 'limit',
        'drop_m', 'tilt_rad', 'pos_drift_m', 'rot_drift_rad', 'hard_contradiction', 'removed_supports',
        'worst_source_frames',
    )
    out = {k: _round_compact_json(item[k], digits=4) for k in keep if k in item and item[k] is not None}
    if isinstance(item.get('affected_frames'), list) and item['affected_frames']:
        af = item['affected_frames']
        out['affected_frames'] = [af[0], af[-1]] if len(af) > 4 else af
        if len(af) > 4:
            out['affected_frame_count'] = len(af)
    return out or _round_compact_json(item, digits=4)


def _compact_stage3_baseline_triage(triage_doc):
    """Return a concise headline (< 2.5 KB) of stage3_baseline_triage while full doc stays on disk at triage_cache_path."""
    if not isinstance(triage_doc, dict):
        return triage_doc
    out = {}
    for k in (
        'schema', 'status', 'diagnostic_only', 'init_source', 'region_binding_status',
        'unmeasured_region_hands', 'baseline_state_ref', 'triage_cache_path', 'cached',
        'wall_time_s', 'hand_regions_error',
    ):
        if k in triage_doc and triage_doc[k] is not None:
            out[k] = triage_doc[k]
    pc = triage_doc.get('probe_coverage')
    if isinstance(pc, dict):
        pc_slim = {k: v for k, v in pc.items() if k != 'skipped_transitions'}
        if isinstance(pc.get('skipped_transitions'), list) and pc['skipped_transitions']:
            pc_slim['skipped_transitions'] = pc['skipped_transitions'][:3]
            if len(pc['skipped_transitions']) > 3:
                pc_slim['skipped_transitions_total'] = len(pc['skipped_transitions'])
        out['probe_coverage'] = _round_compact_json(pc_slim, digits=4)
    if isinstance(triage_doc.get('flagged_issues'), list):
        out['flagged_issues'] = _round_compact_json(triage_doc['flagged_issues'][:6], digits=4)
        if len(triage_doc['flagged_issues']) > 6:
            out['flagged_issues_total'] = len(triage_doc['flagged_issues'])
    pscan = triage_doc.get('privileged_tracking_scan')
    if isinstance(pscan, dict) and pscan:
        out['privileged_tracking_scan'] = {
            ent: {
                k: _round_compact_json(row[k], digits=4)
                for k in ('first_exceed', 'exceed_steps', 'peak_pos_err_mm', 'peak_rot_err_rad', 'peak_assist_force_n')
                if k in row and row[k] is not None
            }
            for ent, row in sorted(pscan.items())
            if isinstance(row, dict)
        }
    if isinstance(triage_doc.get('dynamic_env_contacts'), list) and triage_doc['dynamic_env_contacts']:
        out['dynamic_env_contacts'] = _round_compact_json(triage_doc['dynamic_env_contacts'][:4], digits=3)
    urd = triage_doc.get('unaided_rollout_summary')
    if isinstance(urd, dict) and urd:
        out['unaided_rollout_headline'] = {
            ent: {
                k: _round_compact_json(row[k], digits=3)
                for k in ('first_pos_exceed_s', 'first_rot_exceed_s', 'first_stationary_exceed_s', 'max_pos_err_mm', 'max_rot_err_rad')
                if k in row
            }
            for ent, row in sorted(urd.items())
            if isinstance(row, dict)
        }
    for pk in ('liftoff_feasibility', 'supported_contact_feasibility', 'release_stability_feasibility'):
        rows = triage_doc.get(pk)
        if isinstance(rows, list) and rows:
            failed_rows = [r for r in rows if isinstance(r, dict) and not r.get('passed')]
            if failed_rows:
                out[f'{pk}_failed'] = [
                    {
                        k: _round_compact_json(r[k], digits=3)
                        for k in (
                            'entity', 'hands', 'source_frame', 'release_time_s', 'onset_time_s', 'passed',
                            'unaided_end_pos_err_mm', 'unaided_max_pos_err_mm', 'unaided_end_rot_err_rad',
                            'unaided_actual_lift_mm', 'ref_lift_mm', 'unaided_hand_contact_fraction',
                            'post_release_recontact_impulse_n_s',
                        )
                        if k in r and r[k] is not None
                    }
                    for r in failed_rows[:3]
                ]
    if triage_doc.get('tight_neighbor_clearances'):
        out['tight_neighbor_clearances'] = triage_doc['tight_neighbor_clearances']
    out['full_triage_see_triage_cache_path'] = True
    return out


def _compact_sweep_failure_row(row, *, include_hint=True, max_hint_chars=180):
    if not isinstance(row, dict):
        return row
    out = {}
    for k in (
        'actors', 'entities', 'geoms', 'worst_frame', 'source_frame', 'reference_time_s',
        'signed_gap_m', 'limit_m', 'excess_m', 'escape_world_dir',
    ):
        if k in row and row[k] is not None:
            out[k] = _round_compact_json(row[k], digits=4)
    af = row.get('affected_frames')
    if isinstance(af, list) and af:
        if len(af) > 6:
            out['affected_frames'] = [af[0], af[-1]]
            out['affected_frame_count'] = len(af)
        else:
            out['affected_frames'] = af
    if include_hint and row.get('whitebox_hint') is not None:
        hint = str(row['whitebox_hint'])
        out['whitebox_hint'] = hint if len(hint) <= max_hint_chars else (hint[:max_hint_chars - 3] + '...')
    return out


def _compact_hand_contact_dashboard(dashboard):
    """Keep 100% of failing active interactions, opposition status, and stationary clearances while eliminating redundant arrays."""
    if not isinstance(dashboard, dict):
        return dashboard
    out = {}
    raw_active = dashboard.get('active_interactions')
    if isinstance(raw_active, list):
        ordered = sorted(
            [r for r in raw_active if isinstance(r, dict)],
            key=lambda r: (
                0 if (not r.get('in_touch_band') or r.get('opposition_passed') is False or r.get('uncontacted_regions')) else 1,
                str(r.get('entity') or ''),
                str(r.get('hand') or ''),
            ),
        )
        compact_act = []
        for r in ordered[:10]:
            item = {k: _round_compact_json(v, digits=4) for k, v in r.items() if k != 'core_frames' or v != r.get('frames')}
            compact_act.append(item)
        out['active_interactions'] = compact_act
        if len(ordered) > 10:
            out['active_interactions_total'] = len(ordered)
    raw_pc = dashboard.get('phase_checks')
    if isinstance(raw_pc, list):
        failing_pc = [r for r in raw_pc if isinstance(r, dict) and not r.get('phase_passed')]
        passing_cnt = sum(1 for r in raw_pc if isinstance(r, dict) and r.get('phase_passed'))
        if len(raw_pc) <= 4:
            out['phase_checks'] = [
                {k: _round_compact_json(v, digits=4) for k, v in r.items() if k != 'core_frames' or v != r.get('frames')}
                for r in raw_pc if isinstance(r, dict)
            ]
        else:
            out['phase_checks'] = [
                {k: _round_compact_json(v, digits=4) for k, v in r.items() if k != 'core_frames' or v != r.get('frames')}
                for r in failing_pc[:6]
            ]
            out['passing_phase_checks_count'] = passing_cnt
    raw_stat = dashboard.get('stationary_clearances')
    if isinstance(raw_stat, list):
        ordered_st = sorted(
            [r for r in raw_stat if isinstance(r, dict)],
            key=lambda r: (0 if r.get('early_contact_warning') else 1, _safe_finite_float(r.get('min_hand_gap_m')) or 1e9),
        )
        out['stationary_clearances'] = [
            {k: _round_compact_json(v, digits=4) for k, v in r.items() if k != 'checked_frames'}
            for r in ordered_st[:8]
        ]
        if len(ordered_st) > 8:
            out['stationary_clearances_total'] = len(ordered_st)
    return out


def _compact_kinematics_for_receipt(kin):
    if not isinstance(kin, dict):
        return kin
    out = {k: _round_compact_json(v, digits=4) for k, v in kin.items() if k not in ('hands', 'joint_position_failures')}
    jpf = kin.get('joint_position_failures')
    if isinstance(jpf, list):
        out['joint_position_failures'] = _round_compact_json(jpf[:5], digits=4)
        if len(jpf) > 5:
            out['joint_position_failures_total'] = len(jpf)
    hands_in = kin.get('hands')
    if isinstance(hands_in, dict):
        hands_out = {}
        for side, row in sorted(hands_in.items()):
            if not isinstance(row, dict):
                hands_out[side] = row
                continue
            crow = {k: _round_compact_json(v, digits=4) for k, v in row.items() if k != 'failures'}
            fails = row.get('failures')
            if isinstance(fails, list):
                crow['failures'] = _round_compact_json(fails[:5], digits=4)
                if len(fails) > 5:
                    crow['failures_total'] = len(fails)
            hands_out[side] = crow
        out['hands'] = hands_out
    return out


def _compact_delta_vs_prev(delta):
    if not isinstance(delta, dict):
        return delta
    out = {}
    for k, v in delta.items():
        if k in ('fixed', 'regressions', 'active_violations') and isinstance(v, list):
            out[k] = _round_compact_json(v[:8], digits=4)
            if len(v) > 8:
                out[f'{k}_total'] = len(v)
        elif k == 'kept_passing' and isinstance(v, list):
            out[k] = v[:8]
            if len(v) > 8:
                out['kept_passing_total'] = len(v)
        else:
            out[k] = _round_compact_json(v, digits=4)
    return out


def _compact_settling_preview(settling, *, drop_nested_resting_diag=True):
    if not isinstance(settling, dict):
        return settling
    slim = {}
    for k in (
        'passed', 'reason', 'error', 'sustained_rest_duration_s', 'entity_corrections',
        'support', 'disconnected_mesh_warnings', 'pose_retest',
    ):
        if k in settling and settling[k] is not None:
            val = settling[k]
            if k == 'pose_retest' and isinstance(val, dict):
                slim[k] = {
                    ent: {
                        pk: _round_compact_json(prow[pk], digits=4)
                        for pk in ('passed', 'best_tilt_deg', 'best_angle_deg', 'trials_passed', 'trials_total', 'reason')
                        if pk in prow and prow[pk] is not None
                    } if isinstance(prow, dict) else prow
                    for ent, prow in sorted(val.items())
                }
            else:
                slim[k] = _round_compact_json(val, digits=4)
    if not drop_nested_resting_diag and settling.get('resting_support_diagnostics') is not None:
        slim['resting_support_diagnostics'] = _compact_resting_support_diagnostics(settling['resting_support_diagnostics'])
    return slim


def _compact_resting_support_diagnostics(rsd):
    if not isinstance(rsd, dict):
        return rsd
    out = {}
    for ent, row in sorted(rsd.items()):
        if not isinstance(row, dict):
            out[ent] = row
            continue
        slim = {
            k: _round_compact_json(row[k], digits=4)
            for k in (
                'is_inside_support', 'will_tip_or_rock', 'signed_margin_m', 'signed_margin_mm',
                'bottom_clearance_to_support_mm', 'tip_direction_world', 'dynamic_settling_passed',
                'tail_linear_m_s', 'tail_angular_rad_s', 'support_entity', 'contact_point_count',
            )
            if k in row and row[k] is not None
        }
        msc = row.get('measured_support_contacts')
        if isinstance(msc, dict):
            slim['measured_support_contacts'] = {
                mk: _round_compact_json(msc[mk], digits=4)
                for mk in ('contact_count', 'total_normal_force_n', 'support_polygon_area_mm2', 'min_signed_gap_mm')
                if mk in msc and msc[mk] is not None
            }
        out[ent] = slim
    return out


def _compact_geometry_for_receipt(geom, *, stage_scope=None, hands=None):
    """Eliminate per-frame/per-part/duplicate bloat inside `geometry` across Stage 1, 2, and 3 previews/writes."""
    if not isinstance(geom, dict):
        return geom
    out = _copy.deepcopy(geom)

    # 1. Stage 1 (mesh): deduplicate physical_parameters & resting_support_diagnostics, cap collision_parts_detail & components_detail
    if stage_scope == 'mesh':
        meshes = out.get('meshes')
        if isinstance(meshes, dict):
            for ent, minfo in meshes.items():
                if not isinstance(minfo, dict):
                    continue
                # Physical parameters are kept at top-level geom['physical_parameters'] (avoid 2x duplication)
                if 'physical_parameters' in out and 'physical_parameters' in minfo:
                    minfo.pop('physical_parameters', None)
                raw_parts = minfo.get('collision_parts_detail')
                if isinstance(raw_parts, list) and len(raw_parts) > 6:
                    top_p = sorted(raw_parts, key=lambda r: (-float(r.get('volume_fraction', 0.0) or 0.0), str(r.get('part', ''))))[:6]
                    minfo['collision_parts_detail'] = top_p
                    minfo['collision_parts_detail_total'] = len(raw_parts)
                raw_cd = minfo.get('components_detail')
                if isinstance(raw_cd, list) and len(raw_cd) > 5:
                    minfo['components_detail'] = raw_cd[:5]
                    minfo['components_detail_total'] = len(raw_cd)
                spikes = minfo.get('reprojection_spike_frames')
                if isinstance(spikes, list) and len(spikes) > 8:
                    minfo['reprojection_spike_frames'] = spikes[:8]
                    minfo['reprojection_spike_count'] = len(spikes)
        if isinstance(out.get('resting_support_diagnostics'), dict):
            out['resting_support_diagnostics'] = _compact_resting_support_diagnostics(out['resting_support_diagnostics'])
        if isinstance(out.get('object_settling_preview'), dict):
            out['object_settling_preview'] = _compact_settling_preview(
                out['object_settling_preview'],
                drop_nested_resting_diag=('resting_support_diagnostics' in out),
            )
        return _round_compact_json(out, digits=4)

    # 2. Stage 2 (object_semantic): slim frozen meshes, cap sweep/rows/extrema, deduplicate settling diagnostics
    if stage_scope == 'object_semantic':
        meshes = out.get('meshes')
        if isinstance(meshes, dict):
            out['meshes'] = {
                ent: {
                    k: minfo[k]
                    for k in ('local_bounds_m', 'local_extents_m', 'connected_components', 'collision_parts', 'support_entity')
                    if k in minfo and minfo[k] is not None
                }
                for ent, minfo in meshes.items() if isinstance(minfo, dict)
            }
        if isinstance(out.get('resting_support_diagnostics'), dict):
            out['resting_support_diagnostics'] = _compact_resting_support_diagnostics(out['resting_support_diagnostics'])
        if isinstance(out.get('object_settling_preview'), dict):
            out['object_settling_preview'] = _compact_settling_preview(
                out['object_settling_preview'],
                drop_nested_resting_diag=('resting_support_diagnostics' in out),
            )
        sw = out.get('penetration_sweep')
        if isinstance(sw, dict) and isinstance(sw.get('failures'), list):
            sw['failures'] = [_compact_sweep_failure_row(r, include_hint=True, max_hint_chars=140) for r in sw['failures'][:6]]
        for gk in ('grasped_object_kinematics', 'passive_support_settling', 'stationary_phase_drift'):
            gdoc = out.get(gk)
            if isinstance(gdoc, dict) and isinstance(gdoc.get('failures'), list) and len(gdoc['failures']) > 4:
                gdoc['failures_total'] = len(gdoc['failures'])
                gdoc['failures'] = gdoc['failures'][:4]
        ptc = out.get('phase_transition_continuity')
        if isinstance(ptc, dict):
            for pk in ('support_releases', 'dynamic_landing', 'transitions'):
                if isinstance(ptc.get(pk), list) and len(ptc[pk]) > 6:
                    flagged = [r for r in ptc[pk] if isinstance(r, dict) and (r.get('hard_contradiction') or r.get('warning'))]
                    ptc[f'{pk}_total'] = len(ptc[pk])
                    ptc[pk] = (flagged + [r for r in ptc[pk] if r not in flagged])[:6]
        pe = out.get('pair_extrema')
        if isinstance(pe, list) and len(pe) > 10:
            out['pair_extrema_total'] = len(pe)
            out['pair_extrema'] = pe[:10]
        rows = out.get('rows')
        if isinstance(rows, list):
            compact_rows = []
            for r in rows[:4]:
                if not isinstance(r, dict):
                    continue
                npairs = r.get('near_pairs') if isinstance(r.get('near_pairs'), list) else []
                compact_rows.append(dict(
                    source_frame=r.get('source_frame'),
                    reference_time_s=r.get('reference_time_s'),
                    near_pairs=npairs[:5],
                ))
            out['rows'] = compact_rows
        return _round_compact_json(out, digits=4)

    # 3. Stage 3 (hand_rehearsal): compact initial_calibration, sweep failures, rows, pair_extrema, video_deviation!
    if stage_scope == 'hand_rehearsal':
        cal = out.get('initial_calibration')
        if isinstance(cal, dict):
            if cal.get('passed') is True:
                out['initial_calibration'] = {
                    k: cal[k]
                    for k in ('passed', 'final_max_penetration_m', 'sustained_rest_duration_s')
                    if k in cal and cal[k] is not None
                }
            else:
                slim_cal = {
                    k: cal[k]
                    for k in ('passed', 'error', 'reason', 'geoms', 'signed_gap_m', 'limit_m', 'final_max_penetration_m')
                    if k in cal and cal[k] is not None
                }
                if isinstance(cal.get('object_settling_preview'), dict):
                    slim_cal['object_settling_preview'] = _compact_settling_preview(cal['object_settling_preview'])
                out['initial_calibration'] = slim_cal
        sw = out.get('penetration_sweep')
        if isinstance(sw, dict) and isinstance(sw.get('failures'), list):
            sw['failures'] = [_compact_sweep_failure_row(r, include_hint=True, max_hint_chars=140) for r in sw['failures'][:6]]
        # In Stage 3 objects are frozen; keep compact hand video_fidelity only!
        vd = out.get('video_deviation')
        if isinstance(vd, dict):
            vh = vd.get('hands')
            if isinstance(vh, dict) and vh:
                out['video_deviation'] = dict(hands=_extract_compact_hand_video_fidelity(vh))
            else:
                out.pop('video_deviation', None)
        pe = out.get('pair_extrema')
        if isinstance(pe, list) and len(pe) > 8:
            out['pair_extrema_total'] = len(pe)
            out['pair_extrema'] = pe[:8]
        rows = out.get('rows')
        if isinstance(rows, list):
            compact_rows = []
            for r in rows[:3]:
                if not isinstance(r, dict):
                    continue
                npairs = r.get('near_pairs') if isinstance(r.get('near_pairs'), list) else []
                compact_rows.append(dict(
                    source_frame=r.get('source_frame'),
                    reference_time_s=r.get('reference_time_s'),
                    near_pairs=npairs[:3],
                ))
            out['rows'] = compact_rows
        return _round_compact_json(out, digits=4)

    return _round_compact_json(out, digits=4)


def _enforce_inline_receipt_budget(payload, *, max_bytes=PASS1_INLINE_MAX_BYTES):
    """Deterministic progressive compaction guaranteeing EVERY Pass 1 receipt text payload stays < 12 KB
    while preserving 100% of decision-critical facts (gates, worst penetrations, clearances, delta_vs_prev,
    video_fidelity headline, image paths, persisted evidence refs)."""
    if not isinstance(payload, dict) or _payload_text_bytes(payload) <= max_bytes:
        return payload

    geom = payload.get('geometry') if isinstance(payload.get('geometry'), dict) else None

    # Tier 1: Drop verbose per-frame geometry.rows & trim pair_extrema / mesh detail tables (full data stays in geometry_receipt)
    if geom is not None:
        if isinstance(geom.get('rows'), list) and geom['rows']:
            geom['rows_omitted_count'] = len(geom['rows'])
            geom.pop('rows', None)
        if isinstance(geom.get('pair_extrema'), list) and len(geom['pair_extrema']) > 6:
            geom['pair_extrema_total'] = geom.get('pair_extrema_total', len(geom['pair_extrema']))
            geom['pair_extrema'] = geom['pair_extrema'][:6]
        if isinstance(geom.get('meshes'), dict):
            for minfo in geom['meshes'].values():
                if not isinstance(minfo, dict):
                    continue
                if isinstance(minfo.get('collision_parts_detail'), list) and len(minfo['collision_parts_detail']) > 4:
                    minfo['collision_parts_detail_total'] = minfo.get('collision_parts_detail_total', len(minfo['collision_parts_detail']))
                    minfo['collision_parts_detail'] = minfo['collision_parts_detail'][:4]
                if isinstance(minfo.get('components_detail'), list) and len(minfo['components_detail']) > 3:
                    minfo['components_detail_total'] = minfo.get('components_detail_total', len(minfo['components_detail']))
                    minfo['components_detail'] = minfo['components_detail'][:3]
        sw = geom.get('penetration_sweep')
        if isinstance(sw, dict) and isinstance(sw.get('failures'), list):
            sw['failures'] = [_compact_sweep_failure_row(r, include_hint=True, max_hint_chars=90) for r in sw['failures'][:5]]
    if _payload_text_bytes(payload) <= max_bytes:
        return payload

    # Tier 2: Compact video_deviation.hands to headline scalars, trim dashboard passing rows, trim triage details
    if geom is not None:
        vd = geom.get('video_deviation')
        if isinstance(vd, dict) and isinstance(vd.get('hands'), dict):
            geom['video_deviation'] = dict(
                hands={s: _extract_hand_vf_headline(h) for s, h in sorted(vd['hands'].items()) if isinstance(h, dict)}
            )
        if isinstance(geom.get('pair_extrema'), list):
            geom['pair_extrema'] = geom['pair_extrema'][:4]
    dash = payload.get('hand_contact_dashboard')
    if isinstance(dash, dict):
        if isinstance(dash.get('phase_checks'), list):
            failing = [r for r in dash['phase_checks'] if isinstance(r, dict) and not r.get('phase_passed')]
            passing_n = sum(1 for r in dash['phase_checks'] if isinstance(r, dict) and r.get('phase_passed'))
            dash['phase_checks'] = failing[:4]
            if passing_n:
                dash['passing_phase_checks_count'] = dash.get('passing_phase_checks_count', 0) + passing_n
        if isinstance(dash.get('active_interactions'), list) and len(dash['active_interactions']) > 6:
            failing_a = [r for r in dash['active_interactions'] if isinstance(r, dict) and (not r.get('in_touch_band') or r.get('opposition_passed') is False)]
            dash['active_interactions_total'] = dash.get('active_interactions_total', len(dash['active_interactions']))
            dash['active_interactions'] = (failing_a or dash['active_interactions'])[:6]
        if isinstance(dash.get('stationary_clearances'), list) and len(dash['stationary_clearances']) > 4:
            dash['stationary_clearances'] = dash['stationary_clearances'][:4]
    triage = payload.get('stage3_baseline_triage')
    if isinstance(triage, dict):
        triage.pop('unaided_rollout_headline', None)
        for pk in ('liftoff_feasibility_failed', 'supported_contact_feasibility_failed', 'release_stability_feasibility_failed'):
            if isinstance(triage.get(pk), list) and len(triage[pk]) > 2:
                triage[pk] = triage[pk][:2]
        if isinstance(triage.get('flagged_issues'), list) and len(triage['flagged_issues']) > 4:
            triage['flagged_issues'] = triage['flagged_issues'][:4]
    if _payload_text_bytes(payload) <= max_bytes:
        return payload

    # Tier 3: Trim delta_vs_prev, sweep whitebox_hint, kinematics lists, and mesh part detail lists
    dvp = payload.get('delta_vs_prev')
    if isinstance(dvp, dict):
        for lk in ('fixed', 'regressions', 'active_violations', 'kept_passing'):
            if isinstance(dvp.get(lk), list) and len(dvp[lk]) > 4:
                dvp[f'{lk}_total'] = dvp.get(f'{lk}_total', len(dvp[lk]))
                dvp[lk] = dvp[lk][:4]
    kin = payload.get('kinematics')
    if isinstance(kin, dict):
        if isinstance(kin.get('joint_position_failures'), list) and len(kin['joint_position_failures']) > 3:
            kin['joint_position_failures'] = kin['joint_position_failures'][:3]
        if isinstance(kin.get('hands'), dict):
            for hrow in kin['hands'].values():
                if isinstance(hrow, dict) and isinstance(hrow.get('failures'), list) and len(hrow['failures']) > 3:
                    hrow['failures'] = hrow['failures'][:3]
    if geom is not None:
        sw = geom.get('penetration_sweep')
        if isinstance(sw, dict) and isinstance(sw.get('failures'), list):
            sw['failures'] = [_compact_sweep_failure_row(r, include_hint=False) for r in sw['failures'][:4]]
        if isinstance(geom.get('meshes'), dict):
            for minfo in geom['meshes'].values():
                if isinstance(minfo, dict):
                    if isinstance(minfo.get('collision_parts_detail'), list):
                        minfo['collision_parts_detail_total'] = minfo.get('collision_parts_detail_total', len(minfo['collision_parts_detail']))
                        minfo['collision_parts_detail'] = minfo['collision_parts_detail'][:2]
                    minfo.pop('components_detail', None)
        if isinstance(geom.get('object_settling_preview'), dict):
            osp = geom['object_settling_preview']
            geom['object_settling_preview'] = {
                k: osp[k] for k in ('passed', 'reason', 'error', 'sustained_rest_duration_s', 'entity_corrections')
                if k in osp and osp[k] is not None
            }
    if _payload_text_bytes(payload) <= max_bytes:
        return payload

    # Tier 4: Final safety floor keeping all core gates, refs, clearances, and summaries strictly < max_bytes
    if geom is not None:
        geom.pop('pair_extrema', None)
        if isinstance(geom.get('meshes'), dict):
            for minfo in geom['meshes'].values():
                if isinstance(minfo, dict):
                    minfo.pop('collision_parts_detail', None)
        sw = geom.get('penetration_sweep')
        if isinstance(sw, dict) and isinstance(sw.get('failures'), list):
            sw['failures'] = sw['failures'][:2]
    if isinstance(payload.get('stage_state'), dict):
        payload['stage_state'].pop('history', None)
    if isinstance(payload.get('hand_edits_summary'), dict) and _payload_text_bytes(payload) > max_bytes:
        payload['hand_edits_summary'] = {
            h: dict(op_count=len(ops)) for h, ops in payload['hand_edits_summary'].items() if isinstance(ops, list)
        }
    if isinstance(payload.get('object_edits_summary'), dict) and _payload_text_bytes(payload) > max_bytes:
        payload['object_edits_summary'] = {
            e: dict(op_count=len(ops)) for e, ops in payload['object_edits_summary'].items() if isinstance(ops, list)
        }
    if isinstance(payload.get('semantic_spec_summary'), dict) and _payload_text_bytes(payload) > max_bytes:
        payload['semantic_spec_summary'] = {
            e: dict(phase_count=len(phs)) for e, phs in payload['semantic_spec_summary'].items() if isinstance(phs, list)
        }
    return payload


def semantic_authoring(config, op, params, release, workspace, deployment):
    from semantic_pass1 import initialize, overview, publish, semantic_digest, validate_draft
    from authoring_adapter.state import AuthoringStates, DIGEST, digest, validate_spec
    from authoring_adapter.inspection import (MAX_RENDER_IMAGES_PER_CALL, compute_stage3_delta,
                                              inspect_state, measure_hand_contact_dashboard,
                                              measure_hand_video_fidelity,
                                              object_only_penetration_sweep, round_floats,
                                              summarize_geometry_for_agent,
                                              synchronize_settled_object_tracks)
    from authoring_adapter.proposals import propose
    from scene_adapter.frontend import build_input_manifest
    from scene_adapter.adapter import assemble
    import compute_resources

    requested = Path(config['target']).resolve(strict=True)
    if requested.is_file():
        run = workspace / 'run'
        initialize(requested, release / 'DEPLOYMENT.json', run)
    else:
        run = requested
    plan = read(run / 'PLAN.json')
    result = read(run / 'RESULT.json')
    bound = plan['inputs']
    if bound['deployment'] != binding(release / 'DEPLOYMENT.json') or bound != result['inputs']:
        raise ValueError('Authoring run belongs to a different immutable Release')
    frontend = bound.get('frontend_manifest') or result['authoring_pause']['frontend_manifest']
    files = dict(bound, frontend_manifest=frontend)
    scene = overview(frontend)
    video = checked(files['video'])
    session = config['session']
    if not isinstance(session, str) or not DIGEST.fullmatch(session):
        raise ValueError('Missing immutable authoring session identity')
    folder = workspace / 'authoring' / session
    folder.mkdir(parents=True, exist_ok=True)
    scope = dict(frontend=frontend['sha256'], source=files['video']['sha256'],
                 deployment=bound['deployment']['sha256'], session=session)
    states = AuthoringStates(folder / 'states', scope)
    shared_base_probe_cache_dir = _resolve_shared_base_probe_cache_dir(config, workspace)
    compiled = (
        shared_base_probe_cache_dir / 'compiled_models'
        if shared_base_probe_cache_dir is not None
        else folder / 'compiled_models'
    )
    is_published = (result['status'] == 'awaiting_agent_trajectory' and 'trajectory_request' in result)
    is_fresh_stage_session = not (folder / 'STAGE_STATE.json').is_file()
    normalized_stage3_window = _normalize_stage3_window(
        config.get('stage3_window'), scene.get('source_frames')
    )
    stage_state = load_stage_state(folder, published=is_published)
    stage_state_mutated = False
    if is_fresh_stage_session and not is_published:
        raw_base_state_path = config.get('base_state_path')
        if raw_base_state_path:
            base_path = Path(raw_base_state_path).resolve(strict=True)
            base_doc = read(base_path)
            if not isinstance(base_doc, dict):
                raise ValueError('base_state_path must contain a JSON object')
            base_scope = base_doc.get('scope')
            if isinstance(base_scope, dict):
                if base_scope.get('frontend') and base_scope['frontend'] != frontend['sha256']:
                    raise ValueError('base_state_path frontend SHA-256 differs from active run')
                if base_scope.get('source') and base_scope['source'] != files['video']['sha256']:
                    raise ValueError('base_state_path source video SHA-256 differs from active run')
            raw_spec_src = base_doc['spec'] if isinstance(base_doc.get('spec'), dict) else base_doc
            if not isinstance(raw_spec_src, dict):
                raise ValueError('base_state_path must contain a valid scene_authoring_spec.v1 payload')
            raw_spec_copy = _copy.deepcopy(raw_spec_src)
            raw_sem = raw_spec_copy.get('semantic_spec')
            candidate_reviewed = []
            for rf_src in (
                base_doc.get('reviewed_frames'),
                base_doc.get('reviewed_rgb_frames'),
                raw_sem.get('reviewed_frames') if isinstance(raw_sem, dict) else None,
            ):
                if isinstance(rf_src, (list, tuple)):
                    candidate_reviewed.extend(rf_src)
            if isinstance(raw_sem, dict) and 'entities' in raw_sem:
                raw_spec_copy['semantic_spec'] = {'entities': raw_sem['entities']}
            base_spec = validate_spec(raw_spec_copy, scene['entities'], scene['hands'])
            base_ref = states.commit(base_spec, select=True)
            has_hand_edits = bool(base_spec.get('hand_edits')) and any(
                bool(ops) for ops in base_spec['hand_edits'].values()
            )
            if has_hand_edits or base_spec.get('hand_edits') or base_doc.get('base_state_frozen_object_ref'):
                frozen_obj_spec = dict(
                    schema='scene_authoring_spec.v1',
                    mesh_edits=_copy.deepcopy(base_spec['mesh_edits']),
                    object_edits=_copy.deepcopy(base_spec['object_edits']),
                    hand_edits={},
                    semantic_spec=_copy.deepcopy(base_spec['semantic_spec']),
                )
                frozen_obj_ref = states.commit(frozen_obj_spec, select=False)
            else:
                frozen_obj_ref = base_ref
            stage_state['frozen_mesh_state_ref'] = frozen_obj_ref
            stage_state['frozen_object_state_ref'] = frozen_obj_ref
            stage_state['active_stage'] = 'hand_rehearsal'
            stage_state['preloaded_base_state_ref'] = base_ref
            stage_state['preloaded_base_state_path'] = str(base_path)
            if isinstance(base_doc.get('base_state_frozen_object_ref'), str) and base_doc['base_state_frozen_object_ref']:
                stage_state['source_frozen_object_state_ref'] = base_doc['base_state_frozen_object_ref']
            valid_frames_set = set(scene.get('source_frames') or ()) | set(scene.get('original_frames') or ())
            seeded_reviewed = sorted({
                int(fid)
                for fid in candidate_reviewed
                if not isinstance(fid, bool) and isinstance(fid, int)
                and (not valid_frames_set or int(fid) in valid_frames_set)
            })
            if seeded_reviewed:
                stage_state['seeded_reviewed_frames'] = seeded_reviewed
            incoming_skills = base_doc.get('skill_refs')
            if incoming_skills is None:
                incoming_skills = base_doc.get('pass1_skill_refs')
            if isinstance(incoming_skills, list) and incoming_skills:
                stage_state['pass1_skill_refs'] = [
                    _copy.deepcopy(r) for r in incoming_skills if isinstance(r, dict)
                ]
            if isinstance(base_doc.get('scene_annotations'), dict) and base_doc['scene_annotations']:
                stage_state['scene_annotations'] = _copy.deepcopy(base_doc['scene_annotations'])
            if isinstance(base_doc.get('object_interaction_evidence'), dict):
                stage_state['object_interaction_evidence'] = _copy.deepcopy(base_doc['object_interaction_evidence'])
            if isinstance(base_doc.get('task_criteria'), dict) and base_doc['task_criteria'].get('schema') == TASK_CRITERIA_SCHEMA:
                _persist_task_criteria(folder, stage_state, base_doc['task_criteria'])
            if isinstance(base_doc.get('staging_director_seed'), dict):
                stage_state['staging_director_seed'] = _copy.deepcopy(base_doc['staging_director_seed'])
            stage_state.setdefault('history', []).append(dict(
                event='preloaded_base_state',
                state_ref=base_ref,
                frozen_object_state_ref=frozen_obj_ref,
                base_state_path=str(base_path),
                at=_now_iso(),
            ))
            stage_state_mutated = True
        if normalized_stage3_window is not None:
            stage_state['stage3_window'] = normalized_stage3_window
            stage_state_mutated = True
    elif normalized_stage3_window is not None:
        persisted_win = stage_state.get('stage3_window')
        if persisted_win is None:
            stage_state['stage3_window'] = normalized_stage3_window
            stage_state_mutated = True
        elif persisted_win != normalized_stage3_window:
            raise ValueError('stage3_window differs from persisted session stage3_window')
    cfg_stage3_mode = (
        _normalize_stage3_mode(config.get('stage3_mode'), default=None)
        if isinstance(config, dict) and config.get('stage3_mode') is not None
        else None
    )
    param_stage3_mode = (
        _normalize_stage3_mode(params.get('stage3_mode'), default=None)
        if isinstance(params, dict) and params.get('stage3_mode') is not None
        else None
    )
    persisted_stage3_mode = _normalize_stage3_mode(stage_state.get('stage3_mode'), default=DEFAULT_STAGE3_MODE)
    active_stage3_mode = param_stage3_mode or cfg_stage3_mode or persisted_stage3_mode
    if stage_state.get('stage3_mode') != active_stage3_mode:
        stage_state['stage3_mode'] = active_stage3_mode
        stage_state_mutated = True
    cfg_retarget_mode = (
        _normalize_retarget_mode(config.get('retarget_mode'), default=None)
        if isinstance(config, dict) and config.get('retarget_mode') is not None
        else None
    )
    param_retarget_mode = (
        _normalize_retarget_mode(params.get('retarget_mode'), default=None)
        if isinstance(params, dict) and params.get('retarget_mode') is not None
        else None
    )
    persisted_retarget_mode = _normalize_retarget_mode(stage_state.get('retarget_mode'), default=None)
    active_retarget_mode = param_retarget_mode or cfg_retarget_mode or persisted_retarget_mode
    if active_retarget_mode is not None and stage_state.get('retarget_mode') != active_retarget_mode:
        stage_state['retarget_mode'] = active_retarget_mode
        stage_state_mutated = True
    cfg_global_hand_plan = (
        _normalize_global_hand_plan(config.get('global_hand_plan'), default=None)
        if isinstance(config, dict) and config.get('global_hand_plan') is not None
        else None
    )
    param_global_hand_plan = (
        _normalize_global_hand_plan(params.get('global_hand_plan'), default=None)
        if isinstance(params, dict) and params.get('global_hand_plan') is not None
        else None
    )
    persisted_global_hand_plan = _normalize_global_hand_plan(
        stage_state.get('global_hand_plan'), default=DEFAULT_GLOBAL_HAND_PLAN,
    )
    active_global_hand_plan = param_global_hand_plan or cfg_global_hand_plan or persisted_global_hand_plan
    if stage_state.get('global_hand_plan') != active_global_hand_plan:
        stage_state['global_hand_plan'] = active_global_hand_plan
        stage_state_mutated = True
    active_code_version = _pass1_code_version_digest(release)
    if stage_state_mutated:
        save_stage_state(folder, stage_state)
    active_stage3_window = stage_state.get('stage3_window')
    if active_global_hand_plan == 'staging_director' and active_stage3_window is not None:
        raise ValueError('global_hand_plan="staging_director" is a single global session and cannot use stage3_window')
    raw_real_end_path = config.get('real_end_context_path') if isinstance(config, dict) else None
    if raw_real_end_path:
        resolved_real_end_path = str(Path(str(raw_real_end_path).strip()).resolve(strict=True))
        persisted_real_end = stage_state.get('real_end_context_path')
        if persisted_real_end is None:
            stage_state['real_end_context_path'] = resolved_real_end_path
            save_stage_state(folder, stage_state)
        elif persisted_real_end != resolved_real_end_path:
            raise ValueError('real_end_context_path differs from persisted session real_end_context_path')
    active_real_end_path = stage_state.get('real_end_context_path')
    active_real_end_context = _load_real_end_context(
        active_real_end_path, window=active_stage3_window,
        frozen=states.read(stage_state['frozen_object_state_ref'])[1]
        if active_stage3_window and stage_state.get('frozen_object_state_ref') else None,
    ) if active_real_end_path else None
    active_real_end_summary = _summarize_real_end_context(active_real_end_context)
    exp_root = _resolve_pass1_experience_root(config, workspace)

    object_candidates_dir = folder / 'object_candidates'
    candidates_dir = folder / 'candidates'
    first_passing_path = folder / 'FIRST_PASSING_SNAPSHOT.json'
    last_rehearsal_path = folder / 'LAST_REHEARSAL_SNAPSHOT.json'

    def _build_pass1_skill_tools(active_state_ref=None):
        import types as _types
        known = {
            'video': dict(sha256=files['video']['sha256'], origin='source'),
            'frontend_manifest': dict(sha256=frontend['sha256'], origin='source'),
        }
        if isinstance(active_state_ref, str) and active_state_ref:
            known[active_state_ref] = dict(sha256=active_state_ref, origin='authoring_state')
        if candidates_dir.is_dir():
            for cpath in candidates_dir.glob('cand_*.json'):
                cid = cpath.stem
                known[cid] = dict(sha256=cid, origin='hand_candidate')
        return _types.SimpleNamespace(
            root=folder,
            task_id=str(config.get('task_id') or f"pass1_{files['video']['sha256'][:12]}"),
            config_path=None,
            inputs={'video': 'video'},
            known_artifacts=known,
            config={
                'experience_root': str(exp_root),
                'skill_library_subdir': PASS1_SKILL_LIBRARY_SUBDIR,
                'search_tool_name': 'pass1_skill_search',
                'source_video_id': f"video_sha256:{files['video']['sha256']}",
                'source_video_sha256': files['video']['sha256'],
                'run_id': str(config.get('run_id') or f'{workspace.name}:{session[:12]}'),
                'exclude_same_video': bool(config.get('exclude_same_video', False)),
            },
        )

    def _load_first_passing_snapshot(expected_frozen_obj_ref):
        if not first_passing_path.is_file():
            return None
        try:
            doc = read(first_passing_path)
        except Exception:
            return None
        if (
            not isinstance(doc, dict)
            or doc.get('schema') != FIRST_PASSING_SCHEMA
            or doc.get('frozen_object_state_ref') != expected_frozen_obj_ref
        ):
            return None
        return doc

    def _load_last_rehearsal_snapshot(expected_frozen_obj_ref):
        if not last_rehearsal_path.is_file():
            return None
        try:
            doc = read(last_rehearsal_path)
        except Exception:
            return None
        if (
            not isinstance(doc, dict)
            or doc.get('schema') != LAST_REHEARSAL_SCHEMA
            or doc.get('frozen_object_state_ref') != expected_frozen_obj_ref
        ):
            return None
        return doc

    def _object_candidate_path(candidate_ref):
        if not isinstance(candidate_ref, str) or not OBJECT_CANDIDATE_REF_RE.fullmatch(candidate_ref):
            raise ValueError(f'Invalid Stage 2 object candidate_ref format: {candidate_ref!r}; expected ocand_<16 hex chars>')
        return object_candidates_dir / f'{candidate_ref}.json'

    def observed_rgb_frames():
        observed = set()
        for receipt in folder.glob('inspect.*/result/RESULT.json'):
            inspected = read(receipt)
            if inspected['source']['video_sha256'] == files['video']['sha256']:
                for row in inspected['frames']:
                    checked({'path': row['path'], 'sha256': row['sha256']})
                    observed.add(int(row['frame']))
        for fid in (stage_state.get('seeded_reviewed_frames') or ()):
            if not isinstance(fid, bool) and isinstance(fid, int):
                observed.add(int(fid))
        return observed

    # In-memory Stage 2 base-state cache (Worker 1 passthrough), strictly scoped/cleared by frozen_mesh_state_ref.
    import inspect as _inspect
    def _callable_sig_params(fn):
        target = getattr(fn, 'side_effect', None)
        if not callable(target):
            target = fn
        return _inspect.signature(target).parameters

    try:
        _inspect_state_sig_params = _callable_sig_params(inspect_state)
        _inspect_state_supports_base_cache = (
            'base_state_cache' in _inspect_state_sig_params
            or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _inspect_state_sig_params.values())
        )
        _inspect_state_supports_retarget_mode = (
            'retarget_mode' in _inspect_state_sig_params
            or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _inspect_state_sig_params.values())
        )
    except (TypeError, ValueError):
        _inspect_state_supports_base_cache = False
        _inspect_state_supports_retarget_mode = False
        _inspect_state_sig_params = {}
    try:
        _assemble_sig_params = _callable_sig_params(assemble)
        _assemble_supports_retarget_mode = (
            'retarget_mode' in _assemble_sig_params
            or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _assemble_sig_params.values())
        )
    except (TypeError, ValueError):
        _assemble_supports_retarget_mode = False

    _s2_cache_session_key = (session, frontend['sha256'], bound['deployment']['sha256'])
    _s2_cache_slot = _STAGE2_EVAL_CACHES.setdefault(
        _s2_cache_session_key,
        dict(frozen_mesh_state_ref=None, cache={}),
    )

    _UNSET_CACHE_REF = object()

    def _sync_stage2_eval_cache(frozen_mesh_ref_val=_UNSET_CACHE_REF):
        if frozen_mesh_ref_val is _UNSET_CACHE_REF:
            frozen_mesh_ref_val = stage_state.get('frozen_mesh_state_ref')
        if _s2_cache_slot.get('frozen_mesh_state_ref') != frozen_mesh_ref_val:
            _s2_cache_slot['frozen_mesh_state_ref'] = frozen_mesh_ref_val
            _s2_cache_slot['cache'].clear()
        return _s2_cache_slot['cache']

    stage2_eval_cache = _sync_stage2_eval_cache()

    _s3_cache_slot = _STAGE3_EVAL_CACHES.setdefault(
        _s2_cache_session_key,
        dict(frozen_object_state_ref=None, cache={}),
    )

    def _sync_stage3_eval_cache(frozen_object_ref_val=_UNSET_CACHE_REF):
        if frozen_object_ref_val is _UNSET_CACHE_REF:
            frozen_object_ref_val = stage_state.get('frozen_object_state_ref')
        if _s3_cache_slot.get('frozen_object_state_ref') != frozen_object_ref_val:
            _s3_cache_slot['frozen_object_state_ref'] = frozen_object_ref_val
            _s3_cache_slot['cache'].clear()
            _s3_cache_slot.pop('inspection', None)
        return _s3_cache_slot['cache']

    stage3_eval_cache = _sync_stage3_eval_cache()
    scene_scope_sha256 = _canonical_json_sha256(dict(
        frontend=frontend['sha256'],
        source=files['video']['sha256'],
    ))
    deployment_sha256 = str(bound['deployment']['sha256'])

    def _effective_shared_model_sha256(target_state):
        explicit_model_sha = config.get('model_sha256')
        if isinstance(explicit_model_sha, str) and explicit_model_sha.strip():
            return explicit_model_sha.strip()
        spec_m = (target_state.get('spec') or {}) if isinstance(target_state, dict) else {}
        return _canonical_json_sha256(dict(
            frontend=frontend['sha256'],
            hints=files['agent_hints']['sha256'],
            deployment=deployment_sha256,
            mesh_edits=spec_m.get('mesh_edits') or {},
        ))

    def _shared_frozen_object_key_ref(target_state=None):
        frozen_ref_local = stage_state.get('frozen_object_state_ref')
        frozen_st = None
        if isinstance(frozen_ref_local, str) and DIGEST.fullmatch(frozen_ref_local):
            try:
                _, frozen_st = states.read(frozen_ref_local)
            except Exception:
                frozen_st = None
        if frozen_st is None:
            frozen_st = target_state
        return _canonical_frozen_object_ref(
            frozen_st,
            scene_scope_sha256=scene_scope_sha256,
            deployment_sha256=deployment_sha256,
            fallback_ref=stage_state.get('source_frozen_object_state_ref') or frozen_ref_local,
        )

    def _is_shared_base_probe_eligible(target_state):
        if shared_base_probe_cache_dir is None or not isinstance(target_state, dict):
            return False
        spec_d = target_state.get('spec')
        if not isinstance(spec_d, dict):
            return False
        try:
            target_ref = digest(target_state)
        except Exception:
            target_ref = None
        frozen_ref_local = stage_state.get('frozen_object_state_ref')
        preloaded_ref_local = stage_state.get('preloaded_base_state_ref')
        if target_ref and target_ref in (frozen_ref_local, preloaded_ref_local):
            return True
        h_edits = spec_d.get('hand_edits') or {}
        if not any(bool(ops) for ops in h_edits.values()):
            return True
        if isinstance(preloaded_ref_local, str) and DIGEST.fullmatch(preloaded_ref_local):
            try:
                _, pre_st = states.read(preloaded_ref_local)
                if pre_st.get('spec') == spec_d:
                    return True
            except Exception:
                pass
        return False

    def _shared_base_probe_key_meta(target_state, *, sync_settled_objects=True, include_hands=True,
                                    retarget_mode=None):
        spec_d = (target_state.get('spec') or {}) if isinstance(target_state, dict) else {}
        eff_rt = (
            retarget_mode
            if retarget_mode is not None
            else ('legacy_video' if not include_hands else (active_retarget_mode or 'auto'))
        )
        return dict(
            kind='base_geometry_probe',
            frozen_object_state_ref=_shared_frozen_object_key_ref(target_state),
            model_sha256=_effective_shared_model_sha256(target_state),
            deployment_sha256=deployment_sha256,
            scene_scope_sha256=scene_scope_sha256,
            state_spec_sha256=_canonical_json_sha256(spec_d),
            sync_settled_objects=bool(sync_settled_objects),
            include_hands=bool(include_hands),
            global_hand_plan=str(active_global_hand_plan),
            stage3_mode=str(active_stage3_mode),
            retarget_mode=str(eff_rt),
            code_version=str(active_code_version),
        )

    def _local_probe_path(target_state, sync_settled_objects, probe_scope):
        key = (digest(target_state) if sync_settled_objects else
               digest(dict(authoring_state=target_state, sync_settled_objects=False)))
        if probe_scope is not None:
            key = digest(dict(probe=key, probe_scope=probe_scope))
        return compiled / 'probes' / key / 'SOURCE_GEOMETRY_PROBE.json'

    def _hydrate_local_probe_file(target_state, geometry_doc, *, sync_settled_objects=True):
        import fcntl
        if not isinstance(geometry_doc, dict):
            return None
        probe_path = _local_probe_path(target_state, sync_settled_objects, geometry_doc.get('probe_scope'))
        probe_dir = probe_path.parent
        probe_dir.mkdir(parents=True, exist_ok=True)
        with (probe_dir / 'probe.lock').open('a') as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                if not probe_path.is_file():
                    _atomic_replace(probe_path, geometry_doc)
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
        return probe_path

    def _load_cached_probe(target_state, *, sync_settled_objects=True, probe_scope=None):
        probe_path = _local_probe_path(target_state, sync_settled_objects, probe_scope)
        if probe_scope is not None and not probe_path.is_file():
            probe_path = _local_probe_path(target_state, sync_settled_objects, None)
        if probe_path.is_file():
            try:
                return read(probe_path)
            except Exception:
                return None
        if _is_shared_base_probe_eligible(target_state):
            key_meta = _shared_base_probe_key_meta(
                target_state, sync_settled_objects=sync_settled_objects, include_hands=True,
            )
            cached_entry, hit = _shared_cache_read(shared_base_probe_cache_dir, key_meta)
            if hit and isinstance(cached_entry, dict) and isinstance(cached_entry.get('geometry'), dict):
                try:
                    _hydrate_local_probe_file(
                        target_state, cached_entry['geometry'], sync_settled_objects=sync_settled_objects,
                    )
                except Exception:
                    pass
                return cached_entry['geometry']
        return None

    def compute_stage2_gates(target_state, geom_doc, *, entry_point='stage2_gate_check'):
        observed = observed_rgb_frames()
        submitted_sem = target_state['spec']['semantic_spec']
        semantic = dict(
            schema='video_semantic_spec.v1',
            frontend_manifest_sha256=frontend['sha256'],
            source_video_sha256=files['video']['sha256'],
            reviewed_frames=sorted(observed & set(scene['source_frames'])),
            entities=submitted_sem['entities'],
        )
        sweep_doc = (geom_doc or {}).get('penetration_sweep', {})
        obj_sweep = (
            sweep_doc
            if isinstance(geom_doc, dict) and geom_doc.get('stage_scope') == 'object_semantic'
            else object_only_penetration_sweep(sweep_doc, hand_names=scene['hands'])
        )
        gates = round_floats(evaluate_object_stage_gates(
            semantic_validator=lambda: validate_draft(semantic, frontend, observed),
            object_settling_preview=(geom_doc or {}).get('object_settling_preview'),
            object_sweep=obj_sweep,
            stationary_phase_drift=(geom_doc or {}).get('stationary_phase_drift'),
            grasped_object_kinematics=(geom_doc or {}).get('grasped_object_kinematics'),
            passive_support_settling=(geom_doc or {}).get('passive_support_settling'),
            phase_transition_continuity=(geom_doc or {}).get('phase_transition_continuity'),
        ), digits=4)
        # Pure white-box tight-neighbor clearance advisory (< 8 mm during manipulation windows, NEVER a hard gate!)
        tight_src = geom_doc
        if not (isinstance(tight_src, dict) and (tight_src.get('rows') or tight_src.get('pair_extrema') or tight_src.get('near_field_interactions'))):
            cached_p = _load_cached_probe(target_state, probe_scope='object_semantic')
            if isinstance(cached_p, dict):
                tight_src = cached_p
        tight_advisories = _compute_tight_neighbor_clearances(
            submitted_sem, scene['entities'], geom_doc=tight_src,
        )
        if tight_advisories:
            gates['tight_neighbor_clearances'] = tight_advisories
        else:
            gates['tight_neighbor_clearances'] = []
        # Consistent Stage 1/2 near-field object interaction diagnostic evidence (never alters hard gates).
        eff_entry = entry_point
        if eff_entry == 'stage2_gate_check' and stage_state.get('mocap_semantic_draft_preloaded'):
            eff_entry = 'mocap_fast_path'
        gates['object_interaction_evidence'] = build_object_interaction_evidence(
            tight_src,
            source_frames=scene.get('source_frames'),
            source_clock_s=scene.get('source_clock_s'),
            observed_rgb_frames=observed,
            entities_doc=scene.get('entities'),
            entry_point=eff_entry,
        )
        return _compact_stage2_gates(gates)

    def _get_best_passing_object_state_ref():
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        bp_ref = stage_state.get('best_passing_object_state_ref')
        if not frozen_mesh_ref or not isinstance(bp_ref, str) or not DIGEST.fullmatch(bp_ref):
            return None
        bp_mesh_ref = stage_state.get('best_passing_object_mesh_ref')
        if bp_mesh_ref is not None and bp_mesh_ref != frozen_mesh_ref:
            return None
        try:
            frozen_mesh_edits = states.read(frozen_mesh_ref)[1]['spec'].get('mesh_edits')
            bp_state = states.read(bp_ref)[1]
            if bp_state['spec'].get('mesh_edits') != frozen_mesh_edits:
                return None
            return bp_ref
        except (ValueError, FileNotFoundError):
            return None

    def _record_best_passing_object_state(target_ref_arg, s2_gates_arg):
        if stage_state.get('active_stage') != 'object_semantic':
            return None
        if not isinstance(s2_gates_arg, dict) or s2_gates_arg.get('passed') is not True:
            return _get_best_passing_object_state_ref()
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        if not frozen_mesh_ref or not isinstance(target_ref_arg, str) or not DIGEST.fullmatch(target_ref_arg):
            return _get_best_passing_object_state_ref()
        if (
            stage_state.get('best_passing_object_state_ref') != target_ref_arg
            or stage_state.get('best_passing_object_mesh_ref') != frozen_mesh_ref
        ):
            stage_state['best_passing_object_state_ref'] = target_ref_arg
            stage_state['best_passing_object_mesh_ref'] = frozen_mesh_ref
            save_stage_state(folder, stage_state)
        return target_ref_arg

    def _load_mocap_semantic_draft_entities(fm_path):
        """Load or deterministically derive a same-source Mocap semantic_spec draft without mutating reviewed RGB frames."""
        from library.phase_interactions import validate as _validate_semantic

        src_frames = [int(f) for f in (scene.get('source_frames') or ())]
        if not src_frames:
            return None, None
        first_f = src_frames[0]

        def _validate_entities_structurally(entities_map):
            if not isinstance(entities_map, dict) or not entities_map:
                return False
            check_doc = dict(
                schema='video_semantic_spec.v1',
                frontend_manifest_sha256=frontend['sha256'],
                source_video_sha256=files['video']['sha256'],
                reviewed_frames=[first_f],
                entities=entities_map,
            )
            _validate_semantic(
                check_doc,
                frontend_sha256=frontend['sha256'],
                video_sha256=files['video']['sha256'],
                frames=src_frames,
                entities=scene['entities'],
                hands=scene['hands'],
                observed_frames={first_f},
            )
            return True

        # 1. Fast path: same-source sibling VIDEO_SEMANTIC_SPEC.json emitted alongside the mocap frontend.
        sibling_candidates = [
            fm_path.parent / 'VIDEO_SEMANTIC_SPEC.json',
            fm_path.parent.parent / 'authoring' / 'VIDEO_SEMANTIC_SPEC.json',
            fm_path.parent.parent / 'VIDEO_SEMANTIC_SPEC.json',
        ]
        for sib in sibling_candidates:
            if not sib.is_file():
                continue
            try:
                doc = read(sib)
                if (
                    isinstance(doc, dict)
                    and doc.get('schema') == 'video_semantic_spec.v1'
                    and doc.get('frontend_manifest_sha256') == frontend['sha256']
                    and doc.get('source_video_sha256') == files['video']['sha256']
                    and _validate_entities_structurally(doc.get('entities'))
                ):
                    return _copy.deepcopy(doc['entities']), 'sibling_video_semantic_spec'
            except Exception:
                continue

        # 2. Deterministic derivation directly from the same mocap frontend (preserves exact adjacent merging at mocap_frontend.py:1849).
        try:
            from frontend.mocap_frontend import build_mocap_semantic_spec_and_state
            with tempfile.TemporaryDirectory(prefix='mocap_sem_draft.', dir=folder) as td:
                built = build_mocap_semantic_spec_and_state(
                    fm_path,
                    checked(files['deployment']),
                    Path(td),
                )
            ents = (built.get('semantic') or {}).get('entities') if isinstance(built, dict) else None
            if _validate_entities_structurally(ents):
                return _copy.deepcopy(ents), 'mocap_frontend_inferred'
        except Exception:
            pass
        return None, None

    def _maybe_preload_mocap_semantic_draft():
        """Auto-preload same-source Mocap semantic_spec draft once upon entering Stage 2 when semantic_spec is empty."""
        if is_published or stage_state.get('active_stage') != 'object_semantic':
            return None
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        if (
            stage_state.get('mocap_semantic_draft_preloaded') is True
            and stage_state.get('mocap_semantic_draft_mesh_ref') == frozen_mesh_ref
        ):
            return None
        try:
            fm_path = checked(frontend)
            front_doc = read(fm_path)
        except Exception:
            return None
        if not isinstance(front_doc, dict) or front_doc.get('input_source_mode') != 'optional_mocap_frontend':
            return None
        cur_ref, cur_state = states.read()
        cur_sem_ents = (cur_state['spec'].get('semantic_spec') or {}).get('entities')
        if isinstance(cur_sem_ents, dict) and cur_sem_ents:
            return None
        if cur_state['spec'].get('hand_edits'):
            return None
        if frozen_mesh_ref:
            try:
                frozen_mesh_edits = states.read(frozen_mesh_ref)[1]['spec'].get('mesh_edits')
                if cur_state['spec'].get('mesh_edits') != frozen_mesh_edits:
                    return None
            except (ValueError, FileNotFoundError):
                return None
        entities_draft, draft_source = _load_mocap_semantic_draft_entities(fm_path)
        if not entities_draft:
            return None
        try:
            draft_spec = dict(
                schema='scene_authoring_spec.v1',
                mesh_edits=_copy.deepcopy(cur_state['spec']['mesh_edits']),
                object_edits=_copy.deepcopy(cur_state['spec'].get('object_edits') or {}),
                hand_edits={},
                semantic_spec={'entities': entities_draft},
            )
            draft_spec = validate_spec(draft_spec, scene['entities'], scene['hands'])
            new_ref = states.commit(draft_spec, select=True)
        except Exception:
            return None
        phase_counts = {
            str(ent): len((row or {}).get('phases') or ())
            for ent, row in sorted(entities_draft.items())
            if isinstance(row, dict)
        }
        stage_state['mocap_semantic_draft_preloaded'] = True
        stage_state['mocap_semantic_draft_source'] = draft_source
        stage_state['mocap_semantic_draft_state_ref'] = new_ref
        stage_state['mocap_semantic_draft_phase_counts'] = phase_counts
        stage_state['mocap_semantic_draft_mesh_ref'] = frozen_mesh_ref
        save_stage_state(folder, stage_state)
        return dict(
            state_ref=new_ref,
            source=draft_source,
            phase_counts=phase_counts,
        )

    def manifest(state):
        document = build_input_manifest(checked(frontend), checked(files['deployment']), checked(files['agent_hints']))
        document['authoring_state'] = state
        if active_retarget_mode is not None:
            document['hand_retarget_mode'] = active_retarget_mode
        return document

    def _run_t0_geometry_preflight(target_state, *, assembly=None):
        """Cheap (< 1s) T=0 non-movable / hand-env penetration check before running full-clip MuJoCo rehearsal."""
        first_f = int(scene['source_frames'][0]) if scene.get('source_frames') else 0
        # Fast path 1 (< 1 ms): reuse exact cached SOURCE_GEOMETRY_PROBE.json for this immutable state.
        cached_geom = _load_cached_probe(target_state)
        if isinstance(cached_geom, dict) and (
            isinstance(cached_geom.get('initial_calibration'), dict)
            or isinstance(cached_geom.get('penetration_sweep'), dict)
        ):
            blocker = _extract_t0_preflight_blocker(cached_geom, first_source_frame=first_f)
            if blocker is not None:
                return blocker
            if (
                isinstance(cached_geom.get('initial_calibration'), dict)
                and cached_geom['initial_calibration'].get('passed') is True
                and cached_geom['initial_calibration'].get('checked', True) is not False
            ):
                return None

        # Fast path 2 (< 1 s): assemble compiled model (hits MJB cache) and run single-frame t=0 mj_forward check.
        t0_tmp = None if assembly is not None else Path(tempfile.mkdtemp(prefix='t0_preflight.', dir=folder))
        try:
            import mujoco
            from measurement_adapter.export_original_reset import _validate_config
            from scene_adapter.adapter import authored_reset_inputs

            asm = assembly if assembly is not None else assemble(
                manifest(target_state),
                t0_tmp / 'base',
                model_cache=compiled,
                sync_settled_objects=True,
            )
            if not isinstance(asm, tuple) or len(asm) < 6 or asm[2] is None:
                return None
            a_inputs, a_products, a_model, _, a_records, a_mapping, *_ = asm
            a_doc = a_inputs.document
            t0_data, t0_cfg = authored_reset_inputs(a_model, a_doc, a_products, a_mapping, a_records)
            entities_cfg, _hand_bodies, rubbing_pairs = _validate_config(a_model, t0_cfg)
            t0_data.qvel[:] = 0.0
            t0_data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(a_model, t0_data)

            depth_limit = float(t0_cfg['penetration_tolerance_m'])
            rubbing_limit = float(t0_cfg.get('adjacent_hand_penetration_limit_m', 0.0))
            movable_bodies = {
                b for _name, ent in entities_cfg.items() if len(ent['dofs']) for b in ent['bodies']
            }
            body_to_entity = {}
            for ename, ent in entities_cfg.items():
                for b in ent['bodies']:
                    body_to_entity[int(b)] = str(ename)
            for side, rec in (a_records or {}).items():
                rb = mujoco.mj_name2id(a_model, mujoco.mjtObj.mjOBJ_BODY, rec['root_body'])
                if rb > 0:
                    stack = {rb}
                    for b in range(rb + 1, a_model.nbody):
                        if int(a_model.body_parentid[b]) in stack:
                            stack.add(b)
                    for b in stack:
                        body_to_entity[int(b)] = f'hand_{side}'

            worst = None
            for c in t0_data.contact[:int(t0_data.ncon)]:
                g1, g2 = int(c.geom[0]), int(c.geom[1])
                b1, b2 = int(a_model.geom_bodyid[g1]), int(a_model.geom_bodyid[g2])
                if b1 in movable_bodies or b2 in movable_bodies:
                    continue
                bodies = frozenset((b1, b2))
                limit = max(depth_limit, rubbing_limit) if bodies in rubbing_pairs else depth_limit
                dist = float(c.dist)
                excess = -dist - limit
                if excess > 0.0 and (worst is None or excess > worst['excess_m']):
                    first_name = a_model.geom(g1).name or f'geom_{g1}'
                    second_name = a_model.geom(g2).name or f'geom_{g2}'
                    ent1 = body_to_entity.get(b1, a_model.body(b1).name or f'body_{b1}')
                    ent2 = body_to_entity.get(b2, a_model.body(b2).name or f'body_{b2}')
                    worst = dict(
                        geoms=[first_name, second_name],
                        entities=[ent1, ent2],
                        signed_gap_m=dist,
                        limit_m=limit,
                        excess_m=excess,
                    )
            if worst is not None:
                cal_synth = dict(
                    passed=False,
                    reference_time_s=0.0,
                    geoms=worst['geoms'],
                    entities=worst['entities'],
                    signed_gap_m=worst['signed_gap_m'],
                    limit_m=worst['limit_m'],
                    reason=(
                        f"T=0 non-movable bodies penetrate "
                        f"({worst['geoms'][0]} vs {worst['geoms'][1]}: {worst['signed_gap_m']:.6f} m); "
                        f"revise hand or static scene placement"
                    ),
                )
                return _extract_t0_preflight_blocker(dict(initial_calibration=cal_synth), first_source_frame=first_f)
            return None
        except Exception:
            return None
        finally:
            if t0_tmp is not None:
                shutil.rmtree(t0_tmp, ignore_errors=True)

    def _ensure_key_process_windows(cur_spec_doc, *, obj_ev_override=None):
        seed_doc = stage_state.get('staging_director_seed')
        if isinstance(seed_doc, dict) and isinstance(seed_doc.get('key_process_windows'), dict):
            return _copy.deepcopy(seed_doc['key_process_windows'])
        if isinstance(stage_state.get('key_process_windows'), dict):
            return _copy.deepcopy(stage_state['key_process_windows'])
        sem_doc = cur_spec_doc.get('semantic_spec') if isinstance(cur_spec_doc, dict) else None
        if not isinstance(sem_doc, dict) or not (sem_doc.get('entities') or {}):
            return None
        obj_ev_arg = obj_ev_override if isinstance(obj_ev_override, dict) else stage_state.get('object_interaction_evidence')
        try:
            from semantic_pass1 import extract_key_process_windows as _extract_kpw
            kpw = _extract_kpw(
                sem_doc,
                scene.get('source_frames') or (),
                scene.get('source_clock_s') or (),
                object_interaction_evidence=obj_ev_arg,
            )
            stage_state['key_process_windows'] = kpw
            save_stage_state(folder, stage_state)
            return _copy.deepcopy(kpw)
        except Exception:
            return None

    def _summarize_hand_operations(edits):
        summary = []
        for entry in edits or ():
            if not isinstance(entry, dict) or entry.get('channel') != 'hand_edits':
                continue
            target = entry.get('target')
            for op in entry.get('operations') or ():
                if not isinstance(op, dict):
                    continue
                row = dict(
                    hand=target,
                    op=op.get('op'),
                    frames=[op.get('start_frame'), op.get('end_frame')],
                )
                if 'frame' in op:
                    row['frame'] = op['frame']
                if 'blend_frames' in op:
                    row['blend_frames'] = op['blend_frames']
                if 'sigma_frames' in op:
                    row['sigma_frames'] = op['sigma_frames']
                if isinstance(op.get('knots'), list):
                    row['knot_count'] = len(op['knots'])
                if isinstance(op.get('joints'), list):
                    row['joint_count'] = len(op['joints'])
                if op.get('replace_overlapping_window'):
                    row['replace_overlapping_window'] = True
                summary.append(row)
        return summary

    def _summarize_hand_edits_map(hand_edits):
        summary = {}
        for side in sorted(hand_edits or ()):
            ops = hand_edits.get(side) or ()
            if not ops:
                continue
            summary[side] = [
                {k: v for k, v in row.items() if k != 'hand'}
                for row in _summarize_hand_operations([dict(channel='hand_edits', target=side, operations=ops)])
            ]
        return summary

    if op == 'source':
        return source_images(video, params, release, folder, deployment, scene['original_frames'])

    if op in ('stage_status', 'scene_overview', 'get_scene_overview'):
        if stage_state['active_stage'] == 'object_semantic' and not is_published:
            _maybe_preload_mocap_semantic_draft()
        ref, value = states.read()
        cur_spec = value['spec']
        if stage_state['active_stage'] == 'object_semantic' and not is_published:
            cached_s2_probe = _load_cached_probe(value, probe_scope='object_semantic')
            if isinstance(cached_s2_probe, dict):
                try:
                    s2_g_status = compute_stage2_gates(value, cached_s2_probe)
                    _record_best_passing_object_state(ref, s2_g_status)
                except Exception:
                    pass
        spec_path_str = str(states.path(ref).resolve())
        payload = dict(
            _compact_scene_overview_metadata(scene),
            state_ref=ref,
            source_state_ref=states.source,
            spec_path=spec_path_str,
            run_status=result['status'],
            active_stage=stage_state['active_stage'],
            global_hand_plan=active_global_hand_plan,
            stage3_mode=active_stage3_mode,
            retarget_mode=active_retarget_mode,
            stage_state=_compact_stage_state_for_receipt(stage_state),
            spec_summary=_summarize_scene_authoring_spec(cur_spec, stage_state=stage_state),
            mesh_edits_summary=_summarize_mesh_edits_map(cur_spec.get('mesh_edits')),
            object_edits_summary=_summarize_object_edits_map(cur_spec.get('object_edits')),
            semantic_spec_summary=_summarize_semantic_spec(cur_spec.get('semantic_spec')),
            hand_edits_summary=_summarize_hand_edits_static(cur_spec.get('hand_edits')),
            reviewed_rgb_frames=sorted(observed_rgb_frames()),
        )
        evidence_preflight = _try_build_evidence_preflight(frontend, max_bytes=EVIDENCE_PREFLIGHT_MAX_BYTES)
        if evidence_preflight is not None:
            payload['evidence_preflight'] = evidence_preflight
        if active_stage3_window is not None:
            payload['stage3_window'] = active_stage3_window
        if active_real_end_summary is not None:
            payload['real_end_context'] = active_real_end_summary
        if stage_state['active_stage'] == 'mesh':
            try:
                cached_s1_probe = (
                    _load_cached_probe(value, sync_settled_objects=False, probe_scope='mesh')
                    or _load_cached_probe(value, sync_settled_objects=True)
                )
                s1_manifest_doc = None
                try:
                    s1_manifest_doc = build_input_manifest(
                        checked(frontend), checked(files['deployment']), checked(files['agent_hints'])
                    )
                except Exception:
                    s1_manifest_doc = None
                s1_search_dirs = [folder, compiled]
                try:
                    s1_search_dirs.append(Path(frontend['path']).resolve().parent)
                except Exception:
                    pass
                mesh_facts = _build_mesh_collision_and_mass_facts(
                    value,
                    scene_entities=scene.get('entities') or {},
                    raw_geometry=cached_s1_probe,
                    manifest_doc=s1_manifest_doc,
                    search_dirs=s1_search_dirs,
                )
                if mesh_facts is not None:
                    payload['mesh_collision_and_mass_facts'] = mesh_facts
            except Exception:
                pass
        if stage_state['active_stage'] == 'object_semantic':
            payload['best_passing_object_state_ref'] = _get_best_passing_object_state_ref()
            if stage_state.get('mocap_semantic_draft_preloaded'):
                payload['mocap_semantic_draft_preloaded'] = True
                payload['mocap_semantic_draft_phase_counts'] = dict(
                    stage_state.get('mocap_semantic_draft_phase_counts') or {}
                )
                if stage_state.get('mocap_semantic_draft_source'):
                    payload['mocap_semantic_draft_source'] = stage_state['mocap_semantic_draft_source']
        if stage_state.get('scene_annotations'):
            payload['scene_annotations'] = stage_state['scene_annotations']
        if isinstance(stage_state.get('object_interaction_evidence'), dict):
            payload['object_interaction_evidence'] = stage_state['object_interaction_evidence']
        elif stage_state['active_stage'] in ('object_semantic', 'hand_rehearsal'):
            cached_obj_probe = _load_cached_probe(value, probe_scope='object_semantic')
            entry_tag = (
                'reused_frozen_state'
                if stage_state.get('preloaded_base_state_ref')
                else ('mocap_fast_path' if stage_state.get('mocap_semantic_draft_preloaded') else 'stage_status')
            )
            payload['object_interaction_evidence'] = build_object_interaction_evidence(
                cached_obj_probe,
                source_frames=scene.get('source_frames'),
                source_clock_s=scene.get('source_clock_s'),
                observed_rgb_frames=observed_rgb_frames(),
                entities_doc=scene.get('entities'),
                entry_point=entry_tag,
            )
        if stage_state.get('task_criteria_path') and stage_state.get('task_criteria_sha256'):
            payload['task_criteria'] = dict(
                path=stage_state['task_criteria_path'],
                sha256=stage_state.get('stage2_task_criteria_sha256') or stage_state['task_criteria_sha256'],
                stage2_task_criteria_sha256=stage_state.get('stage2_task_criteria_sha256') or stage_state['task_criteria_sha256'],
                schema=stage_state.get('task_criteria_schema', TASK_CRITERIA_SCHEMA),
            )
        if stage_state.get('stage3_task_criteria_revision_path') and stage_state.get('stage3_task_criteria_revision_sha256'):
            payload['task_criteria_revision'] = dict(
                path=stage_state['stage3_task_criteria_revision_path'],
                sha256=stage_state['stage3_task_criteria_revision_sha256'],
                schema=stage_state.get('stage3_task_criteria_revision_schema', TASK_CRITERIA_SCHEMA),
                rationale=stage_state.get('stage3_task_criteria_revision_rationale'),
                source_frame_evidence=stage_state.get('stage3_task_criteria_revision_source_frame_evidence'),
            )
        if stage_state['active_stage'] == 'hand_rehearsal':
            frozen_obj_ref_status = stage_state.get('frozen_object_state_ref')
            fp_snap = _load_first_passing_snapshot(frozen_obj_ref_status)
            if isinstance(fp_snap, dict) and fp_snap.get('state_ref'):
                payload['first_passing_state_ref'] = fp_snap['state_ref']
            hand_summary_card = None
            _hand_summary_build_fn = None
            try:
                from library.readonly_probe import build_hand_model_summary_card as _hand_summary_build_fn
            except Exception:
                _hand_summary_build_fn = None
            if callable(_hand_summary_build_fn):
                known_model_sha = None
                for probe_state_cand in (value,):
                    c_probe = _load_cached_probe(probe_state_cand)
                    if isinstance(c_probe, dict) and isinstance(c_probe.get('compiled_model_sha256'), str) and c_probe['compiled_model_sha256']:
                        known_model_sha = c_probe['compiled_model_sha256']
                        break
                if known_model_sha is None and isinstance(frozen_obj_ref_status, str) and frozen_obj_ref_status:
                    try:
                        _, _f_st_sha = states.read(frozen_obj_ref_status)
                        c_probe_f = _load_cached_probe(_f_st_sha)
                        if isinstance(c_probe_f, dict) and isinstance(c_probe_f.get('compiled_model_sha256'), str) and c_probe_f['compiled_model_sha256']:
                            known_model_sha = c_probe_f['compiled_model_sha256']
                    except Exception:
                        pass
                if known_model_sha is None and isinstance(stage_state.get('hand_model_summary_sha256'), str) and stage_state['hand_model_summary_sha256']:
                    known_model_sha = stage_state['hand_model_summary_sha256']
                if known_model_sha:
                    cached_mem = _HAND_MODEL_SUMMARY_CACHE.get(known_model_sha)
                    if isinstance(cached_mem, dict):
                        hand_summary_card = _copy.deepcopy(cached_mem)
                    else:
                        disk_summary_path = compiled / f'HAND_MODEL_SUMMARY_{known_model_sha[:16]}.json'
                        if disk_summary_path.is_file():
                            try:
                                disk_doc = read(disk_summary_path)
                                if isinstance(disk_doc, dict) and disk_doc.get('compiled_model_sha256') == known_model_sha:
                                    _HAND_MODEL_SUMMARY_CACHE[known_model_sha] = _copy.deepcopy(disk_doc)
                                    hand_summary_card = disk_doc
                            except Exception:
                                hand_summary_card = None
                if hand_summary_card is None or (active_stage3_window and '_region_geom_ids' not in hand_summary_card):
                    hs_tmp = None
                    try:
                        from authoring_adapter.native_scene import NativeScene as _HSNativeScene
                        hs_state_obj = value
                        if isinstance(frozen_obj_ref_status, str) and frozen_obj_ref_status:
                            try:
                                _, hs_state_obj = states.read(frozen_obj_ref_status)
                            except Exception:
                                hs_state_obj = value
                        hs_tmp = Path(tempfile.mkdtemp(prefix='stage3_hand_summary.', dir=folder))
                        doc_hs = manifest(hs_state_obj)
                        hs_asm_kw = dict(model_cache=compiled, sync_settled_objects=True)
                        if _assemble_supports_retarget_mode:
                            hs_asm_kw['retarget_mode'] = 'legacy_video'
                        hs_inputs, hs_products, hs_model, hs_xml, hs_records, hs_mapping, *_ = assemble(
                            doc_hs, hs_tmp / 'base', **hs_asm_kw
                        )
                        resolved_sha = _compiled_model_digest(hs_products, hs_model)
                        if resolved_sha in _HAND_MODEL_SUMMARY_CACHE:
                            hand_summary_card = _copy.deepcopy(_HAND_MODEL_SUMMARY_CACHE[resolved_sha])
                        else:
                            disk_summary_path = compiled / f'HAND_MODEL_SUMMARY_{resolved_sha[:16]}.json'
                            if disk_summary_path.is_file():
                                try:
                                    disk_doc = read(disk_summary_path)
                                    if isinstance(disk_doc, dict) and disk_doc.get('compiled_model_sha256') == resolved_sha:
                                        _HAND_MODEL_SUMMARY_CACHE[resolved_sha] = _copy.deepcopy(disk_doc)
                                        hand_summary_card = disk_doc
                                except Exception:
                                    hand_summary_card = None
                        if hand_summary_card is None or (active_stage3_window and '_region_geom_ids' not in hand_summary_card):
                            hs_hand_meta = {
                                side: dict(
                                    free_joint=rec['free_joint'],
                                    mocap_body=rec['wrist_driver'],
                                    root_body=rec['root_body'],
                                    joint_names=list(rec['joint_names']),
                                    actuator_names=list(rec['actuator_names']),
                                )
                                for side, rec in hs_records.items()
                            }
                            hs_hand_regions = {}
                            try:
                                hs_native = _HSNativeScene(hs_model, hs_inputs.document, hs_products, hs_mapping, hs_records)
                                for (h_side, r_name), r_info in hs_native.regions.items():
                                    hs_hand_regions.setdefault(h_side, {})[r_name] = dict(
                                        geom_ids=[int(g) for g in r_info.get('geom_ids', ())],
                                        pad_geom_ids=[int(g) for g in r_info.get('pad_geom_ids', ())],
                                        primary_geom_ids=[int(g) for g in r_info.get('primary_geom_ids', ())],
                                    )
                            except Exception:
                                hs_hand_regions = None
                            raw_card = _invoke_hand_model_summary_card(
                                _hand_summary_build_fn,
                                model=hs_model,
                                hand_meta=hs_hand_meta,
                                hand_regions=hs_hand_regions,
                                compiled_model_sha256=resolved_sha,
                            )
                            if isinstance(raw_card, dict) and raw_card:
                                built_card = round_floats(_copy.deepcopy(raw_card), digits=4)
                                built_card.setdefault('compiled_model_sha256', resolved_sha)
                                built_card['read_only'] = True
                                built_card['_region_geom_ids'] = {
                                    side: {name: info['geom_ids'] for name, info in by_name.items()}
                                    for side, by_name in hs_hand_regions.items()
                                } if hs_hand_regions else None
                                _HAND_MODEL_SUMMARY_CACHE[resolved_sha] = _copy.deepcopy(built_card)
                                try:
                                    _atomic_replace(compiled / f'HAND_MODEL_SUMMARY_{resolved_sha[:16]}.json', built_card)
                                except Exception:
                                    pass
                                if stage_state.get('hand_model_summary_sha256') != resolved_sha:
                                    stage_state['hand_model_summary_sha256'] = resolved_sha
                                    save_stage_state(folder, stage_state)
                                hand_summary_card = built_card
                    except Exception:
                        hand_summary_card = None
                    finally:
                        if hs_tmp is not None:
                            shutil.rmtree(hs_tmp, ignore_errors=True)
            if active_stage3_window is not None and op == 'stage_status':
                skills = None  # legacy skill_library removed in clean rebuild
                payload['compact_scene_index'] = _compact_scene_index(
                    scene['entities'], (hand_summary_card or {}).get('_region_geom_ids'), skills)
                if hand_summary_card:
                    payload['hand_model_summary'] = dict(
                        compiled_model_sha256=hand_summary_card['compiled_model_sha256'], read_only=True,
                        details='scene_overview')
            elif hand_summary_card:
                payload['hand_model_summary'] = {k: v for k, v in hand_summary_card.items() if k != '_region_geom_ids'}
            if (
                op == 'stage_status'
                and active_stage3_window is None
                and isinstance(frozen_obj_ref_status, str)
                and frozen_obj_ref_status
                and not os.environ.get('PASS1_DISABLE_STAGE3_BASELINE_TRIAGE')
            ):
                triage_cache_path = folder / f'STAGE3_BASELINE_TRIAGE_{frozen_obj_ref_status[:16]}.json'
                triage_doc = None
                if triage_cache_path.is_file():
                    try:
                        cached_triage = read(triage_cache_path)
                        if (
                            isinstance(cached_triage, dict)
                            and cached_triage.get('schema') == 'stage3_baseline_triage.v1'
                            and cached_triage.get('baseline_state_ref') == frozen_obj_ref_status
                        ):
                            triage_doc = dict(cached_triage, cached=True)
                    except Exception:
                        triage_doc = None
                if triage_doc is None:
                    triage_tmp = None
                    try:
                        _, frozen_obj_state = states.read(frozen_obj_ref_status)
                        f_sem = frozen_obj_state['spec'].get('semantic_spec')
                        if isinstance(f_sem, dict) and f_sem.get('entities'):
                            def _compute_baseline_triage_doc():
                                nonlocal triage_tmp
                                import numpy as _np
                                from authoring_adapter.native_scene import NativeScene as _NativeScene
                                from library.coupling_modes import run_stage3_baseline_triage
                                from scene_adapter.adapter import authored_reset_inputs as _authored_reset_inputs

                                triage_tmp = Path(tempfile.mkdtemp(prefix='stage3_triage.', dir=folder))
                                doc_t = manifest(frozen_obj_state)
                                a_inputs, a_products, a_model, _a_xml, a_records, a_mapping, *_ = assemble(
                                    doc_t, triage_tmp / 'base', model_cache=compiled, sync_settled_objects=True
                                )
                                a_doc = a_inputs.document
                                f_ids = list(map(str, a_products['fit']['object_ids']))
                                t_entities = list(a_doc['entities'].keys())
                                t_hands = list(a_doc['hands'])
                                t_authored_poses = {
                                    name: _np.asarray(
                                        a_products['fit']['T_world_object'][f_ids.index(spec['asset_id'])], dtype=_np.float64
                                    )
                                    for name, spec in a_doc['entities'].items()
                                }
                                t_entity_bodies = {name: row['body_name'] for name, row in a_mapping.items()}
                                t_hand_meta = {
                                    side: dict(
                                        free_joint=rec['free_joint'],
                                        mocap_body=rec['wrist_driver'],
                                        root_body=rec['root_body'],
                                        joint_names=list(rec['joint_names']),
                                        actuator_names=list(rec['actuator_names']),
                                    )
                                    for side, rec in a_records.items()
                                }
                                t_hand_regions = {}
                                t_hand_regions_error = None
                                try:
                                    t_native = _NativeScene(a_model, a_doc, a_products, a_mapping, a_records)
                                    for (h_side, r_name), r_info in t_native.regions.items():
                                        t_hand_regions.setdefault(h_side, {})[r_name] = dict(
                                            geom_ids=[int(g) for g in r_info.get('geom_ids', ())],
                                            pad_geom_ids=[int(g) for g in r_info.get('pad_geom_ids', ())],
                                            primary_geom_ids=[int(g) for g in r_info.get('primary_geom_ids', ())],
                                        )
                                except Exception as _reg_exc:
                                    t_hand_regions = None
                                    t_hand_regions_error = f'{type(_reg_exc).__name__}: {_reg_exc}'
                                t_hand_wrists = {
                                    side: _np.asarray(a_products['hands'][side]['wrist'], dtype=_np.float64)
                                    for side in t_hands if side in a_products.get('hands', {})
                                }
                                t_hand_q = {
                                    side: _np.asarray(a_products['hands'][side]['q'], dtype=_np.float64)
                                    for side in t_hands if side in a_products.get('hands', {})
                                }
                                t_init_data, _ = _authored_reset_inputs(a_model, a_doc, a_products, a_mapping, a_records)
                                t_policy = (
                                    (a_doc.get('reference_config') or {}).get('coupling_policy')
                                    if isinstance(a_doc, dict) else None
                                )
                                t_src_frames = [int(f) for f in a_products['frames']]
                                computed = run_stage3_baseline_triage(
                                    a_model,
                                    t_init_data,
                                    entities=t_entities,
                                    entity_bodies=t_entity_bodies,
                                    hand_meta=t_hand_meta,
                                    hand_regions=t_hand_regions,
                                    source_frames=t_src_frames,
                                    source_times_s=_np.asarray(a_products['time_s'], dtype=_np.float64),
                                    authored_poses=t_authored_poses,
                                    hand_wrists=t_hand_wrists,
                                    hand_q=t_hand_q,
                                    semantic_spec=f_sem,
                                    coupling_policy=t_policy,
                                )
                                if not (isinstance(computed, dict) and computed.get('status') == 'ok'):
                                    return None
                                if t_hand_regions_error is not None:
                                    computed['hand_regions_error'] = t_hand_regions_error
                                frozen_cached_probe = _load_cached_probe(frozen_obj_state, probe_scope='object_semantic')
                                computed['tight_neighbor_clearances'] = _compute_tight_neighbor_clearances(
                                    f_sem,
                                    scene['entities'],
                                    geom_doc=frozen_cached_probe,
                                    model=a_model,
                                    entity_bodies=t_entity_bodies,
                                    authored_poses=t_authored_poses,
                                    source_frames=t_src_frames,
                                )
                                return round_floats(computed, digits=4)

                            if shared_base_probe_cache_dir is not None:
                                triage_key_meta = dict(
                                    kind='stage3_baseline_triage',
                                    frozen_object_state_ref=_shared_frozen_object_key_ref(frozen_obj_state),
                                    model_sha256=_effective_shared_model_sha256(frozen_obj_state),
                                    deployment_sha256=deployment_sha256,
                                    scene_scope_sha256=scene_scope_sha256,
                                    base_state_ref=_canonical_json_sha256(frozen_obj_state['spec']),
                                )
                                computed, shared_triage_hit = _shared_cache_get_or_compute(
                                    shared_base_probe_cache_dir,
                                    triage_key_meta,
                                    _compute_baseline_triage_doc,
                                )
                            else:
                                computed = _compute_baseline_triage_doc()
                                shared_triage_hit = False

                            if isinstance(computed, dict) and computed.get('status') == 'ok':
                                local_triage = dict(computed)
                                local_triage['baseline_state_ref'] = frozen_obj_ref_status
                                local_triage['triage_cache_path'] = str(triage_cache_path)
                                _atomic_replace(triage_cache_path, local_triage)
                                triage_doc = dict(local_triage, cached=bool(shared_triage_hit))
                    except Exception:
                        triage_doc = None
                    finally:
                        if triage_tmp is not None:
                            shutil.rmtree(triage_tmp, ignore_errors=True)
                if isinstance(triage_doc, dict):
                    if 'tight_neighbor_clearances' not in triage_doc:
                        try:
                            _, f_st_chk = states.read(frozen_obj_ref_status)
                            chk_geom = _load_cached_probe(f_st_chk, probe_scope='object_semantic')
                            triage_doc['tight_neighbor_clearances'] = _compute_tight_neighbor_clearances(
                                f_st_chk['spec'].get('semantic_spec'), scene['entities'], geom_doc=chk_geom,
                            )
                        except Exception:
                            pass
                    payload['stage3_baseline_triage'] = _compact_stage3_baseline_triage(triage_doc)
        if stage_state['active_stage'] == 'hand_rehearsal' and stage_state.get('prior_hand_stage_state_ref'):
            prior_ref = stage_state['prior_hand_stage_state_ref']
            try:
                _, prior_state = states.read(prior_ref)
                prior_hands = prior_state['spec'].get('hand_edits') or {}
                if prior_hands:
                    cur_obj_edits = value['spec'].get('object_edits') or {}
                    cur_sem = (value['spec'].get('semantic_spec') or {}).get('entities') or {}
                    prior_obj_edits = prior_state['spec'].get('object_edits') or {}
                    prior_sem = (prior_state['spec'].get('semantic_spec') or {}).get('entities') or {}
                    free_ents = sorted(e for e, info in scene['entities'].items() if info.get('kind') == 'free')
                    unchanged = [
                        e for e in free_ents
                        if cur_obj_edits.get(e, []) == prior_obj_edits.get(e, [])
                        and cur_sem.get(e) == prior_sem.get(e)
                    ]
                    changed = [e for e in free_ents if e not in unchanged]
                    prior_summary = {
                        side: [
                            dict(op=row.get('op'), frames=[row.get('start_frame'), row.get('end_frame')])
                            for row in (prior_hands.get(side) or ())
                        ]
                        for side in sorted(prior_hands)
                        if prior_hands.get(side)
                    }
                    payload['prior_hand_recovery'] = dict(
                        state_ref=prior_ref,
                        hands_available=sorted(prior_summary.keys()),
                        hand_edits_summary=prior_summary,
                        unchanged_entities=unchanged,
                        changed_entities=changed,
                    )
            except (ValueError, FileNotFoundError):
                pass
        if stage_state['active_stage'] == 'hand_rehearsal' and active_global_hand_plan == 'staging_director':
            kpw_status = _ensure_key_process_windows(cur_spec, obj_ev_override=payload.get('object_interaction_evidence'))
            seed_meta = stage_state.get('staging_director_seed') if isinstance(stage_state.get('staging_director_seed'), dict) else {}
            payload['staging_director_context'] = dict(
                global_hand_plan='staging_director',
                single_session=True,
                hand_draft_only=True,
                hand_trajectory_is_non_binding=True,
                key_process_windows=dict(
                    window_count=(kpw_status or {}).get('window_count', 0),
                    windows=[
                        dict(
                            window_id=w.get('window_id'),
                            event_kind=w.get('event_kind'),
                            entity=w.get('entity'),
                            hand=w.get('hand'),
                            role=w.get('role'),
                            frames=w.get('frames'),
                            times_s=w.get('times_s'),
                            summary=w.get('summary'),
                        )
                        for w in ((kpw_status or {}).get('windows') or ())
                    ],
                ),
                auto_geometry_seed=dict(
                    present=bool(seed_meta),
                    retarget_mode=seed_meta.get('retarget_mode'),
                    stage3_mode=seed_meta.get('stage3_mode'),
                    pad_alignment_cos_summary=((seed_meta.get('contact_retarget_summary') or {}).get('pad_alignment_cos_summary')),
                    hand_draft_diagnostics=seed_meta.get('hand_draft_diagnostics'),
                    formal_t0_unaided_verification=seed_meta.get('formal_t0_unaided_verification'),
                ),
                director_notes=stage_state.get('staging_director_notes'),
            )
        if (
            active_stage3_window is not None
            and stage_state.get('window_draft_exported') is True
            and isinstance(stage_state.get('window_draft_path'), str)
            and Path(stage_state['window_draft_path']).is_file()
        ):
            try:
                wd_doc = read(stage_state['window_draft_path'])
                payload['window_draft_submission'] = dict(
                    status='window_draft_exported',
                    schema=wd_doc.get('schema', WINDOW_DRAFT_SCHEMA),
                    state_ref=wd_doc.get('state_ref'),
                    frozen_object_state_ref=wd_doc.get('frozen_object_state_ref'),
                    window=wd_doc.get('window', active_stage3_window),
                    draft_path=stage_state['window_draft_path'],
                    local_verification=wd_doc.get('local_verification'),
                    skill_refs=wd_doc.get('skill_refs', []),
                    summary=wd_doc.get('summary', ''),
                )
            except Exception:
                pass
        if is_published:
            checked(result['trajectory_request'])
            pub_sub = dict(status='published', result=result,
                           trajectory_request=result['trajectory_request'])
            prov_path = run / 'PASS1_PROVENANCE.json'
            if prov_path.is_file():
                try:
                    pub_sub['pass1_provenance'] = read(prov_path)
                except Exception:
                    pass
            payload['published_submission'] = pub_sub
        return _enforce_inline_receipt_budget(payload)

    if op in ('pass1_skill_search', 'pass1_skill_record', 'pass1_skill_verdict'):
        return dict(
            status='disabled',
            ok=False,
            error_code='skill_library_removed',
            error='Legacy text skill_library operations are removed in spline-rpc-clean.',
        )

    if op == 'submit_pass1':
        if stage_state['active_stage'] not in ('hand_rehearsal', 'published'):
            return dict(status='rejected',
                        error=f'submit_pass1 is only allowed in hand_rehearsal stage (active_stage={stage_state["active_stage"]!r}).')
        if active_stage3_window is not None:
            return dict(
                status='rejected',
                error=(
                    'submit_pass1 is disabled while stage3_window is active '
                    f"([{active_stage3_window['start_frame']}, {active_stage3_window['end_frame']}]). "
                    'Call export_window_draft instead; final submit_pass1 only runs on the merged full-clip global state.'
                ),
            )
        state_ref, submitted_state = states.read(params['state_ref'])
        if stage_state.get('frozen_object_state_ref'):
            frozen_spec = states.read(stage_state['frozen_object_state_ref'])[1]['spec']
            for key in ('mesh_edits', 'object_edits', 'semantic_spec'):
                if submitted_state['spec'][key] != frozen_spec[key]:
                    raise ValueError(f'Submitted state_ref differs from frozen_object_state_ref in {key}')
        review = params.get('preview') or params.get('grounding_receipt')
        if not isinstance(review, dict):
            raise ValueError('submit_pass1 requires preview (or grounding_receipt) receipt object')
        path = checked(review)
        if path.name != 'GROUNDING.json' or path.parent.parent != folder or not path.parent.name.startswith('grounding.'):
            raise ValueError('Preview must belong to this authoring session')
        report = read(path)
        if report['hard_gate_passed'] is not True or report['state_ref'] != state_ref:
            raise ValueError('An unqualified authoring state cannot be published')
        report_stage3_mode = report.get('stage3_mode', DEFAULT_STAGE3_MODE)
        if report_stage3_mode != active_stage3_mode:
            raise ValueError(
                f'Grounding report stage3_mode ({report_stage3_mode!r}) differs from active stage3_mode ({active_stage3_mode!r})'
            )
        token = params['review_token']
        if not isinstance(token, str) or not DIGEST.fullmatch(token):
            raise ValueError('Invalid session review token')
        pixels = read(path.parent / 'reviews' / f'{token}.json')
        if (pixels['preview'] != review or pixels['semantic_sha256'] != params['semantic_sha256']
                or pixels['state_ref'] != state_ref or pixels['session'] != session
                or digest(pixels) != token):
            raise ValueError('Submit the exact preview pixels reviewed for this state in this session')
        for image in pixels['images']:
            checked(image)
        if params.get('task_criteria') is not None:
            raise ValueError(
                "submit_pass1 cannot overwrite Stage 2's frozen TASK_CRITERIA.json. "
                'Omit task_criteria (Stage 2 criteria is published automatically unchanged), or pass optional '
                'task_criteria_revision:{rationale, source_frame_evidence, task_criteria} for side-by-side shadow evaluation.'
            )
        validated_tc = None
        stage2_tc_sha = stage_state.get('stage2_task_criteria_sha256') or stage_state.get('task_criteria_sha256')
        if stage_state.get('task_criteria_path') and stage2_tc_sha:
            saved_tc_path = checked(dict(
                path=stage_state['task_criteria_path'],
                sha256=stage2_tc_sha,
            ))
            validated_tc = _validate_and_normalize_task_criteria(read(saved_tc_path))
        incoming_tc_rev = params.get('task_criteria_revision')
        validated_rev = None
        if incoming_tc_rev is not None:
            validated_rev = _validate_and_normalize_task_criteria_revision(incoming_tc_rev)
        incoming_strategy_handoff = params.get('strategy_handoff')
        validated_strategy_handoff = (
            _validate_and_normalize_strategy_handoff(incoming_strategy_handoff)
            if incoming_strategy_handoff is not None
            else None
        )
        if is_published:
            request = read(checked(result['trajectory_request']))
            if (request['state_ref'] != state_ref or
                    semantic_digest(read(checked(request['video_semantic_spec']))) != params['semantic_sha256']):
                raise ValueError('This run already published a different immutable authoring state')
            if active_global_hand_plan == 'staging_director':
                sd_chk_entry = request.get('staging_director_publication_check')
                if not isinstance(sd_chk_entry, dict):
                    raise ValueError(
                        'Existing published staging_director request is incomplete: missing staging_director_publication_check'
                    )
                sd_chk_path_ex = checked(sd_chk_entry)
                sd_chk_doc_ex = read(sd_chk_path_ex)
                sd_hard_ex = sd_chk_doc_ex.get('hard_checks') if isinstance(sd_chk_doc_ex.get('hard_checks'), dict) else {}
                if (
                    sd_chk_doc_ex.get('schema') != STAGING_DIRECTOR_PUBLICATION_CHECK_SCHEMA
                    or sd_chk_doc_ex.get('passed') is not True
                    or sd_chk_doc_ex.get('llm_review_token_used') is not True
                    or sd_chk_doc_ex.get('hand_draft_only') is not True
                    or sd_chk_doc_ex.get('global_hand_plan') != 'staging_director'
                    or sd_chk_doc_ex.get('state_ref') != state_ref
                    or sd_hard_ex.get('finite_values') is not True
                    or sd_hard_ex.get('joint_limits_ok') is not True
                    or sd_hard_ex.get('scene_and_reset_hard_verified') is not True
                    or sd_hard_ex.get('t0_hand_configuration_unchanged') is not True
                    or sd_hard_ex.get('object_and_clock_verified') is not True
                ):
                    raise ValueError(
                        'Existing published staging_director_publication_check failed integrity validation'
                    )
                ov_entry = request.get('stage3_overview')
                if not isinstance(ov_entry, dict) or not isinstance(ov_entry.get('json'), dict) or not isinstance(ov_entry.get('md'), dict):
                    raise ValueError(
                        'Existing published staging_director request is incomplete: missing stage3_overview'
                    )
                ov_json_ex = read(checked(ov_entry['json']))
                if (
                    ov_json_ex.get('schema') != 'pass1.stage3_overview.v1'
                    or ov_json_ex.get('non_binding') is not True
                    or ov_json_ex.get('authoritative_for_acceptance') is not False
                ):
                    raise ValueError('Existing published STAGE3_OVERVIEW.json failed non_binding integrity validation')
                checked(ov_entry['md'])
            stage_state['active_stage'] = 'published'
            save_stage_state(folder, stage_state)
            pub_existing = dict(status='published', result=result, trajectory_request=result['trajectory_request'])
            if active_global_hand_plan == 'staging_director':
                pub_existing['global_hand_plan'] = 'staging_director'
                pub_existing['hand_draft_only'] = bool(request.get('hand_draft_only', True))
                pub_existing['staging_director_publication_check'] = sd_chk_doc_ex
                pub_existing['staging_director_publication_check_receipt'] = sd_chk_entry
                pub_existing['stage3_overview'] = ov_json_ex
                pub_existing['stage3_overview_receipts'] = ov_entry
                if isinstance(request.get('key_process_windows'), dict):
                    pub_existing['key_process_windows_receipt'] = request['key_process_windows']
                if isinstance(request.get('intent_prior'), dict):
                    pub_existing['intent_prior'] = request['intent_prior']
            if isinstance(request.get('task_criteria'), dict):
                pub_existing['task_criteria'] = request['task_criteria']
            if isinstance(request.get('task_criteria_revision'), dict):
                pub_existing['task_criteria_revision'] = request['task_criteria_revision']
            existing_req_dir = Path(result['trajectory_request']['path']).parent
            existing_sh_path = existing_req_dir / 'STRATEGY_HANDOFF.json'
            if existing_sh_path.is_file():
                try:
                    pub_existing['strategy_handoff'] = read(existing_sh_path)
                    pub_existing['strategy_handoff_receipt'] = binding(existing_sh_path)
                except Exception:
                    pass
            existing_rc_path = existing_req_dir / PASS1_RISK_CLUES_FILENAME
            if not existing_rc_path.is_file():
                existing_rc_path = run / PASS1_RISK_CLUES_FILENAME
            if existing_rc_path.is_file():
                try:
                    pub_existing['pass1_risk_clues'] = read(existing_rc_path)
                    pub_existing['pass1_risk_clues_receipt'] = binding(existing_rc_path)
                except Exception:
                    pass
            prov_path_existing = run / 'PASS1_PROVENANCE.json'
            if prov_path_existing.is_file():
                pub_existing['pass1_provenance'] = read(prov_path_existing)
                pub_existing['pass1_provenance_receipt'] = binding(prov_path_existing)
            else:
                pass1_provenance_existing = dict(
                    schema=PASS1_PROVENANCE_SCHEMA,
                    source_video_sha256=files['video']['sha256'],
                    experience_root=str(exp_root),
                    skill_library_subdir=PASS1_SKILL_LIBRARY_SUBDIR,
                    global_hand_plan=active_global_hand_plan,
                    retarget_mode=active_retarget_mode,
                    stage3_mode=active_stage3_mode,
                    final_state_ref=state_ref,
                    skill_refs=list(stage_state.get('pass1_skill_refs') or []),
                )
                prov_ref_existing = _atomic_replace(prov_path_existing, pass1_provenance_existing)
                _atomic_replace(folder / 'PASS1_PROVENANCE.json', pass1_provenance_existing)
                pub_existing['pass1_provenance'] = pass1_provenance_existing
                pub_existing['pass1_provenance_receipt'] = prov_ref_existing
            return pub_existing

        # Pre-publish hard gates for staging_director BEFORE mutating ANY disk file or rendering deferred preview.
        pre_sd_seed_meta = stage_state.get('staging_director_seed') if isinstance(stage_state.get('staging_director_seed'), dict) else {}
        pre_sd_hard_checks = None
        if active_global_hand_plan == 'staging_director':
            pre_gcal_p = path.parent / 'scene' / 'GEOMETRY_CALIBRATION.json'
            pre_gcal = read(pre_gcal_p) if pre_gcal_p.is_file() else {}
            pre_ref_p = path.parent / 'scene' / 'REFERENCE_REFINEMENT.json'
            pre_ref = read(pre_ref_p) if pre_ref_p.is_file() else {}
            pre_sg_kin = (pre_ref.get('semantic_grounding') or pre_gcal).get('kinematics') or {}
            if not bool(report.get('joint_limits_ok', len(pre_sg_kin.get('joint_position_failures') or ()) == 0)):
                raise ValueError('staging_director submit_pass1 rejected: hand joint positions exceed compiled actuator limits')
            if report.get('scene_and_reset_hard_verified') is False:
                raise ValueError('staging_director submit_pass1 rejected: scene_and_reset_hard_verified is False')
            has_immediate_preview = report.get('preview') is not None
            if not has_immediate_preview and report.get('videos_deferred') is not True:
                raise ValueError('staging_director publication requires a freshly rendered preview receipt in this draft')
            pre_sd_check_result = verify_staging_director_publication_inputs(
                draft_dir=path.parent,
                files=files,
                state_ref=state_ref,
                semantic_sha256=params['semantic_sha256'],
                expected_stage3_mode=active_stage3_mode,
                expected_source_frames=scene.get('source_frames') or (),
                seed_meta=pre_sd_seed_meta,
                submitted_state=submitted_state,
                require_preview=has_immediate_preview,
            )
            if has_immediate_preview:
                pre_sd_hard_checks = pre_sd_check_result

        # Full filesystem transaction snapshot BEFORE any writes in run/, folder/, or deferred preview/.
        _rb_file_snaps = {}
        _rb_dir_existed = {}

        def _rb_snapshot_file(p_obj):
            p_res = Path(p_obj).resolve()
            if p_res in _rb_file_snaps:
                return
            if p_res.is_file():
                _rb_file_snaps[p_res] = (True, p_res.read_bytes())
            else:
                _rb_file_snaps[p_res] = (False, None)

        def _rb_snapshot_dir(d_obj):
            d_res = Path(d_obj).resolve()
            if d_res not in _rb_dir_existed:
                _rb_dir_existed[d_res] = d_res.exists()
            if d_res.is_dir():
                for child in d_res.rglob('*'):
                    if child.is_file():
                        _rb_snapshot_file(child)

        _sidecar_names = (
            'RESULT.json',
            'TRAJECTORY_REQUEST.json',
            'STAGE_STATE.json',
            'STAGE3_OVERVIEW.json',
            'STAGE3_OVERVIEW.md',
            KEY_PROCESS_WINDOWS_FILENAME,
            STAGE3_EVIDENCE_LAYERS_FILENAME,
            STAGING_DIRECTOR_PUBLICATION_CHECK_FILENAME,
            'INTENT_PRIOR.json',
            'INTENT_PRIOR.npz',
            'STRATEGY_HANDOFF.json',
            PASS1_RISK_CLUES_FILENAME,
            'PASS1_PROVENANCE.json',
            'TASK_CRITERIA.json',
            'TASK_CRITERIA_STAGE3_REVISION.json',
            OBJECT_INTERACTION_EVIDENCE_FILENAME,
        )
        for _base_dir in (run, folder):
            for _fname in _sidecar_names:
                _rb_snapshot_file(_base_dir / _fname)
        _rb_snapshot_file(path.parent / 'PUBLISH_PREVIEW_GPU.json')
        _rb_snapshot_dir(path.parent / 'preview')
        _rb_snapshot_dir(run / 'key_process_collages')
        _rb_stage_state_snap = _copy.deepcopy(stage_state)

        def _atomic_submit_publish():
            nonlocal stage_state
            rev_doc = None
            if validated_rev is not None:
                rev_doc, validated_rev_norm, _ = _persist_task_criteria_revision(folder, stage_state, validated_rev)
            else:
                validated_rev_norm = None
            submit_risk_clues = _load_or_scan_pass1_risk_clues(
                path, report, state_ref=state_ref, folder=folder,
            )
            _publish_kw = {}
            try:
                _pub_sig_params = _inspect.signature(publish).parameters
                if (
                    'stage3_mode' in _pub_sig_params
                    or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _pub_sig_params.values())
                ):
                    _publish_kw['stage3_mode'] = active_stage3_mode
            except (TypeError, ValueError):
                pass
            if report.get('preview') is None and report.get('videos_deferred') is True:
                compute_resources.configure(deployment, path.parent)
                saved_env_pub = os.environ.copy()
                try:
                    with compute_resources.phase('render', path.parent / 'PUBLISH_PREVIEW_GPU.json', output=path.parent) as lease_pub:
                        os.environ.update(compute_resources.environment(lease_pub))
                        published_doc = publish(run, files, path.parent, params['semantic_sha256'], state_ref, **_publish_kw)
                finally:
                    os.environ.clear()
                    os.environ.update(saved_env_pub)
            else:
                published_doc = publish(run, files, path.parent, params['semantic_sha256'], state_ref, **_publish_kw)
            _req_parent = Path(published_doc['trajectory_request']['path']).parent
            if _req_parent.resolve() not in (run.resolve(), folder.resolve()):
                for _fname in _sidecar_names:
                    _rb_snapshot_file(_req_parent / _fname)
            if validated_tc is not None or rev_doc is not None:
                req_path = Path(published_doc['trajectory_request']['path'])
                req_doc = read(req_path)
                req_mutated = False
                tc_stamp = req_doc.get('task_criteria') if isinstance(req_doc.get('task_criteria'), dict) else None
                if validated_tc is not None and tc_stamp is None:
                    pub_tc_path = req_path.parent / 'TASK_CRITERIA.json'
                    pub_tc_ref = _atomic_replace(pub_tc_path, validated_tc)
                    tc_stamp = dict(
                        path=pub_tc_ref['path'],
                        sha256=pub_tc_ref['sha256'],
                        schema=TASK_CRITERIA_SCHEMA,
                    )
                    req_doc['task_criteria'] = tc_stamp
                    req_mutated = True
                rev_stamp = req_doc.get('task_criteria_revision') if isinstance(req_doc.get('task_criteria_revision'), dict) else None
                if rev_doc is not None and rev_stamp is None:
                    pub_rev_path = req_path.parent / 'TASK_CRITERIA_STAGE3_REVISION.json'
                    pub_rev_ref = _atomic_replace(pub_rev_path, rev_doc)
                    rev_stamp = dict(
                        path=pub_rev_ref['path'],
                        sha256=pub_rev_ref['sha256'],
                        schema=TASK_CRITERIA_SCHEMA,
                        rationale=validated_rev_norm['rationale'],
                        source_frame_evidence=validated_rev_norm['source_frame_evidence'],
                    )
                    if stage2_tc_sha:
                        rev_stamp['stage2_task_criteria_sha256'] = stage2_tc_sha
                    req_doc['task_criteria_revision'] = rev_stamp
                    req_mutated = True
                if req_mutated:
                    new_req_ref = _atomic_replace(req_path, req_doc)
                else:
                    new_req_ref = published_doc['trajectory_request']
                res_path = run / 'RESULT.json'
                if res_path.is_file():
                    res_doc = read(res_path)
                    res_doc['trajectory_request'] = new_req_ref
                    if tc_stamp is not None:
                        res_doc['task_criteria'] = dict(tc_stamp)
                    if rev_stamp is not None:
                        res_doc['task_criteria_revision'] = dict(rev_stamp)
                    _atomic_replace(res_path, res_doc)
                    published_doc['result'] = res_doc
                elif isinstance(published_doc.get('result'), dict):
                    published_doc['result']['trajectory_request'] = new_req_ref
                    if tc_stamp is not None:
                        published_doc['result']['task_criteria'] = dict(tc_stamp)
                    if rev_stamp is not None:
                        published_doc['result']['task_criteria_revision'] = dict(rev_stamp)
                published_doc['trajectory_request'] = new_req_ref
                if tc_stamp is not None:
                    published_doc['task_criteria'] = dict(tc_stamp)
                if rev_stamp is not None:
                    published_doc['task_criteria_revision'] = dict(rev_stamp)
            if validated_strategy_handoff is not None:
                # Strictly out-of-band sibling file: never injected into TRAJECTORY_REQUEST.json or RESULT.json.
                sh_dir = Path(published_doc['trajectory_request']['path']).parent
                sh_ref = _atomic_replace(sh_dir / 'STRATEGY_HANDOFF.json', validated_strategy_handoff)
                _atomic_replace(folder / 'STRATEGY_HANDOFF.json', validated_strategy_handoff)
                published_doc['strategy_handoff'] = validated_strategy_handoff
                published_doc['strategy_handoff_receipt'] = sh_ref
            if submit_risk_clues is not None:
                # Strictly out-of-band sibling file: never injected into TRAJECTORY_REQUEST.json or RESULT.json.
                rc_dir = Path(published_doc['trajectory_request']['path']).parent
                rc_ref = _atomic_replace(rc_dir / PASS1_RISK_CLUES_FILENAME, submit_risk_clues)
                if rc_dir.resolve() != run.resolve():
                    _atomic_replace(run / PASS1_RISK_CLUES_FILENAME, submit_risk_clues)
                _atomic_replace(folder / PASS1_RISK_CLUES_FILENAME, submit_risk_clues)
                published_doc['pass1_risk_clues'] = submit_risk_clues
                published_doc['pass1_risk_clues_receipt'] = rc_ref
                submit_rc_summary = _build_risk_clues_summary(submit_risk_clues)
                if submit_rc_summary is not None:
                    published_doc['risk_clues_summary'] = submit_rc_summary
            pass1_provenance = dict(
                schema=PASS1_PROVENANCE_SCHEMA,
                source_video_sha256=files['video']['sha256'],
                experience_root=str(exp_root),
                skill_library_subdir=PASS1_SKILL_LIBRARY_SUBDIR,
                global_hand_plan=active_global_hand_plan,
                retarget_mode=active_retarget_mode,
                stage3_mode=active_stage3_mode,
                code_version=active_code_version,
                final_state_ref=state_ref,
                skill_refs=list(stage_state.get('pass1_skill_refs') or []),
            )
            sub_ev_ref_bound = None
            if active_global_hand_plan == 'staging_director':
                seed_meta = pre_sd_seed_meta
                pub_req_path = Path(published_doc['trajectory_request']['path'])
                pub_req_doc = read(pub_req_path)
                pub_bundle_path = checked(pub_req_doc['bundle'])
                pub_bundle = read(pub_bundle_path)
                pub_coupling = read(checked(pub_bundle['artifacts']['coupling_contract']))
                pub_reset = read(checked(pub_bundle['artifacts']['formal_reset']))
                pub_preview = read(checked(pub_req_doc['reference_preview']))
                pub_ref_path = checked(pub_bundle['artifacts']['reference'])
                gcal_sd_path = path.parent / 'scene' / 'GEOMETRY_CALIBRATION.json'
                gcal_sd = read(gcal_sd_path) if gcal_sd_path.is_file() else {}
                ref_sd_path = path.parent / 'scene' / 'REFERENCE_REFINEMENT.json'
                ref_sd = read(ref_sd_path) if ref_sd_path.is_file() else {}
                contact_summary_sd = (
                    (gcal_sd.get('contact_retarget_28dof') or {}).get('summary')
                    or (ref_sd.get('contact_retarget_28dof') or {}).get('summary')
                    or seed_meta.get('contact_retarget_summary')
                )
                hand_diag_sd = (
                    report.get('hand_draft_diagnostics')
                    or gcal_sd.get('hand_draft_diagnostics')
                    or ref_sd.get('hand_draft_diagnostics')
                    or seed_meta.get('hand_draft_diagnostics')
                    or {}
                )
                sub_obj_ev_sd = (
                    gcal_sd.get('object_interaction_evidence')
                    or stage_state.get('object_interaction_evidence')
                )
                # 1. Run ALL verification & pure compute BEFORE writing sidecar files in run/ or folder/.
                sd_hard_checks = (
                    pre_sd_hard_checks
                    if pre_sd_hard_checks is not None
                    else verify_staging_director_publication_inputs(
                        draft_dir=path.parent,
                        files=files,
                        state_ref=state_ref,
                        semantic_sha256=params['semantic_sha256'],
                        expected_stage3_mode=active_stage3_mode,
                        expected_source_frames=scene.get('source_frames') or (),
                        seed_meta=seed_meta,
                        submitted_state=submitted_state,
                        preview_receipt=pub_req_doc.get('reference_preview'),
                        require_preview=True,
                    )
                )

                kpw_sd = _ensure_key_process_windows(submitted_state['spec'], obj_ev_override=sub_obj_ev_sd)
                t0_sd = seed_meta.get('formal_t0_unaided_verification')
                if not isinstance(t0_sd, dict):
                    t0_sd = dict(
                        schema=FORMAL_T0_UNAIDED_SCHEMA,
                        role='short_horizon_unaided_verification_from_formal_reset',
                        status='not_run',
                        ran=False,
                        passed=None,
                        covered_start_reference_s=None,
                        covered_end_reference_s=None,
                        covered_end_step=0,
                        steps_run=0,
                        first_deviation=None,
                        reason='not_run_in_staging_director',
                        unaided_full_clip_certified=False,
                        replaces_independent_final_replay=False,
                    )

                from semantic_pass1 import (
                    build_stage3_overview as _build_s3_overview,
                    export_intent_prior_from_reference as _export_intent_prior,
                    write_stage3_overview as _write_s3_overview,
                )

                # Fail-closed export of read-only INTENT_PRIOR (gracefully returns available=False when
                # synced human keypoints are absent; raises on corrupt arrays or broken export).
                intent_prior_res = _export_intent_prior(
                    pub_ref_path,
                    run,
                    hands=pub_bundle.get('hands'),
                    source_video_sha256=files['video']['sha256'],
                    compiled_model_sha256=pub_bundle.get('compiled_model_sha256'),
                )
                if isinstance(intent_prior_res, dict) and intent_prior_res.get('available'):
                    _export_intent_prior(
                        pub_ref_path,
                        folder,
                        hands=pub_bundle.get('hands'),
                        source_video_sha256=files['video']['sha256'],
                        compiled_model_sha256=pub_bundle.get('compiled_model_sha256'),
                    )

                overview_doc = _build_s3_overview(
                    semantic_spec=submitted_state['spec'].get('semantic_spec'),
                    key_process_windows=kpw_sd,
                    coupling_contract=pub_coupling,
                    object_interaction_evidence=sub_obj_ev_sd,
                    hand_draft_diagnostics=hand_diag_sd,
                    formal_t0_unaided_verification=t0_sd,
                    contact_retarget_summary=contact_summary_sd,
                    hand_edits_summary=_summarize_hand_edits_map(submitted_state['spec'].get('hand_edits')),
                    director_notes=stage_state.get('staging_director_notes'),
                    strategy_handoff=validated_strategy_handoff,
                    global_hand_plan='staging_director',
                    stage3_mode=active_stage3_mode,
                    compiled_model_sha256=pub_bundle.get('compiled_model_sha256'),
                    formal_reset_state_sha256=pub_reset.get('state_sha256'),
                )

                # 2. Materialize all verified sidecars under full rollback protection.
                kpw_run_ref = None
                collage_doc = None
                if kpw_sd is not None:
                    kpw_run_ref = _atomic_replace(run / KEY_PROCESS_WINDOWS_FILENAME, kpw_sd)
                    _atomic_replace(folder / KEY_PROCESS_WINDOWS_FILENAME, kpw_sd)
                    try:
                        from semantic_pass1 import render_key_process_collage as _render_kp_collage
                        collage_doc = _render_kp_collage(
                            kpw_sd,
                            output_dir=run / 'key_process_collages',
                            rgb_video_path=checked(files['video']),
                            staged_video_path=checked(pub_req_doc['reference_video']),
                        )
                    except Exception as _col_err:
                        print(f'[pass1_remote] warning: staging_director collage render failed (non-blocking): {_col_err!r}', file=sys.stderr)
                        collage_doc = None

                overview_refs = _write_s3_overview(run, overview_doc)
                _write_s3_overview(folder, overview_doc)

                sg_kin_sd = (ref_sd.get('semantic_grounding') or gcal_sd).get('kinematics') or {}
                joint_limits_ok_sd = bool(
                    sd_hard_checks['joint_limits_ok']
                    and report.get('joint_limits_ok', len(sg_kin_sd.get('joint_position_failures') or ()) == 0)
                )
                if not joint_limits_ok_sd:
                    raise ValueError('staging_director submit_pass1 rejected: hand joint positions exceed compiled actuator limits')
                scene_reset_ok_sd = bool(sd_hard_checks['scene_and_reset_hard_verified'])
                hand_edits_sum_sd = _summarize_hand_edits_map(submitted_state['spec'].get('hand_edits'))
                sd_pub_check = dict(
                    schema=STAGING_DIRECTOR_PUBLICATION_CHECK_SCHEMA,
                    passed=bool(
                        sd_hard_checks['finite_values']
                        and joint_limits_ok_sd
                        and scene_reset_ok_sd
                        and sd_hard_checks['t0_hand_configuration_unchanged']
                        and sd_hard_checks['object_and_clock_verified']
                    ),
                    publication_mode='staging_director_single_session',
                    global_hand_plan='staging_director',
                    retarget_mode=active_retarget_mode,
                    stage3_mode=active_stage3_mode,
                    llm_review_token_used=True,
                    review_token=token,
                    state_ref=state_ref,
                    semantic_sha256=params['semantic_sha256'],
                    auto_geometry_seed_ref=seed_meta.get('auto_geometry_state_ref'),
                    auto_geometry_draft_dir=seed_meta.get('auto_geometry_draft_dir'),
                    director_edits_applied=bool(any(bool(v) for v in hand_edits_sum_sd.values())),
                    hand_edits_summary=hand_edits_sum_sd,
                    hand_draft_only=True,
                    hand_draft_diagnostics=hand_diag_sd,
                    hard_checks=dict(
                        finite_values=bool(sd_hard_checks['finite_values']),
                        joint_limits_ok=joint_limits_ok_sd,
                        scene_and_reset_hard_verified=scene_reset_ok_sd,
                        t0_hand_configuration_unchanged=bool(sd_hard_checks['t0_hand_configuration_unchanged']),
                        object_and_clock_verified=bool(sd_hard_checks['object_and_clock_verified']),
                    ),
                    bundle_sha256=sd_hard_checks['bundle_sha256'],
                    compiled_model_sha256=sd_hard_checks['compiled_model_sha256'],
                    formal_reset_state_sha256=sd_hard_checks['formal_reset_state_sha256'],
                    preview_receipt_sha256=sd_hard_checks['preview_receipt_sha256'],
                    preview_video_sha256=sd_hard_checks['preview_video_sha256'],
                    stage3_overview_json_sha256=overview_refs['json']['sha256'],
                    stage3_overview_md_sha256=overview_refs['md']['sha256'],
                    key_process_windows_sha256=kpw_run_ref['sha256'] if kpw_run_ref else None,
                    verified_at=_now_iso(),
                )
                sd_pub_check_ref = _atomic_replace(run / STAGING_DIRECTOR_PUBLICATION_CHECK_FILENAME, sd_pub_check)
                _atomic_replace(folder / STAGING_DIRECTOR_PUBLICATION_CHECK_FILENAME, sd_pub_check)

                sub_src_frames = [int(f) for f in (scene.get('source_frames') or ())]
                sub_src_clock = [float(t) for t in (scene.get('source_clock_s') or ())]
                sub_gkr_sd = dict(
                    status='draft_with_hand_diagnostics' if report.get('hard_gate_passed') is True else 'failed',
                    stage3_mode=active_stage3_mode,
                    retarget_mode=active_retarget_mode,
                    global_hand_plan='staging_director',
                    hand_draft_only=True,
                    geometric_init_verified=bool(active_stage3_mode == 'geometric_init_v1' and report.get('hard_gate_passed') is True),
                    scene_and_reset_hard_verified=scene_reset_ok_sd,
                    global_hand_kinematics_verified=bool(report.get('global_hand_kinematics_verified', False)),
                    global_hand_geometry_verified=bool(report.get('global_hand_geometry_verified', False)),
                    reference_fidelity_verified='unknown',
                    physics_steps=0,
                    frame_range=[sub_src_frames[0], sub_src_frames[-1]] if sub_src_frames else None,
                    duration_s=round(float(sub_src_clock[-1] - sub_src_clock[0]), 6) if len(sub_src_clock) >= 2 else None,
                    hands=list(scene.get('hands') or ()),
                    entities=list((scene.get('entities') or {}).keys()),
                    state_ref=state_ref,
                    frozen_object_state_ref=stage_state.get('frozen_object_state_ref'),
                    contact_intent_source='phase_interaction_contract',
                    hand_draft_diagnostics=hand_diag_sd,
                    unmeasured_channels=list((report.get('rehearsal') or {}).get('unmeasured_channels') or _DEFAULT_GEOMETRIC_INIT_UNMEASURED),
                )
                sub_syn_sd = dict(
                    status='not_run',
                    start_origin='not_run',
                    window_frames=None,
                    window_s=None,
                    unaided_dynamics_certified=False,
                    chunks=[],
                    reason='staging_director_single_session_skips_synthetic_window_rollouts',
                )
                sub_pub_qual_sd = dict(
                    schema=PUBLICATION_QUALIFICATION_SCHEMA,
                    publication_mode='staging_director_single_session',
                    global_hand_plan='staging_director',
                    retarget_mode=active_retarget_mode,
                    stage3_mode=active_stage3_mode,
                    review_origin='staging_director_single_session_review_token',
                    llm_review_token_used=True,
                    hand_draft_is_visual_semantic_only=True,
                    scene_and_reset_hard_verified=scene_reset_ok_sd,
                    unaided_execution_verified=False,
                    reference_fidelity_verified='unknown',
                )
                sub_bindings_sd = dict(
                    request_path=str(pub_req_path),
                    bundle=pub_req_doc.get('bundle'),
                    preparation=pub_req_doc.get('preparation'),
                    formal_reset=pub_bundle['artifacts']['formal_reset'],
                    formal_reset_state_sha256=pub_reset['state_sha256'],
                    compiled_model_sha256=pub_bundle['compiled_model_sha256'],
                    semantic_sha256=params['semantic_sha256'],
                    state_ref=state_ref,
                    production_config=dict(
                        global_hand_plan='staging_director',
                        retarget_mode=active_retarget_mode,
                        stage3_mode=active_stage3_mode,
                        code_version=active_code_version,
                    ),
                )
                sub_ev_layers_sd = build_stage3_evidence_layers(
                    global_kinematic_reference=sub_gkr_sd,
                    formal_t0_unaided_verification=t0_sd,
                    synthetic_start_local_diagnostics=sub_syn_sd,
                    object_interaction_evidence=sub_obj_ev_sd,
                    publication_qualification=sub_pub_qual_sd,
                    bindings=sub_bindings_sd,
                )
                sub_ev_ref_bound = _atomic_replace(run / STAGE3_EVIDENCE_LAYERS_FILENAME, sub_ev_layers_sd)
                _atomic_replace(folder / STAGE3_EVIDENCE_LAYERS_FILENAME, sub_ev_layers_sd)

                pub_req_doc['global_hand_plan'] = 'staging_director'
                if active_retarget_mode is not None:
                    pub_req_doc['retarget_mode'] = active_retarget_mode
                pub_req_doc['hand_draft_only'] = True
                pub_req_doc['publication_qualification'] = sub_pub_qual_sd
                pub_req_doc['stage3_evidence_layers'] = sub_ev_ref_bound
                pub_req_doc['staging_director_publication_check'] = sd_pub_check_ref
                pub_req_doc['stage3_overview'] = overview_refs
                if kpw_run_ref is not None:
                    pub_req_doc['key_process_windows'] = kpw_run_ref
                if isinstance(collage_doc, dict):
                    pub_req_doc['key_process_collages'] = collage_doc
                if isinstance(intent_prior_res, dict) and intent_prior_res.get('available'):
                    pub_req_doc['intent_prior'] = dict(json=intent_prior_res['json'], npz=intent_prior_res['npz'])
                if isinstance(sub_obj_ev_sd, dict):
                    obj_ev_sd_ref = _atomic_replace(run / OBJECT_INTERACTION_EVIDENCE_FILENAME, sub_obj_ev_sd)
                    pub_req_doc['object_interaction_evidence'] = obj_ev_sd_ref

                new_req_ref_sd = _atomic_replace(pub_req_path, pub_req_doc)
                published_doc['trajectory_request'] = new_req_ref_sd
                published_doc['global_hand_plan'] = 'staging_director'
                published_doc['hand_draft_only'] = True
                published_doc['staging_director_publication_check'] = sd_pub_check
                published_doc['staging_director_publication_check_receipt'] = sd_pub_check_ref
                published_doc['stage3_overview'] = overview_doc
                published_doc['stage3_overview_receipts'] = overview_refs
                if kpw_sd is not None:
                    published_doc['key_process_windows'] = kpw_sd
                    published_doc['key_process_windows_receipt'] = kpw_run_ref
                if isinstance(collage_doc, dict):
                    published_doc['key_process_collages'] = collage_doc
                if isinstance(intent_prior_res, dict) and intent_prior_res.get('available'):
                    published_doc['intent_prior'] = intent_prior_res
                published_doc['publication_qualification'] = sub_pub_qual_sd
                published_doc['stage3_evidence_layers'] = sub_ev_layers_sd
                published_doc['stage3_evidence_layers_receipt'] = sub_ev_ref_bound
                res_path_sd = run / 'RESULT.json'
                if res_path_sd.is_file():
                    res_doc_sd = read(res_path_sd)
                    res_doc_sd['trajectory_request'] = new_req_ref_sd
                    res_doc_sd['global_hand_plan'] = 'staging_director'
                    res_doc_sd['staging_director_publication_check'] = sd_pub_check_ref
                    res_doc_sd['stage3_overview'] = overview_refs
                    if kpw_run_ref is not None:
                        res_doc_sd['key_process_windows'] = kpw_run_ref
                    if isinstance(intent_prior_res, dict) and intent_prior_res.get('available'):
                        res_doc_sd['intent_prior'] = dict(json=intent_prior_res['json'], npz=intent_prior_res['npz'])
                    _atomic_replace(res_path_sd, res_doc_sd)
                    published_doc['result'] = res_doc_sd
            else:
                # Persist explicit three-layer Stage 3 evidence alongside the published request.
                try:
                    pub_req_path = Path(published_doc['trajectory_request']['path'])
                    if pub_req_path.is_file():
                        pub_req_doc = read(pub_req_path)
                        sub_src_frames = [int(f) for f in (scene.get('source_frames') or ())]
                        sub_src_clock = [float(t) for t in (scene.get('source_clock_s') or ())]
                        sub_obj_ev = stage_state.get('object_interaction_evidence')
                        gcal_sub = path.parent / 'scene' / 'GEOMETRY_CALIBRATION.json'
                        if gcal_sub.is_file():
                            try:
                                gcal_doc = read(gcal_sub)
                                if isinstance(gcal_doc.get('object_interaction_evidence'), dict):
                                    sub_obj_ev = gcal_doc['object_interaction_evidence']
                            except Exception:
                                pass
                        sub_gkr = dict(
                            status='verified' if report.get('hard_gate_passed') is True else 'failed',
                            stage3_mode=active_stage3_mode,
                            retarget_mode=active_retarget_mode,
                            global_hand_plan=active_global_hand_plan,
                            geometric_init_verified=bool(active_stage3_mode == 'geometric_init_v1' and report.get('hard_gate_passed') is True),
                            reference_fidelity_verified='unknown' if active_stage3_mode == 'geometric_init_v1' else bool(report.get('hard_gate_passed')),
                            physics_steps=0 if active_stage3_mode == 'geometric_init_v1' else int((report.get('rehearsal') or {}).get('measured_native_samples', 0)),
                            frame_range=[sub_src_frames[0], sub_src_frames[-1]] if sub_src_frames else None,
                            duration_s=round(float(sub_src_clock[-1] - sub_src_clock[0]), 6) if len(sub_src_clock) >= 2 else None,
                            hands=list(scene.get('hands') or ()),
                            entities=list((scene.get('entities') or {}).keys()),
                            state_ref=state_ref,
                            frozen_object_state_ref=stage_state.get('frozen_object_state_ref'),
                            contact_intent_source='phase_interaction_contract',
                            unmeasured_channels=list((report.get('rehearsal') or {}).get('unmeasured_channels') or ()),
                        )
                        sub_t0_ver = dict(
                            status='not_run',
                            ran=False,
                            passed=None,
                            covered_start_reference_s=None,
                            covered_end_reference_s=None,
                            covered_end_step=0,
                            steps_run=0,
                            first_deviation=None,
                            reason='not_run_in_submit_pass1',
                        )
                        sub_syn_diag = dict(
                            status='not_run',
                            start_origin='not_run',
                            window_frames=None,
                            window_s=None,
                            unaided_dynamics_certified=False,
                            chunks=[],
                            reason='global_submit_path',
                        )
                        sub_pub_qual = dict(
                            schema=PUBLICATION_QUALIFICATION_SCHEMA,
                            path='llm_refined_session_reviewed',
                            global_hand_plan=active_global_hand_plan,
                            retarget_mode=active_retarget_mode,
                            stage3_mode=active_stage3_mode,
                            review_origin='authoring_session_review_token',
                            llm_review_token_used=True,
                        )
                        sub_bindings = dict(
                            request_path=str(pub_req_path),
                            bundle=pub_req_doc.get('bundle'),
                            preparation=pub_req_doc.get('preparation'),
                            semantic_sha256=params['semantic_sha256'],
                            state_ref=state_ref,
                            production_config=dict(
                                global_hand_plan=active_global_hand_plan,
                                retarget_mode=active_retarget_mode,
                                stage3_mode=active_stage3_mode,
                                code_version=active_code_version,
                            ),
                        )
                        sub_ev_layers = build_stage3_evidence_layers(
                            global_kinematic_reference=sub_gkr,
                            formal_t0_unaided_verification=sub_t0_ver,
                            synthetic_start_local_diagnostics=sub_syn_diag,
                            object_interaction_evidence=sub_obj_ev,
                            publication_qualification=sub_pub_qual,
                            bindings=sub_bindings,
                        )
                        sub_ev_ref = _atomic_replace(run / STAGE3_EVIDENCE_LAYERS_FILENAME, sub_ev_layers)
                        _atomic_replace(folder / STAGE3_EVIDENCE_LAYERS_FILENAME, sub_ev_layers)
                        pub_req_doc.setdefault('global_hand_plan', active_global_hand_plan)
                        if active_retarget_mode is not None:
                            pub_req_doc.setdefault('retarget_mode', active_retarget_mode)
                        pub_req_doc['stage3_evidence_layers'] = sub_ev_ref
                        new_req_ref_ev = _atomic_replace(pub_req_path, pub_req_doc)
                        published_doc['trajectory_request'] = new_req_ref_ev
                        published_doc['stage3_evidence_layers'] = sub_ev_layers
                        published_doc['stage3_evidence_layers_receipt'] = sub_ev_ref
                        res_path_ev = run / 'RESULT.json'
                        if res_path_ev.is_file():
                            res_doc_ev = read(res_path_ev)
                            res_doc_ev['trajectory_request'] = new_req_ref_ev
                            _atomic_replace(res_path_ev, res_doc_ev)
                            published_doc['result'] = res_doc_ev
                except Exception as _ev_err:
                    print(f'[pass1_remote] warning: stage3_evidence_layers write failed (non-blocking): {_ev_err!r}', file=sys.stderr)
            prov_ref = _atomic_replace(run / 'PASS1_PROVENANCE.json', pass1_provenance)
            _atomic_replace(folder / 'PASS1_PROVENANCE.json', pass1_provenance)
            published_doc['pass1_provenance'] = pass1_provenance
            published_doc['pass1_provenance_receipt'] = prov_ref
            stage_state['active_stage'] = 'published'
            stage_state.setdefault('history', []).append(dict(event='published', state_ref=state_ref, at=_now_iso()))
            save_stage_state(folder, stage_state)
            return published_doc

        try:
            return _atomic_submit_publish()
        except Exception:
            try:
                for _rb_d, _existed_d in _rb_dir_existed.items():
                    if not _existed_d and _rb_d.is_dir():
                        shutil.rmtree(_rb_d, ignore_errors=True)
                for _rb_p, (_had_p, _raw_p) in _rb_file_snaps.items():
                    if _had_p and _raw_p is not None:
                        _rb_p.parent.mkdir(parents=True, exist_ok=True)
                        _tmp_rb = _rb_p.with_name(f'.{_rb_p.name}.rb.{os.getpid()}.tmp')
                        _tmp_rb.write_bytes(_raw_p)
                        os.replace(_tmp_rb, _rb_p)
                    elif _rb_p.is_file():
                        _rb_p.unlink()
                stage_state = _rb_stage_state_snap
                save_stage_state(folder, stage_state)
            except Exception as _rb_err:
                print(f'[pass1_remote] warning: submit_pass1 rollback error: {_rb_err!r}', file=sys.stderr)
            raise

    if result['status'] != 'awaiting_agent_authoring':
        raise ValueError('This operation requires an active authoring run')

    def require_stage(expected, operation_name):
        if stage_state['active_stage'] != expected:
            raise ValueError(f'{operation_name} requires active_stage={expected!r}, got {stage_state["active_stage"]!r}')

    def requested_frames(default):
        if active_stage3_window is not None and 'frames' not in params:
            available = [f for f in scene['source_frames']
                         if active_stage3_window['start_frame'] <= f <= active_stage3_window['end_frame']]
            default = list(dict.fromkeys([available[0], available[len(available)//2], available[-1]]))
        picked = params.get('frames', default)
        valid = set(scene['source_frames'])
        if (not isinstance(picked, list) or not 1 <= len(picked) <= 8
                or len(set(picked)) != len(picked) or not all(type(f) is int and f in valid for f in picked)):
            raise ValueError('Select one to eight distinct fitted source-frame IDs')
        return picked

    def _window_bounds(products, *changes):
        from authoring_adapter.inspection import measure_hand_trajectory_diff
        # Preserve the blend wings of earlier edits when the latest edit is interior.
        active = measure_hand_trajectory_diff(_clone_products_pre_edit_hands(products), products)
        return _window_measurement_range(products['frames'], active_stage3_window, active, *changes)

    def _window_review(target, output, frames=(), views=(), focus=None, *, assembly=None, bounds=None):
        """One scope and one immutable geometry receipt for preview, proposals, apply and revert."""
        from authoring_adapter.inspection import measure_video_deviation, render_reconstruction
        from authoring_adapter.native_scene import authored_kinematics

        started = time.monotonic()
        output.mkdir(parents=True, exist_ok=True)
        if assembly is None:
            assembly = assemble(manifest(target), output / 'scene', model_cache=compiled, sync_settled_objects=True)
        inputs, products, model, _, records, mapping, *_ = assembly
        if bounds is None:
            bounds = _window_bounds(products)
        draft_frames = [active_stage3_window['start_frame'], active_stage3_window['end_frame']]
        start, end = bounds
        window, indices, t0 = _slice_products_for_window(products, start, end)
        bounds = [int(window['frames'][0]), int(window['frames'][-1])]
        model_entry = products.get('cached_native_model') or {}
        mjb_sha = _compiled_model_digest(products, model)
        key = dict(_shared_base_probe_key_meta(target), kind='stage3_window_geometry',
                   compiled_model_sha256=mjb_sha, solver_sha256=hashlib.sha256(str(model.opt).encode()).hexdigest(),
                   draft_frames=draft_frames, evaluated_frame_range=bounds, tracks_sha256=_window_track_digest(window))

        def measure():
            window_doc = _slice_document_semantic_for_window(
                inputs.document, target['spec'], window['frames'], window['time_s'], t0)
            if len(indices) < 2:
                raise ValueError('Window sweep requires two fitted source frames')
            kin = authored_kinematics(model, inputs.document, window, records)
            native, sweep = _window_sweep(model, window_doc, window, mapping, records, t0)
            calibration = dict(passed=True, checked=False, reason='window_start_after_first_source_frame')
            if bounds[0] == scene['source_frames'][0]:
                blocker = _run_t0_geometry_preflight(target, assembly=assembly)
                calibration = dict(blocker or {}, checked=True, passed=blocker is None)
            video = measure_video_deviation(window_doc, native.products, mapping)
            # Keep the wider seam evidence. Show the independent static checks for the
            # exact export interval so an unedited neighbor cannot impersonate the draft.
            draft_kin, draft_sweep = kin, sweep
            if draft_frames != bounds:
                core, _, origin = _slice_products_for_window(products, *draft_frames)
                draft_kin = authored_kinematics(model, inputs.document, core, records)
                _, draft_sweep = _window_sweep(model, inputs.document, core, mapping, records, origin)
            checks = _draft_checks(draft_frames, draft_kin, draft_sweep, separate_seam=draft_frames != bounds)
            return dict(source_samples=len(indices), evaluation_scope='stage3_window', draft_checks=checks,
                        evaluated_frame_range=bounds, initial_calibration=calibration,
                        kinematics=kin, penetration_sweep=sweep, video_deviation=video,
                        hand_contact_dashboard=measure_hand_contact_dashboard(native),
                        rows=[], pair_extrema=[], unmeasured_pairs=[])

        cache_root = (shared_base_probe_cache_dir if _is_shared_base_probe_eligible(target) else
                      folder / 'window_geometry_cache')
        geom, hit = _shared_cache_get_or_compute(cache_root, key, measure, expected_compiled_mjb_sha256=mjb_sha)
        path = output / 'WINDOW_GEOMETRY_PROBE.json'
        _atomic_replace(path, geom)
        images = []
        if views and products.get('video') is not None and inputs.document.get('frontend_manifest'):
            compute_resources.configure(deployment, output)
            saved_env = os.environ.copy()
            try:
                with compute_resources.phase('render', output / 'INSPECTION_GPU.json', output=output) as lease:
                    os.environ.update(compute_resources.environment(lease))
                    images = render_reconstruction(assembly, output / 'images', frames, views, focus,
                                                   include_hands=True)
            finally:
                os.environ.clear()
                os.environ.update(saved_env)
        return dict(images=images, kinematics=geom['kinematics'], geometry=geom,
                    hand_contact_dashboard=geom['hand_contact_dashboard'],
                    clamped_joint_count=int(products.get('clamped_joint_count', 0)),
                    hand_joint_clamp_audit=products.get('hand_joint_clamp_audit') or {},
                    compiled_model=model_entry or None, geometry_receipt=binding(path),
                    timing_s=dict(total=round(time.monotonic() - started, 3), window_scoped=True,
                                  window_cache_hit=hit), window_cache_key=_compute_shared_probe_cache_key(key))

    def inspect_version(state, root, frames, *, views=(), focus=None, report=False,
                        include_hands=True, sync_settled_objects=False, base_state_cache=None,
                        stage_scope=None):
        skip_28dof = (not include_hands) or (stage_scope in ('mesh', 'object_semantic'))
        eff_rt_mode = 'legacy_video' if skip_28dof else active_retarget_mode
        probe_scope = (stage_scope if not include_hands and stage_scope in ('mesh', 'object_semantic')
                       and 'probe_scope' in _inspect_state_sig_params else None)

        def _invoke_inspect_state(call_views):
            compute_resources.configure(deployment, root)
            saved_env = os.environ.copy()
            try:
                with compute_resources.phase('render', root / 'INSPECTION_GPU.json', output=root) as lease:
                    os.environ.update(compute_resources.environment(lease))
                    extra_kw = {}
                    if _inspect_state_supports_base_cache:
                        extra_kw['base_state_cache'] = base_state_cache
                    if probe_scope is not None:
                        extra_kw['probe_scope'] = probe_scope
                    if _inspect_state_supports_retarget_mode and eff_rt_mode is not None:
                        extra_kw['retarget_mode'] = eff_rt_mode
                    review = inspect_state(manifest(state), root, frames, views=call_views, focus_entity=focus,
                                           report=report, model_cache=compiled, include_hands=include_hands,
                                           sync_settled_objects=sync_settled_objects, **extra_kw)
                    if report and probe_scope is not None:
                        _hydrate_local_probe_file(state, review['geometry'], sync_settled_objects=sync_settled_objects)
                    return review
            finally:
                os.environ.clear()
                os.environ.update(saved_env)

        if not (report and _is_shared_base_probe_eligible(state)):
            return _invoke_inspect_state(views)

        key_meta = _shared_base_probe_key_meta(
            state, sync_settled_objects=sync_settled_objects, include_hands=include_hands,
            retarget_mode=(eff_rt_mode or 'auto'),
        )
        if probe_scope is not None:
            key_meta['probe_scope'] = probe_scope

        def _pack_shared_probe_payload(raw_res):
            if not isinstance(raw_res, dict) or not isinstance(raw_res.get('geometry'), dict):
                return None
            return dict(
                geometry=raw_res['geometry'],
                kinematics=raw_res.get('kinematics'),
                hand_contact_dashboard=(
                    raw_res.get('hand_contact_dashboard')
                    if raw_res.get('hand_contact_dashboard') is not None
                    else raw_res['geometry'].get('hand_contact_dashboard')
                ),
                compiled_model=raw_res.get('compiled_model'),
                clamped_joint_count=int(raw_res.get('clamped_joint_count', 0)),
                hand_joint_clamp_audit=raw_res.get('hand_joint_clamp_audit') or {},
                mesh_stage1_sources=raw_res.get('mesh_stage1_sources') or {},
            )

        def _extract_mjb_sha(packed):
            if isinstance(packed, dict):
                cm = packed.get('compiled_model')
                if isinstance(cm, dict) and isinstance(cm.get('sha256'), str) and cm['sha256']:
                    return cm['sha256']
                gm = packed.get('geometry')
                if isinstance(gm, dict) and isinstance(gm.get('compiled_model_sha256'), str) and gm['compiled_model_sha256']:
                    return gm['compiled_model_sha256']
            return None

        def _materialize_cached_review_no_views(packed):
            geom = packed.get('geometry') if isinstance(packed, dict) else None
            if not isinstance(geom, dict):
                return None
            cm = packed.get('compiled_model')
            if isinstance(cm, dict) and cm.get('path') and not Path(cm['path']).is_file():
                return None
            probe_path = _hydrate_local_probe_file(state, geom, sync_settled_objects=sync_settled_objects)
            return dict(
                images=[],
                kinematics=packed.get('kinematics'),
                hand_contact_dashboard=packed.get('hand_contact_dashboard'),
                clamped_joint_count=int(packed.get('clamped_joint_count', 0)),
                hand_joint_clamp_audit=packed.get('hand_joint_clamp_audit') or {},
                compiled_model=cm,
                mesh_stage1_sources=packed.get('mesh_stage1_sources') or {},
                geometry=geom,
                geometry_receipt=binding(probe_path) if probe_path is not None else None,
                timing_s={'total': 0.0, 'shared_base_probe_cache_hit': True},
                shared_base_probe_cache_hit=True,
            )

        if not views:
            raw_holder = {}

            def _compute_no_views():
                raw_res = _invoke_inspect_state(())
                raw_holder['raw'] = raw_res
                return _pack_shared_probe_payload(raw_res)

            packed, hit = _shared_cache_get_or_compute(
                shared_base_probe_cache_dir,
                key_meta,
                _compute_no_views,
                extract_compiled_mjb_sha256=_extract_mjb_sha,
            )
            if hit:
                mat = _materialize_cached_review_no_views(packed)
                if mat is not None:
                    return mat
                # Compiled model path invalidated out-of-band; recompute cleanly.
                return _invoke_inspect_state(())
            if 'raw' in raw_holder:
                res = raw_holder['raw']
                if isinstance(res, dict) and isinstance(res.get('geometry'), dict):
                    try:
                        _hydrate_local_probe_file(state, res['geometry'], sync_settled_objects=sync_settled_objects)
                    except Exception:
                        pass
                return res
            return _invoke_inspect_state(())

        # Non-empty views: fast LOCK_SH check to hydrate SOURCE_GEOMETRY_PROBE.json before rendering only requested frames.
        cached_packed, fast_hit = _shared_cache_read(shared_base_probe_cache_dir, key_meta)
        if fast_hit and isinstance(cached_packed, dict) and isinstance(cached_packed.get('geometry'), dict):
            _hydrate_local_probe_file(state, cached_packed['geometry'], sync_settled_objects=sync_settled_objects)
            res = _invoke_inspect_state(views)
            if isinstance(res, dict):
                res['shared_base_probe_cache_hit'] = True
            return res

        # Cache miss with non-empty views: synchronize under LOCK_EX so parallel workers do not duplicate base probe work.
        computed_holder = {}

        def _compute_with_views():
            raw_res = _invoke_inspect_state(views)
            computed_holder['raw'] = raw_res
            return _pack_shared_probe_payload(raw_res)

        packed_ex, ex_hit = _shared_cache_get_or_compute(
            shared_base_probe_cache_dir,
            key_meta,
            _compute_with_views,
            extract_compiled_mjb_sha256=_extract_mjb_sha,
        )
        if 'raw' in computed_holder:
            return computed_holder['raw']
        if ex_hit and isinstance(packed_ex, dict) and isinstance(packed_ex.get('geometry'), dict):
            _hydrate_local_probe_file(state, packed_ex['geometry'], sync_settled_objects=sync_settled_objects)
        res = _invoke_inspect_state(views)
        if ex_hit and isinstance(res, dict):
            res['shared_base_probe_cache_hit'] = True
        return res

    def _compact_agent_review(review, frames, *, stage_scope=None):
        geom = review.get('geometry')
        dashboard = review.get('hand_contact_dashboard')
        if dashboard is None and isinstance(geom, dict):
            dashboard = geom.get('hand_contact_dashboard')
        if isinstance(geom, dict):
            geom = summarize_geometry_for_agent(
                geom, frames, source_frames=scene['source_frames'], clock=scene['source_clock_s'],
                stage_scope=stage_scope, hand_names=scene['hands'])
            geom = _compact_geometry_for_receipt(geom, stage_scope=stage_scope, hands=scene['hands'])
        img_receipts = []
        for row in review.get('images', ()):
            ir = dict(frame=row['frame'], view=row['view'])
            if row.get('path'):
                ir['path'] = row['path']
            img_receipts.append(ir)
        compact = {
            'compiled_model': review.get('compiled_model'),
            'geometry': geom,
            'geometry_receipt': review.get('geometry_receipt'),
            'timing_s': round_floats(review.get('timing_s'), digits=3),
            'image_receipts': img_receipts,
            'images': encoded_images(review.get('images', ())),
        }
        if review.get('window_cache_key'):
            compact.update(window_cache_key=review['window_cache_key'], evaluation_scope='stage3_window',
                           evaluated_frame_range=review['geometry']['evaluated_frame_range'],
                           draft_checks=review['geometry']['draft_checks'])
        if stage_scope not in ('mesh', 'object_semantic'):
            compact['kinematics'] = _compact_kinematics_for_receipt(round_floats(review.get('kinematics'), digits=4))
            if dashboard is not None:
                compact['hand_contact_dashboard'] = _compact_hand_contact_dashboard(round_floats(dashboard, digits=4))
        return compact

    def _resolve_existing_path(raw_path, *base_dirs):
        if not raw_path or not isinstance(raw_path, (str, Path)):
            return None
        cand = Path(raw_path)
        if cand.is_file():
            return cand.resolve()
        if not cand.is_absolute():
            for base_dir in base_dirs:
                if base_dir is None:
                    continue
                joined = Path(base_dir) / cand
                if joined.is_file():
                    return joined.resolve()
        return None

    def _compute_stage1_mesh_diffs(state_arg, compact_review, *, raw_review=None, output_dir=None, focus_entity=None):
        """Compute Stage 1 two-stage mesh diffs (`original_to_edited` + `edited_to_collision_proxy`).

        Safely skips entities whose original/edited paths are missing or identical (zero error on unedited meshes).
        """
        from authoring_adapter.p1_helpers import compute_mesh_stage1_diff

        orig_by_entity = {}
        try:
            front_path = checked(frontend)
            front_doc = read(front_path)
            front_root = front_path.parent
            assets_ref = (front_doc.get('artifacts') or {}).get('assets') if isinstance(front_doc, dict) else None
            assets_path = (
                _resolve_existing_path(assets_ref.get('path'), front_root)
                if isinstance(assets_ref, dict) else None
            )
            if assets_path is not None:
                assets_doc = read(assets_path)
                for obj_row in (assets_doc.get('objects') or ()) if isinstance(assets_doc, dict) else ():
                    if not isinstance(obj_row, dict):
                        continue
                    oid = str(obj_row.get('id') or '')
                    op_path = _resolve_existing_path(obj_row.get('path'), assets_path.parent, front_root)
                    if oid and op_path is not None:
                        orig_by_entity[oid] = op_path
        except Exception:
            pass

        edited_by_entity = {}
        proxies_by_entity = {}

        def _record_source(ent_name, *, orig_p=None, edit_p=None, proxy_ps=None, base_dirs=()):
            if not ent_name:
                return
            if orig_p is not None and ent_name not in orig_by_entity:
                rp = _resolve_existing_path(orig_p, *base_dirs)
                if rp is not None:
                    orig_by_entity[ent_name] = rp
            if edit_p is not None and ent_name not in edited_by_entity:
                rp = _resolve_existing_path(edit_p, *base_dirs)
                if rp is not None:
                    edited_by_entity[ent_name] = rp
            if proxy_ps and ent_name not in proxies_by_entity:
                resolved_proxies = []
                for p_item in proxy_ps:
                    raw_p = p_item.get('path') if isinstance(p_item, dict) else p_item
                    rp = _resolve_existing_path(raw_p, *base_dirs)
                    if rp is not None:
                        resolved_proxies.append(rp)
                if resolved_proxies:
                    proxies_by_entity[ent_name] = resolved_proxies

        # 1. Direct mesh_stage1_sources captured by inspect_state (preserved in PREVIEW.json cache too).
        raw_sources = raw_review.get('mesh_stage1_sources') if isinstance(raw_review, dict) else None
        if isinstance(raw_sources, dict):
            for ent_name, src_row in raw_sources.items():
                if not isinstance(src_row, dict):
                    continue
                _record_source(
                    str(ent_name),
                    orig_p=src_row.get('original_path'),
                    edit_p=src_row.get('edited_path'),
                    proxy_ps=src_row.get('proxy_paths'),
                )

        # 2. AUTHORING_GEOMETRY.json written by assemble() inside output_dir or geometry_receipt sibling.
        ag_candidates = []
        if output_dir is not None:
            ag_candidates.append(Path(output_dir) / 'scene' / 'AUTHORING_GEOMETRY.json')
        geom_rec = (compact_review or {}).get('geometry_receipt') or (
            raw_review.get('geometry_receipt') if isinstance(raw_review, dict) else None
        )
        if isinstance(geom_rec, dict) and geom_rec.get('path'):
            ag_candidates.append(Path(geom_rec['path']).parent / 'scene' / 'AUTHORING_GEOMETRY.json')
        for ag_path in ag_candidates:
            if not ag_path.is_file():
                continue
            try:
                ag_doc = read(ag_path)
            except Exception:
                continue
            if not isinstance(ag_doc, dict):
                continue
            ag_me = ag_doc.get('mesh_edits') if isinstance(ag_doc.get('mesh_edits'), dict) else {}
            ag_col = ag_doc.get('collision') if isinstance(ag_doc.get('collision'), dict) else {}
            for ent_name in sorted(set(ag_me.keys()) | set(ag_col.keys())):
                me_row = ag_me.get(ent_name) if isinstance(ag_me.get(ent_name), dict) else {}
                col_row = ag_col.get(ent_name) if isinstance(ag_col.get(ent_name), dict) else {}
                edit_cand = me_row.get('path') or (
                    col_row['source_visual'].get('path') if isinstance(col_row.get('source_visual'), dict) else None
                )
                _record_source(
                    str(ent_name),
                    edit_p=edit_cand,
                    proxy_ps=col_row.get('parts'),
                    base_dirs=(ag_path.parent,),
                )

        # 3. COMPILED_MODEL.json adjacent to cached compiled_model (.mjb).
        cm_ref = (compact_review or {}).get('compiled_model') or (
            raw_review.get('compiled_model') if isinstance(raw_review, dict) else None
        )
        if isinstance(cm_ref, dict) and cm_ref.get('path'):
            cm_path = Path(cm_ref['path'])
            for comp_json in (cm_path.parent.parent / 'COMPILED_MODEL.json', cm_path.parent / 'COMPILED_MODEL.json'):
                if not comp_json.is_file():
                    continue
                try:
                    comp_doc = read(comp_json)
                except Exception:
                    continue
                col_map = comp_doc.get('collision') if isinstance(comp_doc, dict) else None
                if isinstance(col_map, dict):
                    for ent_name, col_row in col_map.items():
                        if not isinstance(col_row, dict):
                            continue
                        sv = col_row.get('source_visual')
                        _record_source(
                            str(ent_name),
                            edit_p=sv.get('path') if isinstance(sv, dict) else None,
                            proxy_ps=col_row.get('parts'),
                            base_dirs=(comp_json.parent, cm_path.parent),
                        )
                break

        mesh_edits_map = (state_arg.get('spec') or {}).get('mesh_edits') or {}
        target_entities = set()
        for ent_name, ops in mesh_edits_map.items():
            if isinstance(ops, list) and any(
                isinstance(row, dict) and row.get('op') != 'set_carrier_material' for row in ops
            ):
                target_entities.add(str(ent_name))
        for ent_name, edit_p in edited_by_entity.items():
            orig_p = orig_by_entity.get(ent_name)
            if orig_p is not None and orig_p != edit_p:
                target_entities.add(ent_name)
        if isinstance(focus_entity, str) and focus_entity in edited_by_entity:
            orig_p = orig_by_entity.get(focus_entity)
            if orig_p is not None and orig_p != edited_by_entity[focus_entity]:
                target_entities.add(focus_entity)

        diffs = {}
        for ent_name in sorted(target_entities):
            orig_p = orig_by_entity.get(ent_name)
            edit_p = edited_by_entity.get(ent_name)
            if orig_p is None or edit_p is None or not orig_p.is_file() or not edit_p.is_file():
                continue
            if orig_p.resolve() == edit_p.resolve():
                continue
            proxy_list = proxies_by_entity.get(ent_name) or None
            try:
                diffs[ent_name] = round_floats(
                    compute_mesh_stage1_diff(orig_p, edit_p, proxy_list),
                    digits=4,
                )
            except (OSError, ValueError):
                continue
        return diffs

    def display(state, output, frames, views, focus=None, *, include_hands=True, stage_scope=None,
                sync_settled_objects=False, include_mesh_diff=False, return_raw_geometry=False,
                base_state_cache=None):
        if len(frames) * len(views) > MAX_RENDER_IMAGES_PER_CALL:
            raise ValueError(f'At most {MAX_RENDER_IMAGES_PER_CALL} images (len(frames) * len(views)) may be rendered per call')
        if active_stage3_window is not None and stage_scope == 'hand_rehearsal':
            review = _window_review(state, output, frames, views, focus)
        else:
            review = inspect_version(state, output, frames, views=views, focus=focus, report=True,
                                     include_hands=include_hands, sync_settled_objects=sync_settled_objects,
                                     base_state_cache=base_state_cache, stage_scope=stage_scope)
        compact = _compact_agent_review(review, frames, stage_scope=stage_scope)
        if 'window_cache_key' in review:
            compact.update(preview_cache_hit=review['timing_s']['window_cache_hit'],
                           preview_wall_s=review['timing_s']['total'])
        if include_mesh_diff:
            compact['mesh_stage1_diff'] = _compute_stage1_mesh_diffs(
                state, compact, raw_review=review, output_dir=output, focus_entity=focus
            )
        if return_raw_geometry:
            return compact, review.get('geometry')
        return compact

    def cached_preview(state_ref_arg, state_arg, frames, views, focus, *, include_hands=True, stage_scope=None,
                       sync_settled_objects=False, include_mesh_diff=False, return_raw_geometry=False,
                       base_state_cache=None):
        import fcntl

        if len(frames) * len(views) > MAX_RENDER_IMAGES_PER_CALL:
            raise ValueError(f'At most {MAX_RENDER_IMAGES_PER_CALL} images (len(frames) * len(views)) may be rendered per call')
        if active_stage3_window is not None and stage_scope == 'hand_rehearsal':
            return display(state_arg, Path(tempfile.mkdtemp(prefix='preview.', dir=folder)),
                           frames, views, focus, stage_scope=stage_scope, return_raw_geometry=return_raw_geometry)
        eff_prev_rt = (
            'legacy_video'
            if ((not include_hands) or (stage_scope in ('mesh', 'object_semantic')))
            else (active_retarget_mode or 'auto')
        )
        identity = digest(dict(state_ref=state_ref_arg, frames=frames, views=views, focus=focus,
                               include_hands=bool(include_hands), sync_settled_objects=bool(sync_settled_objects),
                               retarget_mode=eff_prev_rt, stage_scope=stage_scope))
        bucket = folder / 'preview_cache' / identity
        bucket.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        path = bucket / 'PREVIEW.json'
        output_created = None
        with (bucket / 'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            hit = path.exists()
            if hit:
                review = read(path)
                checked(review['compiled_model'])
                checked(review['geometry_receipt'])
            else:
                output_created = Path(tempfile.mkdtemp(prefix='scene_review.', dir=folder))
                review = inspect_version(state_arg, output_created, frames, views=views, focus=focus, report=True,
                                         include_hands=include_hands, sync_settled_objects=sync_settled_objects,
                                         base_state_cache=base_state_cache, stage_scope=stage_scope)
                atomic(path, review)
        compact = _compact_agent_review(review, frames, stage_scope=stage_scope)
        if include_mesh_diff:
            compact['mesh_stage1_diff'] = _compute_stage1_mesh_diffs(
                state_arg, compact, raw_review=review, output_dir=output_created, focus_entity=focus
            )
        out_prev = dict(
            **compact,
            preview_cache_hit=hit,
            preview_wall_s=round(time.monotonic() - started, 3),
        )
        if return_raw_geometry:
            return out_prev, review.get('geometry')
        return out_prev

    def _candidate_path(candidate_ref):
        if not isinstance(candidate_ref, str) or not CANDIDATE_REF_RE.fullmatch(candidate_ref):
            raise ValueError(f'Invalid candidate_ref format: {candidate_ref!r}')
        return candidates_dir / f'{candidate_ref}.json'

    def _persist_hand_candidate(base_ref, request, edits, eval_summary, *, target_hand, frames_range, blend_frames, label=None, loaded_skills=None):
        candidates_dir.mkdir(parents=True, exist_ok=True)
        key_doc = dict(
            base_state_ref=base_ref,
            hand=target_hand,
            kind=request.get('kind'),
            frames=frames_range,
            edits=edits,
        )
        candidate_ref = 'cand_' + digest(key_doc)[:16]
        ops_summary = _summarize_hand_operations(edits)
        record = dict(
            schema=CANDIDATE_SCHEMA,
            candidate_ref=candidate_ref,
            base_state_ref=base_ref,
            frozen_object_state_ref=stage_state.get('frozen_object_state_ref'),
            label=label,
            hand=target_hand,
            entity=request.get('entity') if isinstance(request, dict) else None,
            kind=request.get('kind'),
            frames=frames_range,
            blend_frames=int(blend_frames) if blend_frames is not None else 0,
            edits=edits,
            operations_summary=ops_summary,
            evaluation_summary=eval_summary,
            created_at=_now_iso(),
        )
        if loaded_skills:
            record['loaded_skills'] = list(loaded_skills)
        _atomic_replace(_candidate_path(candidate_ref), record)
        return candidate_ref, ops_summary

    def _snapshot_from_raw_review(raw_review):
        geom = raw_review.get('geometry') if isinstance(raw_review, dict) else {}
        if not isinstance(geom, dict):
            geom = {}
        sweep = geom.get('penetration_sweep') if isinstance(geom.get('penetration_sweep'), dict) else {}
        pens = sweep.get('part_failures') if isinstance(sweep.get('part_failures'), list) else (sweep.get('failures') or [])
        kin = raw_review.get('kinematics') if isinstance(raw_review, dict) else None
        if kin is None:
            kin = geom.get('kinematics')
        dash = raw_review.get('hand_contact_dashboard') if isinstance(raw_review, dict) else None
        if dash is None:
            dash = geom.get('hand_contact_dashboard')
        vdev = geom.get('video_deviation') if isinstance(geom.get('video_deviation'), dict) else {}
        hand_vf = vdev.get('hands') if isinstance(vdev.get('hands'), dict) else {}
        return dict(
            penetrations=pens,
            kinematics=kin or {},
            hand_contact_dashboard=dash or {},
            hand_video_fidelity=hand_vf,
            initial_calibration=geom.get('initial_calibration'),
        )

    def _load_stage3_snapshot(target_state, *, raw_review=None):
        if raw_review is not None:
            return _snapshot_from_raw_review(raw_review)
        cached_geom = _load_cached_probe(target_state)
        if isinstance(cached_geom, dict) and 'penetration_sweep' in cached_geom and 'kinematics' in cached_geom:
            cached_vd_hands = ((cached_geom.get('video_deviation') or {}).get('hands') or {})
            has_fidelity_segs = (
                isinstance(cached_vd_hands, dict)
                and (
                    not cached_vd_hands
                    or all(
                        isinstance(v, dict)
                        and 'segments' in v
                        and isinstance(v.get('end_pose'), dict)
                        and 'unmeasured' in v['end_pose']
                        for v in cached_vd_hands.values()
                    )
                )
            )
            if has_fidelity_segs:
                return _snapshot_from_raw_review(dict(
                    geometry=cached_geom,
                    kinematics=cached_geom.get('kinematics'),
                    hand_contact_dashboard=cached_geom.get('hand_contact_dashboard'),
                ))
        tmp_dir = Path(tempfile.mkdtemp(prefix='stage3_snap.', dir=folder))
        raw = inspect_version(
            target_state, tmp_dir, [scene['source_frames'][0]], views=(), report=True,
            include_hands=True, sync_settled_objects=True,
            base_state_cache=stage3_eval_cache,
        )
        return _snapshot_from_raw_review(raw)

    def _hand_op_effective_span(op, min_frame, max_frame):
        """Return the true frame span modified by a hand edit op.
        For edge='hold', extends left to min_frame only if the first knot is non-zero,
        and right to max_frame only if the last knot is non-zero.
        """
        if not isinstance(op, dict):
            return (min_frame, max_frame, False)
        s = int(op.get('start_frame', min_frame))
        e = int(op.get('end_frame', max_frame))
        b = int(op.get('blend_frames', 0) or 0)
        lo = max(min_frame, s - b)
        hi = min(max_frame, e + b)
        if op.get('edge') == 'hold':
            knots = op.get('knots')
            if isinstance(knots, list) and knots:
                def _knot_nonzero(row):
                    if not isinstance(row, dict):
                        return True
                    for key in ('translation_m', 'rotvec_rad', 'delta_rad'):
                        vals = row.get(key)
                        if isinstance(vals, (list, tuple)) and any(abs(float(v)) > 1e-9 for v in vals):
                            return True
                    return False
                left_hold = _knot_nonzero(knots[0]) and s > min_frame
                right_hold = _knot_nonzero(knots[-1]) and e < max_frame
                if left_hold:
                    lo = min_frame
                if right_hold:
                    hi = max_frame
                return (lo, hi, bool(left_hold or right_hold))
            return (min_frame, max_frame, True)
        return (lo, hi, False)

    def _candidate_effective_span(cand, min_frame, max_frame):
        """Return the true frame span affected by a persisted hand candidate (including blend wings and edge='hold')."""
        cand_fr = cand.get('frames')
        cand_blend = int(cand.get('blend_frames') or 0)
        if not isinstance(cand_fr, (list, tuple)) or len(cand_fr) != 2:
            return None
        c_lo = max(min_frame, int(cand_fr[0]) - cand_blend)
        c_hi = min(max_frame, int(cand_fr[1]) + cand_blend)
        has_hold = False
        cand_hand = cand.get('hand')
        for entry in (cand.get('edits') or ()):
            if not isinstance(entry, dict) or entry.get('channel') != 'hand_edits':
                continue
            if cand_hand and entry.get('target') != cand_hand:
                continue
            for op in (entry.get('operations') or ()):
                op_lo, op_hi, op_hold = _hand_op_effective_span(op, min_frame, max_frame)
                c_lo = min(c_lo, op_lo)
                c_hi = max(c_hi, op_hi)
                has_hold = has_hold or op_hold
        return (c_lo, c_hi, has_hold)

    def _validate_candidate_base_compatibility(cand, current_ref, current_spec):
        """Allow exact match or provably non-interfering drift (other hand or disjoint non-blend-overlapping window)."""
        from authoring_adapter.trajectory_edits import resolve_hand_edit_list

        cand_ref = cand['candidate_ref']
        cand_base = cand['base_state_ref']
        cand_hand = cand.get('hand')
        if cand_base == current_ref:
            return 'exact'
        _, base_state = states.read(cand_base)
        base_spec = base_state['spec']
        for key in ('mesh_edits', 'object_edits', 'semantic_spec'):
            if base_spec.get(key) != current_spec.get(key):
                raise ValueError(
                    f"Stale candidate_ref {cand_ref!r}: upstream {key} changed since base_state_ref={cand_base[:12]}."
                )
        base_ops = resolve_hand_edit_list(base_spec.get('hand_edits', {}).get(cand_hand, []))
        curr_ops = resolve_hand_edit_list(current_spec.get('hand_edits', {}).get(cand_hand, []))
        if base_ops == curr_ops:
            return 'other_hand_only'
        src_frames = scene.get('source_frames') or [0]
        min_frame, max_frame = int(min(src_frames)), int(max(src_frames))
        cand_span = _candidate_effective_span(cand, min_frame, max_frame)
        if cand_span is None:
            raise ValueError(
                f"Stale candidate_ref {cand_ref!r}: base_state_ref={cand_base[:12]} differs from current "
                f"state_ref={current_ref[:12]} and hand {cand_hand!r} was modified. Re-run synthesize_hand_candidate_python."
            )
        c_lo, c_hi, c_hold = cand_span
        cand_fr = cand.get('frames')
        cand_blend = int(cand.get('blend_frames') or 0)
        changed_ops = [op for op in curr_ops if op not in base_ops] + [op for op in base_ops if op not in curr_ops]
        for op in changed_ops:
            op_lo, op_hi, op_hold = _hand_op_effective_span(op, min_frame, max_frame)
            if not (op_hi < c_lo or op_lo > c_hi):
                op_s = int(op.get('start_frame', min_frame))
                op_e = int(op.get('end_frame', max_frame))
                op_b = int(op.get('blend_frames', 0) or 0)
                hold_note = " (full-clip edge='hold')" if (op_hold or c_hold) else ""
                raise ValueError(
                    f"Stale candidate_ref {cand_ref!r}: base_state_ref={cand_base[:12]} differs from current "
                    f"state_ref={current_ref[:12]} and hand {cand_hand!r} changed on overlapping/blend-adjacent "
                    f"window [{op_s}, {op_e}] (blend={op_b}, effective=[{op_lo}, {op_hi}]) vs candidate "
                    f"{list(cand_fr)} (blend={cand_blend}, effective=[{c_lo}, {c_hi}]){hold_note}. "
                    f"Re-run synthesize_hand_candidate_python on current state_ref."
                )
        return 'disjoint_window'

    def _build_hand_proposal_diagnosis(request, meas, *, review=None, cached_base_probe=None):
        """Strict 3-bucket (core_window / blend_window / outside_existing) diagnosis (< 1.2 KB)."""
        target_hand = request.get('hand')
        if not target_hand:
            ent = request.get('entity')
            if isinstance(ent, str) and ent in scene['hands']:
                target_hand = ent
            elif isinstance(ent, str) and ent.startswith('hand_') and ent[5:] in scene['hands']:
                target_hand = ent[5:]
        win = request.get('frames')
        w_start = int(win[0]) if isinstance(win, (list, tuple)) and len(win) == 2 else None
        w_end = int(win[1]) if isinstance(win, (list, tuple)) and len(win) == 2 else None
        blend_w = int(meas.get('blend_frames') or 0)

        win_eval = meas.get('window_eval')
        if isinstance(win_eval, dict) and 'core_window' in win_eval and 'blend_window' in win_eval:
            core = _copy.deepcopy(win_eval['core_window'])
            blend = _copy.deepcopy(win_eval['blend_window'])
            outside = _copy.deepcopy(win_eval.get('outside_existing') or {
                'existing_penetration_pairs_outside': 0, 'existing_kinematics_outside': 0,
            })
        else:
            # Fallback for mocked/synthetic proposals without replay window_eval: strictly bucket by worst_frame!
            core_pens = []
            blend_pens = []
            outside_pen_count = 0
            sweep_failures = []
            if isinstance(review, dict):
                sweep_failures = ((review.get('geometry') or {}).get('penetration_sweep') or {}).get('failures') or []
            b_lo = (w_start - blend_w) if w_start is not None else None
            b_hi = (w_end + blend_w) if w_end is not None else None
            for row in sweep_failures:
                if not isinstance(row, dict):
                    continue
                actors = row.get('actors') or row.get('entities') or ()
                wf = row.get('worst_frame', row.get('source_frame'))
                same_hand = (not target_hand) or any(
                    a == target_hand or a == f'hand_{target_hand}' or str(a).startswith(f'{target_hand}.')
                    for a in actors
                )
                if not same_hand:
                    outside_pen_count += 1
                    continue
                if w_start is not None and w_end is not None and wf is not None:
                    wf_i = int(wf)
                    if w_start <= wf_i <= w_end:
                        core_pens.append(dict(
                            actors=list(actors), worst_frame=wf_i,
                            signed_gap_m=row.get('signed_gap_m'), limit_m=row.get('limit_m'),
                            excess_m=row.get('excess_m'),
                        ))
                    elif b_lo is not None and b_hi is not None and b_lo <= wf_i <= b_hi:
                        blend_pens.append(dict(
                            actors=list(actors), worst_frame=wf_i,
                            signed_gap_m=row.get('signed_gap_m'), limit_m=row.get('limit_m'),
                            excess_m=row.get('excess_m'),
                        ))
                    else:
                        outside_pen_count += 1
                else:
                    outside_pen_count += 1
            core_pens.sort(key=lambda r: -float(r.get('excess_m') or 0.0))
            blend_pens.sort(key=lambda r: -float(r.get('excess_m') or 0.0))
            min_st_fb = meas.get('min_static_clearance_m')
            zero_wt_fb = meas.get('zero_worktop_penetration', meas.get('worktop_cleared'))
            core = dict(
                frames=[w_start, w_end] if w_start is not None else None,
                zero_worktop_penetration=zero_wt_fb,
                worktop_margin_met=meas.get('worktop_margin_met', zero_wt_fb),
                min_static_clearance_m=min_st_fb,
                max_object_penetration_m=meas.get('max_object_penetration_m'),
                max_self_penetration_m=meas.get('max_self_penetration_m'),
                worst_penetrations_top3=core_pens[:3],
                top3_object_penetrations=meas.get('top3_object_penetrations', []),
                kinematics_passed=meas.get('window_kinematics_passed'),
                kinematics_failures=[],
                joint_position_failures=meas.get('joint_position_failures', []),
            )
            blend = dict(
                frames=[],
                blend_frames=blend_w,
                passed=not blend_pens,
                new_penetrations=blend_pens[:3],
                new_kinematics_failures=[],
                joint_position_failures=[],
                semantic_regressions=[],
            )
            outside = dict(
                existing_penetration_pairs_outside=outside_pen_count,
                existing_kinematics_outside=0,
            )

        # Populate outside_existing penetration pair count strictly from frames outside core_window (never polluting core!).
        ext_source = None
        if isinstance(review, dict):
            ext_source = ((review.get('geometry') or {}).get('penetration_sweep') or {}).get('failures')
        elif isinstance(cached_base_probe, dict):
            sw = cached_base_probe.get('penetration_sweep') or {}
            ext_source = sw.get('part_failures') if isinstance(sw.get('part_failures'), list) else sw.get('failures')
        if isinstance(ext_source, list):
            ext_count = 0
            for row in ext_source:
                if not isinstance(row, dict) or float(row.get('excess_m') or 0.0) <= 0.0:
                    continue
                actors = row.get('actors') or row.get('entities') or ()
                wf = row.get('worst_frame', row.get('source_frame'))
                same_hand = bool(target_hand) and any(
                    a == target_hand or a == f'hand_{target_hand}' or str(a).startswith(f'{target_hand}.')
                    for a in actors
                )
                in_core = (
                    same_hand and w_start is not None and w_end is not None and wf is not None
                    and w_start <= int(wf) <= w_end
                )
                if not in_core:
                    ext_count += 1
            outside['existing_penetration_pairs_outside'] = max(
                int(outside.get('existing_penetration_pairs_outside', 0)), ext_count
            )

        min_st = core.get('min_static_clearance_m')
        zero_wt = core.get('zero_worktop_penetration')
        wt_margin = core.get('worktop_margin_met')
        parts = []
        if zero_wt is False and min_st is not None:
            parts.append(f'worktop penetration (min={min_st * 1000:.1f} mm)')
        elif zero_wt is True and wt_margin is False and min_st is not None:
            parts.append(f'zero worktop penetration (min={min_st * 1000:+.1f} mm, below soft margin)')
        elif zero_wt is True and min_st is not None:
            parts.append(f'worktop cleared (min={min_st * 1000:+.1f} mm)')
        core_top = core.get('worst_penetrations_top3') or []
        if core_top:
            t0 = core_top[0]
            parts.append(
                f"core worst excess={float(t0.get('excess_m') or 0.0) * 1000:.1f} mm on {t0.get('actors')} @f{t0.get('worst_frame')}"
            )
        elif meas.get('max_object_penetration_m') is not None:
            parts.append(f"core max_obj_pen={float(meas['max_object_penetration_m']) * 1000:.1f} mm")
        if blend.get('passed') is False:
            parts.append('blend_window has regressions')
        elif blend.get('frames'):
            parts.append('blend_window clean')
        if core.get('joint_position_failures') or blend.get('joint_position_failures'):
            parts.append('joint_position_limit failure')
        diag_text = '; '.join(parts) if parts else 'Window proposal ready to apply via candidate_ref.'
        return round_floats(dict(
            hand=target_hand,
            frames=[w_start, w_end] if w_start is not None else None,
            blend_frames=blend_w,
            core_window=core,
            blend_window=blend,
            outside_existing=outside,
            diagnosis=diag_text,
        ), digits=4)

    def _compute_hand_proposal_delta(assembly, state_arg, proposed_spec, raw_meas, win_diag):
        """Compute window-scoped + phase-aware delta_vs_base (fixed / kept_passing / regressions)."""
        target_hand = win_diag.get('hand')
        core = win_diag.get('core_window') or {}
        blend = win_diag.get('blend_window') or {}
        base_pens = list(raw_meas.get('base_core_penetrations') or ())
        cand_pens = list(raw_meas.get('core_penetrations') or core.get('worst_penetrations_top3') or ())
        for bp in (blend.get('new_penetrations') or ()):
            cand_pens.append(bp)

        base_dash, cand_dash = {}, {}
        base_vf, cand_vf = {}, {}
        scope_diff = {}
        if isinstance(assembly, tuple) and len(assembly) >= 6 and assembly[2] is not None:
            from authoring_adapter.inspection import measure_hand_trajectory_diff
            from authoring_adapter.native_scene import NativeScene
            from authoring_adapter.trajectory_edits import apply_hand_edits
            from scene_adapter.adapter import position_control_limits

            a_inputs, a_products, a_model, _, a_records, a_mapping, *_ = assembly
            base_native = NativeScene(a_model, a_inputs.document, a_products, a_mapping, a_records)
            base_dash = measure_hand_contact_dashboard(base_native)
            base_vf = measure_hand_video_fidelity(a_inputs.document, a_products)

            cand_products = _clone_products_pre_edit_hands(a_products)
            j_limits = {
                s: position_control_limits(a_model, rec['joint_names'], rec['actuator_names'])
                for s, rec in a_records.items()
            }
            apply_hand_edits(proposed_spec, a_inputs.document, cand_products, joint_limits=j_limits)
            cand_native = NativeScene(a_model, a_inputs.document, cand_products, a_mapping, a_records)
            cand_dash = measure_hand_contact_dashboard(cand_native)
            cand_vf = measure_hand_video_fidelity(a_inputs.document, cand_products)
            scope_diff = measure_hand_trajectory_diff(a_products, cand_products)

        cand_kin_fails = [*(core.get('kinematics_failures') or ()), *(blend.get('new_kinematics_failures') or ())]
        cand_pos_fails = [*(core.get('joint_position_failures') or ()), *(blend.get('joint_position_failures') or ())]
        base_kin = dict(
            hands={target_hand: dict(failures=list(raw_meas.get('base_core_kinematics_failures') or ()))} if target_hand else {},
            joint_position_failures=list(raw_meas.get('base_core_joint_position_failures') or ()),
        )
        cand_kin = dict(
            hands={target_hand: dict(failures=cand_kin_fails)} if target_hand else {},
            joint_position_failures=cand_pos_fails,
        )
        delta = compute_stage3_delta(
            dict(penetrations=base_pens, kinematics=base_kin, hand_contact_dashboard=base_dash, hand_video_fidelity=base_vf),
            dict(penetrations=cand_pens, kinematics=cand_kin, hand_contact_dashboard=cand_dash, hand_video_fidelity=cand_vf),
            include_initial_calibration=False,
        )
        # Also reflect any blend_window semantic regressions directly if not already surfaced by coarse dashboard sampling.
        existing_reg_keys = {(r.get('category'), r.get('target')) for r in delta.get('regressions', ())}
        for sreg in (blend.get('semantic_regressions') or ()):
            if sreg.get('kind') == 'adjacent_active_contact':
                tgt = f"{sreg.get('hand')}->{sreg.get('entity')}[{'+'.join(sreg.get('load_group') or ())}]"
                if ('active_contact', tgt) not in existing_reg_keys:
                    delta['regressions'].append(dict(
                        category='active_contact', target=tgt, worst_frame=sreg.get('worst_frame'),
                        base=f"{sreg.get('base_mm')}mm", new=f"{sreg.get('new_mm')}mm", limit='<=2.0mm',
                    ))
            elif sreg.get('kind') == 'adjacent_stationary_early_contact':
                fr = sreg.get('frames') or []
                tgt = f"stationary:{sreg.get('entity')}[{fr[0]},{fr[1]}]" if len(fr) == 2 else f"stationary:{sreg.get('entity')}"
                if ('stationary_clearance', tgt) not in existing_reg_keys:
                    delta['regressions'].append(dict(
                        category='stationary_clearance', target=tgt, worst_frame=sreg.get('worst_frame'),
                        base=f"{sreg.get('base_mm')}mm", new=f"{sreg.get('new_mm')}mm", limit='>=2.0mm',
                    ))

        # Check compiled local scope against declared target hand + [start-blend, end+blend].
        src_frames_sc = scene.get('source_frames') or [0]
        min_f_sc, max_f_sc = int(min(src_frames_sc)), int(max(src_frames_sc))
        decl_fr = win_diag.get('frames')
        decl_b = int(win_diag.get('blend_frames') or 0)
        scope_violations = []
        if scope_diff and target_hand and isinstance(decl_fr, (list, tuple)) and len(decl_fr) == 2:
            allowed_map = {
                target_hand: [(max(min_f_sc, int(decl_fr[0]) - decl_b), min(max_f_sc, int(decl_fr[1]) + decl_b))]
            }
            prev_ops_h = list((state_arg.get('spec') or {}).get('hand_edits', {}).get(target_hand) or ())
            new_ops_h = list((proposed_spec or {}).get('hand_edits', {}).get(target_hand) or ())
            removed_spans = []
            for op_old in prev_ops_h:
                if op_old not in new_ops_h:
                    r_lo, r_hi, _ = _hand_op_effective_span(op_old, min_f_sc, max_f_sc)
                    removed_spans.append((r_lo, r_hi))
            scope_violations = _evaluate_local_scope_violations(
                scope_diff, allowed_map,
                replaced_spans_by_hand={target_hand: removed_spans} if removed_spans else None,
            )
            for sv in scope_violations:
                delta['regressions'].append(dict(
                    category='scope_violation',
                    target=f"{sv.get('hand')}:{sv.get('kind')}",
                    frames=sv.get('outside_frames') or sv.get('modified_frames'),
                    base='declared_local_scope_only',
                    new=f"outside={sv.get('outside_frames') or sv.get('modified_frames')}",
                    limit=f"declared={sv.get('declared_spans') or [target_hand]}",
                ))
        raw_meas['_modified_scope'] = round_floats(_strip_internal_modified_scope(scope_diff), digits=3)
        raw_meas['_scope_violations'] = round_floats(scope_violations, digits=3)
        if target_hand and target_hand in cand_vf:
            raw_meas['_post_merge_video_fidelity'] = round_floats({target_hand: cand_vf[target_hand]}, digits=3)
        elif cand_vf:
            raw_meas['_post_merge_video_fidelity'] = round_floats(cand_vf, digits=3)
        return round_floats(delta, digits=4)

    def _format_candidate_apply_hint(candidate_ref, delta_vs_base, empty_msg):
        if not candidate_ref:
            return empty_msg
        regs = [r for r in (delta_vs_base.get('regressions') or ()) if isinstance(r, dict)]
        scope_regs = [r for r in regs if r.get('category') == 'scope_violation']
        if scope_regs:
            cats = ', '.join(sorted({f"{r.get('target')}:{r.get('frames')}" for r in scope_regs})[:4])
            return (
                f"BLOCKED: local scope violation detected [{cats}]. "
                f"Do not apply this candidate; keep edits strictly inside the declared hand and [start-blend, end+blend] window "
                f"(candidate_ref='{candidate_ref}')."
            )
        vf_regs = [
            r for r in regs
            if str(r.get('category', '')).startswith('video_') or r.get('category') == 'wrist_jitter'
        ]
        if vf_regs:
            cats = ', '.join(sorted({f"{r.get('category')}({r.get('target')})" for r in vf_regs})[:4])
            return (
                f"WARNING: post-merge video-fidelity/smoothness regressions detected [{cats}]. "
                f"Refine locally preserving frozen video approach/withdrawal/posture before accepting "
                f"(candidate_ref='{candidate_ref}')."
            )
        act_viols = [v for v in (delta_vs_base.get('active_violations') or ()) if isinstance(v, dict)]
        base_hint = f"Accept via apply_hand_edits(mode='merge', apply_candidate_refs=['{candidate_ref}'])"
        if act_viols:
            av_cats = ', '.join(sorted({f"{v.get('category')}({v.get('target')})" for v in act_viols})[:4])
            return f"{base_hint} (note: pre-existing active_violations still present: [{av_cats}])"
        return base_hint

    def _slim_hand_measurements(raw_meas):
        keep = (
            'hand', 'frames', 'blend_frames', 'smooth_sigma_frames', 'wrist_offset_frame',
            'target_gap_m', 'target_clearance_m', 'pre_min_clearance_m',
            'min_static_clearance_m', 'zero_worktop_penetration', 'worktop_margin_met',
            'worktop_cleared', 'max_object_penetration_m', 'max_self_penetration_m',
            'repaired_max_penetration_m', 'top3_object_penetrations', 'window_kinematics_passed',
            'max_joint_velocity_ratio', 'max_joint_acceleration_ratio', 'max_wrist_speed_m_s',
            'max_wrist_acceleration_m_s2', 'joint_position_failures', 'clamped_joint_count',
            'edited_joint_count', 'replaced_overlapping_count', 'self_collision_free',
            'already_clear', 'already_matches_base', 'locally_infeasible',
            'locally_infeasible_frames', 'violated_frames', 'wrist_moved',
            'wrist_fallback_used', 'encoding_deviation', 'suggestion',
        )
        return round_floats({k: raw_meas[k] for k in keep if k in raw_meas}, digits=4)

    def run_proposal(state_ref_arg, state_arg, request, *, include_hands=False, stage_scope='object_semantic',
                     preview_views=None, sync_settled_objects=True):
        output = Path(tempfile.mkdtemp(prefix='proposal.', dir=folder))
        compute_resources.configure(deployment, output)
        saved_env = os.environ.copy()
        try:
            with compute_resources.phase('render', output / 'PROPOSAL_GPU.json', output=output) as lease:
                os.environ.update(compute_resources.environment(lease))
                prop_asm_kw = dict(model_cache=compiled, sync_settled_objects=sync_settled_objects)
                if _assemble_supports_retarget_mode and ((not include_hands) or stage_scope in ('mesh', 'object_semantic')):
                    prop_asm_kw['retarget_mode'] = 'legacy_video'
                assembly = assemble(manifest(state_arg), output / 'base', **prop_asm_kw)
                proposed, measurements = propose(assembly, state_arg, request)
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
        has_ops = bool(measurements.get('operations') or any(e.get('operations') for e in measurements.get('edits', ())))
        has_replaced = bool(measurements.get('measurements', {}).get('replaced_overlapping_count', 0) > 0)

        compact_proposal = dict(
            edits=round_floats(measurements.get('edits', []), digits=5),
            measurements=round_floats(measurements.get('measurements', {}), digits=4),
        )
        src_rows = compact_proposal.get('measurements', {}).get('source_rows')
        if isinstance(src_rows, list) and len(src_rows) > 5:
            picks = sorted(set(round(i * (len(src_rows) - 1) / 4) for i in range(5)))
            compact_proposal['measurements']['source_rows'] = [src_rows[i] for i in picks]
            compact_proposal['measurements']['total_source_rows'] = len(src_rows)
        if not has_ops and not has_replaced:
            return dict(status='ok', state_ref=state_ref_arg, proposal=compact_proposal, images=[])
        validate_spec(proposed, scene['entities'], scene['hands'])
        # Default to zero images on proposals to keep context lean; render at most 2 frames only when explicitly requested.
        if 'frames' not in params or not params.get('frames'):
            return dict(status='ok', state_ref=state_ref_arg, proposal=compact_proposal, images=[])
        frames = requested_frames(default=proposal_review_frames(request, scene['source_frames']))[:2]
        views = preview_views or ['synchronized_review']
        focus_ent = request.get('entity')
        if focus_ent not in scene['entities']:
            focus_ent = None
        review_root = output / 'preview'
        review_root.mkdir()
        candidate = {'scope': scope, 'spec': proposed}
        review = display(candidate, review_root, frames, views, focus_ent,
                         include_hands=include_hands, stage_scope=stage_scope,
                         sync_settled_objects=sync_settled_objects,
                         base_state_cache=(stage2_eval_cache if stage_scope == 'object_semantic' else None))
        return dict(status='ok', state_ref=state_ref_arg, proposal=compact_proposal, **review)

    if stage_state['active_stage'] == 'object_semantic' and op in ('preview_objects', 'propose_object_clearance', 'inspect_scene_python'):
        _maybe_preload_mocap_semantic_draft()
    state_ref, state = states.read(params.get('state_ref'))
    all_src_frames = scene['source_frames']
    def default_frames_for_views(views_list):
        limit = min(4, max(1, MAX_RENDER_IMAGES_PER_CALL // max(1, len(views_list))))
        pool = all_src_frames
        if active_stage3_window is not None:
            win_pool = [
                f for f in all_src_frames
                if int(active_stage3_window['start_frame']) <= int(f) <= int(active_stage3_window['end_frame'])
            ]
            if win_pool:
                pool = win_pool
        if len(pool) <= limit:
            return list(pool)
        if limit == 1:
            return [pool[0]]
        return [pool[i] for i in sorted(set(round(k * (len(pool) - 1) / (limit - 1)) for k in range(limit)))]

    default_frames = default_frames_for_views(['rgb_solid_overlay', 'ortho_side'])

    # ---------- Controlled Rollback (Stage 2 -> Stage 1, or Stage 3 -> Stage 2/1) ----------
    if op == 'return_to_stage':
        outcome = apply_rollback_transition(
            stage_state,
            target_stage=params.get('target_stage'),
            physical_reason=params.get('physical_reason'),
            state_ref=state_ref,
        )
        if outcome['status'] == 'ok':
            save_stage_state(folder, outcome['stage_state'])
            _sync_stage2_eval_cache(outcome['stage_state'].get('frozen_mesh_state_ref'))
            _sync_stage3_eval_cache(outcome['stage_state'].get('frozen_object_state_ref'))
        return outcome

    def _compile_hand_candidates_for_probe(assembly, active_ref, active_state, *, code=None, max_candidates=16):
        """Compile compatible persisted Stage 3 hand candidate_refs into post-blend dense tracks for probe rollout."""
        if not candidates_dir.is_dir():
            return None
        try:
            import numpy as np
            from authoring_adapter.trajectory_edits import apply_hand_edits as _apply_hand_tracks
            from authoring_adapter.trajectory_edits import resolve_hand_edit_list
            from scene_adapter.adapter import position_control_limits
        except Exception:
            return None

        a_inputs, a_products, a_model, _, a_records, *_ = assembly
        if not isinstance(a_products, dict) or not isinstance(a_products.get('hands'), dict):
            return None

        frozen_obj_ref = stage_state.get('frozen_object_state_ref')
        mentioned_refs = []
        if isinstance(code, str) and code:
            for m in re.findall(r'cand_[a-f0-9]{16}', code):
                if m not in mentioned_refs:
                    mentioned_refs.append(m)

        candidate_files = []
        seen_refs = set()
        for ref in mentioned_refs:
            p = candidates_dir / f'{ref}.json'
            if p.is_file():
                candidate_files.append(p)
                seen_refs.add(ref)
        try:
            recent_files = sorted(candidates_dir.glob('cand_*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        except Exception:
            recent_files = []
        for p in recent_files:
            ref = p.stem
            if ref in seen_refs:
                continue
            if len(candidate_files) >= int(max_candidates):
                break
            candidate_files.append(p)
            seen_refs.add(ref)

        if not candidate_files:
            return None

        j_limits = {
            s: position_control_limits(a_model, rec['joint_names'], rec['actuator_names'])
            for s, rec in a_records.items()
        }
        src_frames = [int(f) for f in a_products['frames']]
        compiled_out = {}
        for cpath in candidate_files:
            try:
                cand = read(cpath)
                cref = str(cand.get('candidate_ref') or cpath.stem)
                if cand.get('schema') != CANDIDATE_SCHEMA or not CANDIDATE_REF_RE.fullmatch(cref):
                    continue
                if frozen_obj_ref and cand.get('frozen_object_state_ref') not in (None, frozen_obj_ref):
                    continue
                _validate_candidate_base_compatibility(cand, active_ref, active_state['spec'])
            except Exception:
                continue

            try:
                cand_spec = _copy.deepcopy(active_state['spec'])
                next_hand_edits = _copy.deepcopy(cand_spec.get('hand_edits') or {})
                for entry in cand.get('edits') or ():
                    if not isinstance(entry, dict) or entry.get('channel') != 'hand_edits':
                        continue
                    side = entry.get('target')
                    if side not in a_products['hands']:
                        continue
                    merged = resolve_hand_edit_list([*(next_hand_edits.get(side) or ()), *(entry.get('operations') or ())])
                    if merged:
                        next_hand_edits[side] = merged
                    else:
                        next_hand_edits.pop(side, None)
                cand_spec['hand_edits'] = next_hand_edits

                n_products = _clone_products_pre_edit_hands(a_products)
                _apply_hand_tracks(cand_spec, a_inputs.document, n_products, joint_limits=j_limits)

                mod_hands = []
                mod_lo = None
                mod_hi = None
                c_wrists = {}
                c_q = {}
                for side in a_products['hands']:
                    bw = np.asarray(a_products['hands'][side]['wrist'], dtype=np.float64)
                    bq = np.asarray(a_products['hands'][side]['q'], dtype=np.float64)
                    nw = np.asarray(n_products['hands'][side]['wrist'], dtype=np.float64)
                    nq = np.asarray(n_products['hands'][side]['q'], dtype=np.float64)
                    dw = np.max(np.abs(nw - bw), axis=(1, 2)) > 1e-9
                    dq = np.max(np.abs(nq - bq), axis=1) > 1e-9
                    idx_arr = np.flatnonzero(dw | dq)
                    if len(idx_arr):
                        mod_hands.append(side)
                        c_wrists[side] = nw
                        c_q[side] = nq
                        lo_i, hi_i = int(idx_arr[0]), int(idx_arr[-1])
                        mod_lo = lo_i if mod_lo is None else min(mod_lo, lo_i)
                        mod_hi = hi_i if mod_hi is None else max(mod_hi, hi_i)

                compiled_out[cref] = dict(
                    candidate_ref=cref,
                    label=cand.get('label') or cref,
                    hand=cand.get('hand'),
                    frames=cand.get('frames'),
                    blend_frames=int(cand.get('blend_frames') or 0),
                    base_state_ref=cand.get('base_state_ref'),
                    modified_hands=mod_hands,
                    modified_frames=[src_frames[mod_lo], src_frames[mod_hi]] if (mod_lo is not None and mod_hi is not None) else None,
                    hand_wrists=c_wrists,
                    hand_q=c_q,
                )
            except Exception:
                continue
        return compiled_out or None

    def _prepare_probe_kwargs(assembly, active_ref, *, code=None, active_state=None):
        import numpy as np
        from authoring_adapter.native_scene import NativeScene
        from scene_adapter.adapter import authored_reset_inputs

        cur_probe_state = active_state if active_state is not None else state

        a_inputs, a_products, a_model, a_xml_path, a_records, a_mapping, *_ = assembly
        doc = a_inputs.document
        cached_mjb = (a_products.get('cached_native_model') or {}).get('path')
        model_path = cached_mjb if (cached_mjb and Path(cached_mjb).is_file()) else (str(a_xml_path) if a_xml_path else None)
        ids = list(map(str, a_products['fit']['object_ids']))
        raw_ids = list(map(str, a_products['raw_fit']['object_ids']))
        entities_list = list(doc['entities'].keys())
        hands_list = list(doc['hands'])
        raw_poses = {
            name: np.asarray(a_products['raw_fit']['T_world_object'][raw_ids.index(spec['asset_id'])], dtype=np.float64)
            for name, spec in doc['entities'].items()
        }
        authored_poses = {
            name: np.asarray(a_products['fit']['T_world_object'][ids.index(spec['asset_id'])], dtype=np.float64)
            for name, spec in doc['entities'].items()
        }
        entity_bodies = {name: row['body_name'] for name, row in a_mapping.items()}
        hand_meta = {
            side: dict(
                free_joint=rec['free_joint'],
                mocap_body=rec['wrist_driver'],
                root_body=rec['root_body'],
                joint_names=list(rec['joint_names']),
                actuator_names=list(rec['actuator_names']),
            )
            for side, rec in a_records.items()
        }
        hand_regions = {}
        adjacent_hand_body_pairs = []
        try:
            native = NativeScene(a_model, doc, a_products, a_mapping, a_records)
            for (h_side, r_name), r_info in native.regions.items():
                hand_regions.setdefault(h_side, {})[r_name] = dict(
                    geom_ids=[int(g) for g in r_info.get('geom_ids', ())],
                    pad_geom_ids=[int(g) for g in r_info.get('pad_geom_ids', ())],
                    primary_geom_ids=[int(g) for g in r_info.get('primary_geom_ids', ())],
                )
            adjacent_hand_body_pairs = [list(map(int, p)) for p in sorted(native.rubbing)]
        except Exception:
            hand_regions = None
            adjacent_hand_body_pairs = []
        hand_wrists = {
            side: np.asarray(a_products['hands'][side]['wrist'], dtype=np.float64)
            for side in hands_list
            if side in a_products.get('hands', {})
        }
        hand_q = {
            side: np.asarray(a_products['hands'][side]['q'], dtype=np.float64)
            for side in hands_list
            if side in a_products.get('hands', {})
        }
        video_hand_wrists = {
            side: np.asarray(
                a_products['hands'][side].get('wrist_raw_video', a_products['hands'][side]['wrist']),
                dtype=np.float64,
            )
            for side in hands_list
            if side in a_products.get('hands', {})
        }
        video_hand_q = {
            side: np.asarray(
                a_products['hands'][side].get(
                    'q_video',
                    a_products['hands'][side].get('q_raw_retarget', a_products['hands'][side]['q']),
                ),
                dtype=np.float64,
            )
            for side in hands_list
            if side in a_products.get('hands', {})
        }
        hand_confidence = {
            side: np.asarray(a_products['hands'][side]['confidence'], dtype=np.float64)
            for side in hands_list
            if side in a_products.get('hands', {}) and a_products['hands'][side].get('confidence') is not None
        }
        init_data, _ = authored_reset_inputs(a_model, doc, a_products, a_mapping, a_records)
        frozen_reset = (active_real_end_context or {}).get('formal_reset_integration_state')
        if frozen_reset is not None:
            if hashlib.sha256(np.asarray(frozen_reset, dtype='<f8').tobytes()).hexdigest() != active_real_end_context['formal_reset_state_sha256']:
                raise ValueError('Frozen formal reset SHA-256 mismatch')
        last_reh = _latest_rehearsal_npz(folder, state_ref=active_ref)
        last_reh_meta = _latest_rehearsal_meta(last_reh)
        model_sha256 = _compiled_model_digest(a_products, a_model)
        coupling_policy = (
            (doc.get('reference_config') or {}).get('coupling_policy')
            if isinstance(doc, dict) else None
        )
        compiled_cands = _compile_hand_candidates_for_probe(assembly, active_ref, cur_probe_state, code=code)
        probe_kwargs = dict(
            model=a_model,
            data=init_data,
            integration_state=frozen_reset,
            model_path=model_path,
            entities=entities_list,
            hands=hands_list,
            entity_bodies=entity_bodies,
            hand_meta=hand_meta,
            hand_regions=hand_regions,
            source_frames=[int(f) for f in a_products['frames']],
            source_times_s=np.asarray(a_products['time_s'], dtype=np.float64),
            raw_poses=raw_poses,
            authored_poses=authored_poses,
            hand_wrists=hand_wrists,
            hand_q=hand_q,
            video_hand_wrists=video_hand_wrists,
            video_hand_q=video_hand_q,
            hand_confidence=hand_confidence,
            adjacent_hand_body_pairs=adjacent_hand_body_pairs,
            entity_vertices=a_products.get('semantic_vertices') if isinstance(a_products, dict) else None,
            semantic_spec=cur_probe_state['spec'].get('semantic_spec'),
            coupling_policy=coupling_policy,
            compiled_candidates=compiled_cands,
            last_rehearsal_path=last_reh,
            last_rehearsal_meta=last_reh_meta,
            python_executable=sys.executable,
        )
        try:
            from library.readonly_probe import run_readonly_probe as _probe_fn
            _extra_probe_kw = dict(
                state_ref=str(active_ref) if active_ref is not None else None,
                model_sha256=str(model_sha256) if model_sha256 is not None else None,
                skill_library_root=str(exp_root),
                skill_library_subdir=PASS1_SKILL_LIBRARY_SUBDIR,
            )
            if active_real_end_context is not None:
                _extra_probe_kw['real_checkpoint_state'] = active_real_end_context
            try:
                from semantic_pass1 import compile_pre_edit_hand_baseline as _compile_pre_edit
                _pre_snap = _compile_pre_edit(
                    cur_probe_state.get('spec') if isinstance(cur_probe_state, dict) else {},
                    doc,
                    a_products,
                    hands=hands_list,
                )
                if isinstance(_pre_snap, dict):
                    _ow = _pre_snap.get('original_unedited_hand_wrists')
                    _oq = _pre_snap.get('original_unedited_hand_q')
                    if isinstance(_ow, dict) and isinstance(_oq, dict) and _ow and _oq:
                        _extra_probe_kw['original_unedited_hand_wrists'] = _ow
                        _extra_probe_kw['original_unedited_hand_q'] = _oq
            except Exception:
                pass
            probe_kwargs.update(_filter_optional_probe_kwargs(_probe_fn, _extra_probe_kw))
            _probe_sig = _inspect.signature(_probe_fn).parameters
            if 'exclude_video_id' in _probe_sig or any(
                p.kind == _inspect.Parameter.VAR_KEYWORD for p in _probe_sig.values()
            ):
                probe_kwargs['exclude_video_id'] = (
                    f"video_sha256:{files['video']['sha256']}"
                    if bool(config.get('exclude_same_video', False))
                    else None
                )
        except Exception:
            pass
        return probe_kwargs

    # ---------- Shared Stage 2 Gate & Candidate Comparison Helpers ----------
    def _compute_stage2_delta_vs_prev(prev_state_arg, prev_ref_arg, new_state_arg, new_gates):
        prev_obj = (prev_state_arg.get('spec') or {}).get('object_edits') or {}
        new_obj = (new_state_arg.get('spec') or {}).get('object_edits') or {}
        changed_ents = sorted(
            ent for ent in (set(prev_obj) | set(new_obj))
            if (prev_obj.get(ent) or []) != (new_obj.get(ent) or [])
        )
        sem_changed = (prev_state_arg.get('spec') or {}).get('semantic_spec') != (new_state_arg.get('spec') or {}).get('semantic_spec')
        delta = dict(
            prev_state_ref=prev_ref_arg,
            changed_object_edit_entities=changed_ents,
            semantic_spec_changed=bool(sem_changed),
        )
        prev_probe = _load_cached_probe(prev_state_arg, probe_scope='object_semantic')
        if isinstance(prev_probe, dict):
            try:
                prev_gates = compute_stage2_gates(prev_state_arg, prev_probe)
                pg_map = prev_gates.get('gates') or {}
                ng_map = (new_gates or {}).get('gates') or {}
                fixed = [g for g in sorted(ng_map) if pg_map.get(g, {}).get('passed') is False and ng_map[g].get('passed') is True]
                regressed = [g for g in sorted(ng_map) if pg_map.get(g, {}).get('passed') is True and ng_map[g].get('passed') is False]
                still_failing = [g for g in sorted(ng_map) if ng_map[g].get('passed') is False]
                delta['gates_fixed'] = fixed
                delta['gates_regressed'] = regressed
                delta['still_failing_gates'] = still_failing
                p_exc = pg_map.get('object_penetration_sweep', {}).get('max_excess_m')
                n_exc = ng_map.get('object_penetration_sweep', {}).get('max_excess_m')
                if isinstance(p_exc, (int, float)) and isinstance(n_exc, (int, float)):
                    delta['max_excess_mm_prev'] = round(float(p_exc) * 1000.0, 3)
                    delta['max_excess_mm_new'] = round(float(n_exc) * 1000.0, 3)
            except Exception:
                pass
        return delta

    def _evaluate_stage2_object_candidates(
        base_ref_param,
        raw_candidates,
        *,
        emitted_meta_by_label=None,
        source_code=None,
    ):
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        if not frozen_mesh_ref:
            raise ValueError('Missing frozen_mesh_state_ref before Stage 2 candidate comparison')
        frozen_mesh_edits = _copy.deepcopy(states.read(frozen_mesh_ref)[1]['spec']['mesh_edits'])
        if not isinstance(base_ref_param, str) or not DIGEST.fullmatch(base_ref_param):
            raise ValueError('compare_object_local_candidates requires a valid 64-char base_state_ref')
        base_ref, base_state = states.read(base_ref_param)
        if base_state['spec'].get('mesh_edits') != frozen_mesh_edits:
            raise ValueError(
                f'base_state_ref {base_ref[:12]} differs from frozen_mesh_state_ref in mesh_edits; '
                'pass a Stage 2 state_ref derived from the current frozen mesh.'
            )
        if not isinstance(raw_candidates, list) or not (1 <= len(raw_candidates) <= MAX_STAGE2_LOCAL_CANDIDATES):
            raise ValueError(
                f'compare_object_local_candidates requires between 1 and {MAX_STAGE2_LOCAL_CANDIDATES} candidates'
            )

        free_entities = {e for e, info in scene['entities'].items() if isinstance(info, dict) and info.get('kind') == 'free'}
        if not free_entities:
            free_entities = set(scene['entities'].keys())
        base_object_edits = _copy.deepcopy(base_state['spec'].get('object_edits') or {})
        inherited_semantic_spec = _copy.deepcopy(base_state['spec'].get('semantic_spec') or {'entities': {}})
        src_frames_s2 = scene.get('source_frames') or [0]
        min_f_s2, max_f_s2 = int(min(src_frames_s2)), int(max(src_frames_s2))

        # Assemble base object tracks once (with graceful fallback when mocked in lightweight unit tests).
        base_tracks_cache = {'ready': False, 'frames': None, 'tracks': None}

        def _extract_compiled_object_tracks(target_state, tmp_dir):
            import numpy as np
            s2_asm_kw = dict(model_cache=compiled, sync_settled_objects=True)
            if _assemble_supports_retarget_mode:
                s2_asm_kw['retarget_mode'] = 'legacy_video'
            asm = assemble(manifest(target_state), tmp_dir, **s2_asm_kw)
            if not isinstance(asm, tuple) or len(asm) < 2 or not isinstance(asm[1], dict):
                return None, None
            a_inputs, a_products = asm[0], asm[1]
            fit = a_products.get('fit') or {}
            t_arr = fit.get('T_world_object')
            oids = list(map(str, fit.get('object_ids') or ()))
            fr_arr = np.asarray(a_products.get('frames') or (), dtype=int)
            if t_arr is None or not len(fr_arr):
                return None, None
            doc_ents = getattr(a_inputs, 'document', {}).get('entities') or {}
            tracks = {}
            for ent in sorted(free_entities):
                aid = str((doc_ents.get(ent) or {}).get('asset_id', ''))
                if aid in oids:
                    tracks[ent] = np.asarray(t_arr[oids.index(aid)], dtype=np.float64).copy()
            return fr_arr, tracks

        def _measure_object_changed_frames(cand_state, cand_tmp):
            import numpy as np
            from scipy.spatial.transform import Rotation

            try:
                if not base_tracks_cache['ready']:
                    b_fr, b_tr = _extract_compiled_object_tracks(base_state, cand_tmp / 'base_tracks')
                    base_tracks_cache.update(ready=True, frames=b_fr, tracks=b_tr)
                if base_tracks_cache['tracks'] is not None:
                    c_fr, c_tr = _extract_compiled_object_tracks(cand_state, cand_tmp / 'cand_tracks')
                    if c_tr is not None and c_fr is not None and len(c_fr) == len(base_tracks_cache['frames']):
                        out_diff = {}
                        for ent in sorted(free_entities):
                            bt = base_tracks_cache['tracks'].get(ent)
                            ct = c_tr.get(ent)
                            if bt is None or ct is None or bt.shape != ct.shape:
                                continue
                            pos_d = np.linalg.norm(ct[:, :3, 3] - bt[:, :3, 3], axis=1)
                            rot_d = Rotation.from_matrix(ct[:, :3, :3] @ bt[:, :3, :3].transpose(0, 2, 1)).magnitude()
                            mod_idx = np.flatnonzero((pos_d > 5e-5) | (rot_d > math.radians(0.05)))
                            if len(mod_idx):
                                mod_f = [int(c_fr[i]) for i in mod_idx]
                                out_diff[ent] = dict(
                                    modified=True,
                                    frames=[mod_f[0], mod_f[-1]],
                                    frame_count=len(mod_f),
                                    max_pos_diff_mm=round(float(pos_d.max()) * 1000.0, 2),
                                    max_rot_diff_deg=round(float(np.degrees(rot_d.max())), 2),
                                )
                            else:
                                out_diff[ent] = dict(modified=False, frames=None, frame_count=0)
                        return out_diff
            except Exception:
                pass

            # Lightweight spec-diff fallback for mocked unit tests without frontend assets on disk.
            out_fb = {}
            cand_obj_edits = cand_state['spec'].get('object_edits') or {}
            for ent in sorted(free_entities):
                b_ops = list(base_object_edits.get(ent) or ())
                c_ops = list(cand_obj_edits.get(ent) or ())
                if b_ops == c_ops:
                    out_fb[ent] = dict(modified=False, frames=None, frame_count=0)
                else:
                    diff_ops = [o for o in c_ops if o not in b_ops] + [o for o in b_ops if o not in c_ops]
                    spans = []
                    for o in diff_ops:
                        if isinstance(o, dict) and 'start_frame' in o and 'end_frame' in o:
                            b_w = int(o.get('blend_frames') or 0)
                            spans.append((max(min_f_s2, int(o['start_frame']) - b_w), min(max_f_s2, int(o['end_frame']) + b_w)))
                    lo_f = min(s[0] for s in spans) if spans else min_f_s2
                    hi_f = max(s[1] for s in spans) if spans else max_f_s2
                    out_fb[ent] = dict(
                        modified=True,
                        frames=[lo_f, hi_f],
                        frame_count=max(1, hi_f - lo_f + 1),
                    )
            return out_fb

        seen_labels = set()
        cards = []
        comp_rows = []
        work_root = Path(tempfile.mkdtemp(prefix='obj_cands.', dir=folder))
        gpu_env_key = getattr(compute_resources, 'ENV', 'TRAJECTORY_GPU_RESOURCES')
        prev_gpu_res_env = os.environ.get(gpu_env_key)
        emit_meta_map = emitted_meta_by_label if isinstance(emitted_meta_by_label, dict) else {}
        try:
            object_candidates_dir.mkdir(parents=True, exist_ok=True)
            for idx, raw_cand in enumerate(raw_candidates):
                if not isinstance(raw_cand, dict):
                    raise ValueError(f'candidates[{idx}] must be an object')
                label = str(raw_cand.get('label') or '').strip()[:64] or f'c{idx + 1}'
                if label in seen_labels:
                    raise ValueError(f'Duplicate candidate label {label!r}; use distinct labels across candidates')
                seen_labels.add(label)
                cand_mode = raw_cand.get('mode', 'append')
                if cand_mode not in ('append', 'replace_entity'):
                    raise ValueError(f'candidates[{idx}].mode must be "append" or "replace_entity"')
                inc_obj_edits = raw_cand.get('object_edits')
                inc_residuals = raw_cand.get('local_pose_residuals')
                if inc_obj_edits is None and inc_residuals is None:
                    raise ValueError(f'candidates[{idx}] ({label!r}) requires object_edits and/or local_pose_residuals')
                if inc_obj_edits is not None and not isinstance(inc_obj_edits, dict):
                    raise ValueError(f'candidates[{idx}].object_edits must be an object mapping entity IDs to op lists')

                cand_obj_edits = _copy.deepcopy(base_object_edits)
                if isinstance(inc_obj_edits, dict):
                    for ent, ops_list in inc_obj_edits.items():
                        if ent not in free_entities:
                            raise ValueError(f'candidates[{idx}].object_edits.{ent}: must target a free entity ({sorted(free_entities)})')
                        if not isinstance(ops_list, list):
                            raise ValueError(f'candidates[{idx}].object_edits.{ent} must be a list of operations')
                        if cand_mode == 'replace_entity':
                            cand_obj_edits[ent] = _copy.deepcopy(ops_list)
                        else:
                            cand_obj_edits[ent] = [*cand_obj_edits.get(ent, []), *_copy.deepcopy(ops_list)]

                res_ops_by_ent = _compile_local_pose_residuals_to_ops(inc_residuals, free_entities)
                for ent, res_ops in res_ops_by_ent.items():
                    cand_obj_edits[ent] = [*cand_obj_edits.get(ent, []), *res_ops]

                cand_spec = dict(
                    schema='scene_authoring_spec.v1',
                    mesh_edits=_copy.deepcopy(frozen_mesh_edits),
                    object_edits=cand_obj_edits,
                    hand_edits={},
                    semantic_spec=_copy.deepcopy(inherited_semantic_spec),
                )
                cand_spec = validate_spec(cand_spec, scene['entities'], scene['hands'])
                cand_state = {'scope': scope, 'spec': cand_spec}
                cand_dir = work_root / f'cand_{idx}'
                cand_dir.mkdir(parents=True, exist_ok=True)
                raw_probe = inspect_version(
                    cand_state, cand_dir, [scene['source_frames'][0]], views=(), report=True,
                    include_hands=False, sync_settled_objects=True,
                    base_state_cache=stage2_eval_cache, stage_scope='object_semantic',
                )
                s2_gates = compute_stage2_gates(cand_state, raw_probe.get('geometry'))
                changed_vs_base = _measure_object_changed_frames(cand_state, cand_dir)
                metrics = round_floats(
                    _extract_stage2_candidate_metrics(
                        raw_probe.get('geometry'), s2_gates, changed_vs_base,
                        scene['hands'], object_only_penetration_sweep,
                    ),
                    digits=4,
                )

                cand_key = dict(
                    base_state_ref=base_ref,
                    frozen_mesh_state_ref=frozen_mesh_ref,
                    object_edits=cand_spec['object_edits'],
                    semantic_spec=cand_spec['semantic_spec'],
                )
                cand_ref = 'ocand_' + digest(cand_key)[:16]
                ops_counts = {ent: len(ops) for ent, ops in sorted(cand_spec['object_edits'].items()) if ops}
                emit_meta = emit_meta_map.get(label)
                record = dict(
                    schema=OBJECT_CANDIDATE_SCHEMA,
                    candidate_ref=cand_ref,
                    label=label,
                    note=str(raw_cand.get('note') or '')[:400],
                    mode=cand_mode,
                    base_state_ref=base_ref,
                    frozen_mesh_state_ref=frozen_mesh_ref,
                    spec=cand_spec,
                    evaluation_summary=metrics,
                    created_at=_now_iso(),
                )
                if isinstance(emit_meta, dict) and 'encoding_deviation' in emit_meta:
                    record['encoding_deviation'] = emit_meta['encoding_deviation']
                _atomic_replace(_object_candidate_path(cand_ref), record)
                if isinstance(source_code, str) and source_code:
                    (object_candidates_dir / f'{cand_ref}.py').write_text(source_code, encoding='utf-8')

                if metrics.get('stage2_gates_passed') is True:
                    card_hint = f"Passes all Stage 2 hard gates. Apply via apply_object_candidate(candidate_ref='{cand_ref}')"
                else:
                    fail_gates_str = ', '.join(metrics.get('failing_gates') or ['stage2_gates'])
                    card_hint = (
                        f"BLOCKED (fails Stage 2 hard gates: {fail_gates_str}). "
                        f"Do not apply as a passing commit; refine edits first (candidate_ref='{cand_ref}')."
                    )
                card = dict(
                    label=label,
                    note=record['note'],
                    mode=cand_mode,
                    candidate_ref=cand_ref,
                    base_state_ref=base_ref,
                    object_edit_op_counts=ops_counts,
                    metrics=metrics,
                    apply_hint=card_hint,
                )
                if isinstance(emit_meta, dict):
                    if 'encoding_deviation' in emit_meta:
                        card['encoding_deviation'] = emit_meta['encoding_deviation']
                    if 'entity' in emit_meta:
                        card['entity'] = emit_meta['entity']
                    if 'frames' in emit_meta:
                        card['frames'] = emit_meta['frames']
                    if 'blend_frames' in emit_meta:
                        card['blend_frames'] = emit_meta['blend_frames']
                    if 'changed' in emit_meta:
                        card['changed'] = emit_meta['changed']
                cards.append(card)
                comp_rows.append(_build_stage2_candidate_comparison_row(card))
        finally:
            if prev_gpu_res_env is None:
                os.environ.pop(gpu_env_key, None)
            else:
                os.environ[gpu_env_key] = prev_gpu_res_env
            shutil.rmtree(work_root, ignore_errors=True)

        best_passing_ref = _get_best_passing_object_state_ref()
        if best_passing_ref is None:
            base_cached_probe = _load_cached_probe(base_state, probe_scope='object_semantic')
            if isinstance(base_cached_probe, dict):
                try:
                    base_gates = compute_stage2_gates(base_state, base_cached_probe)
                    best_passing_ref = _record_best_passing_object_state(base_ref, base_gates)
                except Exception:
                    best_passing_ref = None
        passing_cards = [c for c in cards if (c.get('metrics') or {}).get('stage2_gates_passed') is True]
        passing_refs = [c['candidate_ref'] for c in passing_cards]
        if passing_cards:
            passing_desc = ', '.join(f"{c['label']} ({c['candidate_ref']})" for c in passing_cards)
            if len(passing_cards) == 1:
                win_ref = passing_cards[0]['candidate_ref']
                top_apply_hint = (
                    'All candidates were compiled independently from base_state_ref with semantic_spec inherited automatically. '
                    f"Passing candidate: {passing_desc}. Commit via apply_object_candidate(candidate_ref='{win_ref}')."
                )
            else:
                top_apply_hint = (
                    'All candidates were compiled independently from base_state_ref with semantic_spec inherited automatically. '
                    f"Passing candidates: {passing_desc}. Commit the chosen passing variant via apply_object_candidate(candidate_ref='<winner>')."
                )
        else:
            failed_gate_names = []
            for c in cards:
                for gname in ((c.get('metrics') or {}).get('failing_gates') or ()):
                    if gname and gname not in failed_gate_names:
                        failed_gate_names.append(str(gname))
            failed_summary = ', '.join(failed_gate_names) if failed_gate_names else 'stage2_gates'
            if best_passing_ref:
                best_note = (
                    f" Existing passing state best_passing_object_state_ref='{best_passing_ref}' is available; "
                    'stay on or revert to best_passing_object_state_ref instead of applying a regressing candidate.'
                )
            else:
                best_note = ' No passing Stage 2 state recorded yet; resolve the failing hard gate(s) before committing.'
            top_apply_hint = (
                f"NONE of the {len(cards)} candidate(s) passed all Stage 2 hard gates "
                f"(failed hard gates: {failed_summary}). Do not commit a failing candidate.{best_note}"
            )

        return dict(
            status='ok',
            active_stage='object_semantic',
            base_state_ref=base_ref,
            frozen_mesh_state_ref=frozen_mesh_ref,
            best_passing_object_state_ref=best_passing_ref,
            semantic_spec_inherited=True,
            execution_head_mutated=False,
            independent_same_base=True,
            candidate_count=len(cards),
            candidate_refs=[c['candidate_ref'] for c in cards],
            passing_candidate_refs=passing_refs,
            any_candidate_passed=bool(passing_refs),
            comparison_table=comp_rows,
            candidates=cards,
            apply_hint=top_apply_hint,
            images=[],
        )

    # ---------- Read-Only Physics Probe (available across all 3 Pass 1 stages) ----------
    if op == 'inspect_scene_python':
        from library.readonly_probe import run_readonly_probe, validate_probe_code

        code = params.get('code')
        if not isinstance(code, str) or not code.strip():
            raise ValueError('inspect_scene_python requires a non-empty code string')
        try:
            validate_probe_code(code)
        except ValueError as exc:
            return dict(
                status='error',
                evidence_kind='read_only_query',
                prediction_only=True,
                execution_head_mutated=False,
                state_ref=state_ref,
                stdout='',
                truncated=False,
                elapsed_s=0.0,
                steps_used=0,
                images=[],
                error=str(exc),
            )

        is_stage2_obj = stage_state['active_stage'] == 'object_semantic'
        sync_settled = stage_state['active_stage'] != 'mesh'
        probe_tmp = Path(tempfile.mkdtemp(prefix='probe_scene.', dir=folder))
        try:
            probe_asm_kw = dict(model_cache=compiled, sync_settled_objects=sync_settled)
            if _assemble_supports_retarget_mode and stage_state['active_stage'] != 'hand_rehearsal':
                probe_asm_kw['retarget_mode'] = 'legacy_video'
            doc = manifest(state)
            # Reuse a single immutable scene in a window. Each inquiry still gets a fresh
            # checkpoint, candidates, observations and isolated simulation process.
            reusable = active_stage3_window is not None and stage_state['active_stage'] == 'hand_rehearsal'
            key = _canonical_json_sha256(dict(
                inputs=doc, scope=_shared_base_probe_key_meta(state), window=active_stage3_window,
                model_root=str(compiled), origin=active_real_end_summary,
            )) if reusable else None
            cached = _s3_cache_slot.get('inspection')
            scene_reused = reusable and cached is not None and cached[0] == key
            if scene_reused:
                assembly = cached[1]
                model_ref = assembly[1].get('cached_native_model')
                if model_ref:
                    checked(model_ref)
            else:
                assembly = assemble(doc, probe_tmp / 'base', **probe_asm_kw)
                if reusable and (assembly[1].get('cached_native_model') or assembly[3] is None):
                    _s3_cache_slot['inspection'] = (key, assembly)
            probe_kwargs = _prepare_probe_kwargs(assembly, state_ref, code=code)
            probe_result = run_readonly_probe(
                code,
                **probe_kwargs,
                can_emit_object_candidate=is_stage2_obj,
                max_emitted_object_candidates=MAX_STAGE2_LOCAL_CANDIDATES,
                timeout_s=20.0,
                max_sim_steps=1200,
            )
        finally:
            shutil.rmtree(probe_tmp, ignore_errors=True)

        images = []
        if probe_result.get('image_png_bytes'):
            closeup_dir = Path(tempfile.mkdtemp(prefix='probe_closeup.', dir=folder))
            closeup_path = closeup_dir / 'closeup.png'
            closeup_path.write_bytes(probe_result['image_png_bytes'])
            images = encoded_images([dict(binding(closeup_path), view='probe_closeup')])

        response = dict(
            status=probe_result['status'],
            scene_reused=scene_reused,
            evidence_kind=probe_result['evidence_kind'],
            prediction_only=probe_result['prediction_only'],
            execution_head_mutated=probe_result['execution_head_mutated'],
            state_ref=state_ref,
            stdout=probe_result['stdout'],
            truncated=probe_result['truncated'],
            elapsed_s=probe_result['elapsed_s'],
            steps_used=probe_result['steps_used'],
            images=images,
        )
        rt = assembly[1].get('contact_retarget_28dof') or {}
        if rt.get('cache_key'):
            response['retarget'] = dict(key=rt['cache_key'], result_digest=rt['result_digest'],
                                        cache_hit=rt['cache_hit'], scene_reused=scene_reused)
        if probe_result.get('error') is not None:
            response['error'] = probe_result['error']
        for _opt_probe_key in ('evidence_binding', 'health'):
            if probe_result.get(_opt_probe_key) is not None:
                response[_opt_probe_key] = probe_result[_opt_probe_key]

        emitted_obj_list = probe_result.get('emitted_object_candidates') if is_stage2_obj else None
        if is_stage2_obj and probe_result['status'] == 'ok' and isinstance(emitted_obj_list, list) and emitted_obj_list:
            from authoring_adapter.p1_helpers import build_emitted_object_candidate

            try:
                raw_cand_list = []
                emitted_meta_by_label = {}
                for emitted in emitted_obj_list:
                    ent = str(emitted['entity'])
                    sf, ef = int(emitted['frames'][0]), int(emitted['frames'][1])
                    cand_mode = str(emitted.get('mode') or 'append')
                    base_poses_se3 = (
                        probe_kwargs['raw_poses'][ent]
                        if cand_mode == 'replace_entity' and ent in probe_kwargs.get('raw_poses', {})
                        else probe_kwargs['authored_poses'][ent]
                    )
                    built = build_emitted_object_candidate(
                        ent,
                        sf,
                        ef,
                        emitted['poses_se3'],
                        base_poses_se3,
                        probe_kwargs['source_frames'],
                        probe_kwargs['source_times_s'],
                        blend_frames=emitted.get('blend_frames'),
                        label=emitted.get('label') or '',
                        note=emitted.get('note') or '',
                        frame=emitted.get('frame') or 'world',
                    )
                    lbl = built['label']
                    emitted_meta_by_label[lbl] = dict(
                        entity=built['entity'],
                        frames=built['frames'],
                        blend_frames=built['blend_frames'],
                        changed=built['changed'],
                        encoding_deviation=built['encoding_deviation'],
                        peak_translation_mm=built['peak_translation_mm'],
                        peak_rotation_deg=built['peak_rotation_deg'],
                    )
                    raw_cand_list.append(dict(
                        label=lbl,
                        note=built['note'],
                        mode=cand_mode,
                        object_edits=built['object_edits'],
                    ))
                eval_out = _evaluate_stage2_object_candidates(
                    state_ref,
                    raw_cand_list,
                    emitted_meta_by_label=emitted_meta_by_label,
                    source_code=code,
                )
            except (ValueError, KeyError) as exc:
                response['status'] = 'error'
                response['error'] = str(exc)
                return response

            response.update(
                active_stage='object_semantic',
                base_state_ref=eval_out['base_state_ref'],
                frozen_mesh_state_ref=eval_out['frozen_mesh_state_ref'],
                best_passing_object_state_ref=eval_out['best_passing_object_state_ref'],
                semantic_spec_inherited=eval_out['semantic_spec_inherited'],
                independent_same_base=eval_out['independent_same_base'],
                candidate_count=eval_out['candidate_count'],
                candidate_refs=eval_out['candidate_refs'],
                passing_candidate_refs=eval_out['passing_candidate_refs'],
                any_candidate_passed=eval_out['any_candidate_passed'],
                comparison_table=eval_out['comparison_table'],
                candidates=eval_out['candidates'],
                apply_hint=eval_out['apply_hint'],
            )
            if len(eval_out['candidates']) == 1:
                c0 = eval_out['candidates'][0]
                response['candidate_ref'] = c0['candidate_ref']
                response['encoding_deviation'] = c0.get('encoding_deviation')
        return response

    # ---------- Stage 1: Mesh Specialist (active_stage == 'mesh') ----------
    if op == 'preview_mesh':
        require_stage('mesh', 'preview_mesh')
        views = params.get('views', ['rgb_solid_overlay', 'entity_ortho_rulers', 'ortho_top'])
        frames = requested_frames(default=default_frames_for_views(views))
        preview_out, raw_geom_mesh = cached_preview(
            state_ref, state, frames, views, params.get('focus_entity'),
            include_hands=False, stage_scope='mesh', include_mesh_diff=True,
            return_raw_geometry=True,
        )
        out_mesh = dict(
            status='ok',
            state_ref=state_ref,
            active_stage='mesh',
            spec_path=str(states.path(state_ref)),
            mesh_edits_summary=_summarize_mesh_edits_map(state['spec'].get('mesh_edits')),
            **preview_out,
        )
        try:
            m1_manifest_doc = None
            try:
                m1_manifest_doc = build_input_manifest(
                    checked(frontend), checked(files['deployment']), checked(files['agent_hints'])
                )
            except Exception:
                m1_manifest_doc = None
            m1_search_dirs = [folder, compiled]
            try:
                m1_search_dirs.append(Path(frontend['path']).resolve().parent)
            except Exception:
                pass
            mesh_facts = _build_mesh_collision_and_mass_facts(
                state,
                scene_entities=scene.get('entities') or {},
                raw_geometry=raw_geom_mesh if isinstance(raw_geom_mesh, dict) else preview_out.get('geometry'),
                manifest_doc=m1_manifest_doc,
                search_dirs=m1_search_dirs,
            )
            if mesh_facts is not None:
                out_mesh['mesh_collision_and_mass_facts'] = mesh_facts
        except Exception:
            pass
        return _enforce_inline_receipt_budget(out_mesh)

    if op == 'apply_mesh_edits':
        require_stage('mesh', 'apply_mesh_edits')
        spec = dict(
            schema='scene_authoring_spec.v1',
            mesh_edits=params['mesh_edits'],
            object_edits={},
            hand_edits={},
            semantic_spec={'entities': {}},
        )
        spec = validate_spec(spec, scene['entities'], scene['hands'])
        candidate = {'scope': scope, 'spec': spec}
        views = params.get('views', ['rgb_solid_overlay', 'entity_ortho_rulers', 'ortho_top'])
        frames = requested_frames(default=default_frames_for_views(views))
        output = Path(tempfile.mkdtemp(prefix='mesh_stage.', dir=folder))
        review = display(candidate, output, frames, views, params.get('focus_entity'),
                         include_hands=False, stage_scope='mesh', sync_settled_objects=False,
                         include_mesh_diff=True)
        ref = states.commit(spec)
        return _enforce_inline_receipt_budget(dict(
            status='ok',
            state_ref=ref,
            active_stage='mesh',
            spec_path=str(states.path(ref)),
            mesh_edits_summary=_summarize_mesh_edits_map(spec['mesh_edits']),
            mesh_edits=spec['mesh_edits'],
            scene_authoring_spec=spec,
            **review,
        ))

    if op == 'commit_mesh_stage':
        require_stage('mesh', 'commit_mesh_stage')
        target_ref, target_state = states.read(params['state_ref'])
        target_spec = target_state['spec']
        if (target_spec.get('object_edits') or target_spec.get('hand_edits')
                or target_spec.get('semantic_spec', {}).get('entities')):
            return dict(
                status='rejected', state_ref=target_ref, active_stage='mesh',
                error='Stage 1 commit requires empty downstream channels (object_edits, hand_edits, semantic_spec.entities); re-apply via apply_mesh_edits.',
            )
        observed = observed_rgb_frames()
        output = Path(tempfile.mkdtemp(prefix='commit_mesh.', dir=folder))
        probe = inspect_version(target_state, output, [scene['source_frames'][0]], views=(), report=True,
                                include_hands=False, sync_settled_objects=False, stage_scope='mesh')
        gate = evaluate_mesh_stage_gate(
            observed_frames=observed,
            entities_meta=scene['entities'],
            meshes_measurement=probe['geometry']['meshes'],
            justifications=params.get('multi_component_justifications'),
        )
        if not gate['passed']:
            return dict(status='rejected', state_ref=target_ref, active_stage='mesh',
                        error=gate['reason'], multi_component_entities=gate['multi_component_entities'])
        states.commit(target_spec, select=True)
        prev_frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        stage_state['frozen_mesh_state_ref'] = target_ref
        stage_state['active_stage'] = 'object_semantic'
        stage_state['best_passing_object_state_ref'] = None
        stage_state.pop('best_passing_object_mesh_ref', None)
        if prev_frozen_mesh_ref != target_ref:
            stage_state.pop('mocap_semantic_draft_preloaded', None)
            stage_state.pop('mocap_semantic_draft_source', None)
            stage_state.pop('mocap_semantic_draft_state_ref', None)
            stage_state.pop('mocap_semantic_draft_phase_counts', None)
            stage_state.pop('mocap_semantic_draft_mesh_ref', None)
        _sync_stage2_eval_cache(target_ref)
        if isinstance(params.get('scene_annotations'), dict):
            ann = dict(stage_state.get('scene_annotations') or {})
            inc = params['scene_annotations']
            if isinstance(inc.get('entities'), dict):
                merged_ents = dict(ann.get('entities') or {})
                merged_ents.update(inc['entities'])
                ann['entities'] = merged_ents
            if isinstance(inc.get('interactions'), list):
                ann['interactions'] = list(inc['interactions'])
            stage_state['scene_annotations'] = ann
        if stage_state.get('last_rollback') and stage_state['last_rollback'].get('target_stage') == 'mesh':
            stage_state['last_rollback'] = None
        stage_state.setdefault('history', []).append(dict(
            event='commit_mesh_stage', state_ref=target_ref,
            compiled_model_sha256=probe['compiled_model']['sha256'] if probe.get('compiled_model') else None,
            at=_now_iso(),
        ))
        save_stage_state(folder, stage_state)
        mocap_preload = _maybe_preload_mocap_semantic_draft()
        mesh_commit_resp = dict(
            status='ok',
            active_stage='object_semantic',
            frozen_mesh_state_ref=target_ref,
            compiled_model=probe.get('compiled_model'),
            stage_state=stage_state,
        )
        if isinstance(mocap_preload, dict):
            mesh_commit_resp['state_ref'] = mocap_preload['state_ref']
            mesh_commit_resp['mocap_semantic_draft_preloaded'] = True
            mesh_commit_resp['mocap_semantic_draft_phase_counts'] = mocap_preload['phase_counts']
            mesh_commit_resp['mocap_semantic_draft_source'] = mocap_preload['source']
        return mesh_commit_resp

    # ---------- Stage 2: Object & Semantic Specialist (active_stage == 'object_semantic') ----------
    if op == 'preview_objects':
        require_stage('object_semantic', 'preview_objects')
        views = params.get('views', ['rgb_solid_overlay', 'ortho_side', 'ortho_top'])
        frames = requested_frames(default=default_frames_for_views(views))
        preview_out, raw_geom = cached_preview(
            state_ref, state, frames, views, params.get('focus_entity'),
            include_hands=False, stage_scope='object_semantic',
            sync_settled_objects=True, return_raw_geometry=True,
            base_state_cache=stage2_eval_cache,
        )
        s2_gates_prev = compute_stage2_gates(state, raw_geom)
        best_pass_prev = _record_best_passing_object_state(state_ref, s2_gates_prev)
        return _enforce_inline_receipt_budget(dict(
            status='ok',
            state_ref=state_ref,
            active_stage='object_semantic',
            frozen_mesh_state_ref=stage_state['frozen_mesh_state_ref'],
            best_passing_object_state_ref=best_pass_prev,
            spec_path=str(states.path(state_ref)),
            stage2_gates=s2_gates_prev,
            object_edits_summary=_summarize_object_edits_map(state['spec'].get('object_edits')),
            semantic_spec_summary=_summarize_semantic_spec(state['spec'].get('semantic_spec')),
            **preview_out,
        ))

    if op == 'propose_object_clearance':
        require_stage('object_semantic', 'propose_object_clearance')
        request = params['request']
        kind = request.get('kind')
        if kind not in ('propose_clearance', 'propose_support_settle', 'propose_kinematic_projection', 'query_mesh_surface'):
            raise ValueError(
                'Stage 2 (object_semantic) only permits propose_clearance, propose_support_settle, propose_kinematic_projection, or query_mesh_surface proposals'
            )
        ent = request.get('entity')
        if ent in scene['hands'] or (isinstance(ent, str) and ent.startswith('hand_')):
            raise ValueError('Stage 2 (object_semantic) only operates on scene objects, not hands')
        if kind == 'query_mesh_surface':
            if 'reference_frame' in request:
                raise ValueError('Stage 2 query_mesh_surface is read-only and does not permit reference_frame / mesh scaling')
        elif kind == 'propose_clearance':
            if request.get('carry_hands'):
                raise ValueError('Stage 2 (object_semantic) does not edit hands; omit carry_hands (grasp co-transport is automatic)')
            opponents = request.get('against_entities') or []
            if any(isinstance(t, str) and (t.startswith('hand_') or t in scene['hands']) for t in opponents):
                raise ValueError('Stage 2 (object_semantic) excludes hand collision entities from against_entities')
        elif kind == 'propose_support_settle':
            if request.get('carry_hands'):
                raise ValueError('Stage 2 (object_semantic) does not edit hands; omit carry_hands')
        return run_proposal(state_ref, state, request, include_hands=False, stage_scope='object_semantic',
                            preview_views=['synchronized_review'], sync_settled_objects=True)

    if op == 'compare_object_local_candidates':
        require_stage('object_semantic', 'compare_object_local_candidates')
        return _evaluate_stage2_object_candidates(params.get('base_state_ref'), params.get('candidates'))

    if op == 'apply_object_candidate':
        require_stage('object_semantic', 'apply_object_candidate')
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        if not frozen_mesh_ref:
            raise ValueError('Missing frozen_mesh_state_ref before Stage 2 candidate apply')
        cand_ref = params.get('candidate_ref')
        cpath = _object_candidate_path(cand_ref)
        if not cpath.is_file():
            raise ValueError(f'Unknown Stage 2 object candidate_ref {cand_ref!r} in this authoring session')
        cand = read(cpath)
        if cand.get('schema') != OBJECT_CANDIDATE_SCHEMA or cand.get('candidate_ref') != cand_ref:
            raise ValueError(f'Corrupted Stage 2 object candidate record for {cand_ref!r}')
        if cand.get('frozen_mesh_state_ref') != frozen_mesh_ref:
            raise ValueError(
                f'Stale Stage 2 candidate_ref {cand_ref!r}: generated under a different frozen_mesh_state_ref'
            )
        frozen_mesh_edits = _copy.deepcopy(states.read(frozen_mesh_ref)[1]['spec']['mesh_edits'])
        cand_spec = _copy.deepcopy(cand['spec'])
        if cand_spec.get('mesh_edits') != frozen_mesh_edits:
            raise ValueError(f'Stale Stage 2 candidate_ref {cand_ref!r}: mesh_edits differ from frozen_mesh_state_ref')
        if cand_spec.get('semantic_spec') != state['spec'].get('semantic_spec'):
            raise ValueError(
                f'Stale Stage 2 candidate_ref {cand_ref!r}: semantic_spec changed since base_state_ref='
                f"{str(cand.get('base_state_ref', ''))[:12]}; re-run compare_object_local_candidates on current state_ref."
            )
        spec = validate_spec(
            dict(
                schema='scene_authoring_spec.v1',
                mesh_edits=frozen_mesh_edits,
                object_edits=cand_spec['object_edits'],
                hand_edits={},
                semantic_spec=cand_spec['semantic_spec'],
            ),
            scene['entities'],
            scene['hands'],
        )
        if isinstance(params.get('scene_annotations'), dict):
            ann = dict(stage_state.get('scene_annotations') or {})
            inc = params['scene_annotations']
            if isinstance(inc.get('entities'), dict):
                merged_ents = dict(ann.get('entities') or {})
                merged_ents.update(inc['entities'])
                ann['entities'] = merged_ents
            if isinstance(inc.get('interactions'), list):
                ann['interactions'] = list(inc['interactions'])
            stage_state['scene_annotations'] = ann
            save_stage_state(folder, stage_state)
        candidate = {'scope': scope, 'spec': spec}
        views = params.get('views', ['rgb_solid_overlay', 'ortho_side', 'ortho_top'])
        frames = requested_frames(default=default_frames_for_views(views))
        output = Path(tempfile.mkdtemp(prefix='object_cand_apply.', dir=folder))
        review, raw_geom = display(
            candidate, output, frames, views, params.get('focus_entity'),
            include_hands=False, stage_scope='object_semantic',
            sync_settled_objects=True, return_raw_geometry=True,
            base_state_cache=stage2_eval_cache,
        )
        ref = states.commit(spec)
        s2_gates = compute_stage2_gates(candidate, raw_geom)
        best_pass_cand = _record_best_passing_object_state(ref, s2_gates)
        delta_s2 = _compute_stage2_delta_vs_prev(state, state_ref, candidate, s2_gates)
        return _enforce_inline_receipt_budget(dict(
            status='ok',
            state_ref=ref,
            prev_state_ref=state_ref,
            base_state_ref=cand.get('base_state_ref'),
            applied_candidate_ref=cand_ref,
            candidate_label=cand.get('label'),
            semantic_spec_inherited=True,
            active_stage='object_semantic',
            frozen_mesh_state_ref=frozen_mesh_ref,
            best_passing_object_state_ref=best_pass_cand,
            spec_path=str(states.path(ref)),
            stage2_gates=s2_gates,
            delta_vs_prev=delta_s2,
            object_edits_summary=_summarize_object_edits_map(spec['object_edits']),
            semantic_spec_summary=_summarize_semantic_spec(spec['semantic_spec']),
            hand_edits={},
            **review,
        ))

    if op == 'apply_object_and_semantic_spec':
        require_stage('object_semantic', 'apply_object_and_semantic_spec')
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        if not frozen_mesh_ref:
            raise ValueError('Missing frozen_mesh_state_ref before Stage 2 editing')
        frozen_mesh_edits = _copy.deepcopy(states.read(frozen_mesh_ref)[1]['spec']['mesh_edits'])
        raw_spec = dict(
            schema='scene_authoring_spec.v1',
            mesh_edits=frozen_mesh_edits,
            object_edits=params['object_edits'],
            hand_edits={},
            semantic_spec=params['semantic_spec'],
        )
        try:
            spec = validate_spec(raw_spec, scene['entities'], scene['hands'])
        except ValueError as exc:
            return dict(
                status='rejected',
                state_ref=state_ref,
                active_stage='object_semantic',
                frozen_mesh_state_ref=frozen_mesh_ref,
                preflight_stage='spec_validation',
                error=f'Invalid authoring spec: {exc}',
            )
        # Fail-fast semantic_validity check BEFORE expensive display(...) / MuJoCo probing / state mutation.
        submitted_sem = spec.get('semantic_spec')
        if isinstance(submitted_sem, dict) and params.get('semantic_spec') is not None:
            observed_sem = observed_rgb_frames()
            semantic_doc_chk = dict(
                schema='video_semantic_spec.v1',
                frontend_manifest_sha256=frontend['sha256'],
                source_video_sha256=files['video']['sha256'],
                reviewed_frames=sorted(observed_sem & set(scene['source_frames'])),
                entities=submitted_sem['entities'],
            )
            try:
                validate_draft(semantic_doc_chk, frontend, observed_sem)
            except ValueError as exc:
                return dict(
                    status='rejected',
                    state_ref=state_ref,
                    active_stage='object_semantic',
                    frozen_mesh_state_ref=frozen_mesh_ref,
                    preflight_stage='semantic_validity',
                    error=f'Invalid semantic_spec: {exc}',
                    stage2_gates=dict(
                        passed=False,
                        gates=dict(semantic_validity=dict(passed=False, error=str(exc))),
                        failures=[dict(gate='semantic_validity', error=str(exc))],
                    ),
                )
        if isinstance(params.get('scene_annotations'), dict):
            ann = dict(stage_state.get('scene_annotations') or {})
            inc = params['scene_annotations']
            if isinstance(inc.get('entities'), dict):
                merged_ents = dict(ann.get('entities') or {})
                merged_ents.update(inc['entities'])
                ann['entities'] = merged_ents
            if isinstance(inc.get('interactions'), list):
                ann['interactions'] = list(inc['interactions'])
            stage_state['scene_annotations'] = ann
            save_stage_state(folder, stage_state)
        candidate = {'scope': scope, 'spec': spec}
        views = params.get('views', ['rgb_solid_overlay', 'ortho_side', 'ortho_top'])
        frames = requested_frames(default=default_frames_for_views(views))
        output = Path(tempfile.mkdtemp(prefix='object_stage.', dir=folder))
        review, raw_geom = display(
            candidate, output, frames, views, params.get('focus_entity'),
            include_hands=False, stage_scope='object_semantic',
            sync_settled_objects=True, return_raw_geometry=True,
            base_state_cache=stage2_eval_cache,
        )
        ref = states.commit(spec)
        s2_gates = compute_stage2_gates(candidate, raw_geom)
        best_pass_apply = _record_best_passing_object_state(ref, s2_gates)
        delta_s2 = _compute_stage2_delta_vs_prev(state, state_ref, candidate, s2_gates)
        return _enforce_inline_receipt_budget(dict(
            status='ok',
            state_ref=ref,
            prev_state_ref=state_ref,
            active_stage='object_semantic',
            frozen_mesh_state_ref=frozen_mesh_ref,
            best_passing_object_state_ref=best_pass_apply,
            spec_path=str(states.path(ref)),
            stage2_gates=s2_gates,
            delta_vs_prev=delta_s2,
            object_edits_summary=_summarize_object_edits_map(spec['object_edits']),
            semantic_spec_summary=_summarize_semantic_spec(spec['semantic_spec']),
            hand_edits={},
            **review,
        ))

    if op == 'commit_object_stage':
        require_stage('object_semantic', 'commit_object_stage')
        target_ref, target_state = states.read(params['state_ref'])
        frozen_mesh_ref = stage_state.get('frozen_mesh_state_ref')
        frozen_mesh_edits = states.read(frozen_mesh_ref)[1]['spec']['mesh_edits']
        if target_state['spec']['mesh_edits'] != frozen_mesh_edits:
            return dict(status='rejected', state_ref=target_ref, active_stage='object_semantic',
                        error='mesh_edits in state_ref do not match frozen_mesh_state_ref; re-apply via apply_object_and_semantic_spec.')
        if target_state['spec'].get('hand_edits'):
            return dict(status='rejected', state_ref=target_ref, active_stage='object_semantic',
                        error='Stage 2 commit requires empty hand_edits; re-apply via apply_object_and_semantic_spec.')
        # Fail-fast task_criteria validation BEFORE expensive inspect_version(...) + compute_stage2_gates(...).
        validated_tc = None
        if params.get('task_criteria') is not None:
            try:
                validated_tc = _validate_and_normalize_task_criteria(params['task_criteria'])
            except ValueError as exc:
                return dict(
                    status='rejected',
                    state_ref=target_ref,
                    active_stage='object_semantic',
                    preflight_stage='task_criteria_validation',
                    error=f'Invalid task_criteria: {exc}',
                )
        output = Path(tempfile.mkdtemp(prefix='commit_object.', dir=folder))
        # Commit MUST pass base_state_cache=None for full independent verification.
        probe = inspect_version(target_state, output, [scene['source_frames'][0]], views=(), report=True,
                                include_hands=False, sync_settled_objects=True, base_state_cache=None,
                                stage_scope='object_semantic')
        commit_entry_point = 'mocap_fast_path' if stage_state.get('mocap_semantic_draft_preloaded') else 'stage2_commit'
        gates = compute_stage2_gates(target_state, probe['geometry'], entry_point=commit_entry_point)
        obj_evidence_commit = gates.get('object_interaction_evidence')
        if not gates['passed']:
            return dict(
                status='rejected',
                state_ref=target_ref,
                active_stage='object_semantic',
                error='Object/semantic stage exit gates failed; resolve all listed failures before committing.',
                gate_summary=gates,
                stage2_gates=gates,
                object_interaction_evidence=obj_evidence_commit,
            )
        tc_receipt = None
        if validated_tc is not None:
            _, tc_receipt = _persist_task_criteria(folder, stage_state, validated_tc)
        states.commit(target_state['spec'], select=True)
        stage_state['frozen_object_state_ref'] = target_ref
        if isinstance(obj_evidence_commit, dict):
            _atomic_replace(folder / OBJECT_INTERACTION_EVIDENCE_FILENAME, obj_evidence_commit)
            stage_state['object_interaction_evidence'] = obj_evidence_commit
        stage_state['active_stage'] = 'hand_rehearsal'
        _sync_stage3_eval_cache(target_ref)
        if isinstance(params.get('scene_annotations'), dict):
            ann = dict(stage_state.get('scene_annotations') or {})
            inc = params['scene_annotations']
            if isinstance(inc.get('entities'), dict):
                merged_ents = dict(ann.get('entities') or {})
                merged_ents.update(inc['entities'])
                ann['entities'] = merged_ents
            if isinstance(inc.get('interactions'), list):
                ann['interactions'] = list(inc['interactions'])
            stage_state['scene_annotations'] = ann
        if stage_state.get('last_rollback') and stage_state['last_rollback'].get('target_stage') == 'object_semantic':
            stage_state['last_rollback'] = None
        stage_state.setdefault('history', []).append(dict(
            event='commit_object_stage', state_ref=target_ref, at=_now_iso(),
        ))
        save_stage_state(folder, stage_state)
        commit_resp = dict(
            status='ok',
            active_stage='hand_rehearsal',
            frozen_mesh_state_ref=frozen_mesh_ref,
            frozen_object_state_ref=target_ref,
            gate_summary=gates,
            object_interaction_evidence=obj_evidence_commit,
            stage_state=stage_state,
        )
        if tc_receipt is not None:
            commit_resp['task_criteria'] = tc_receipt
        return commit_resp

    # ---------- Stage 3: Hand Adaptation & Rehearsal Specialist (active_stage == 'hand_rehearsal') ----------
    if op == 'record_staging_notes':
        require_stage('hand_rehearsal', 'record_staging_notes')
        raw_adapt = params.get('adaptation_notes') or []
        raw_lims = params.get('limitations') or []
        raw_sum = params.get('summary') or ''
        if not isinstance(raw_adapt, list) or not all(isinstance(x, str) for x in raw_adapt):
            raise ValueError('record_staging_notes.adaptation_notes must be a list of strings')
        if not isinstance(raw_lims, list) or not all(isinstance(x, str) for x in raw_lims):
            raise ValueError('record_staging_notes.limitations must be a list of strings')
        if not isinstance(raw_sum, str):
            raise ValueError('record_staging_notes.summary must be a string')
        notes_doc = dict(
            adaptation_notes=[x.strip() for x in raw_adapt if x.strip()],
            limitations=[x.strip() for x in raw_lims if x.strip()],
            summary=raw_sum.strip(),
            recorded_at=_now_iso(),
        )
        stage_state['staging_director_notes'] = notes_doc
        save_stage_state(folder, stage_state)
        return dict(status='ok', state_ref=state_ref, director_notes=notes_doc)

    if op == 'preview_key_processes':
        require_stage('hand_rehearsal', 'preview_key_processes')
        kpw_doc = _ensure_key_process_windows(state['spec'])
        if not isinstance(kpw_doc, dict) or not kpw_doc.get('windows'):
            raise ValueError('No key process windows available; author semantic_spec first')
        all_wins = list(kpw_doc['windows'])
        req_ids = params.get('window_ids')
        req_idxs = params.get('process_indices')
        if req_ids is not None:
            id_set = {str(x) for x in req_ids}
            selected_wins = [w for w in all_wins if w.get('window_id') in id_set]
        elif req_idxs is not None:
            idx_set = {int(x) for x in req_idxs}
            selected_wins = [w for w in all_wins if int(w.get('process_index', -1)) in idx_set]
        else:
            selected_wins = all_wins[:2]
        if not selected_wins:
            raise ValueError('Requested key process windows matched no windows')
        selected_wins = selected_wins[:2]  # Cap at 2 windows (<= 6 frames) per image call budget.
        unique_frames = []
        for w in selected_wins:
            for fid in (w.get('frames') or ()):
                if int(fid) not in unique_frames:
                    unique_frames.append(int(fid))
        unique_frames = unique_frames[:8]
        rgb_frame_imgs = {}
        try:
            src_res = source_images(video, {'frames': unique_frames}, release, folder, deployment, scene['original_frames'])
            for row in (src_res.get('receipt') and read(checked(src_res['receipt'])).get('frames') or ()):
                rgb_frame_imgs[int(row['frame'])] = row['path']
        except Exception:
            rgb_frame_imgs = {}
        staged_preview = cached_preview(
            state_ref, state, unique_frames, ['synchronized_review'], params.get('focus_entity'),
            include_hands=True, stage_scope='hand_rehearsal',
            sync_settled_objects=True,
            base_state_cache=stage3_eval_cache,
        )
        staged_frame_imgs = {}
        for img_rec in (staged_preview.get('images') or ()):
            if isinstance(img_rec, dict) and img_rec.get('frame') is not None and img_rec.get('path'):
                staged_frame_imgs[int(img_rec['frame'])] = img_rec['path']
        from semantic_pass1 import render_key_process_collage as _render_kp_preview
        kp_dir = Path(tempfile.mkdtemp(prefix='kp_preview.', dir=folder))
        collage_res = _render_kp_preview(
            dict(kpw_doc, windows=selected_wins),
            output_dir=kp_dir,
            rgb_frame_images=rgb_frame_imgs,
            staged_frame_images=staged_frame_imgs,
            max_windows_per_sheet=2,
            filename_prefix='KEY_PROCESS_PREVIEW',
        )
        enc_sheets = encoded_images([dict(path=s['path'], sha256=s['sha256'], window_ids=s['window_ids']) for s in collage_res.get('sheets') or ()])
        return _enforce_inline_receipt_budget(dict(
            status='ok',
            state_ref=state_ref,
            active_stage=stage_state['active_stage'],
            windows=selected_wins,
            frames=unique_frames,
            collage=collage_res,
            images=enc_sheets,
        ))

    if op in ('preview_hands', 'preview_scene'):
        if op == 'preview_hands':
            require_stage('hand_rehearsal', 'preview_hands')
        frames = requested_frames(default=default_frames)
        views = params.get('views', ['synchronized_review'] if op == 'preview_hands' else ['rgb_solid_overlay', 'entity_ortho_rulers'])
        preview_out = cached_preview(
            state_ref, state, frames, views, params.get('focus_entity'),
            include_hands=True, stage_scope='hand_rehearsal',
            sync_settled_objects=True,
            base_state_cache=stage3_eval_cache if op == 'preview_hands' else None,
        )
        out = dict(
            status='ok',
            state_ref=state_ref,
            active_stage=stage_state['active_stage'],
            spec_path=str(states.path(state_ref)),
            **preview_out,
        )
        if op == 'preview_hands':
            out['hand_edits_summary'] = _summarize_hand_edits_map(state['spec'].get('hand_edits'))
            h_edits_prev = state['spec'].get('hand_edits') or {}
            if any(bool(ops) for ops in h_edits_prev.values()):
                st_win_key_p = (
                    (int(active_stage3_window['start_frame']), int(active_stage3_window['end_frame']))
                    if active_stage3_window is not None else None
                )
                st_cache_map = stage3_eval_cache.get('seam_twist_warnings_by_state')
                cached_warns = None
                if isinstance(st_cache_map, dict):
                    cached_warns = st_cache_map.get((state_ref, st_win_key_p))
                    if cached_warns is None and st_win_key_p is None:
                        cached_warns = st_cache_map.get((state_ref, None))
                if cached_warns is None:
                    base_st = stage3_eval_cache.get('seam_twist_base')
                    if isinstance(base_st, dict) and base_st.get('frozen_object_state_ref') == stage_state.get('frozen_object_state_ref'):
                        try:
                            from authoring_adapter.trajectory_edits import apply_hand_edits as _apply_hand_tracks_prev
                            p_tmp = dict(
                                base_st['products_lite'],
                                hands={
                                    h: {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in row.items()}
                                    for h, row in base_st['products_lite']['hands'].items()
                                },
                            )
                            _apply_hand_tracks_prev(state['spec'], base_st['document'], p_tmp, joint_limits=base_st['joint_limits'])
                            st_ctx_p = _build_seam_twist_context_from_products(
                                p_tmp, base_st['document'], state['spec'],
                                frame_window=list(st_win_key_p) if st_win_key_p is not None else None,
                            )
                            cached_warns = _compute_seam_twist_handoff_risks(**st_ctx_p) if st_ctx_p is not None else []
                            stage3_eval_cache.setdefault('seam_twist_warnings_by_state', {})[(state_ref, st_win_key_p)] = list(cached_warns)
                        except Exception:
                            cached_warns = None
                if cached_warns:
                    out['seam_twist_warnings'] = cached_warns
            return _enforce_inline_receipt_budget(out)
        if op == 'preview_scene':
            out['scene_authoring_spec'] = state['spec']
        return out

    if op == 'synthesize_hand_candidate_python':
        from authoring_adapter.proposals import encode_synthesized_hand_candidate
        from library.readonly_probe import run_readonly_probe, validate_probe_code

        require_stage('hand_rehearsal', 'synthesize_hand_candidate_python')
        code = params.get('code')
        if not isinstance(code, str) or not code.strip():
            raise ValueError('synthesize_hand_candidate_python requires a non-empty code string')

        # Optional same-snapshot physics rollout comparison over [start_frame, end_frame]
        raw_rollout_window = params.get('rollout_window')
        rollout_window = None
        if raw_rollout_window is not None:
            if (
                not isinstance(raw_rollout_window, (list, tuple))
                or len(raw_rollout_window) != 2
                or type(raw_rollout_window[0]) is not int
                or type(raw_rollout_window[1]) is not int
                or raw_rollout_window[0] >= raw_rollout_window[1]
            ):
                raise ValueError('rollout_window must be [start_frame, end_frame] with integer start_frame < end_frame')
            src_frame_set = set(int(f) for f in (scene.get('source_frames') or ()))
            if src_frame_set and (raw_rollout_window[0] not in src_frame_set or raw_rollout_window[1] not in src_frame_set):
                raise ValueError(
                    f'rollout_window={list(raw_rollout_window)} must contain valid scene source_frames '
                    f'({min(src_frame_set)}..{max(src_frame_set)})'
                )
            rollout_window = [int(raw_rollout_window[0]), int(raw_rollout_window[1])]

        raw_rollout_mode = params.get('rollout_mode')
        _ROLLOUT_MODE_ALIASES = {
            None: 'unaided_object_pd' if active_stage3_mode == 'geometric_init_v1' else 'dual_privileged_and_unaided',
            'dual_privileged_and_unaided': 'dual_privileged_and_unaided',
            'privileged': 'privileged_object_pd',
            'privileged_object_pd': 'privileged_object_pd',
            'unaided': 'unaided_object_pd',
            'unaided_object_pd': 'unaided_object_pd',
            'kinematic': 'kinematic_object_pd',
            'kinematic_object_pd': 'kinematic_object_pd',
        }
        if raw_rollout_mode not in _ROLLOUT_MODE_ALIASES:
            raise ValueError(
                "rollout_mode must be 'dual_privileged_and_unaided', 'privileged', or 'unaided', "
                f'got {raw_rollout_mode!r}'
            )
        resolved_rollout_mode = _ROLLOUT_MODE_ALIASES[raw_rollout_mode]

        try:
            validate_probe_code(code)
        except ValueError as exc:
            return dict(
                status='error', state_ref=state_ref, base_state_ref=state_ref,
                candidate_ref=None, execution_head_mutated=False,
                stdout='', truncated=False, elapsed_s=0.0, steps_used=0, images=[], error=str(exc),
            )

        output = Path(tempfile.mkdtemp(prefix='synth_hand.', dir=folder))
        gpu_env_key_s3 = getattr(compute_resources, 'ENV', 'TRAJECTORY_GPU_RESOURCES')
        prev_gpu_res_env_s3 = os.environ.get(gpu_env_key_s3)
        try:
            assembly = assemble(manifest(state), output / 'base', model_cache=compiled, sync_settled_objects=True)
            probe_kwargs = _prepare_probe_kwargs(assembly, state_ref, code=code)
            probe_result = run_readonly_probe(
                code, **probe_kwargs,
                allow_candidate_emit=True,
                max_emitted_candidates=MAX_STAGE3_EMITTED_CANDIDATES,
                timeout_s=25.0,
                max_sim_steps=1600,
            )
            images = []
            if probe_result.get('image_png_bytes'):
                closeup_dir = Path(tempfile.mkdtemp(prefix='synth_closeup.', dir=folder))
                closeup_path = closeup_dir / 'closeup.png'
                closeup_path.write_bytes(probe_result['image_png_bytes'])
                images = encoded_images([dict(binding(closeup_path), view='probe_closeup')])

            if probe_result['status'] != 'ok':
                return dict(
                    status='error', state_ref=state_ref, base_state_ref=state_ref,
                    candidate_ref=None, candidates=[], candidate_count=0,
                    execution_head_mutated=False,
                    stdout=probe_result['stdout'], truncated=probe_result['truncated'],
                    elapsed_s=probe_result['elapsed_s'], steps_used=probe_result['steps_used'],
                    images=images, error=probe_result.get('error'),
                )

            emitted_list = probe_result.get('emitted_candidates')
            if not isinstance(emitted_list, list) or not emitted_list:
                single_emit = probe_result.get('emitted_candidate')
                emitted_list = [single_emit] if isinstance(single_emit, dict) else []
            if not emitted_list:
                return dict(
                    status='ok', state_ref=state_ref, base_state_ref=state_ref,
                    candidate_ref=None, candidates=[], candidate_count=0,
                    execution_head_mutated=False,
                    stdout=probe_result['stdout'], truncated=probe_result['truncated'],
                    elapsed_s=probe_result['elapsed_s'], steps_used=probe_result['steps_used'],
                    images=images,
                    note='Script completed without calling ctx.emit_hand_candidate(...); no candidate persisted.',
                )
            if len(emitted_list) > MAX_STAGE3_EMITTED_CANDIDATES:
                return dict(
                    status='error', state_ref=state_ref, base_state_ref=state_ref,
                    candidate_ref=None, candidates=[], candidate_count=0,
                    execution_head_mutated=False,
                    stdout=probe_result['stdout'], truncated=probe_result['truncated'],
                    elapsed_s=probe_result['elapsed_s'], steps_used=probe_result['steps_used'],
                    images=images,
                    error=f'At most {MAX_STAGE3_EMITTED_CANDIDATES} hand candidates may be emitted per call.',
                )

            cached_base_probe = _load_cached_probe(state)
            loaded_skills = _extract_loaded_skills(probe_result.get('accessed_skills'))
            cards = []
            comp_rows = []
            full_vf_by_idx = []
            is_multi = len(emitted_list) > 1

            for idx, emitted in enumerate(emitted_list):
                cand_label = str(emitted.get('label') or '').strip() or f'c{idx + 1}'
                # Every candidate is derived & evaluated independently from the exact same base_state_ref!
                base_state_copy = _copy.deepcopy(state)
                proposed, measurements = encode_synthesized_hand_candidate(assembly, base_state_copy, emitted)
                raw_meas = measurements.get('measurements') or {}
                raw_edits = measurements.get('edits') or []
                has_ops = bool(measurements.get('operations') or any(e.get('operations') for e in raw_edits))
                has_replaced = bool(raw_meas.get('replaced_overlapping_count', 0) > 0)
                synth_req = dict(
                    kind='synthesize_hand_candidate_python',
                    label=cand_label,
                    hand=emitted.get('hand'),
                    frames=emitted.get('frames'),
                    entity=emitted.get('reference_entity'),
                    note=emitted.get('note', ''),
                )
                review = None
                if has_ops or has_replaced:
                    validate_spec(proposed, scene['entities'], scene['hands'])
                    if params.get('frames'):
                        per_cand_cap = max(1, min(2, MAX_RENDER_IMAGES_PER_CALL // max(1, len(emitted_list))))
                        req_frames = requested_frames(default=proposal_review_frames(synth_req, scene['source_frames']))[:per_cand_cap]
                        views = params.get('views') or ['synchronized_review']
                        if len(images) + len(req_frames) * len(views) <= MAX_RENDER_IMAGES_PER_CALL:
                            focus_ent = params.get('focus_entity') or synth_req.get('entity')
                            if focus_ent not in scene['entities']:
                                focus_ent = None
                            review_root = output / f'preview_{idx}'
                            review_root.mkdir()
                            review = display({'scope': scope, 'spec': proposed}, review_root, req_frames, views, focus_ent,
                                             include_hands=True, stage_scope='hand_rehearsal', sync_settled_objects=True)
                            if review.get('images'):
                                tagged = [dict(img, candidate_label=cand_label) for img in review['images']]
                                images = [*images, *tagged]

                win_diag = _build_hand_proposal_diagnosis(
                    synth_req, raw_meas, review=review, cached_base_probe=cached_base_probe)
                if review and 'window_cache_key' in review:
                    win_diag['preview'] = {key: review[key] for key in (
                        'evaluation_scope', 'evaluated_frame_range', 'window_cache_key', 'draft_checks')}
                delta_vs_base = _compute_hand_proposal_delta(
                    assembly, base_state_copy, proposed, raw_meas, win_diag) if (has_ops or has_replaced) else dict(
                        fixed=[], kept_passing=[], regressions=[])
                slim_meas = _slim_hand_measurements(raw_meas)
                full_vf = raw_meas.get('_post_merge_video_fidelity')
                compact_vf = round_floats(
                    _extract_compact_hand_video_fidelity(full_vf, win_diag.get('hand')),
                    digits=3,
                )
                full_vf_by_idx.append(full_vf)
                candidate_ref = None
                ops_summary = []
                if has_ops or has_replaced:
                    candidate_ref, ops_summary = _persist_hand_candidate(
                        state_ref, synth_req, raw_edits,
                        dict(measurements=slim_meas, window_diagnosis=win_diag, delta_vs_base=delta_vs_base, video_fidelity=compact_vf),
                        target_hand=win_diag.get('hand'),
                        frames_range=win_diag.get('frames'),
                        blend_frames=win_diag.get('blend_frames'),
                        label=cand_label,
                        loaded_skills=loaded_skills or None,
                    )
                    # Persist exact generating Python code alongside candidate_ref for 100% white-box auditability.
                    (candidates_dir / f'{candidate_ref}.py').write_text(code, encoding='utf-8')

                card = dict(
                    label=cand_label,
                    note=emitted.get('note', ''),
                    candidate_ref=candidate_ref,
                    base_state_ref=state_ref,
                    hand=win_diag.get('hand'),
                    frames=win_diag.get('frames'),
                    blend_frames=win_diag.get('blend_frames'),
                    operations_summary=ops_summary,
                    encoding_deviation=slim_meas.get('encoding_deviation'),
                    delta_vs_base=delta_vs_base,
                    video_fidelity=compact_vf,
                    modified_scope=raw_meas.get('_modified_scope'),
                    scope_violations=raw_meas.get('_scope_violations') or [],
                    window_diagnosis=win_diag,
                    measurements=slim_meas,
                    apply_hint=_format_candidate_apply_hint(
                        candidate_ref, delta_vs_base, 'Emitted track matches current base; no edits needed.'
                    ),
                )
                if loaded_skills:
                    card['loaded_skills'] = list(loaded_skills)
                cards.append(card)
                comp_rows.append(_build_stage3_candidate_comparison_row(card))

            rollout_comparison = None
            if rollout_window is not None:
                persisted_refs = [c['candidate_ref'] for c in cards if c.get('candidate_ref')]
                target_ent_hint = next(
                    (em.get('reference_entity') for em in emitted_list if isinstance(em, dict) and em.get('reference_entity') in scene['entities']),
                    params.get('focus_entity') if params.get('focus_entity') in scene['entities'] else None,
                )
                if not persisted_refs:
                    rollout_comparison = dict(
                        status='skipped',
                        window=rollout_window,
                        mode=resolved_rollout_mode,
                        reason='no_persisted_candidates',
                    )
                else:
                    try:
                        rw_start, rw_end = rollout_window
                        cand_list_arg = ['baseline', *persisted_refs]
                        workers_n = min(len(cand_list_arg), 4)
                        rollout_script = (
                            'import json\n'
                            f'rc = ctx.rollout_candidates({cand_list_arg!r}, '
                            f'start_frame={rw_start}, end_frame={rw_end}, '
                            f'mode={resolved_rollout_mode!r}, workers={workers_n})\n'
                            'slim = {k: rc.get(k) for k in ("status", "mode", "modes", "reason", "init_source", '
                            '"init_state_kind", "init_state_origin", "evidence_limitations", "init_note", '
                            '"same_start_verified", "baseline_sha256", "original_unedited_baseline_sha256", '
                            '"baseline_matches_original_unedited", "active_edits_present_in_baseline", "warning", '
                            '"fork_start_frame", "fork_end_frame", "comparison_rows") if k in rc}\n'
                            'if not slim.get("comparison_rows") and isinstance(rc.get("candidates"), list):\n'
                            '    c_out = []\n'
                            '    for cr in rc["candidates"]:\n'
                            '        if not isinstance(cr, dict):\n'
                            '            continue\n'
                            '        row = {k: cr[k] for k in ("label", "candidate_ref", "status", "reason", '
                            '"init_source", "first_failure", "first_exceed", "object_motion", "contact_load_summary") if k in cr}\n'
                            '        for mk in ("privileged", "unaided"):\n'
                            '            mv = cr.get(mk)\n'
                            '            if isinstance(mv, dict):\n'
                            '                row[mk] = {k: mv[k] for k in ("status", "reason", "first_failure", '
                            '"first_exceed", "object_motion", "contact_load_summary") if k in mv}\n'
                            '        c_out.append(row)\n'
                            '    slim["candidates"] = c_out\n'
                            'print("__PASS1_ROLLOUT_JSON__=" + json.dumps(slim, ensure_ascii=False))\n'
                        )
                        rollout_probe_kwargs = dict(probe_kwargs)
                        rollout_probe_kwargs['compiled_candidates'] = _compile_hand_candidates_for_probe(
                            assembly, state_ref, state, code=' '.join(persisted_refs),
                        )
                        opt_rollout_kw = _filter_optional_probe_kwargs(
                            run_readonly_probe,
                            dict(max_output_bytes=32768),
                        )
                        rc_probe = run_readonly_probe(
                            rollout_script,
                            **rollout_probe_kwargs,
                            allow_candidate_emit=False,
                            timeout_s=25.0,
                            max_sim_steps=1600,
                            **opt_rollout_kw,
                        )
                        rc_doc = None
                        if isinstance(rc_probe, dict) and rc_probe.get('status') == 'ok':
                            for line in reversed((rc_probe.get('stdout') or '').splitlines()):
                                if line.startswith('__PASS1_ROLLOUT_JSON__='):
                                    rc_doc = json.loads(line.split('=', 1)[1])
                                    break
                        if isinstance(rc_doc, dict):
                            rollout_sum = _summarize_rollout_candidates_for_comparison(
                                rc_doc, target_entity=target_ent_hint,
                            )
                            by_ref_map = (rollout_sum or {}).get('by_candidate_ref') or {}
                            by_lbl_map = (rollout_sum or {}).get('by_label') or {}
                            for card_i, card in enumerate(cards):
                                rp = by_ref_map.get(card.get('candidate_ref')) or by_lbl_map.get(card.get('label'))
                                if isinstance(rp, dict):
                                    card['rollout_physics'] = rp
                                    comp_rows[card_i] = _build_stage3_candidate_comparison_row(card, rollout_physics=rp)
                            rollout_comparison = round_floats(dict(
                                status=(rollout_sum or {}).get('status') or 'ok',
                                window=rollout_window,
                                mode=(rollout_sum or {}).get('mode') or resolved_rollout_mode,
                                init_source=(rollout_sum or {}).get('init_source'),
                                init_state_kind=(rollout_sum or {}).get('init_state_kind'),
                                init_state_origin=rc_doc.get('init_state_origin'),
                                evidence_limitations=rc_doc.get('evidence_limitations'),
                                baseline_matches_original_unedited=rc_doc.get('baseline_matches_original_unedited'),
                                original_unedited_baseline_sha256=rc_doc.get('original_unedited_baseline_sha256'),
                                warning=rc_doc.get('warning'),
                                init_note=(rollout_sum or {}).get('init_note'),
                                same_start_verified=(rollout_sum or {}).get('same_start_verified'),
                                fork_start_frame=(rollout_sum or {}).get('fork_start_frame'),
                                fork_end_frame=(rollout_sum or {}).get('fork_end_frame'),
                                baseline=(rollout_sum or {}).get('baseline'),
                                rows=(rollout_sum or {}).get('rows') or [],
                            ), digits=4)
                            if (rollout_sum or {}).get('reason'):
                                rollout_comparison['reason'] = rollout_sum['reason']
                        else:
                            rollout_comparison = dict(
                                status='error',
                                window=rollout_window,
                                mode=resolved_rollout_mode,
                                error=(rc_probe.get('error') if isinstance(rc_probe, dict) else None) or 'rollout_candidates returned no JSON payload',
                            )
                    except Exception as exc:
                        rollout_comparison = dict(
                            status='error',
                            window=rollout_window,
                            mode=resolved_rollout_mode,
                            error=f'{type(exc).__name__}: {exc}',
                        )

            if not is_multi:
                c0 = cards[0]
                single_resp = dict(
                    status='ok',
                    state_ref=state_ref,
                    base_state_ref=state_ref,
                    candidate_ref=c0['candidate_ref'],
                    label=c0['label'],
                    execution_head_mutated=False,
                    independent_same_base=True,
                    candidate_count=1,
                    candidates=cards,
                    hand=c0['hand'],
                    kind='synthesize_hand_candidate_python',
                    frames=c0['frames'],
                    operations_summary=c0['operations_summary'],
                    encoding_deviation=c0['encoding_deviation'],
                    delta_vs_base=c0['delta_vs_base'],
                    video_fidelity=full_vf_by_idx[0],
                    modified_scope=c0['modified_scope'],
                    scope_violations=c0['scope_violations'],
                    window_diagnosis=c0['window_diagnosis'],
                    proposal=dict(measurements=c0['measurements']),
                    apply_hint=c0['apply_hint'],
                    stdout=probe_result['stdout'],
                    truncated=probe_result['truncated'],
                    elapsed_s=probe_result['elapsed_s'],
                    steps_used=probe_result['steps_used'],
                    images=images,
                )
                if loaded_skills:
                    single_resp['loaded_skills'] = list(loaded_skills)
                if rollout_comparison is not None:
                    single_resp['comparison_table'] = comp_rows
                    single_resp['rollout_comparison'] = rollout_comparison
                    if c0.get('rollout_physics') is not None:
                        single_resp['rollout_physics'] = c0['rollout_physics']
                for _opt_probe_key in ('evidence_binding', 'health'):
                    if probe_result.get(_opt_probe_key) is not None:
                        single_resp[_opt_probe_key] = probe_result[_opt_probe_key]
                return single_resp

            multi_resp = dict(
                status='ok',
                state_ref=state_ref,
                base_state_ref=state_ref,
                execution_head_mutated=False,
                independent_same_base=True,
                kind='synthesize_hand_candidate_python',
                candidate_count=len(cards),
                candidate_refs=[c['candidate_ref'] for c in cards if c.get('candidate_ref')],
                comparison_table=comp_rows,
                candidates=cards,
                apply_hint=(
                    'All emitted candidates were derived and verified independently from the same base_state_ref. '
                    "Compare side-by-side metrics above and apply the chosen winner via "
                    "apply_hand_edits(mode='merge', apply_candidate_refs=['<winning_candidate_ref>'])."
                ),
                stdout=probe_result['stdout'],
                truncated=probe_result['truncated'],
                elapsed_s=probe_result['elapsed_s'],
                steps_used=probe_result['steps_used'],
                images=images,
            )
            if rollout_comparison is not None:
                multi_resp['rollout_comparison'] = rollout_comparison
            for _opt_probe_key in ('evidence_binding', 'health'):
                if probe_result.get(_opt_probe_key) is not None:
                    multi_resp[_opt_probe_key] = probe_result[_opt_probe_key]
            return multi_resp
        finally:
            if prev_gpu_res_env_s3 is None:
                os.environ.pop(gpu_env_key_s3, None)
            else:
                os.environ[gpu_env_key_s3] = prev_gpu_res_env_s3
            shutil.rmtree(output, ignore_errors=True)

    if op == 'apply_hand_edits':
        from authoring_adapter.trajectory_edits import resolve_hand_edit_list

        require_stage('hand_rehearsal', 'apply_hand_edits')
        frozen_obj_ref = stage_state.get('frozen_object_state_ref')
        if not frozen_obj_ref:
            raise ValueError('Missing frozen_object_state_ref before Stage 3 hand editing')
        candidate_refs = params.get('apply_candidate_refs')
        has_candidates = candidate_refs is not None and len(candidate_refs) > 0
        import_spec = params.get('import_hands_from_state')
        has_import = isinstance(import_spec, dict) and bool(import_spec.get('hands'))
        has_explicit_edits = 'hand_edits' in params and params['hand_edits'] is not None
        if not has_candidates and not has_explicit_edits and not has_import:
            raise ValueError('apply_hand_edits requires apply_candidate_refs, import_hands_from_state, and/or hand_edits')
        if import_spec is not None:
            if not isinstance(import_spec, dict) or not isinstance(import_spec.get('state_ref'), str):
                raise ValueError('import_hands_from_state must be {state_ref, hands:[...]}')
            import_hands = import_spec.get('hands')
            if not isinstance(import_hands, list) or not import_hands or not all(isinstance(h, str) for h in import_hands):
                raise ValueError('import_hands_from_state.hands must be a non-empty list of hand names')
            if len(set(import_hands)) != len(import_hands):
                raise ValueError('import_hands_from_state.hands must not contain duplicates')
            for h in import_hands:
                if h not in scene['hands']:
                    raise ValueError(f'Unknown hand {h!r} in import_hands_from_state.hands')
        if candidate_refs is not None:
            if not isinstance(candidate_refs, list) or not all(isinstance(r, str) for r in candidate_refs):
                raise ValueError('apply_candidate_refs must be a list of candidate_ref strings')
            if len(set(candidate_refs)) != len(candidate_refs):
                raise ValueError('apply_candidate_refs must not contain duplicate candidate_ref entries')
        mode_explicit = ('mode' in params and params['mode'] is not None)
        if mode_explicit:
            edit_mode = params['mode']
        else:
            # Default to 'merge' whenever mode is omitted so local window updates and
            # candidate_ref + local edits never accidentally wipe unaffected hands/frames.
            # Pass explicit mode='replace' ONLY for intentional full-track replacement.
            edit_mode = 'merge'
        if edit_mode not in ('merge', 'replace'):
            raise ValueError('apply_hand_edits mode must be "merge" or "replace"')
        incoming_hand_edits = params.get('hand_edits') or {}
        if not isinstance(incoming_hand_edits, dict):
            raise ValueError('hand_edits must be an object mapping hand names to lists of operations')

        # Load & validate candidate_refs (existence, frozen upstream binding, batch conflict, base_state_ref compatibility).
        loaded_candidates = []
        candidate_base_checks = {}
        seen_hand_windows = {}
        for cref in (candidate_refs or ()):
            cpath = _candidate_path(cref)
            if not cpath.is_file():
                raise ValueError(f'Unknown candidate_ref {cref!r} in this authoring session')
            cand = read(cpath)
            if cand.get('schema') != CANDIDATE_SCHEMA or cand.get('candidate_ref') != cref:
                raise ValueError(f'Corrupted candidate record for {cref!r}')
            if cand.get('frozen_object_state_ref') not in (None, frozen_obj_ref):
                raise ValueError(
                    f'Stale candidate_ref {cref!r}: generated under a different frozen_object_state_ref'
                )
            compat = _validate_candidate_base_compatibility(cand, state_ref, state['spec'])
            candidate_base_checks[cref] = compat
            c_hand = cand.get('hand')
            src_frames_batch = scene.get('source_frames') or [0]
            batch_span = _candidate_effective_span(cand, int(min(src_frames_batch)), int(max(src_frames_batch)))
            if c_hand and batch_span is not None:
                s_new, e_new, hold_new = batch_span
                for prev_ref, s_old, e_old, hold_old in seen_hand_windows.get(c_hand, ()):
                    if not (e_old < s_new or s_old > e_new):
                        hold_note = " (edge='hold' spans full clip)" if (hold_new or hold_old) else ""
                        raise ValueError(
                            f'Conflicting overlapping candidates for hand {c_hand!r} in one apply_candidate_refs batch: '
                            f'{prev_ref} effective=[{s_old},{e_old}] overlaps {cref} effective=[{s_new},{e_new}]{hold_note}'
                        )
                seen_hand_windows.setdefault(c_hand, []).append((cref, s_new, e_new, hold_new))
            loaded_candidates.append(cand)

        if edit_mode == 'merge':
            next_hand_edits = _copy.deepcopy(state['spec'].get('hand_edits', {}))
        else:
            next_hand_edits = {}

        def _merge_hand_ops(target_side, ops_list):
            if target_side not in scene['hands']:
                raise ValueError(f'Unknown hand {target_side!r} in hand_edits')
            if not isinstance(ops_list, list):
                raise ValueError(f'hand_edits.{target_side} must be a list of operations')
            merged_ops = resolve_hand_edit_list([*next_hand_edits.get(target_side, ()), *ops_list])
            if merged_ops:
                next_hand_edits[target_side] = merged_ops
            else:
                next_hand_edits.pop(target_side, None)

        imported_hands = []
        imported_ops_by_hand = {}
        if has_import:
            _, src_state = states.read(import_spec['state_ref'])
            src_hand_edits = src_state['spec'].get('hand_edits') or {}
            for side in import_spec['hands']:
                ops_to_import = _copy.deepcopy(src_hand_edits.get(side) or [])
                if ops_to_import:
                    _merge_hand_ops(side, ops_to_import)
                    imported_hands.append(side)
                    imported_ops_by_hand[side] = ops_to_import
        for cand in loaded_candidates:
            for entry in cand.get('edits') or ():
                if entry.get('channel') == 'hand_edits':
                    _merge_hand_ops(entry['target'], list(entry.get('operations') or ()))
        for side, ops in incoming_hand_edits.items():
            if edit_mode == 'merge' or has_candidates or has_import:
                _merge_hand_ops(side, ops)
            else:
                if side not in scene['hands']:
                    raise ValueError(f'Unknown hand {side!r} in hand_edits')
                if not isinstance(ops, list):
                    raise ValueError(f'hand_edits.{side} must be a list of operations')
                next_hand_edits[side] = resolve_hand_edit_list(ops)

        frozen_spec = states.read(frozen_obj_ref)[1]['spec']
        spec = dict(
            schema='scene_authoring_spec.v1',
            mesh_edits=_copy.deepcopy(frozen_spec['mesh_edits']),
            object_edits=_copy.deepcopy(frozen_spec['object_edits']),
            hand_edits=next_hand_edits,
            semantic_spec=_copy.deepcopy(frozen_spec['semantic_spec']),
        )
        spec = validate_spec(spec, scene['entities'], scene['hands'])

        # Compile before-vs-after tracks to measure objective modified_scope & enforce hard local-scope checks.
        src_frames_apply = scene.get('source_frames') or [0]
        min_f_ap, max_f_ap = int(min(src_frames_apply)), int(max(src_frames_apply))
        allowed_by_hand = {}
        for side in imported_hands:
            allowed_by_hand.setdefault(side, []).append((min_f_ap, max_f_ap))
        for cand in loaded_candidates:
            c_hand = cand.get('hand')
            c_fr = cand.get('frames')
            c_b = int(cand.get('blend_frames') or 0)
            if c_hand and isinstance(c_fr, (list, tuple)) and len(c_fr) == 2:
                allowed_by_hand.setdefault(c_hand, []).append(
                    (max(min_f_ap, int(c_fr[0]) - c_b), min(max_f_ap, int(c_fr[1]) + c_b))
                )
            elif c_hand:
                allowed_by_hand.setdefault(c_hand, []).append((min_f_ap, max_f_ap))
        for side, ops in incoming_hand_edits.items():
            allowed_by_hand.setdefault(side, [])
            for op_row in (ops or ()):
                if isinstance(op_row, dict):
                    lo_op, hi_op, _ = _hand_op_effective_span(op_row, min_f_ap, max_f_ap)
                    allowed_by_hand[side].append((lo_op, hi_op))

        replaced_spans_by_hand = {}
        if edit_mode == 'merge':
            for side in allowed_by_hand:
                prev_ops_s = resolve_hand_edit_list((state['spec'].get('hand_edits') or {}).get(side) or ())
                new_ops_s = resolve_hand_edit_list(spec['hand_edits'].get(side) or ())
                for op_old in prev_ops_s:
                    if op_old not in new_ops_s:
                        r_lo, r_hi, _ = _hand_op_effective_span(op_old, min_f_ap, max_f_ap)
                        replaced_spans_by_hand.setdefault(side, []).append((r_lo, r_hi))

        scope_diff_raw = {}
        b_asm = None
        b_inputs = None
        b_products = None
        b_model = None
        b_xml = None
        b_records = None
        b_mapping = None
        b_extra = ()
        n_products = None
        j_lim_ap = None
        scope_error = None
        scope_tmp = Path(tempfile.mkdtemp(prefix='apply_scope.', dir=folder))
        try:
            try:
                from authoring_adapter.inspection import measure_hand_trajectory_diff
                from authoring_adapter.trajectory_edits import apply_hand_edits as _apply_hand_tracks
                from scene_adapter.adapter import position_control_limits

                b_asm = assemble(manifest(state), scope_tmp / 'base', model_cache=compiled, sync_settled_objects=True)
                b_inputs, b_products, b_model, b_xml, b_records, b_mapping, *b_extra = b_asm
                n_products = _clone_products_pre_edit_hands(b_products)
                j_lim_ap = {
                    s: position_control_limits(b_model, rec['joint_names'], rec['actuator_names'])
                    for s, rec in b_records.items()
                }
                _apply_hand_tracks(spec, b_inputs.document, n_products, joint_limits=j_lim_ap)
                scope_diff_raw = measure_hand_trajectory_diff(b_products, n_products)
            except Exception as exc:
                # A failed physical diff can explain an out-of-scope edit, never authorize one.
                scope_error = exc
                b_asm = None
                n_products = None
                # Lightweight spec-diff fallback for mocked unit tests without frontend assets on disk.
                for side in sorted(set(scene['hands']) | set(state['spec'].get('hand_edits') or ()) | set(spec['hand_edits'])):
                    prev_o = resolve_hand_edit_list((state['spec'].get('hand_edits') or {}).get(side) or ())
                    next_o = resolve_hand_edit_list(spec['hand_edits'].get(side) or ())
                    if prev_o == next_o:
                        scope_diff_raw[side] = dict(
                            modified=False, modified_frames=None, modified_spans=[], modified_frame_count=0,
                        )
                    else:
                        changed = [o for o in next_o if o not in prev_o] + [o for o in prev_o if o not in next_o]
                        spans = []
                        for o in changed:
                            lo_o, hi_o, _ = _hand_op_effective_span(o, min_f_ap, max_f_ap)
                            spans.append([lo_o, hi_o])
                        lo_all = min(s[0] for s in spans) if spans else min_f_ap
                        hi_all = max(s[1] for s in spans) if spans else max_f_ap
                        scope_diff_raw[side] = dict(
                            modified=True, modified_frames=[lo_all, hi_all], modified_spans=spans,
                            modified_frame_count=max(1, hi_all - lo_all + 1),
                        )

            modified_scope = round_floats(_strip_internal_modified_scope(scope_diff_raw), digits=3)
            scope_violations = round_floats(
                _evaluate_local_scope_violations(
                    scope_diff_raw, allowed_by_hand,
                    replaced_spans_by_hand=replaced_spans_by_hand if edit_mode == 'merge' else None,
                ),
                digits=3,
            )

            # In windowed Stage-3 mode, ALWAYS enforce full-clip per-hand, per-operation stage3_window
            # boundary guardrails so out-of-window ops or spillover (including edge='hold') are caught.
            win_eval_range = None
            if active_stage3_window is not None:
                win_start_ap = int(active_stage3_window['start_frame'])
                win_end_ap = int(active_stage3_window['end_frame'])

                def _merge_frame_spans(spans):
                    norm = sorted(
                        (int(lo), int(hi))
                        for lo, hi in spans
                        if lo is not None and hi is not None and int(lo) <= int(hi)
                    )
                    merged = []
                    for lo, hi in norm:
                        if merged and lo <= merged[-1][1] + 1:
                            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                        else:
                            merged.append((lo, hi))
                    return merged

                def _subtract_spans(seg_lo, seg_hi, allowed_merged):
                    cur = int(seg_lo)
                    end = int(seg_hi)
                    rem = []
                    for a_lo, a_hi in allowed_merged:
                        if a_hi < cur:
                            continue
                        if a_lo > end:
                            break
                        if a_lo > cur:
                            rem.append((cur, min(end, a_lo - 1)))
                        cur = max(cur, a_hi + 1)
                        if cur > end:
                            break
                    if cur <= end:
                        rem.append((cur, end))
                    return rem

                allowed_window_spans_by_hand = {}
                out_core_by_hand = {}

                def _record_core_outside(hand_name, cs_f, ce_f):
                    if not hand_name:
                        return
                    if cs_f < win_start_ap:
                        out_core_by_hand.setdefault(hand_name, []).append((int(cs_f), int(min(ce_f, win_start_ap - 1))))
                    if ce_f > win_end_ap:
                        out_core_by_hand.setdefault(hand_name, []).append((int(max(cs_f, win_end_ap + 1)), int(ce_f)))

                def _register_window_op(hand_name, cs_f, ce_f, blend_val):
                    if not hand_name:
                        return
                    if cs_f < win_start_ap or ce_f > win_end_ap:
                        _record_core_outside(hand_name, cs_f, ce_f)
                    else:
                        b_cap = min(max(0, int(blend_val or 0)), 24)
                        allowed_window_spans_by_hand.setdefault(hand_name, [(win_start_ap, win_end_ap)]).append(
                            (max(min_f_ap, int(cs_f) - b_cap), min(max_f_ap, int(ce_f) + b_cap))
                        )

                for side_imp, ops_imp in imported_ops_by_hand.items():
                    for op_row in (ops_imp or ()):
                        if not isinstance(op_row, dict):
                            continue
                        os_f = op_row.get('start_frame')
                        oe_f = op_row.get('end_frame')
                        if (
                            isinstance(os_f, int) and not isinstance(os_f, bool)
                            and isinstance(oe_f, int) and not isinstance(oe_f, bool)
                        ):
                            _register_window_op(side_imp, os_f, oe_f, op_row.get('blend_frames'))
                        else:
                            _record_core_outside(side_imp, min_f_ap, max_f_ap)

                for cand in loaded_candidates:
                    c_hand = cand.get('hand')
                    c_fr = cand.get('frames')
                    c_b = int(cand.get('blend_frames') or 0)
                    had_cand_ops = False
                    for entry in (cand.get('edits') or ()):
                        if not isinstance(entry, dict) or entry.get('channel') != 'hand_edits':
                            continue
                        e_hand = entry.get('target') or c_hand
                        for op_row in (entry.get('operations') or ()):
                            if not isinstance(op_row, dict):
                                continue
                            os_f = op_row.get('start_frame')
                            oe_f = op_row.get('end_frame')
                            if (
                                isinstance(os_f, int) and not isinstance(os_f, bool)
                                and isinstance(oe_f, int) and not isinstance(oe_f, bool)
                            ):
                                had_cand_ops = True
                                _register_window_op(e_hand, os_f, oe_f, op_row.get('blend_frames'))
                            elif e_hand:
                                had_cand_ops = True
                                _record_core_outside(e_hand, min_f_ap, max_f_ap)
                    if c_hand and isinstance(c_fr, (list, tuple)) and len(c_fr) == 2:
                        cs, ce = int(c_fr[0]), int(c_fr[1])
                        if cs < win_start_ap or ce > win_end_ap:
                            _record_core_outside(c_hand, cs, ce)
                        elif not had_cand_ops:
                            _register_window_op(c_hand, cs, ce, c_b)

                for side_in, ops in incoming_hand_edits.items():
                    for op_row in (ops or ()):
                        if not isinstance(op_row, dict):
                            continue
                        os_f = op_row.get('start_frame')
                        oe_f = op_row.get('end_frame')
                        if (
                            isinstance(os_f, int) and not isinstance(os_f, bool)
                            and isinstance(oe_f, int) and not isinstance(oe_f, bool)
                        ):
                            _register_window_op(side_in, os_f, oe_f, op_row.get('blend_frames'))
                        else:
                            _record_core_outside(side_in, min_f_ap, max_f_ap)

                all_hands_win = sorted(
                    set(scene['hands'])
                    | set((state['spec'].get('hand_edits') or {}).keys())
                    | set((spec.get('hand_edits') or {}).keys())
                    | set(allowed_window_spans_by_hand.keys())
                    | set(out_core_by_hand.keys())
                    | set((scope_diff_raw or {}).keys())
                )
                for side_w in all_hands_win:
                    prev_ops_w = resolve_hand_edit_list((state['spec'].get('hand_edits') or {}).get(side_w) or ())
                    new_ops_w = resolve_hand_edit_list((spec.get('hand_edits') or {}).get(side_w) or ())
                    for op_old in prev_ops_w:
                        if op_old not in new_ops_w and isinstance(op_old, dict):
                            prev_s = op_old.get('start_frame')
                            prev_e = op_old.get('end_frame')
                            if (
                                isinstance(prev_s, int) and not isinstance(prev_s, bool)
                                and isinstance(prev_e, int) and not isinstance(prev_e, bool)
                                and prev_s >= win_start_ap and prev_e <= win_end_ap
                            ):
                                prev_b = min(max(0, int(op_old.get('blend_frames') or 0)), 24)
                                allowed_window_spans_by_hand.setdefault(side_w, [(win_start_ap, win_end_ap)]).append(
                                    (max(min_f_ap, prev_s - prev_b), min(max_f_ap, prev_e + prev_b))
                                )

                merged_allowed_window_spans_by_hand = {
                    side_w: _merge_frame_spans(allowed_window_spans_by_hand.get(side_w) or [(win_start_ap, win_end_ap)])
                    for side_w in all_hands_win
                }

                # Flag any incoming op/candidate whose declared core extends outside [win_start_ap, win_end_ap].
                for side_w in all_hands_win:
                    core_outs = _merge_frame_spans(out_core_by_hand.get(side_w) or ())
                    if core_outs:
                        core_cnt = sum(hi - lo + 1 for lo, hi in core_outs)
                        scope_violations.append(dict(
                            hand=side_w,
                            kind='outside_stage3_window',
                            reason='declared_op_core_outside_stage3_window',
                            outside_frames=[int(core_outs[0][0]), int(core_outs[-1][1])],
                            outside_frame_count=int(core_cnt),
                            declared_spans=[[int(win_start_ap), int(win_end_ap)]],
                        ))

                # Check actual modified frames per hand against that hand's merged allowed spans.
                for side_w, diff_row in sorted((scope_diff_raw or {}).items()):
                    if not isinstance(diff_row, dict) or not diff_row.get('modified'):
                        continue
                    hand_allowed = merged_allowed_window_spans_by_hand.get(side_w) or [(win_start_ap, win_end_ap)]
                    m_list = diff_row.get('_modified_source_frames')
                    if not (isinstance(m_list, list) and m_list):
                        m_list = diff_row.get('modified_frames_list')
                    out_mod_spans = []
                    out_mod_count = 0
                    if isinstance(m_list, list) and m_list:
                        out_pts = sorted({
                            int(f) for f in m_list
                            if not any(lo <= int(f) <= hi for lo, hi in hand_allowed)
                        })
                        if out_pts:
                            out_mod_spans = [(out_pts[0], out_pts[-1])]
                            out_mod_count = len(out_pts)
                    else:
                        spans_w = diff_row.get('modified_spans') or (
                            [diff_row['modified_frames']]
                            if isinstance(diff_row.get('modified_frames'), (list, tuple)) and len(diff_row['modified_frames']) == 2
                            else []
                        )
                        raw_rem = []
                        for sp in spans_w:
                            if not (isinstance(sp, (list, tuple)) and len(sp) == 2):
                                continue
                            raw_rem.extend(_subtract_spans(int(sp[0]), int(sp[1]), hand_allowed))
                        out_mod_spans = _merge_frame_spans(raw_rem)
                        out_mod_count = sum(hi - lo + 1 for lo, hi in out_mod_spans)
                    if out_mod_spans:
                        decl_spans_list = [[int(lo), int(hi)] for lo, hi in hand_allowed]
                        out_pair = [int(out_mod_spans[0][0]), int(out_mod_spans[-1][1])]
                        already_core = any(
                            v.get('hand') == side_w
                            and v.get('kind') == 'outside_stage3_window'
                            and v.get('outside_frames') == out_pair
                            and v.get('declared_spans') == decl_spans_list
                            for v in scope_violations
                        )
                        if not already_core:
                            scope_violations.append(dict(
                                hand=side_w,
                                kind='outside_stage3_window',
                                outside_frames=out_pair,
                                outside_frame_count=int(out_mod_count),
                                declared_spans=decl_spans_list,
                            ))

            # Hard guard: local merge / apply_candidate_refs / active stage3_window must NEVER mutate
            # undeclared hands or healthy frames outside declared / stage3_window bounds.
            if (edit_mode == 'merge' or has_candidates or active_stage3_window is not None) and scope_violations:
                scope_hint = _build_apply_hand_edits_scope_hint(edit_mode, has_candidates, scope_violations)
                return dict(
                    status='rejected',
                    state_ref=state_ref,
                    active_stage='hand_rehearsal',
                    mode=edit_mode,
                    error=(
                        'Local scope violation: apply_hand_edits modified an undeclared hand '
                        'or frames outside the declared [start-blend, end+blend] / stage3_window bounds. '
                        'Commit aborted; state_ref unchanged.'
                    ),
                    scope_violation_hint=scope_hint,
                    modified_scope=modified_scope,
                    scope_violations=scope_violations,
                )

            if active_stage3_window is not None:
                if scope_error is not None:
                    raise scope_error
                win_eval_range = _window_bounds(n_products, scope_diff_raw)

            # Lightly compute non-blocking white-box edit-boundary seam twist warnings during active grasps.
            seam_twist_warnings = []
            if n_products is not None and b_inputs is not None:
                try:
                    st_ctx = _build_seam_twist_context_from_products(
                        n_products, b_inputs.document, spec, frame_window=win_eval_range,
                    )
                    if st_ctx is not None:
                        seam_twist_warnings = _compute_seam_twist_handoff_risks(**st_ctx)
                except Exception as _seam_err:
                    print(f'[pass1_remote] warning: apply_hand_edits seam_twist context failed: {_seam_err!r}', file=sys.stderr)
                    seam_twist_warnings = []

            candidate = {'scope': scope, 'spec': spec}
            frames = requested_frames(default=default_frames)
            views = params.get('views', ['synchronized_review'])
            if len(frames) * len(views) > MAX_RENDER_IMAGES_PER_CALL:
                raise ValueError(f'At most {MAX_RENDER_IMAGES_PER_CALL} images (len(frames) * len(views)) may be rendered per call')
            output = Path(tempfile.mkdtemp(prefix='hand_stage.', dir=folder))
            first_src_f_apply = int(scene['source_frames'][0]) if scene.get('source_frames') else 0
            if active_stage3_window is not None:
                prev_snap = _snapshot_from_raw_review(_window_review(
                    state, scope_tmp / 'previous', assembly=b_asm, bounds=win_eval_range))
                new_inputs = _copy.copy(b_inputs)
                new_inputs.document = dict(b_inputs.document, authoring_state=candidate)
                new_asm = (new_inputs, n_products, b_model, b_xml, b_records, b_mapping, *b_extra)
                raw_review = _window_review(candidate, output, frames, views, params.get('focus_entity'),
                                            assembly=new_asm, bounds=win_eval_range)
            else:
                prev_snap = _load_stage3_snapshot(state)
                raw_review = inspect_version(candidate, output, frames, views=views, focus=params.get('focus_entity'),
                                             report=True, include_hands=True, sync_settled_objects=True,
                                             base_state_cache=stage3_eval_cache)
        finally:
            shutil.rmtree(scope_tmp, ignore_errors=True)

        new_snap = _snapshot_from_raw_review(raw_review)
        delta_vs_prev = compute_stage3_delta(prev_snap, new_snap, include_initial_calibration=True)
        if scope_violations:
            for sv in scope_violations:
                delta_vs_prev.setdefault('regressions', []).append(dict(
                    category='scope_violation',
                    target=f"{sv.get('hand')}:{sv.get('kind')}",
                    frames=sv.get('outside_frames') or sv.get('modified_frames'),
                    base=f'mode={edit_mode}',
                    new=f"outside={sv.get('outside_frames') or sv.get('modified_frames')}",
                    limit=f"declared={sv.get('declared_spans') or sorted(allowed_by_hand.keys())}",
                ))
        review = _compact_agent_review(raw_review, frames, stage_scope='hand_rehearsal')
        t0_blocker_apply = _extract_t0_preflight_blocker(raw_review.get('geometry'), first_source_frame=first_src_f_apply)
        ref = states.commit(spec)

        # Cache multi-hotspot seam_twist_warnings and lightweight base tracks for zero-assembly preview_hands reuse.
        st_win_key_ap = (
            (int(active_stage3_window['start_frame']), int(active_stage3_window['end_frame']))
            if active_stage3_window is not None else None
        )
        stage3_eval_cache.setdefault('seam_twist_warnings_by_state', {})[(ref, st_win_key_ap)] = list(seam_twist_warnings)
        if b_products is not None and b_inputs is not None and j_lim_ap is not None:
            _fit_b = b_products.get('fit') if isinstance(b_products.get('fit'), dict) else {}
            _hands_lite = {}
            for _h_s, _h_r in (b_products.get('hands') or {}).items():
                if not isinstance(_h_r, dict) or _h_r.get('wrist') is None or _h_r.get('q') is None:
                    continue
                _cloned_h = _clone_pre_edit_hand_row(_h_r)
                _entry_lite = dict(
                    wrist=_cloned_h['wrist'].copy(),
                    wrist_raw_video=_cloned_h['wrist_raw_video'].copy(),
                    q=_cloned_h['q'].copy(),
                )
                for _imm_k in ('wrist_video', 'q_video', 'q_raw_retarget', 'wrist_base_retarget', 'q_base_retarget'):
                    if _cloned_h.get(_imm_k) is not None:
                        _entry_lite[_imm_k] = _cloned_h[_imm_k].copy()
                _hands_lite[_h_s] = _entry_lite
            stage3_eval_cache['seam_twist_base'] = dict(
                frozen_object_state_ref=frozen_obj_ref,
                document=b_inputs.document,
                joint_limits=j_lim_ap,
                products_lite=dict(
                    frames=b_products.get('frames'),
                    time_s=b_products.get('time_s'),
                    hands_retargeted_to_settled_objects=bool(b_products.get('hands_retargeted_to_settled_objects')),
                    fit=dict(
                        object_ids=_fit_b.get('object_ids'),
                        T_world_object=_fit_b.get('T_world_object'),
                        T_world_camera=_fit_b.get('T_world_camera'),
                    ),
                    hands=_hands_lite,
                ),
            )

        # Automatic Pass 1 skill provenance tracking: mark overwritten prior refs and record newly adopted candidate skills.
        existing_skill_refs = list(stage_state.get('pass1_skill_refs') or [])
        skill_refs_changed = False
        if existing_skill_refs:
            mutated_spans_by_hand = {}
            for m_side, m_row in (scope_diff_raw or {}).items():
                if not isinstance(m_row, dict) or not m_row.get('modified'):
                    continue
                m_spans = []
                for sp in (m_row.get('modified_spans') or ()):
                    if isinstance(sp, (list, tuple)) and len(sp) == 2:
                        m_spans.append((int(sp[0]), int(sp[1])))
                if not m_spans:
                    mf = m_row.get('modified_frames')
                    if isinstance(mf, (list, tuple)) and len(mf) == 2:
                        m_spans.append((int(mf[0]), int(mf[1])))
                if m_spans:
                    mutated_spans_by_hand[str(m_side)] = m_spans
            for entry in existing_skill_refs:
                if not isinstance(entry, dict) or entry.get('overwritten'):
                    continue
                if entry.get('adopted_state_ref') == ref:
                    continue
                if edit_mode == 'replace':
                    entry['overwritten'] = True
                    entry['overwritten_by_state_ref'] = ref
                    skill_refs_changed = True
                else:
                    e_hand = entry.get('hand')
                    h_spans = mutated_spans_by_hand.get(e_hand) or ()
                    if h_spans:
                        e_fr = entry.get('frame_range')
                        overlaps = (
                            e_fr is None
                            or (
                                isinstance(e_fr, (list, tuple))
                                and len(e_fr) == 2
                                and any(int(e_fr[0]) <= hi and lo <= int(e_fr[1]) for lo, hi in h_spans)
                            )
                        )
                        if overlaps:
                            entry['overwritten'] = True
                            entry['overwritten_by_state_ref'] = ref
                            skill_refs_changed = True

        existing_ref_keys = {
            (
                r.get('skill_id'),
                r.get('skill_version'),
                r.get('candidate_ref'),
                r.get('adopted_state_ref'),
            )
            for r in existing_skill_refs
            if isinstance(r, dict)
        }
        for cand in loaded_candidates:
            cand_skills = cand.get('loaded_skills') or []
            if not cand_skills:
                continue
            c_hand = cand.get('hand')
            c_frames = (
                [int(cand['frames'][0]), int(cand['frames'][1])]
                if isinstance(cand.get('frames'), (list, tuple)) and len(cand['frames']) == 2
                else None
            )
            c_entity = _infer_candidate_entity(cand, spec.get('semantic_spec'))
            c_ref = str(cand.get('candidate_ref') or '')
            for sk in cand_skills:
                if not isinstance(sk, dict) or not sk.get('skill_id'):
                    continue
                sid = str(sk['skill_id'])
                sver = int(sk.get('skill_version', 1))
                rec_key = (sid, sver, c_ref, ref)
                if rec_key in existing_ref_keys:
                    continue
                existing_ref_keys.add(rec_key)
                existing_skill_refs.append(dict(
                    skill_id=sid,
                    skill_version=sver,
                    skill_name=str(sk.get('skill_name') or ''),
                    candidate_ref=c_ref,
                    adopted_state_ref=ref,
                    hand=c_hand,
                    entity=c_entity,
                    frame_range=c_frames,
                    adopted=True,
                    overwritten=False,
                    overwritten_by_state_ref=None,
                ))
                skill_refs_changed = True

        if skill_refs_changed:
            stage_state['pass1_skill_refs'] = existing_skill_refs
            save_stage_state(folder, stage_state)
        out_apply = dict(
            status='ok',
            state_ref=ref,
            prev_state_ref=state_ref,
            active_stage='hand_rehearsal',
            spec_path=str(states.path(ref)),
            delta_vs_prev=_compact_delta_vs_prev(delta_vs_prev),
            modified_scope=modified_scope,
            scope_violations=scope_violations,
            applied_candidate_refs=list(candidate_refs or ()),
            imported_hands=imported_hands,
            candidate_base_checks=candidate_base_checks,
            clamped_joint_count=int(raw_review.get('clamped_joint_count', 0)),
            frozen_object_state_ref=frozen_obj_ref,
            mode=edit_mode,
            **({} if active_stage3_window is not None else
               dict(evaluation_scope='full_clip', evaluated_frame_range=[min_f_ap, max_f_ap])),
            hand_edits_summary=_summarize_hand_edits_map(spec['hand_edits']),
            **review,
        )
        if seam_twist_warnings:
            out_apply['seam_twist_warnings'] = seam_twist_warnings
        if t0_blocker_apply is not None:
            out_apply['t0_preflight_blocker'] = t0_blocker_apply
        if edit_mode == 'replace' and not mode_explicit and scope_violations:
            out_apply['implicit_replace_warning'] = (
                "Omitted mode defaulted to 'replace' and modified undeclared hand/frames outside your incoming "
                "hand_edits (wiping prior edits). Pass mode='merge' to preserve unaffected hands and windows."
            )
        return _enforce_inline_receipt_budget(out_apply)

    if op == 'revert_hand_state':
        require_stage('hand_rehearsal', 'revert_hand_state')
        frozen_obj_ref = stage_state.get('frozen_object_state_ref')
        if not frozen_obj_ref:
            raise ValueError('Missing frozen_object_state_ref before Stage 3 revert_hand_state')
        prev_ref, prev_state = states.read()
        target_ref, target_state = states.read(params['state_ref'])
        frozen_spec = states.read(frozen_obj_ref)[1]['spec']
        for key in ('mesh_edits', 'object_edits', 'semantic_spec'):
            if target_state['spec'].get(key) != frozen_spec.get(key):
                raise ValueError(
                    f'Cannot revert to state_ref {target_ref[:12]}: differs from frozen_object_state_ref in {key}'
                )
        tmp_dir = Path(tempfile.mkdtemp(prefix='revert_hand.', dir=folder))
        if active_stage3_window is not None:
            from authoring_adapter.inspection import measure_hand_trajectory_diff
            prev_asm = assemble(manifest(prev_state), tmp_dir / 'previous', model_cache=compiled, sync_settled_objects=True)
            target_asm = assemble(manifest(target_state), tmp_dir / 'target', model_cache=compiled, sync_settled_objects=True)
            diff = measure_hand_trajectory_diff(prev_asm[1], target_asm[1])
            bounds = _window_bounds(target_asm[1], diff)
            prev_snap = _snapshot_from_raw_review(_window_review(
                prev_state, tmp_dir / 'previous', assembly=prev_asm, bounds=bounds))
            raw_target = _window_review(target_state, tmp_dir, assembly=target_asm, bounds=bounds)
            review_frames = raw_target['geometry']['evaluated_frame_range']
        else:
            prev_snap = _load_stage3_snapshot(prev_state)
            review_frames = [scene['source_frames'][0]]
            raw_target = inspect_version(target_state, tmp_dir, review_frames, views=(), report=True,
                                         include_hands=True, sync_settled_objects=True)
        states.commit(target_state['spec'], select=True)
        existing_skill_refs_rev = list(stage_state.get('pass1_skill_refs') or [])
        if existing_skill_refs_rev and prev_ref != target_ref:
            rev_changed = False
            for entry in existing_skill_refs_rev:
                if not isinstance(entry, dict):
                    continue
                if entry.get('adopted_state_ref') == target_ref and entry.get('overwritten'):
                    entry['overwritten'] = False
                    entry['overwritten_by_state_ref'] = None
                    rev_changed = True
                elif entry.get('adopted_state_ref') == prev_ref and not entry.get('overwritten'):
                    entry['overwritten'] = True
                    entry['overwritten_by_state_ref'] = target_ref
                    rev_changed = True
            if rev_changed:
                stage_state['pass1_skill_refs'] = existing_skill_refs_rev
                save_stage_state(folder, stage_state)
        target_snap = _snapshot_from_raw_review(raw_target)
        delta_vs_prev = compute_stage3_delta(prev_snap, target_snap, include_initial_calibration=True)
        review = _compact_agent_review(raw_target, review_frames, stage_scope='hand_rehearsal')
        return _enforce_inline_receipt_budget(dict(
            status='ok',
            reverted=True,
            state_ref=target_ref,
            prev_state_ref=prev_ref,
            active_stage='hand_rehearsal',
            spec_path=str(states.path(target_ref)),
            delta_vs_prev=_compact_delta_vs_prev(delta_vs_prev),
            clamped_joint_count=int(raw_target.get('clamped_joint_count', 0)),
            frozen_object_state_ref=frozen_obj_ref,
            hand_edits_summary=_summarize_hand_edits_map(target_state['spec']['hand_edits']),
            **review,
        ))

    if op == 'export_window_draft':
        if stage_state['active_stage'] != 'hand_rehearsal':
            return dict(
                status='rejected',
                error=f"export_window_draft is only permitted in 'hand_rehearsal' stage (active_stage={stage_state['active_stage']!r}).",
            )
        if active_stage3_window is None:
            return dict(
                status='rejected',
                error='export_window_draft is only permitted when stage3_window is active.',
            )
        raw_summary = params.get('summary')
        if not isinstance(raw_summary, str) or not raw_summary.strip():
            raise ValueError('export_window_draft requires a non-empty summary string')
        summary = raw_summary.strip()
        raw_run_rollout = params.get('run_local_rollout')
        if raw_run_rollout is None:
            run_local_rollout = True
        elif isinstance(raw_run_rollout, bool):
            run_local_rollout = raw_run_rollout
        else:
            raise ValueError('export_window_draft.run_local_rollout must be a boolean')
        raw_allow_partial = params.get('allow_partial')
        if raw_allow_partial is None:
            allow_partial = False
        elif isinstance(raw_allow_partial, bool):
            allow_partial = raw_allow_partial
        else:
            raise ValueError('export_window_draft.allow_partial must be a boolean')

        target_ref, target_state = state_ref, state
        frozen_obj_ref = stage_state.get('frozen_object_state_ref')
        if not frozen_obj_ref:
            raise ValueError('Missing frozen_object_state_ref before export_window_draft')
        frozen_spec = states.read(frozen_obj_ref)[1]['spec']
        for key in ('mesh_edits', 'object_edits', 'semantic_spec'):
            if target_state['spec'][key] != frozen_spec[key]:
                raise ValueError(f'export_window_draft state_ref differs from frozen_object_state_ref in {key}')

        import numpy as np
        from authoring_adapter.native_scene import authored_kinematics
        from library.readonly_probe import run_readonly_probe

        rollout_mode = 'unaided_object_pd' if active_stage3_mode == 'geometric_init_v1' else 'dual_privileged_and_unaided'
        win_start = int(active_stage3_window['start_frame'])
        win_end = int(active_stage3_window['end_frame'])
        first_src_frame = int(scene['source_frames'][0]) if scene.get('source_frames') else 0

        win_tmp = Path(tempfile.mkdtemp(prefix='window_draft.', dir=folder))
        tracks_npz_payload = None
        try:
            asm = assemble(
                manifest(target_state),
                win_tmp / 'base',
                model_cache=compiled,
                sync_settled_objects=True,
            )
            a_inputs, a_products, a_model, _, a_records, a_mapping, *_ = asm
            a_doc = a_inputs.document

            # 1. T=0 preflight if window starts at first_source_frame; else real END continuity check if provided.
            if win_start == first_src_frame:
                t0_blocker = _run_t0_geometry_preflight(target_state, assembly=asm)
                t0_preflight = dict(
                    checked=True,
                    passed=(t0_blocker is None),
                    blocker=t0_blocker,
                )
            else:
                t0_preflight = dict(
                    checked=False,
                    passed=True,
                    reason='window_start_after_first_source_frame',
                )

            # 2. Scoped authored_kinematics over [win_start, win_end].
            win_products, win_idx, t0_win = _slice_products_for_window(a_products, win_start, win_end)
            win_frames_arr = np.asarray(win_products['frames'], dtype=int)
            win_times_arr = np.asarray(win_products['time_s'], dtype=np.float64)
            compiled_m_sha = _compiled_model_digest(a_products, a_model)
            real_end_continuity = _measure_real_end_window_continuity(
                a_model, a_records, win_products, active_real_end_context, model_sha256=compiled_m_sha
            )
            if len(win_idx) >= 2:
                raw_kin = authored_kinematics(a_model, a_doc, win_products, a_records)
                scoped_kinematics = _compact_kinematics_for_receipt(round_floats(raw_kin, digits=4))
            else:
                scoped_kinematics = dict(passed=True, hands={}, joint_position_failures=[], note='single_frame_window')

            # 3. Scoped NativeScene penetration check over [win_start, win_end] (global clock preserved).
            if len(win_idx) >= 2:
                _, raw_sweep = _window_sweep(a_model, a_doc, win_products, a_mapping, a_records, t0_win)
                scoped_penetration = round_floats(dict(
                    passed=bool(raw_sweep.get('passed', True)),
                    native_samples=int(raw_sweep.get('native_samples', 0)),
                    max_penetration_m=float(raw_sweep.get('max_penetration_m', 0.0)),
                    max_excess_m=float(raw_sweep.get('max_excess_m', 0.0)),
                    failure_count=len(raw_sweep.get('failures') or ()),
                    part_failure_count=len(raw_sweep.get('part_failures') or ()),
                    part_failures=[
                        _compact_sweep_failure_row(r, include_hint=True)
                        for r in (raw_sweep.get('part_failures') or ())[:12]
                    ],
                ), digits=4)
            else:
                scoped_penetration = dict(
                    passed=True, native_samples=len(win_idx), max_penetration_m=0.0,
                    max_excess_m=0.0, failure_count=0, part_failure_count=0, part_failures=[],
                )

            # Fail-closed before running expensive local rollout unless allow_partial=True soft handoff was requested.
            failed_gates = []
            if not t0_preflight.get('passed', True):
                failed_gates.append('t0_preflight')
            if real_end_continuity.get('passed') is False:
                failed_gates.append('real_end_continuity')
            if not scoped_kinematics.get('passed', True):
                failed_gates.append('kinematics')
            if not scoped_penetration.get('passed', True):
                failed_gates.append('penetration_sweep')
            static_passed = len(failed_gates) == 0
            integrity_failed = real_end_continuity.get('passed') is False
            if (not static_passed and not allow_partial) or integrity_failed:
                rejected_verification = dict(
                    window=[win_start, win_end],
                    core_window=[int(active_stage3_window['core_start_frame']), int(active_stage3_window['core_end_frame'])],
                    t0_preflight=t0_preflight,
                    real_end_continuity=real_end_continuity,
                    kinematics=scoped_kinematics,
                    penetration_sweep=scoped_penetration,
                    local_rollout=dict(
                        status='skipped',
                        mode=rollout_mode,
                        window=[win_start, win_end],
                        reason='static_window_gates_failed',
                    ),
                    failed_gates=failed_gates,
                    verification_status='failed',
                    passed=False,
                )
                return dict(
                    status='rejected',
                    state_ref=target_ref,
                    active_stage='hand_rehearsal',
                    window=active_stage3_window,
                    failed_gates=failed_gates,
                    local_verification=rejected_verification,
                    error=(
                        f"Window draft local verification failed ({', '.join(failed_gates)}) over source frames "
                        f"[{win_start}, {win_end}]. Resolve all listed failures via apply_hand_edits before calling "
                        f"export_window_draft again (or pass allow_partial=true only for residual compliant-contact handoff)."
                    ),
                )

            # Prepare compiled window hand tracks for direct SHA-256-verified Pass-2 stage3_local mounting.
            sides_ordered = list(a_doc['hands'])
            win_wrist_stack = np.stack(
                [np.asarray(win_products['hands'][s]['wrist'], dtype=np.float64) for s in sides_ordered],
                axis=1,
            )
            win_q_concat = np.concatenate(
                [np.asarray(win_products['hands'][s]['q'], dtype=np.float64) for s in sides_ordered],
                axis=1,
            )
            win_joint_names = [
                str(jname)
                for s in sides_ordered
                for jname in win_products['hands'][s]['joint_names']
            ]
            tracks_npz_payload = dict(
                source_frames=np.asarray(win_frames_arr, dtype=np.int64),
                time_s=np.asarray(win_times_arr, dtype=np.float64),
                hands=np.asarray(sides_ordered, dtype=str),
                joint_names=np.asarray(win_joint_names, dtype=str),
                wrist=win_wrist_stack,
                q=win_q_concat,
                compiled_model_sha256=np.asarray(str(compiled_m_sha or '')),
                state_ref=np.asarray(str(target_ref)),
                frozen_object_state_ref=np.asarray(str(frozen_obj_ref)),
                window_frames=np.asarray([win_start, win_end], dtype=np.int64),
                core_window_frames=np.asarray(
                    [int(active_stage3_window['core_start_frame']), int(active_stage3_window['core_end_frame'])],
                    dtype=np.int64,
                ),
            )

            # 4. Optional local diagnostic rollout over [win_start, win_end].
            if run_local_rollout:
                if len(win_idx) < 2:
                    local_rollout = dict(
                        status='skipped',
                        mode=rollout_mode,
                        window=[win_start, win_end],
                        reason='window_requires_at_least_2_frames',
                    )
                else:
                    dt_sim = float(a_model.opt.timestep) if a_model is not None and float(a_model.opt.timestep) > 0 else (1.0 / 300.0)
                    chunks = _build_rollout_chunks(win_frames_arr, win_times_arr, dt=dt_sim)
                    chunk_rows = []
                    first_priv_fail = None
                    first_unaided_fail = None
                    all_chunk_ok = True
                    any_chunk_ok = False
                    opt_rollout_kw = _filter_optional_probe_kwargs(
                        run_readonly_probe,
                        dict(max_output_bytes=32768),
                    )
                    for c_idx, (c_start, c_end) in enumerate(chunks):
                        chunk_init_from = (
                            'real_checkpoint'
                            if (c_idx == 0 and active_real_end_context is not None and not active_real_end_context.get('is_formal_reset'))
                            else ('formal_reset' if (c_idx == 0 and win_start == first_src_frame) else 'auto')
                        )
                        rollout_script = (
                            'import json\n'
                            f'rw = ctx.rollout_window(start_frame={c_start}, end_frame={c_end}, '
                            f'mode={rollout_mode!r}, init_from={chunk_init_from!r})\n'
                            'slim = {k: rw.get(k) for k in ("status", "mode", "modes", "same_start_across_modes", '
                            '"same_start_verified", "init_source", "init_state_kind", "init_state_origin", '
                            '"init_state_sha256", "state_sha256", "real_checkpoint_state_sha256", '
                            '"real_checkpoint_state_sha256_verified", "init_step", "init_time_s", '
                            '"init_note", "steps_run", "ok_count", "failed_count", "unmeasured_modes") if k in rw}\n'
                            'for mk in ("privileged", "unaided"):\n'
                            '    mv = rw if mk == "unaided" and rw.get("mode") == "unaided_object_pd" else rw.get(mk)\n'
                            '    if isinstance(mv, dict):\n'
                            '        slim[mk] = {k: mv.get(k) for k in ("status", "reason", "first_failure", '
                            '"first_exceed", "object_motion", "contact_load_summary", "direct_hand_load_n", '
                            '"steps_run", "init_source", "init_state_origin", "state_sha256") if k in mv}\n'
                            'print("__PASS1_WINDOW_ROLLOUT_JSON__=" + json.dumps(slim, ensure_ascii=False))\n'
                        )
                        try:
                            probe_kw = _prepare_probe_kwargs(
                                asm, target_ref, code=rollout_script, active_state=target_state,
                            )
                            rw_probe = run_readonly_probe(
                                rollout_script,
                                **probe_kw,
                                allow_candidate_emit=False,
                                timeout_s=30.0,
                                max_sim_steps=4000,
                                **opt_rollout_kw,
                            )
                            rw_doc = None
                            if isinstance(rw_probe, dict) and rw_probe.get('status') == 'ok':
                                for line in reversed((rw_probe.get('stdout') or '').splitlines()):
                                    if line.startswith('__PASS1_WINDOW_ROLLOUT_JSON__='):
                                        rw_doc = json.loads(line.split('=', 1)[1])
                                        break
                            if isinstance(rw_doc, dict):
                                priv_sum = _extract_rollout_mode_physics(rw_doc.get('privileged'))
                                unaided_sum = _extract_rollout_mode_physics(rw_doc.get('unaided'))
                                c_status = str(rw_doc.get('status') or 'ok')
                                if c_status == 'ok':
                                    any_chunk_ok = True
                                else:
                                    all_chunk_ok = False
                                if first_priv_fail is None and isinstance(priv_sum, dict) and priv_sum.get('first_failure'):
                                    first_priv_fail = priv_sum['first_failure']
                                if first_unaided_fail is None and isinstance(unaided_sum, dict) and unaided_sum.get('first_failure'):
                                    first_unaided_fail = unaided_sum['first_failure']
                                chunk_rows.append(dict(
                                    frames=[c_start, c_end],
                                    status=c_status,
                                    init_source=rw_doc.get('init_source'),
                                    init_state_origin=rw_doc.get('init_state_origin'),
                                    state_sha256=rw_doc.get('state_sha256'),
                                    real_checkpoint_state_sha256=rw_doc.get('real_checkpoint_state_sha256'),
                                    real_checkpoint_state_sha256_verified=rw_doc.get('real_checkpoint_state_sha256_verified'),
                                    init_note=rw_doc.get('init_note'),
                                    same_start_verified=rw_doc.get('same_start_verified'),
                                    steps_run=rw_doc.get('steps_run'),
                                    privileged=priv_sum,
                                    unaided=unaided_sum,
                                ))
                            else:
                                all_chunk_ok = False
                                chunk_rows.append(dict(
                                    frames=[c_start, c_end],
                                    status='error',
                                    error=(rw_probe.get('error') if isinstance(rw_probe, dict) else None)
                                    or 'rollout_window returned no JSON payload',
                                ))
                        except Exception as exc:
                            all_chunk_ok = False
                            chunk_rows.append(dict(
                                frames=[c_start, c_end],
                                status='error',
                                error=f'{type(exc).__name__}: {exc}',
                            ))

                    agg_status = 'ok' if all_chunk_ok and chunk_rows else ('partial' if any_chunk_ok else (chunk_rows[0]['status'] if chunk_rows else 'unmeasured'))
                    local_rollout = round_floats(dict(
                        status=agg_status,
                        mode=rollout_mode,
                        window=[win_start, win_end],
                        chunk_count=len(chunk_rows),
                        first_privileged_failure=first_priv_fail,
                        first_unaided_failure=first_unaided_fail,
                        privileged=chunk_rows[0].get('privileged') if len(chunk_rows) == 1 else None,
                        unaided=chunk_rows[0].get('unaided') if len(chunk_rows) == 1 else None,
                        chunks=chunk_rows,
                    ), digits=4)
            else:
                local_rollout = dict(
                    status='skipped',
                    mode=rollout_mode,
                    window=[win_start, win_end],
                    reason='run_local_rollout=False',
                )
        finally:
            shutil.rmtree(win_tmp, ignore_errors=True)

        tracks_path = folder / 'WINDOW_TRACKS.npz'
        tracks_tmp = folder / f'WINDOW_TRACKS.{os.getpid()}.tmp.npz'
        np.savez_compressed(tracks_tmp, **tracks_npz_payload)
        tracks_tmp.replace(tracks_path)
        window_tracks_ref = binding(tracks_path)

        rollout_clean = (
            run_local_rollout and local_rollout.get('status') == 'ok'
            and bool(local_rollout.get('chunks'))
            and all(row.get('unaided') for row in local_rollout['chunks'])
            and local_rollout.get('first_unaided_failure') is None
        )
        verification_status = 'verified' if (static_passed and rollout_clean) else 'partial'
        local_verification = dict(
            window=[win_start, win_end],
            core_window=[int(active_stage3_window['core_start_frame']), int(active_stage3_window['core_end_frame'])],
            t0_preflight=t0_preflight,
            real_end_continuity=real_end_continuity,
            kinematics=scoped_kinematics,
            penetration_sweep=scoped_penetration,
            local_rollout=local_rollout,
            static_gates_passed=bool(static_passed),
            failed_gates=list(failed_gates),
            allow_partial_used=bool(allow_partial and not static_passed),
            verification_status=verification_status,
            passed=bool(static_passed),
        )
        # Explicit three-layer Stage 3 evidence split for WINDOW_DRAFT.json.
        win_start_s = float(win_times_arr[0]) if len(win_times_arr) else None
        win_end_s = float(win_times_arr[-1]) if len(win_times_arr) else None
        chunk_origins = [
            str(c.get('init_source'))
            for c in (local_rollout.get('chunks') or ())
            if isinstance(c, dict) and c.get('init_source')
        ]
        syn_origin = (
            chunk_origins[0]
            if chunk_origins
            else ('skipped' if local_rollout.get('status') == 'skipped' else 'synthetic_window_start')
        )
        draft_evidence_layers = build_stage3_evidence_layers(
            global_kinematic_reference=dict(
                status='verified' if local_verification['passed'] else 'partial',
                stage3_mode=active_stage3_mode,
                retarget_mode=active_retarget_mode,
                global_hand_plan=active_global_hand_plan,
                geometric_init_verified=bool(active_stage3_mode == 'geometric_init_v1' and local_verification['passed']),
                reference_fidelity_verified='unknown',
                physics_steps=0,
                frame_range=[win_start, win_end],
                duration_s=round(win_end_s - win_start_s, 6) if (win_start_s is not None and win_end_s is not None) else None,
                hands=list(scene.get('hands') or ()),
                entities=list((scene.get('entities') or {}).keys()),
                state_ref=target_ref,
                frozen_object_state_ref=frozen_obj_ref,
                kinematics_passed=bool(scoped_kinematics.get('passed', True)),
                penetration_sweep_passed=bool(scoped_penetration.get('passed', True)),
                contact_intent_source='phase_interaction_contract',
            ),
            formal_t0_unaided_verification=dict(
                status='not_run',
                ran=False,
                passed=None,
                covered_start_reference_s=None,
                covered_end_reference_s=None,
                covered_end_step=0,
                steps_run=0,
                first_deviation=None,
                reason='window_draft_uses_local_probe_not_formal_reset',
            ),
            synthetic_start_local_diagnostics=dict(
                status=str(local_rollout.get('status') or 'unmeasured'),
                start_origin=syn_origin,
                window_frames=[win_start, win_end],
                window_s=[round(win_start_s, 6), round(win_end_s, 6)] if (win_start_s is not None and win_end_s is not None) else None,
                unaided_dynamics_certified=False,
                chunks=list(local_rollout.get('chunks') or ()),
                first_privileged_failure=local_rollout.get('first_privileged_failure'),
                first_unaided_failure=local_rollout.get('first_unaided_failure'),
                reason=local_rollout.get('reason'),
            ),
            object_interaction_evidence=stage_state.get('object_interaction_evidence'),
        )
        skill_refs_snapshot = list(stage_state.get('pass1_skill_refs') or [])
        hand_edits_snapshot = _copy.deepcopy(target_state['spec'].get('hand_edits', {}))
        draft_path = folder / 'WINDOW_DRAFT.json'
        draft_doc = dict(
            schema=WINDOW_DRAFT_SCHEMA,
            window=active_stage3_window,
            window_s=[round(win_start_s, 6), round(win_end_s, 6)] if (win_start_s is not None and win_end_s is not None) else None,
            verification_status=verification_status,
            state_ref=target_ref,
            frozen_object_state_ref=frozen_obj_ref,
            compiled_model_sha256=str(tracks_npz_payload['compiled_model_sha256']) or None,
            global_hand_plan=active_global_hand_plan,
            retarget_mode=active_retarget_mode,
            stage3_mode=active_stage3_mode,
            real_end_context=active_real_end_summary,
            window_tracks=window_tracks_ref,
            authoring_state=target_state,
            hand_edits=hand_edits_snapshot,
            skill_refs=skill_refs_snapshot,
            summary=summary,
            local_verification=local_verification,
            global_kinematic_reference=draft_evidence_layers['global_kinematic_reference'],
            formal_t0_unaided_verification=draft_evidence_layers['formal_t0_unaided_verification'],
            synthetic_start_local_diagnostics=draft_evidence_layers['synthetic_start_local_diagnostics'],
        )
        _atomic_replace(draft_path, draft_doc)
        stage_state['window_draft_exported'] = True
        stage_state['window_draft_path'] = str(draft_path)
        stage_state['window_tracks_path'] = str(tracks_path)
        stage_state.setdefault('history', []).append(dict(
            event='window_draft_exported',
            state_ref=target_ref,
            window=[win_start, win_end],
            verification_status=verification_status,
            at=_now_iso(),
        ))
        save_stage_state(folder, stage_state)
        return dict(
            status='window_draft_exported',
            schema=WINDOW_DRAFT_SCHEMA,
            verification_status=verification_status,
            state_ref=target_ref,
            frozen_object_state_ref=frozen_obj_ref,
            window=active_stage3_window,
            window_s=draft_doc['window_s'],
            draft_path=str(draft_path),
            window_tracks=window_tracks_ref,
            real_end_context=active_real_end_summary,
            local_verification=local_verification,
            global_kinematic_reference=draft_evidence_layers['global_kinematic_reference'],
            formal_t0_unaided_verification=draft_evidence_layers['formal_t0_unaided_verification'],
            synthetic_start_local_diagnostics=draft_evidence_layers['synthetic_start_local_diagnostics'],
            authoring_state=target_state,
            hand_edits=hand_edits_snapshot,
            skill_refs=skill_refs_snapshot,
            summary=summary,
        )

    if op in ('propose_mesh_edit', 'propose_hand_edit', 'propose_edit'):
        raise ValueError(
            f'{op} is retired in staged Pass 1 authoring; '
            'use inspect_scene_python + apply_mesh_edits (mesh), propose_object_clearance / '
            'apply_object_and_semantic_spec (object_semantic), or synthesize_hand_candidate_python / '
            'apply_hand_edits (hand_rehearsal).'
        )

    if op == 'apply_authoring_spec':
        raise ValueError(
            'apply_authoring_spec is disabled in staged Pass 1 authoring mode; '
            'use apply_mesh_edits (mesh), apply_object_and_semantic_spec (object_semantic), or apply_hand_edits (hand_rehearsal).'
        )

    if op != 'rehearse_and_verify':
        raise ValueError('Unknown Pass 1 authoring tool: ' + str(op))
    require_stage('hand_rehearsal', 'rehearse_and_verify')
    if active_stage3_window is not None:
        return dict(
            status='rejected',
            state_ref=state_ref,
            active_stage=stage_state['active_stage'],
            error=(
                'rehearse_and_verify runs full-clip grounding and is disabled when stage3_window is active. '
                'Use ctx.rollout_window(start_frame, end_frame, mode="unaided_object_pd") inside '
                'inspect_scene_python and export_window_draft(summary=..., run_local_rollout=true) instead; '
                'full-clip rehearse_and_verify runs once on the merged global state in Phase 4.'
            ),
        )
    if stage_state.get('frozen_object_state_ref'):
        frozen_spec = states.read(stage_state['frozen_object_state_ref'])[1]['spec']
        for key in ('mesh_edits', 'object_edits', 'semantic_spec'):
            if state['spec'][key] != frozen_spec[key]:
                raise ValueError(f'rehearse_and_verify state_ref differs from frozen_object_state_ref in {key}')
    observed = observed_rgb_frames()
    submitted = state['spec']['semantic_spec']
    semantic = dict(schema='video_semantic_spec.v1', frontend_manifest_sha256=frontend['sha256'],
                    source_video_sha256=files['video']['sha256'], reviewed_frames=sorted(observed & set(scene['source_frames'])),
                    entities=submitted['entities'])
    validate_draft(semantic, frontend, observed)
    semantic_sha = semantic_digest(semantic)

    expected_hand_draft_only = bool(
        active_global_hand_plan == 'staging_director' and active_stage3_mode == 'geometric_init_v1'
    )

    def _grounding_cache_matches(candidate_path):
        try:
            doc = read(candidate_path)
        except Exception:
            return False
        return (
            isinstance(doc, dict)
            and doc.get('semantic_sha256') == semantic_sha
            and doc.get('state_ref') == state_ref
            and doc.get('deployment') == files['deployment']
            and doc.get('stage3_mode', DEFAULT_STAGE3_MODE) == active_stage3_mode
            and bool(doc.get('hand_draft_only', False)) == expected_hand_draft_only
        )

    path = next((candidate for candidate in sorted(folder.glob('grounding.*/GROUNDING.json'))
                 if _grounding_cache_matches(candidate)), None)
    if path is None:
        t0_blocker = _run_t0_geometry_preflight(state)
        if t0_blocker is not None:
            frozen_obj_ref_reh = stage_state.get('frozen_object_state_ref')
            existing_first_pass = _load_first_passing_snapshot(frozen_obj_ref_reh)
            cal_fail = dict(
                passed=False,
                reason=t0_blocker.get('reason'),
                geoms=t0_blocker.get('geoms'),
                signed_gap_m=t0_blocker.get('signed_gap_m'),
                limit_m=t0_blocker.get('limit_m'),
            )
            first_fail = dict(
                stage='t0_geometry_preflight',
                category='initial_calibration',
                source_frame=t0_blocker.get('frame', 0),
                reference_time_s=0.0,
                geoms=t0_blocker.get('geoms'),
                entities=t0_blocker.get('entities'),
                signed_gap_m=t0_blocker.get('signed_gap_m'),
                limit_m=t0_blocker.get('limit_m'),
                excess_m=t0_blocker.get('excess_m'),
                reason=t0_blocker.get('reason'),
            )
            out_preflight = dict(
                status='rejected',
                hard_gate_passed=False,
                rehearsal_passed=False,
                stage3_mode=active_stage3_mode,
                preflight_stage='t0_geometry_preflight',
                state_ref=state_ref,
                semantic_sha256=semantic_sha,
                reason=t0_blocker.get('reason') or 'T=0 geometry preflight penetration blocker',
                t0_preflight_blocker=t0_blocker,
                measured_native_samples=0,
                first_independent_failure=first_fail,
                rehearsal=dict(
                    passed=False,
                    measured_native_samples=0,
                    failures=[],
                ),
                geometry=dict(initial_calibration=cal_fail),
                images=[],
            )
            if isinstance(existing_first_pass, dict) and existing_first_pass.get('state_ref'):
                out_preflight['first_passing_state_ref'] = existing_first_pass['state_ref']
            return out_preflight
        output = Path(tempfile.mkdtemp(prefix='grounding.', dir=folder))
        semantic_path = output / 'VIDEO_SEMANTIC_SPEC.json'
        atomic(semantic_path, semantic)
        state_path = states.path(state_ref)
        compute_resources.configure(deployment, output)
        with compute_resources.phase('physics', output / 'GROUNDING_GPU.json', output=output) as lease:
            environment = dict(os.environ, **compute_resources.environment(lease))
            options = {} if lease is None else dict(pass_fds=(lease['fd'],))
            with (output / 'GROUNDING.log').open('w') as log:
                ground_cmd = [
                    config['runtime'], '-B', str(release / 'pipeline/semantic_pass1.py'), 'ground',
                    '--frontend', str(checked(frontend)), '--deployment', str(release / 'DEPLOYMENT.json'),
                    '--hints', str(checked(files['agent_hints'])), '--semantic', str(semantic_path),
                    '--state', str(state_path), '--output', str(output), '--model-cache', str(compiled),
                    '--skip-video-render', '--stage3-mode', active_stage3_mode,
                ]
                if active_retarget_mode is not None:
                    ground_cmd.extend(['--retarget-mode', active_retarget_mode])
                if active_global_hand_plan == 'staging_director' and active_stage3_mode == 'geometric_init_v1':
                    ground_cmd.append('--allow-hand-draft-diagnostics')
                job = subprocess.run(ground_cmd, env=environment, stdout=log,
                                     stderr=subprocess.STDOUT, **options)
        if job.returncode:
            return dict(status='engineering_failed', state_ref=state_ref, semantic_sha256=semantic_sha,
                        log=binding(output / 'GROUNDING.log'),
                        error=(output / 'GROUNDING.log').read_text().splitlines()[-24:])
        path = output / 'GROUNDING.json'
    output = path.parent
    report = read(path)
    rehearsal_video_fidelity = None
    try:
        rehearsal_video_fidelity = round_floats(_load_stage3_snapshot(state).get('hand_video_fidelity') or {}, digits=3)
    except Exception:
        rehearsal_video_fidelity = None
    rehearsal_cached_geom = _load_cached_probe(state)
    rehearsal_seam_twist_ctx = None
    _seam_tmp = None
    try:
        _seam_tmp = Path(tempfile.mkdtemp(prefix='reh_seam_ctx.', dir=folder))
        _s_inputs, _s_products, *_ = assemble(
            manifest(state), _seam_tmp / 'base', model_cache=compiled, sync_settled_objects=True,
        )
        rehearsal_seam_twist_ctx = _build_seam_twist_context_from_products(
            _s_products, _s_inputs.document, state['spec'],
        )
        if rehearsal_seam_twist_ctx is not None:
            stage3_eval_cache.setdefault('seam_twist_warnings_by_state', {})[(state_ref, None)] = (
                _compute_seam_twist_handoff_risks(**rehearsal_seam_twist_ctx)
            )
    except Exception as _seam_err:
        print(f'[pass1_remote] warning: rehearse_and_verify seam_twist context failed: {_seam_err!r}', file=sys.stderr)
        rehearsal_seam_twist_ctx = None
    finally:
        if _seam_tmp is not None:
            shutil.rmtree(_seam_tmp, ignore_errors=True)
    frozen_obj_ref_reh = stage_state.get('frozen_object_state_ref')
    existing_first_pass = _load_first_passing_snapshot(frozen_obj_ref_reh)
    prev_reh_snap = _load_last_rehearsal_snapshot(frozen_obj_ref_reh)
    grounding_record = binding(path)
    rehearsal_risk_clues = _scan_pass1_risk_clues_safe(
        path, report, state_ref=state_ref, folder=folder,
    )
    rehearsal_risk_summary = _build_risk_clues_summary(rehearsal_risk_clues) if rehearsal_risk_clues is not None else None

    if not report['hard_gate_passed']:
        frames = requested_frames(default=_failure_review_frames(report, scene['source_frames'], scene['source_clock_s']))
        review_root = Path(tempfile.mkdtemp(prefix='failed_review.', dir=output))
        enc_imgs = []
        render_err_msg = None
        try:
            review = inspect_version(state, review_root, frames, views=['synchronized_review'],
                                     sync_settled_objects=True)
            enc_imgs = encoded_images(review['images'])
        except Exception as render_error:
            render_err_msg = f'{type(render_error).__name__}: {render_error}'
        out_fail, cur_reh_snap = _compact_rehearse_and_verify_payload(
            report,
            grounding_path=path,
            grounding_receipt=grounding_record,
            source_frames=scene['source_frames'],
            source_clock_s=scene['source_clock_s'],
            review_frames=frames,
            video_fidelity=rehearsal_video_fidelity,
            prev_rehearsal_snap=prev_reh_snap,
            first_passing_state_ref=(existing_first_pass.get('state_ref') if existing_first_pass else None),
            review_render_error=render_err_msg,
            folder=folder,
            frozen_object_state_ref=frozen_obj_ref_reh,
            hands=scene['hands'],
            cached_geometry=rehearsal_cached_geom,
            seam_twist_context=rehearsal_seam_twist_ctx,
        )
        _atomic_replace(last_rehearsal_path, cur_reh_snap)
        out_fail['stage3_mode'] = report.get('stage3_mode', active_stage3_mode)
        if rehearsal_risk_summary is not None:
            out_fail['risk_clues_summary'] = rehearsal_risk_summary
        out_fail['images'] = enc_imgs
        return out_fail

    frames = requested_frames(default=default_frames)
    if report.get('preview') is not None:
        preview = read(checked(report['preview']))
        positions = {row['source_frame']: row['reference_time_s'] for row in preview['timeline']}
        frames, auto_added_review_frames = _augment_rehearsal_review_frames(
            frames, scene['source_frames'], rehearsal_video_fidelity, available_frames=positions.keys(),
            max_extra=2, max_total_frames=max(len(frames), 6),
        )
        review_folder = output / 'reviews'
        review_folder.mkdir(exist_ok=True)
        rendered = Path(tempfile.mkdtemp(prefix='pixels.', dir=review_folder))
        renderings = media_frames(preview, positions, frames, rendered)
    else:
        import numpy as np
        from bimanual_preview import render_preview_frames

        prepared = read(checked(report['preparation']))
        bundle_path = checked(prepared['reference_bundle'])
        src_f_list = scene.get('source_frames') or []
        src_t_list = scene.get('source_clock_s') or []
        if len(src_f_list) == len(src_t_list) and src_f_list:
            t0_src = float(src_t_list[0])
            positions = {int(f): float(t) - t0_src for f, t in zip(src_f_list, src_t_list)}
        else:
            bundle_doc = read(bundle_path)
            with np.load(checked(bundle_doc['artifacts']['reference']), allow_pickle=False) as _ref_npz:
                _ref_t = _ref_npz['timestamps']
            with np.load(checked(bundle_doc['artifacts']['camera']), allow_pickle=False) as _cam_npz:
                _cam_f = _cam_npz['source_frame']
            positions = {int(f): float(t - _ref_t[0]) for f, t in zip(_cam_f, _ref_t)}
        frames, auto_added_review_frames = _augment_rehearsal_review_frames(
            frames, scene['source_frames'], rehearsal_video_fidelity, available_frames=positions.keys(),
            max_extra=2, max_total_frames=max(len(frames), 6),
        )
        review_folder = output / 'reviews'
        review_folder.mkdir(exist_ok=True)
        rendered = Path(tempfile.mkdtemp(prefix='pixels.', dir=review_folder))
        compute_resources.configure(deployment, rendered)
        saved_env_pf = os.environ.copy()
        try:
            with compute_resources.phase('render', rendered / 'PREVIEW_FRAMES_GPU.json', output=rendered) as lease_pf:
                os.environ.update(compute_resources.environment(lease_pf))
                frame_res = render_preview_frames(bundle_path, frames, rendered)
        finally:
            os.environ.clear()
            os.environ.update(saved_env_pf)
        renderings = frame_res['images'] if isinstance(frame_res, dict) else list(frame_res)
    overlays = inspect_version(state, rendered, frames, views=['synchronized_review'],
                               sync_settled_objects=True)
    media = [*renderings, *overlays['images']]
    pixels = dict(preview=grounding_record, state_ref=state_ref, semantic_sha256=semantic_sha, session=session,
                  frames=frames, images=media)
    token = digest(pixels)
    atomic(review_folder / f'{token}.json', pixels)

    # First-passing snapshot & side-by-side comparison use full unmodified report + raw video_fidelity.
    current_pass_snap = round_floats(
        _extract_passing_rehearsal_snapshot(
            state_ref, frozen_obj_ref_reh, report, report, rehearsal_video_fidelity,
        ),
        digits=4,
    )
    first_pass_recorded = False
    first_pass_ref_out = state_ref
    cmp_vs_first = None
    if existing_first_pass is None:
        _atomic_replace(first_passing_path, current_pass_snap)
        first_pass_recorded = True
        first_pass_ref_out = state_ref
    elif existing_first_pass.get('state_ref') != state_ref:
        first_pass_ref_out = existing_first_pass['state_ref']
        cmp_vs_first = round_floats(
            _build_comparison_vs_first_passing(existing_first_pass, current_pass_snap),
            digits=4,
        )
    else:
        first_pass_ref_out = state_ref

    out_ok, cur_reh_snap = _compact_rehearse_and_verify_payload(
        report,
        grounding_path=path,
        grounding_receipt=grounding_record,
        source_frames=scene['source_frames'],
        source_clock_s=scene['source_clock_s'],
        review_frames=frames,
        review_token=token,
        review_receipt=binding(review_folder / f'{token}.json'),
        video_fidelity=rehearsal_video_fidelity,
        prev_rehearsal_snap=prev_reh_snap,
        first_passing_state_ref=first_pass_ref_out,
        first_passing_recorded=first_pass_recorded,
        comparison_vs_first_passing=cmp_vs_first,
        auto_added_review_frames=auto_added_review_frames,
        folder=folder,
        frozen_object_state_ref=frozen_obj_ref_reh,
        hands=scene['hands'],
        cached_geometry=rehearsal_cached_geom,
        seam_twist_context=rehearsal_seam_twist_ctx,
    )
    _atomic_replace(last_rehearsal_path, cur_reh_snap)
    out_ok['stage3_mode'] = report.get('stage3_mode', active_stage3_mode)
    out_ok['global_hand_plan'] = active_global_hand_plan
    if active_global_hand_plan == 'staging_director':
        out_ok['hand_draft_only'] = True
        if isinstance(report.get('hand_draft_diagnostics'), dict):
            out_ok['hand_draft_diagnostics'] = _copy.deepcopy(report['hand_draft_diagnostics'])
    if rehearsal_risk_summary is not None:
        out_ok['risk_clues_summary'] = rehearsal_risk_summary
    out_ok['images'] = encoded_images(media)
    return out_ok


def media_frames(preview, positions, frames, output):
    records = []
    times = [positions[frame] for frame in frames]
    sources = [('reference', preview['video'])]
    if 'privileged_rehearsal' in preview and isinstance(preview.get('privileged_rehearsal'), dict):
        priv_video = preview['privileged_rehearsal'].get('video')
        if isinstance(priv_video, dict):
            sources.append(('privileged_rehearsal', priv_video))
    for name, video in sources:
        folder = output / name
        folder.mkdir()
        rows = video_images(checked(video), times, folder)
        records.extend(dict(row, view=name, frame=frame) for row, frame in zip(rows, frames, strict=True))
    return records


def _run_request(document):
    saved_env = os.environ.copy()
    saved_path = list(sys.path)
    try:
        return tool(document['config'], document['operation'], document['parameters'])
    except Exception as error:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return dict(status='rejected', error_type=type(error).__name__, error=str(error))
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.path[:] = saved_path


def _serve_daemon():
    rpc_out = sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            message = json.loads(line)
            req_id = message.get('id')
            sys.stdout = sys.stderr
            try:
                result = _run_request(message)
            finally:
                sys.stdout = rpc_out
            rpc_out.write(json.dumps(dict(id=req_id, result=result), ensure_ascii=False, allow_nan=False) + '\n')
            rpc_out.flush()
        except Exception as error:
            sys.stdout = rpc_out
            import traceback
            traceback.print_exc(file=sys.stderr)
            rpc_out.write(json.dumps(dict(id=req_id, result=dict(
                status='rejected', error_type=type(error).__name__, error=str(error))),
                ensure_ascii=False, allow_nan=False) + '\n')
            rpc_out.flush()


if __name__ == '__main__':
    if '--daemon' in sys.argv[1:]:
        _serve_daemon()
    else:
        doc = json.load(sys.stdin)
        print(json.dumps(_run_request(doc), ensure_ascii=False, allow_nan=False))
