"""One RGB semantic review transaction and immutable same-release publication."""
import argparse
import copy
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from frontend.components import artifact, checked, read
from trajectory_review import make_request, publish_record, publish_trajectory_request


def write(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
        temporary = stream.name
    os.replace(temporary, path)


def semantic_digest(document):
    content = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def inputs(frontend, deployment):
    front = read(frontend)
    return dict(video=artifact(front['source']['video']), frontend_manifest=artifact(frontend),
                deployment=artifact(deployment), agent_hints=front['artifacts']['hints'])


def initialize(frontend, deployment, run):
    files = inputs(frontend, deployment)
    front = read(checked(files['frontend_manifest']))
    if front['status'] != 'conversion_complete' or front['uses_egodex_labels'] is not False:
        raise ValueError('A completed RGB-only frontend is required')
    if files['video']['sha256'] != front['source']['video_sha256']:
        raise ValueError('Cached video differs from frontend')
    checked(files['agent_hints'])
    run.mkdir(parents=True, exist_ok=True)
    plan = dict(schema='video_semantic_pass1_plan.v1', inputs=files)
    publish_record(run / 'PLAN.json', plan)
    pending = dict(status='awaiting_agent_authoring', active_stage='agent_authoring', inputs=files,
                   authoring_pause=dict(frontend_manifest=files['frontend_manifest']))
    if not (run / 'RESULT.json').exists():
        write(run / 'RESULT.json', pending)
    return pending


def overview(frontend_record):
    front = read(checked(frontend_record))
    assets = read(checked(front['artifacts']['assets']))
    with np.load(checked(front['artifacts']['timeline']), allow_pickle=False) as timeline:
        original_frames = timeline['source_frame_id'].tolist()
    with np.load(checked(front['artifacts']['joint_scene']), allow_pickle=False) as fit:
        sides = fit['hand_sides'].tolist()
        frames = fit['source_frame_id'].tolist()
        times = (fit['pts_s'] - fit['pts_s'][0]).tolist()
    from scene_adapter.adapter import obj_vertices
    geometry = {}
    for asset in assets['objects']:
        vertices = obj_vertices(checked({'path': asset['path'], 'sha256': asset['sha256']}))
        geometry[asset['id']] = dict(vertex_count=len(vertices), local_extent_m=np.ptp(vertices, axis=0).tolist())
    return dict(schema='video_semantic_spec.v1', frontend_manifest_sha256=frontend_record['sha256'],
                source_video_sha256=front['source']['video_sha256'], source_frames=frames, original_frames=original_frames,
                source_clock_s=times, image_size_wh=front['source']['image_size_wh'],
                entities=front['scene_entities'], hands=sides, initial_geometry=geometry)


try:
    from pass1.grounding_gate import (
        DEFAULT_GEOMETRIC_INIT_UNMEASURED as _DEFAULT_GEOMETRIC_INIT_UNMEASURED,
        VALID_STAGE3_MODES,
        evaluate_grounding_hard_gate,
    )
except ImportError:
    from grounding_gate import (
        DEFAULT_GEOMETRIC_INIT_UNMEASURED as _DEFAULT_GEOMETRIC_INIT_UNMEASURED,
        VALID_STAGE3_MODES,
        evaluate_grounding_hard_gate,
    )

VALID_GLOBAL_HAND_PLANS = ('llm_refined', 'auto_geometry', 'staging_director')
STAGE3_ROLLOUT_COMPARISON_METADATA_SCHEMA = 'pass1.stage3_rollout_comparison_metadata.v1'
STAGE3_ROLLOUT_COMPARISON_FILENAME = 'STAGE3_ROLLOUT_COMPARISON_METADATA.json'

# Public configurable M1 Staging Director defaults (sources: SPEC.md §3 & IMPLEMENTATION_PLAN_V1_AUTONOMOUS.md).
# - KEY_PROCESS_WINDOW_MIN_COUNT / MAX_COUNT = 6 / 12: SPEC.md §3 key process transition window range.
# - KEY_PROCESS_PRE_POST_OFFSET_S = 0.12: SPEC.md §3, aligned with CAUSAL_LOOP_DEFAULTS['pre_onset_lead_s'] = 0.12.
# - KEY_PROCESS_COLLAGE_TILE_WIDTH / HEIGHT = 384 / 216: SPEC.md §3, aligned with renderer.py default 16:9 tile size.
# - KEY_PROCESS_COLLAGE_MAX_WINDOWS_PER_SHEET = 4: bounds collage dimensions to <= 1600 px height for VLM clarity.
KEY_PROCESS_WINDOW_MIN_COUNT = 6
KEY_PROCESS_WINDOW_MAX_COUNT = 12
KEY_PROCESS_PRE_POST_OFFSET_S = 0.12
KEY_PROCESS_COLLAGE_TILE_WIDTH = 384
KEY_PROCESS_COLLAGE_TILE_HEIGHT = 216
KEY_PROCESS_COLLAGE_MAX_WINDOWS_PER_SHEET = 4
KEY_PROCESS_WINDOWS_SCHEMA = 'pass1.key_process_windows.v1'
STAGE3_OVERVIEW_SCHEMA = 'pass1.stage3_overview.v1'
INTENT_PRIOR_SCHEMA = 'intent_prior.v1'


def snapshot_stage3_pre_edit_baseline(hand_wrists, hand_q, *, source: str = 'stage3_pre_edit_snapshot'):
    """Freeze immutable copies of pre-Stage-3-edit hand wrist & joint tracks with SHA-256 provenance."""
    from library.readonly_probe import compute_hand_tracks_sha256

    if not isinstance(hand_wrists, dict) or not isinstance(hand_q, dict):
        raise ValueError('snapshot_stage3_pre_edit_baseline requires hand_wrists and hand_q dicts')
    sides = sorted(set(map(str, hand_wrists.keys())) & set(map(str, hand_q.keys())))
    if not sides:
        raise ValueError('snapshot_stage3_pre_edit_baseline requires at least one shared hand side')
    frozen_wrists = {
        side: np.asarray(hand_wrists[side], dtype=np.float64).copy()
        for side in sides
    }
    frozen_q = {
        side: np.asarray(hand_q[side], dtype=np.float64).copy()
        for side in sides
    }
    digest_sha = compute_hand_tracks_sha256(frozen_wrists, frozen_q)
    return dict(
        original_unedited_hand_wrists=frozen_wrists,
        original_unedited_hand_q=frozen_q,
        original_unedited_baseline_sha256=digest_sha,
        hands=sides,
        source=str(source),
    )


def compile_pre_edit_hand_baseline(spec, document, products, *, hands=None, originals=None, joint_limits=None):
    """Compile exact Stage 2 pre-hand-edit hand tracks (with Stage 2 grasp co-transport, zero Stage 3 hand_edits).

    Never mutates ``products`` or ``spec`` so multi-round Stage 3 editing always preserves a genuinely
    unedited pre-edit control group for ``ctx.rollout_candidates(['original_unedited', ...])``.
    """
    from authoring_adapter.trajectory_edits import apply_hand_edits, clone_pre_edit_hand_row

    if not isinstance(products, dict) or not isinstance(products.get('hands'), dict):
        raise ValueError('compile_pre_edit_hand_baseline requires products with a hands dict')
    doc_hands = list(hands) if hands is not None else list((document or {}).get('hands') or sorted(products['hands'].keys()))
    if not doc_hands:
        raise ValueError('compile_pre_edit_hand_baseline requires at least one hand')

    isolated_hands = {
        side: clone_pre_edit_hand_row(hand)
        for side, hand in products['hands'].items()
        if isinstance(hand, dict)
    }

    pre_products = dict(products)
    pre_products['hands'] = isolated_hands
    pre_spec = dict(spec or {})
    pre_spec['hand_edits'] = {}

    apply_hand_edits(pre_spec, document, pre_products, originals=originals, joint_limits=joint_limits)

    wrists_out = {
        side: np.asarray(pre_products['hands'][side]['wrist'], dtype=np.float64).copy()
        for side in doc_hands
        if side in pre_products['hands']
    }
    q_out = {
        side: np.asarray(pre_products['hands'][side]['q'], dtype=np.float64).copy()
        for side in doc_hands
        if side in pre_products['hands']
    }
    return snapshot_stage3_pre_edit_baseline(wrists_out, q_out, source='stage2_pre_hand_edits')


def build_stage3_probe_kwargs(
    probe_kwargs,
    *,
    pre_edit_baseline=None,
    spec=None,
    document=None,
    products=None,
    originals=None,
    joint_limits=None,
):
    """Bind frozen pre-edit original hand tracks into Stage 3 readonly_probe kwargs without mutating input."""
    out = dict(probe_kwargs or {})
    baseline_snap = pre_edit_baseline
    if baseline_snap is None and spec is not None and document is not None and products is not None:
        baseline_snap = compile_pre_edit_hand_baseline(
            spec,
            document,
            products,
            hands=out.get('hands'),
            originals=originals,
            joint_limits=joint_limits,
        )
    if isinstance(baseline_snap, dict):
        orig_w = baseline_snap.get('original_unedited_hand_wrists')
        orig_q = baseline_snap.get('original_unedited_hand_q')
        if isinstance(orig_w, dict) and isinstance(orig_q, dict) and orig_w and orig_q:
            out['original_unedited_hand_wrists'] = {
                str(s): np.asarray(arr, dtype=np.float64).copy()
                for s, arr in orig_w.items()
            }
            out['original_unedited_hand_q'] = {
                str(s): np.asarray(arr, dtype=np.float64).copy()
                for s, arr in orig_q.items()
            }
    return out


def run_stage3_same_start_probe(
    code: str,
    *,
    pre_edit_baseline=None,
    spec=None,
    document=None,
    products=None,
    originals=None,
    joint_limits=None,
    **probe_kwargs,
):
    """Run readonly_probe for Stage 3 with frozen pre-edit original tracks bound for 'original_unedited' control."""
    from library.readonly_probe import run_readonly_probe

    bound_kwargs = build_stage3_probe_kwargs(
        probe_kwargs,
        pre_edit_baseline=pre_edit_baseline,
        spec=spec,
        document=document,
        products=products,
        originals=originals,
        joint_limits=joint_limits,
    )
    return run_readonly_probe(code, **bound_kwargs)


def normalize_stage3_rollout_comparison_metadata(comparison_doc, *, state_ref=None, stage3_mode=None):
    """Normalize read-only diagnostic Stage 3 rollout_candidates metadata (zero contract mutation)."""
    if stage3_mode is not None and stage3_mode not in VALID_STAGE3_MODES:
        raise ValueError(f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
    if isinstance(comparison_doc, dict) and comparison_doc.get('schema') == STAGE3_ROLLOUT_COMPARISON_METADATA_SCHEMA:
        raw_items = comparison_doc.get('comparisons')
        if not isinstance(raw_items, list):
            raise ValueError('stage3_rollout_comparison_metadata.comparisons must be a list')
        in_state_ref = state_ref if state_ref is not None else comparison_doc.get('state_ref')
        in_mode = stage3_mode if stage3_mode is not None else comparison_doc.get('stage3_mode')
    elif isinstance(comparison_doc, dict):
        raw_items = [comparison_doc]
        in_state_ref = state_ref
        in_mode = stage3_mode
    elif isinstance(comparison_doc, (list, tuple)):
        raw_items = list(comparison_doc)
        in_state_ref = state_ref
        in_mode = stage3_mode
    else:
        raise ValueError('rollout_comparison_metadata must be a rollout_candidates dict, list of dicts, or metadata envelope')

    clean_items = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f'rollout_comparison_metadata[{idx}] must be a dict')
        lims = item.get('evidence_limitations')
        if lims is None:
            clean_lims = []
        elif isinstance(lims, (list, tuple)):
            clean_lims = [str(x) for x in lims if isinstance(x, str) and x.strip()]
        else:
            raise ValueError(f'rollout_comparison_metadata[{idx}].evidence_limitations must be a list of strings')
        entry = dict(
            status=item.get('status'),
            mode=item.get('mode'),
            modes=list(item['modes']) if isinstance(item.get('modes'), (list, tuple)) else None,
            same_start_verified=item.get('same_start_verified'),
            init_state_sha256=item.get('init_state_sha256'),
            init_source=item.get('init_source'),
            init_state_origin=item.get('init_state_origin', 'unknown'),
            evidence_limitations=clean_lims,
            init_note=item.get('init_note'),
            baseline_sha256=item.get('baseline_sha256'),
            original_unedited_baseline_sha256=item.get('original_unedited_baseline_sha256'),
            baseline_matches_original_unedited=item.get('baseline_matches_original_unedited'),
            active_edits_present_in_baseline=item.get('active_edits_present_in_baseline'),
            warning=item.get('warning'),
            fork_start_frame=item.get('fork_start_frame'),
            fork_end_frame=item.get('fork_end_frame'),
            earliest_modified_frame=item.get('earliest_modified_frame'),
            auto_backed_up_for_edits=item.get('auto_backed_up_for_edits'),
            candidate_count=item.get('candidate_count'),
            comparison_rows=copy.deepcopy(item.get('comparison_rows') or []),
        )
        if item.get('reason') is not None:
            entry['reason'] = str(item['reason'])
        clean_items.append(entry)

    out = dict(
        schema=STAGE3_ROLLOUT_COMPARISON_METADATA_SCHEMA,
        diagnostic_only=True,
        mutates_formal_contract=False,
        state_ref=str(in_state_ref) if in_state_ref is not None else None,
        stage3_mode=str(in_mode) if in_mode is not None else None,
        comparisons=clean_items,
    )
    return out


def record_stage3_rollout_comparison_metadata(output_dir, comparison_doc, *, state_ref=None, stage3_mode=None):
    """Persist read-only diagnostic Stage 3 rollout comparison metadata alongside Stage 3 authoring outputs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    normalized = normalize_stage3_rollout_comparison_metadata(
        comparison_doc,
        state_ref=state_ref,
        stage3_mode=stage3_mode,
    )
    meta_path = out_path / STAGE3_ROLLOUT_COMPARISON_FILENAME
    write(meta_path, normalized)
    rec = artifact(meta_path)
    return dict(
        path=rec['path'],
        sha256=rec['sha256'],
        schema=STAGE3_ROLLOUT_COMPARISON_METADATA_SCHEMA,
        diagnostic_only=True,
        mutates_formal_contract=False,
        comparison_count=len(normalized['comparisons']),
    )


def ground(frontend, deployment, hints, semantic_path, state_path, output, model_cache,
           render_videos=True, stage3_mode: str = 'privileged_rehearsal',
           rollout_comparison_metadata=None, retarget_mode=None,
           allow_hand_draft_diagnostics: bool = False,
           physics_contact_profile: str | None = None,
           retarget_constraints_profile: str | None = None,
           enable_collision_fidelity_escalation: bool = False):
    from bimanual_preview import render_reference
    from scene_adapter.frontend import build_input_manifest
    from scene_adapter.adapter import convert, ReferenceGateError, ConversionQualityError
    from scene_adapter.area_contact_profile import PHYSICS_CONTACT_PROFILES
    from _internal.wrist_constraints import VALID_RETARGET_CONSTRAINTS_PROFILES
    from library.coupling_modes import PreviewGateError
    from authoring_adapter.state import digest

    if stage3_mode not in VALID_STAGE3_MODES:
        raise ValueError(f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
    if allow_hand_draft_diagnostics and stage3_mode != 'geometric_init_v1':
        raise ValueError("allow_hand_draft_diagnostics=True is only permitted under stage3_mode='geometric_init_v1'")
    if physics_contact_profile is not None and physics_contact_profile not in PHYSICS_CONTACT_PROFILES:
        raise ValueError(
            f'Invalid physics_contact_profile {physics_contact_profile!r}; '
            f'expected one of {PHYSICS_CONTACT_PROFILES}'
        )
    if retarget_constraints_profile is not None and retarget_constraints_profile not in VALID_RETARGET_CONSTRAINTS_PROFILES:
        raise ValueError(
            f'Invalid retarget_constraints_profile {retarget_constraints_profile!r}; '
            f'expected one of {VALID_RETARGET_CONSTRAINTS_PROFILES}'
        )
    semantic = read(semantic_path)
    document = build_input_manifest(frontend, deployment, hints)
    if physics_contact_profile is not None:
        physics_cfg = dict(document.get('physics') or {})
        physics_cfg['physics_contact_profile'] = physics_contact_profile
        document['physics'] = physics_cfg
    state = read(state_path)
    state_ref = digest(state)
    rollout_meta_binding = (
        record_stage3_rollout_comparison_metadata(
            output,
            rollout_comparison_metadata,
            state_ref=state_ref,
            stage3_mode=stage3_mode,
        )
        if rollout_comparison_metadata is not None
        else None
    )

    def _attach_diag_rollout_meta(doc_out):
        if rollout_meta_binding is not None:
            doc_out['stage3_rollout_comparison'] = dict(rollout_meta_binding)
        if physics_contact_profile is not None:
            doc_out['physics_contact_profile'] = physics_contact_profile
        if retarget_constraints_profile is not None:
            doc_out['retarget_constraints_profile'] = retarget_constraints_profile
        return doc_out
    document['authoring_state'] = state
    write(output / 'SCENE_AUTHORING_SPEC.json', state['spec'])
    document['video_semantic_spec'] = artifact(semantic_path)
    document['run_id'] = output.name
    try:
        conv_kwargs = dict(model_cache=model_cache)
        if stage3_mode != 'privileged_rehearsal':
            conv_kwargs['stage3_mode'] = stage3_mode
        if retarget_mode is not None:
            conv_kwargs['retarget_mode'] = retarget_mode
        if retarget_constraints_profile is not None:
            conv_kwargs['retarget_constraints_profile'] = retarget_constraints_profile
        if allow_hand_draft_diagnostics:
            conv_kwargs['allow_hand_draft_diagnostics'] = True
        if enable_collision_fidelity_escalation:
            conv_kwargs['enable_collision_fidelity_escalation'] = True
        scene = convert(document, output / 'scene', **conv_kwargs)
    except (ReferenceGateError, ConversionQualityError) as error:
        rehearsal_fail = (
            dict(
                mode='geometric_init_v1',
                passed=False,
                privileged_rehearsal_ran=False,
                geometric_init_verified=False,
                unmeasured_channels=list(_DEFAULT_GEOMETRIC_INIT_UNMEASURED),
            )
            if stage3_mode == 'geometric_init_v1'
            else dict(passed=False, measured_native_samples=0)
        )
        report = _attach_diag_rollout_meta(dict(status='preview_failed', stage3_mode=stage3_mode, state_ref=state_ref,
                      semantic_sha256=semantic_digest(semantic),
                      deployment=artifact(deployment), hard_gate_passed=False,
                      geometry=(error.quality_check if isinstance(error, ConversionQualityError) else
                                read(output / 'scene/GEOMETRY_CALIBRATION.json')),
                      rehearsal=rehearsal_fail, reason=str(error)))
        write(output / 'GROUNDING.json', report)
        return report
    except PreviewGateError:
        failure_path = (
            output / 'scene/reference/geometric_init/FAILURE.json'
            if stage3_mode == 'geometric_init_v1'
            else output / 'scene/reference/privileged_preview/FAILURE.json'
        )
        failure = read(failure_path)
        if stage3_mode == 'geometric_init_v1':
            rehearsal_fail = dict(
                mode='geometric_init_v1',
                passed=False,
                privileged_rehearsal_ran=False,
                geometric_init_verified=False,
                unmeasured_channels=list(failure.get('unmeasured_channels') or _DEFAULT_GEOMETRIC_INIT_UNMEASURED),
                failures=list((failure.get('reference_contact_review') or {}).get('failures') or ()),
            )
        else:
            rehearsal_fail = failure['reference_contact_review']
        report = _attach_diag_rollout_meta(dict(status='preview_failed', stage3_mode=stage3_mode, state_ref=state_ref,
                      semantic_sha256=semantic_digest(semantic),
                      deployment=artifact(deployment), hard_gate_passed=False,
                      geometry=read(output / 'scene/GEOMETRY_CALIBRATION.json'),
                      rehearsal=rehearsal_fail, reason=failure['reason']))
        write(output / 'GROUNDING.json', report)
        return report
    bundle = read(checked(scene['reference_bundle']))
    coupling = read(checked(bundle['artifacts']['coupling_contract']))
    refinement = read(checked(scene['reference_refinement']))
    gate = evaluate_grounding_hard_gate(
        stage3_mode=stage3_mode,
        scene=scene,
        bundle=bundle,
        coupling=coupling,
        refinement=refinement,
        allow_hand_draft_diagnostics=allow_hand_draft_diagnostics,
    )
    hard_gate_passed = gate['hard_gate_passed']
    rehearsal_entry = gate['rehearsal']
    hand_draft_meta = gate['hand_draft_meta']
    preparation = dict(schema='video_only_backend_preparation_v1', status='preparation_complete',
        stage3_mode=stage3_mode,
        reference_bundle=scene['reference_bundle'], frontend_manifest=scene['frontend_manifest'],
        deployment=artifact(deployment), hints=scene['hints'], source_video_sha256=bundle['source_video_sha256'],
        formal_reset=scene['formal_reset'], model=scene['model'], compiled_model_sha256=scene['compiled_model_sha256'],
        measurement_inputs=scene['measurement_inputs'], native_compilations=1,
        video_semantic_spec=document['video_semantic_spec'], authoring_state=artifact(state_path),
        state_ref=state_ref, scene_authoring_spec=artifact(output/'SCENE_AUTHORING_SPEC.json'),
        run_root=str(output))
    if physics_contact_profile is not None:
        preparation['physics_contact_profile'] = physics_contact_profile
    if retarget_constraints_profile is not None:
        preparation['retarget_constraints_profile'] = retarget_constraints_profile
    if 'reference_layers' in bundle:
        preparation['reference_layers'] = bundle['reference_layers']
    if allow_hand_draft_diagnostics:
        preparation['scene_and_reset_hard_verified'] = gate['scene_and_reset_hard_verified']
        preparation['global_hand_kinematics_verified'] = gate['global_hand_kinematics_verified']
        preparation['global_hand_geometry_verified'] = gate['global_hand_geometry_verified']
    write(output / 'PREPARATION.json', preparation)
    if not hard_gate_passed:
        fail_reason = gate['fail_reason']
        result = _attach_diag_rollout_meta(dict(status='preview_failed', stage3_mode=stage3_mode, state_ref=state_ref,
                      semantic_sha256=semantic_digest(semantic),
                      deployment=artifact(deployment), hard_gate_passed=False,
                      geometry=refinement['semantic_grounding'], rehearsal=rehearsal_entry,
                      preparation=artifact(output / 'PREPARATION.json'),
                      reason=fail_reason, **hand_draft_meta))
        write(output / 'GROUNDING.json', result)
        return result
    if not render_videos:
        result = _attach_diag_rollout_meta(dict(status='preview_ready', stage3_mode=stage3_mode, state_ref=state_ref,
                      semantic_sha256=semantic_digest(semantic),
                      deployment=artifact(deployment), hard_gate_passed=True, videos_deferred=True,
                      geometry=refinement['semantic_grounding'], rehearsal=rehearsal_entry,
                      preparation=artifact(output / 'PREPARATION.json'), preview=None, **hand_draft_meta))
        write(output / 'GROUNDING.json', result)
        return result
    render_reference(checked(scene['reference_bundle']), output / 'preview')
    preview = output / 'preview/PREVIEW_RECEIPT.json'
    result = _attach_diag_rollout_meta(dict(status='preview_ready', stage3_mode=stage3_mode, state_ref=state_ref,
                  semantic_sha256=semantic_digest(semantic), deployment=artifact(deployment),
                  hard_gate_passed=True,
                  geometry=refinement['semantic_grounding'], rehearsal=rehearsal_entry,
                  preparation=artifact(output / 'PREPARATION.json'), preview=artifact(preview), **hand_draft_meta))
    write(output / 'GROUNDING.json', result)
    return result


def validate_draft(semantic, frontend, observed_frames):
    from library.phase_interactions import validate

    scene = overview(frontend)
    validate(semantic, frontend_sha256=scene['frontend_manifest_sha256'],
             video_sha256=scene['source_video_sha256'], frames=scene['source_frames'],
             entities=scene['entities'], hands=scene['hands'], observed_frames=observed_frames)


_TASK_CRITERIA_SCHEMA = 'pass1.task_criteria.v1'
_TASK_CRITERIA_KINDS = frozenset({
    'pair_contact_and_slide',
    'relative_pose_alignment',
    'support_stability',
    'impact_or_impulse_event',
    'sustained_transport_clearance',
})


def _validate_task_criteria_document(doc):
    try:
        from trajectory_harness.repair.shadow_task_evaluator import validate_task_criteria_v1
        return validate_task_criteria_v1(doc)
    except ModuleNotFoundError:
        harness_src = Path(__file__).resolve().parents[1] / 'harness' / 'src'
        if harness_src.is_dir():
            h_str = str(harness_src)
            if h_str not in sys.path:
                sys.path.insert(0, h_str)
            try:
                from trajectory_harness.repair.shadow_task_evaluator import validate_task_criteria_v1
                return validate_task_criteria_v1(doc)
            except ModuleNotFoundError:
                pass
    # Lightweight fallback validation when harness package is absent.
    if not isinstance(doc, dict) or doc.get('schema') != _TASK_CRITERIA_SCHEMA:
        raise ValueError(f'Expected {_TASK_CRITERIA_SCHEMA} document')
    frames = doc.get('reviewed_rgb_frames')
    if not isinstance(frames, list) or not frames:
        raise ValueError('reviewed_rgb_frames must be a non-empty list')
    for entry in frames:
        if not isinstance(entry, dict):
            raise ValueError('Each reviewed_rgb_frames entry must be a JSON object')
        if entry.get('frame_index') is None and entry.get('time_s') is None:
            raise ValueError('Each reviewed_rgb_frames entry needs frame_index or time_s')
        if not isinstance(entry.get('observation'), str) or not entry['observation'].strip():
            raise ValueError('Each reviewed_rgb_frames entry needs a non-empty observation')
    criteria = doc.get('criteria')
    if not isinstance(criteria, list) or not criteria:
        raise ValueError('criteria must be a non-empty list')
    seen = set()
    for item in criteria:
        if not isinstance(item, dict):
            raise ValueError('Each criterion must be a JSON object')
        cid = item.get('criterion_id')
        if not isinstance(cid, str) or not cid.strip() or cid.strip() in seen:
            raise ValueError('Each criterion needs a unique non-empty criterion_id')
        seen.add(cid.strip())
        if item.get('kind') not in _TASK_CRITERIA_KINDS:
            raise ValueError(f'Unsupported criterion kind: {item.get("kind")!r}')
        win = item.get('window_s')
        if (not isinstance(win, (list, tuple)) or len(win) != 2
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in win)
                or float(win[1]) <= float(win[0])):
            raise ValueError('Each criterion needs finite window_s [start_s, end_s] with end_s > start_s')
        ents = item.get('entities')
        if not isinstance(ents, list) or not ents or any(not isinstance(e, str) or not e.strip() for e in ents):
            raise ValueError('Each criterion needs a non-empty entities list')
        th = item.get('thresholds')
        if (not isinstance(th, dict) or not th
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in th.values())):
            raise ValueError('Each criterion needs a non-empty thresholds dict of finite numbers')
        ev = item.get('source_frame_evidence')
        if not ((isinstance(ev, str) and ev.strip()) or (isinstance(ev, list) and len(ev) > 0)):
            raise ValueError('Each criterion needs non-empty source_frame_evidence')
        if not isinstance(item.get('rationale'), str) or not item['rationale'].strip():
            raise ValueError('Each criterion needs a non-empty rationale')
    return doc


def _resolve_criteria_file_binding(run, draft, *, explicit_path=None, filenames=('TASK_CRITERIA.json',), label='Task criteria'):
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if not candidate.is_file():
            raise ValueError(f'{label} file not found: {candidate}')
    else:
        candidate = None
        for fname in filenames:
            for probe in (Path(draft) / fname, Path(run) / fname):
                if probe.is_file():
                    candidate = probe
                    break
            if candidate is not None:
                break
        if candidate is None:
            return None
    doc = read(candidate)
    _validate_task_criteria_document(doc)
    rec = artifact(candidate)
    return dict(path=rec['path'], sha256=rec['sha256'], schema=_TASK_CRITERIA_SCHEMA)


def _resolve_task_criteria_binding(run, draft, task_criteria_path=None):
    return _resolve_criteria_file_binding(
        run,
        draft,
        explicit_path=task_criteria_path,
        filenames=('TASK_CRITERIA.json',),
        label='Task criteria',
    )


def _resolve_task_criteria_revision_binding(run, draft, task_criteria_revision_path=None):
    return _resolve_criteria_file_binding(
        run,
        draft,
        explicit_path=task_criteria_revision_path,
        filenames=('TASK_CRITERIA_STAGE3_REVISION.json',),
        label='Task criteria stage-3 revision',
    )


def publish(run, files, draft, reviewed_digest, reviewed_state, *,
            task_criteria_path=None, task_criteria_revision_path=None, stage3_mode=None):
    report = read(draft / 'GROUNDING.json')
    report_mode = report.get('stage3_mode', 'privileged_rehearsal')
    if report_mode not in VALID_STAGE3_MODES:
        raise ValueError(f'Invalid stage3_mode in GROUNDING.json: {report_mode!r}')
    if stage3_mode is None:
        effective_mode = report_mode
    else:
        if stage3_mode not in VALID_STAGE3_MODES:
            raise ValueError(f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
        if stage3_mode != report_mode:
            raise ValueError(f'Requested stage3_mode {stage3_mode!r} differs from GROUNDING.json stage3_mode {report_mode!r}')
        effective_mode = stage3_mode
    if (report['semantic_sha256'] != reviewed_digest or report['state_ref'] != reviewed_state
            or report['hard_gate_passed'] is not True
            or report['rehearsal'].get('passed') is not True):
        raise ValueError('Publish requires the reviewed digest of a preview which passed the physical gate')
    preparation = checked(report['preparation'])
    from authoring_adapter.state import digest

    prepared = read(preparation)
    if (prepared['frontend_manifest'] != files['frontend_manifest']
            or prepared['deployment'] != files['deployment']
            or prepared['state_ref'] != reviewed_state
            or digest(read(checked(prepared['authoring_state']))) != reviewed_state
            or read(checked(prepared['scene_authoring_spec'])) != read(checked(prepared['authoring_state']))['spec']
            or semantic_digest(read(checked(prepared['video_semantic_spec']))) != reviewed_digest):
        raise ValueError('Release, source and semantic preview bindings differ')
    bundle = read(checked(prepared['reference_bundle']))
    rehearsal = read(checked(bundle['artifacts']['coupling_contract']))
    if effective_mode == 'geometric_init_v1':
        if (rehearsal.get('status') != 'complete'
                or rehearsal.get('rehearsal_mode') != 'geometric_init_v1'
                or rehearsal.get('geometric_init_verified') is not True
                or rehearsal.get('reference_fidelity_verified') != 'unknown'
                or rehearsal.get('unaided_execution_verified') is not False
                or report['rehearsal'].get('mode') != 'geometric_init_v1'
                or report['rehearsal'].get('geometric_init_verified') is not True
                or report['rehearsal'].get('privileged_rehearsal_ran') is not False
                or report['rehearsal'].get('passed') is not True):
            raise ValueError('Publish in geometric_init_v1 requires a bound, verified pure-geometry initialization contract')
    else:
        if (rehearsal['status'] != 'complete' or rehearsal['reference_fidelity_verified'] is not True
                or rehearsal['reference_contact_review'] != report['rehearsal']
                or rehearsal['reference_contact_review']['passed'] is not True):
            raise ValueError('Publish requires the bound, fully qualified native rehearsal')
    if report.get('preview') is not None:
        preview = checked(report['preview'])
    elif report.get('videos_deferred') is True:
        preview_dir = draft / 'preview'
        preview_receipt = preview_dir / 'PREVIEW_RECEIPT.json'
        if not preview_receipt.is_file():
            from bimanual_preview import render_reference
            render_reference(checked(prepared['reference_bundle']), preview_dir)
        preview = checked(artifact(preview_receipt))
    else:
        raise ValueError('Publish requires a bound preview receipt or videos_deferred=True')
    request_path = run / 'TRAJECTORY_REQUEST.json'
    request = make_request(preparation, preview, checked(files['video']))
    request['stage3_mode'] = effective_mode
    from scene_adapter.area_contact_profile import PHYSICS_CONTACT_PROFILES
    from _internal.wrist_constraints import VALID_RETARGET_CONSTRAINTS_PROFILES
    for profile_key, valid_profiles in (
        ('physics_contact_profile', PHYSICS_CONTACT_PROFILES),
        ('retarget_constraints_profile', VALID_RETARGET_CONSTRAINTS_PROFILES),
    ):
        prep_val = prepared.get(profile_key)
        rep_val = report.get(profile_key)
        if prep_val is not None and rep_val is not None and prep_val != rep_val:
            raise ValueError(
                f'Conflicting {profile_key} between PREPARATION.json ({prep_val!r}) '
                f'and GROUNDING.json ({rep_val!r})'
            )
        profile_val = prep_val if prep_val is not None else rep_val
        if profile_val is not None:
            if profile_val not in valid_profiles:
                raise ValueError(
                    f'Invalid {profile_key} {profile_val!r} in published Pass 1 artifacts; '
                    f'expected one of {valid_profiles}'
                )
            request[profile_key] = profile_val
    if 'reference_layers' in bundle:
        request['reference_layers'] = bundle['reference_layers']
    if effective_mode == 'geometric_init_v1':
        request.setdefault('privileged_rehearsal_video', None)
        request['privileged_preview'] = bundle['artifacts'].get('privileged_preview')
    for hand_key in ('scene_and_reset_hard_verified', 'global_hand_kinematics_verified', 'global_hand_geometry_verified'):
        if hand_key in report:
            request[hand_key] = bool(report[hand_key])
        elif hand_key in prepared:
            request[hand_key] = bool(prepared[hand_key])
    if isinstance(report.get('hand_draft_diagnostics'), dict):
        request['hand_draft_diagnostics'] = copy.deepcopy(report['hand_draft_diagnostics'])
    if 'hand_draft_only' in report:
        request['hand_draft_only'] = bool(report['hand_draft_only'])
    request['video_semantic_spec'] = prepared['video_semantic_spec']
    request['semantic_grounding'] = artifact(draft / 'GROUNDING.json')
    request['authoring_state'] = prepared['authoring_state']
    request['scene_authoring_spec'] = prepared['scene_authoring_spec']
    request['state_ref'] = reviewed_state
    # Preserve Stage 2 frozen TASK_CRITERIA.json untouched as primary `task_criteria`,
    # and independently bind optional Stage 3 revision as `task_criteria_revision`.
    task_criteria = _resolve_task_criteria_binding(run, draft, task_criteria_path=task_criteria_path)
    if task_criteria is not None:
        request['task_criteria'] = task_criteria
    task_criteria_revision = _resolve_task_criteria_revision_binding(
        run,
        draft,
        task_criteria_revision_path=task_criteria_revision_path,
    )
    if task_criteria_revision is not None:
        request['task_criteria_revision'] = task_criteria_revision
    publish_trajectory_request(request_path, request)
    bound_inputs = read(run / 'PLAN.json')['inputs']
    result = dict(status=request['status'], active_stage=None, inputs=bound_inputs,
                  authoring_pause=dict(frontend_manifest=files['frontend_manifest']),
                  trajectory_request=artifact(request_path), reference_preview=request['reference_preview'],
                  reference_video=request['reference_video'])
    write(run / 'RESULT.json', result)
    return dict(status='published', result=result, trajectory_request=result['trajectory_request'])


def _nearest_clock_index(times_s, target_t):
    best_i = 0
    best_d = abs(float(times_s[0]) - float(target_t))
    for i, t in enumerate(times_s):
        d = abs(float(t) - float(target_t))
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _frame_index_for_id(frames, frame_id):
    for i, f in enumerate(frames):
        if int(f) == int(frame_id):
            return i
    return min(range(len(frames)), key=lambda i: abs(int(frames[i]) - int(frame_id)))


def extract_key_process_windows(
    semantic_spec,
    source_frames,
    source_clock_s,
    *,
    object_interaction_evidence=None,
    object_poses=None,
    min_windows: int = KEY_PROCESS_WINDOW_MIN_COUNT,
    max_windows: int = KEY_PROCESS_WINDOW_MAX_COUNT,
    pre_post_offset_s: float = KEY_PROCESS_PRE_POST_OFFSET_S,
):
    """Extract 6-12 key transition process windows `[t_pre, t_key, t_post]` from semantic & interaction specs.

    Pure white-box event extraction (zero black-box scoring, zero hardware-coupled verbs):
    - Phase transitions from `VIDEO_SEMANTIC_SPEC.json`: hand contact onset/role change/release,
      support attach/release, stationary motion start/end, and mid-span active transport/manipulation.
    - Object-object near-field interactions from `OBJECT_INTERACTION_EVIDENCE.json`: midpoint and span bounds.
    - Optional object pose kinematics transitions (if `object_poses` provided).
    """
    frames = [int(f) for f in (source_frames or ())]
    times = [float(t) for t in (source_clock_s or ())]
    if len(frames) == 0 or len(frames) != len(times):
        raise ValueError('extract_key_process_windows requires non-empty matching source_frames and source_clock_s')
    if any(frames[i] >= frames[i + 1] for i in range(len(frames) - 1)):
        raise ValueError('source_frames must be strictly increasing')
    if any(not math.isfinite(t) for t in times) or any(times[i] > times[i + 1] + 1e-9 for i in range(len(times) - 1)):
        raise ValueError('source_clock_s must be finite and monotonic')
    min_w = int(min_windows)
    max_w = int(max_windows)
    if min_w < 1 or max_w < min_w:
        raise ValueError(f'Invalid min_windows/max_windows: {min_windows!r}, {max_windows!r}')
    offset_s = float(pre_post_offset_s)
    if not math.isfinite(offset_s) or offset_s < 0.0:
        raise ValueError(f'pre_post_offset_s must be finite and >= 0, got {pre_post_offset_s!r}')

    t0 = times[0]
    rel_times = [float(t - t0) for t in times]
    entities_map = (
        semantic_spec.get('entities')
        if isinstance(semantic_spec, dict) and isinstance(semantic_spec.get('entities'), dict)
        else (semantic_spec if isinstance(semantic_spec, dict) else {})
    )

    candidates = []

    def _add_candidate(*, key_idx, event_kind, entity, hand=None, role=None, load_groups=None,
                       phase_frames=None, priority=1, summary=''):
        idx = max(0, min(len(frames) - 1, int(key_idx)))
        candidates.append(dict(
            key_idx=idx,
            event_kind=str(event_kind),
            entity=str(entity) if entity is not None else 'scene',
            hand=str(hand) if hand is not None else None,
            role=str(role) if role is not None else None,
            load_groups=copy.deepcopy(load_groups) if load_groups else [],
            phase_source_frames=[int(phase_frames[0]), int(phase_frames[1])] if phase_frames else None,
            priority=int(priority),
            summary=str(summary),
        ))

    def _hand_sig(hi_list):
        if not isinstance(hi_list, list):
            return ()
        sig = []
        for hi in hi_list:
            if not isinstance(hi, dict):
                continue
            lg = tuple(tuple(str(r) for r in g) for g in (hi.get('load_groups') or ()))
            sig.append((str(hi.get('hand') or ''), str(hi.get('role') or ''), lg))
        return tuple(sorted(sig))

    for ent_name in sorted(entities_map.keys()):
        ent_doc = entities_map.get(ent_name)
        phases = ent_doc.get('phases') if isinstance(ent_doc, dict) else (ent_doc if isinstance(ent_doc, list) else [])
        if not isinstance(phases, list):
            continue
        prev_ph = None
        for ph in phases:
            if not isinstance(ph, dict):
                continue
            sf = ph.get('source_frames')
            if isinstance(sf, (list, tuple)) and len(sf) == 2:
                s_idx = _frame_index_for_id(frames, int(sf[0]))
                e_idx = _frame_index_for_id(frames, int(sf[1]))
            else:
                rt = ph.get('reference_times_s')
                if isinstance(rt, (list, tuple)) and len(rt) == 2:
                    s_idx = _nearest_clock_index(rel_times, float(rt[0]))
                    e_idx = _nearest_clock_index(rel_times, float(rt[1]))
                else:
                    continue
            if e_idx < s_idx:
                s_idx, e_idx = e_idx, s_idx
            phase_span = [frames[s_idx], frames[e_idx]]
            hi_list = ph.get('hand_interactions') or []
            cur_sig = _hand_sig(hi_list)
            prev_sig = _hand_sig(prev_ph.get('hand_interactions') or []) if prev_ph is not None else ()
            cur_sup = tuple(sorted(str(s) for s in (ph.get('support_entities') or ())))
            prev_sup = tuple(sorted(str(s) for s in (prev_ph.get('support_entities') or ()))) if prev_ph is not None else ()
            cur_stat = bool(ph.get('stationary', False))
            prev_stat = bool(prev_ph.get('stationary', True)) if prev_ph is not None else True

            if cur_sig and cur_sig != prev_sig:
                first_hi = hi_list[0] if hi_list and isinstance(hi_list[0], dict) else {}
                role_s = str(first_hi.get('role') or 'contact')
                hand_s = '+'.join(sorted({str(h.get('hand')) for h in hi_list if isinstance(h, dict) and h.get('hand')})) or None
                ev_kind = (
                    'regrasp_transition' if role_s == 'regrasp'
                    else ('bimanual_contact_onset' if role_s == 'bimanual_grasp'
                          else f'{role_s}_onset')
                )
                _add_candidate(
                    key_idx=s_idx,
                    event_kind=ev_kind,
                    entity=ent_name,
                    hand=hand_s,
                    role=role_s,
                    load_groups=first_hi.get('load_groups'),
                    phase_frames=phase_span,
                    priority=10,
                    summary=f'{ent_name}: {hand_s or "hand"} {role_s} onset at f{frames[s_idx]}',
                )
                if e_idx - s_idx >= 4:
                    mid_idx = (s_idx + e_idx) // 2
                    _add_candidate(
                        key_idx=mid_idx,
                        event_kind='mid_interaction',
                        entity=ent_name,
                        hand=hand_s,
                        role=role_s,
                        load_groups=first_hi.get('load_groups'),
                        phase_frames=phase_span,
                        priority=6,
                        summary=f'{ent_name}: {hand_s or "hand"} {role_s} mid-span at f{frames[mid_idx]}',
                    )
            if prev_ph is not None and prev_sig and not cur_sig:
                prev_hi = (prev_ph.get('hand_interactions') or [{}])[0]
                hand_p = prev_hi.get('hand') if isinstance(prev_hi, dict) else None
                _add_candidate(
                    key_idx=s_idx,
                    event_kind='release_withdrawal',
                    entity=ent_name,
                    hand=hand_p,
                    role='release',
                    phase_frames=phase_span,
                    priority=9,
                    summary=f'{ent_name}: hand release/withdrawal at f{frames[s_idx]}',
                )
            if prev_ph is not None and prev_sup and not cur_sup and not bool(ph.get('ballistic', False)):
                _add_candidate(
                    key_idx=s_idx,
                    event_kind='support_release_liftoff',
                    entity=ent_name,
                    hand=(hi_list[0].get('hand') if hi_list and isinstance(hi_list[0], dict) else None),
                    role=(hi_list[0].get('role') if hi_list and isinstance(hi_list[0], dict) else None),
                    phase_frames=phase_span,
                    priority=9,
                    summary=f'{ent_name}: support released / liftoff at f{frames[s_idx]}',
                )
            if prev_ph is not None and not prev_sup and cur_sup:
                _add_candidate(
                    key_idx=s_idx,
                    event_kind='support_placement',
                    entity=ent_name,
                    hand=(hi_list[0].get('hand') if hi_list and isinstance(hi_list[0], dict) else None),
                    role=(hi_list[0].get('role') if hi_list and isinstance(hi_list[0], dict) else None),
                    phase_frames=phase_span,
                    priority=8,
                    summary=f'{ent_name}: placement onto {list(cur_sup)} at f{frames[s_idx]}',
                )
            if prev_ph is not None and prev_stat != cur_stat:
                ev_m = 'object_motion_start' if (prev_stat and not cur_stat) else 'object_motion_stop'
                _add_candidate(
                    key_idx=s_idx,
                    event_kind=ev_m,
                    entity=ent_name,
                    phase_frames=phase_span,
                    priority=7,
                    summary=f'{ent_name}: {ev_m} at f{frames[s_idx]}',
                )
            prev_ph = ph

    if isinstance(object_interaction_evidence, dict):
        for pair in (object_interaction_evidence.get('pairs') or ()):
            if not isinstance(pair, dict):
                continue
            sf = pair.get('source_frames')
            if not isinstance(sf, (list, tuple)) or len(sf) != 2:
                continue
            s_idx = _frame_index_for_id(frames, int(sf[0]))
            e_idx = _frame_index_for_id(frames, int(sf[1]))
            mid_idx = (s_idx + e_idx) // 2
            actor = pair.get('actor') or 'actor'
            target = pair.get('target') or 'target'
            _add_candidate(
                key_idx=mid_idx,
                event_kind='object_pair_interaction',
                entity=f'{actor}->{target}',
                phase_frames=[frames[s_idx], frames[e_idx]],
                priority=8,
                summary=f'Object interaction {actor}->{target} (status={pair.get("status", "unknown")}) at f{frames[mid_idx]}',
            )

    if isinstance(object_poses, dict) and len(frames) >= 3:
        for ent_name, poses in sorted(object_poses.items()):
            arr = np.asarray(poses, dtype=np.float64)
            if arr.ndim == 3 and arr.shape[0] == len(frames) and arr.shape[1:] == (4, 4):
                trans = np.linalg.norm(np.diff(arr[:, :3, 3], axis=0), axis=1)
                if len(trans) > 0 and float(np.max(trans)) > 1e-4:
                    peak_i = int(np.argmax(trans)) + 1
                    _add_candidate(
                        key_idx=peak_i,
                        event_kind='object_motion_peak',
                        entity=ent_name,
                        priority=5,
                        summary=f'{ent_name}: peak translation rate at f{frames[peak_i]}',
                    )

    # Sort by time, then priority descending; merge near-duplicate key indices.
    candidates.sort(key=lambda c: (c['key_idx'], -c['priority'], c['entity'], c['event_kind']))
    clip_dur_s = max(0.0, rel_times[-1] - rel_times[0])
    min_sep_s = max(0.04, min(offset_s * 0.5, clip_dur_s / max(max_w * 2, 1))) if clip_dur_s > 0 else 0.0

    deduped = []
    for cand in candidates:
        t_c = rel_times[cand['key_idx']]
        merged = False
        for existing_i, existing in enumerate(deduped):
            t_e = rel_times[existing['key_idx']]
            if abs(t_c - t_e) < min_sep_s and existing['entity'] == cand['entity']:
                if cand['priority'] > existing['priority']:
                    deduped[existing_i] = cand
                merged = True
                break
        if not merged:
            deduped.append(cand)

    # Trim to max_windows while preserving highest-priority and timeline coverage.
    if len(deduped) > max_w:
        # Keep top-priority diverse event types distributed across timeline buckets.
        selected_indices = set()
        buckets = [[] for _ in range(max_w)]
        span_t = max(rel_times[-1] - rel_times[0], 1e-9)
        for idx_c, cand in enumerate(deduped):
            b = min(max_w - 1, int(((rel_times[cand['key_idx']] - rel_times[0]) / span_t) * max_w))
            buckets[b].append((idx_c, cand))
        for b_list in buckets:
            if b_list:
                best_idx, _ = max(b_list, key=lambda pair: (pair[1]['priority'], -pair[0]))
                selected_indices.add(best_idx)
        if len(selected_indices) < max_w:
            remaining = [i for i in range(len(deduped)) if i not in selected_indices]
            remaining.sort(key=lambda i: (-deduped[i]['priority'], deduped[i]['key_idx']))
            for i in remaining:
                selected_indices.add(i)
                if len(selected_indices) >= max_w:
                    break
        deduped = [deduped[i] for i in sorted(selected_indices)]

    # Pad up to min_windows with uniform timeline coverage if clip has enough distinct frames.
    target_min = min(min_w, len(frames))
    if len(deduped) < target_min:
        used_idx = {c['key_idx'] for c in deduped}
        grid_count = max(target_min, 2)
        for g in range(grid_count):
            if len(deduped) >= target_min:
                break
            g_idx = int(round(g * (len(frames) - 1) / max(grid_count - 1, 1)))
            if g_idx in used_idx:
                # Find nearest unused index.
                avail = sorted((abs(i - g_idx), i) for i in range(len(frames)) if i not in used_idx)
                if not avail:
                    break
                g_idx = avail[0][1]
            used_idx.add(g_idx)
            deduped.append(dict(
                key_idx=g_idx,
                event_kind='uniform_timeline_coverage',
                entity='scene',
                hand=None,
                role=None,
                load_groups=[],
                phase_source_frames=None,
                priority=1,
                summary=f'Timeline coverage sample at f{frames[g_idx]} (t={rel_times[g_idx]:.3f}s)',
            ))
        deduped.sort(key=lambda c: (c['key_idx'], -c['priority'], c['entity']))

    windows_out = []
    for w_i, item in enumerate(deduped):
        k_idx = int(item['key_idx'])
        t_key = rel_times[k_idx]
        pre_idx = _nearest_clock_index(rel_times, max(rel_times[0], t_key - offset_s))
        post_idx = _nearest_clock_index(rel_times, min(rel_times[-1], t_key + offset_s))
        if pre_idx > k_idx:
            pre_idx = k_idx
        if post_idx < k_idx:
            post_idx = k_idx
        f_pre, f_key, f_post = frames[pre_idx], frames[k_idx], frames[post_idx]
        t_pre_val, t_key_val, t_post_val = round(rel_times[pre_idx], 6), round(t_key, 6), round(rel_times[post_idx], 6)
        windows_out.append(dict(
            window_id=f'kpw_{w_i:02d}',
            process_index=w_i,
            event_kind=item['event_kind'],
            entity=item['entity'],
            hand=item['hand'],
            role=item['role'],
            load_groups=item['load_groups'],
            f_pre=f_pre,
            f_key=f_key,
            f_post=f_post,
            t_pre=t_pre_val,
            t_key=t_key_val,
            t_post=t_post_val,
            frames=[f_pre, f_key, f_post],
            times_s=[t_pre_val, t_key_val, t_post_val],
            phase_source_frames=item['phase_source_frames'],
            summary=item['summary'],
        ))

    return dict(
        schema=KEY_PROCESS_WINDOWS_SCHEMA,
        config=dict(
            min_windows=min_w,
            max_windows=max_w,
            pre_post_offset_s=offset_s,
            offset_basis='SPEC.md §3 / CAUSAL_LOOP_DEFAULTS pre_onset_lead_s=0.12',
        ),
        frame_range=[frames[0], frames[-1]],
        duration_s=round(clip_dur_s, 6),
        window_count=len(windows_out),
        short_clip_under_min_windows=bool(len(windows_out) < min_w),
        windows=windows_out,
    )


def _extract_video_frame_pil_no_cv2(video_path, *, time_s: float, width: int, height: int, tag: str):
    """Extract a single resized RGB frame via imageio/av or ffmpeg + PIL (zero cv2)."""
    from PIL import Image, ImageDraw, ImageFont

    def _placeholder(reason_text: str):
        im = Image.new('RGB', (width, height), (34, 36, 42))
        dr = ImageDraw.Draw(im)
        font = ImageFont.load_default()
        dr.text((10, max(8, height // 2 - 12)), f'{tag} ({reason_text})', fill=(220, 180, 120), font=font)
        return im, False

    if video_path is None:
        return _placeholder('missing_video')
    vp = Path(video_path)
    if not vp.is_file() or vp.stat().st_size <= 0:
        return _placeholder('unavailable')
    try:
        with tempfile.TemporaryDirectory(prefix='kp_frame_') as tmpd:
            out_png = Path(tmpd) / 'frame.png'
            cmd = [
                'ffmpeg', '-v', 'error', '-nostdin', '-y',
                '-ss', f'{max(0.0, float(time_s)):.6f}',
                '-i', str(vp),
                '-frames:v', '1',
                str(out_png),
            ]
            proc = subprocess.run(cmd, capture_output=True, check=False)
            if proc.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 0:
                with Image.open(out_png) as src_im:
                    return src_im.convert('RGB').resize((width, height)), True
    except Exception:
        pass
    try:
        import imageio.v3 as iio
        with iio.imopen(str(vp), 'r', plugin='pyav') as reader:
            meta = reader.metadata()
            fps_val = float(meta.get('fps') or 30.0)
            idx = max(0, int(round(max(0.0, float(time_s)) * fps_val)))
            arr = reader.read(index=idx)
            im = Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert('RGB').resize((width, height))
            return im, True
    except Exception:
        pass
    return _placeholder('decode_unavailable')


def render_key_process_collage(
    windows_doc,
    *,
    output_dir,
    rgb_video_path=None,
    staged_video_path=None,
    rgb_frame_images=None,
    staged_frame_images=None,
    tile_width: int = KEY_PROCESS_COLLAGE_TILE_WIDTH,
    tile_height: int = KEY_PROCESS_COLLAGE_TILE_HEIGHT,
    max_windows_per_sheet: int = KEY_PROCESS_COLLAGE_MAX_WINDOWS_PER_SHEET,
    filename_prefix: str = 'KEY_PROCESS_COLLAGE',
):
    """Render `[t_pre, t_key, t_post]` `[Real RGB | Staged]` sequence collage PNGs using PIL + numpy + ffmpeg (zero cv2)."""
    from PIL import Image, ImageDraw, ImageFont

    windows = list((windows_doc or {}).get('windows') or ())
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not windows:
        return dict(schema='pass1.key_process_collages.v1', sheets=[], window_count=0)

    w_i = max(128, int(tile_width))
    h_i = max(72, int(tile_height))
    per_sheet = max(1, int(max_windows_per_sheet))
    title_h = 22
    group_hdr_h = 22
    font = ImageFont.load_default()

    rgb_map = dict(rgb_frame_images or {})
    staged_map = dict(staged_frame_images or {})

    def _load_tile(frame_id, time_s, frame_map, video_p, missing_tag):
        if int(frame_id) in frame_map:
            src_val = frame_map[int(frame_id)]
            try:
                if isinstance(src_val, (str, Path)):
                    with Image.open(Path(src_val)) as im:
                        return im.convert('RGB').resize((w_i, h_i)), True
                if isinstance(src_val, Image.Image):
                    return src_val.convert('RGB').resize((w_i, h_i)), True
                if isinstance(src_val, np.ndarray):
                    return Image.fromarray(np.asarray(src_val, dtype=np.uint8)).convert('RGB').resize((w_i, h_i)), True
            except Exception:
                pass
        return _extract_video_frame_pil_no_cv2(video_p, time_s=time_s, width=w_i, height=h_i, tag=missing_tag)

    sheets = []
    chunks = [windows[i:i + per_sheet] for i in range(0, len(windows), per_sheet)]
    for s_idx, chunk in enumerate(chunks, start=1):
        row_block_h = group_hdr_h + 2 * (title_h + h_i)
        canvas = Image.new('RGB', (3 * w_i, len(chunk) * row_block_h), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        covered_ids = []
        missing_tiles = 0
        for r_idx, win in enumerate(chunk):
            covered_ids.append(win['window_id'])
            y_base = r_idx * row_block_h
            draw.rectangle([0, y_base, 3 * w_i - 1, y_base + group_hdr_h - 1], fill=(38, 44, 54))
            hdr_txt = f"{win['window_id']} | {win['event_kind']} | {win['entity']} | f={win['frames']} | t={win['times_s']}"
            draw.text((6, y_base + 5), hdr_txt[:150], fill=(240, 244, 248), font=font)
            triplets = [
                ('pre', win['f_pre'], win['t_pre']),
                ('key', win['f_key'], win['t_key']),
                ('post', win['f_post'], win['t_post']),
            ]
            for c_idx, (lbl, fid, ts) in enumerate(triplets):
                x0 = c_idx * w_i
                rgb_im, rgb_ok = _load_tile(fid, ts, rgb_map, rgb_video_path, 'NO_RGB')
                stg_im, stg_ok = _load_tile(fid, ts, staged_map, staged_video_path, 'NO_STAGED')
                if not rgb_ok:
                    missing_tiles += 1
                if not stg_ok:
                    missing_tiles += 1
                y_rgb = y_base + group_hdr_h
                draw.rectangle([x0, y_rgb, x0 + w_i - 1, y_rgb + title_h - 1], fill=(30, 34, 42))
                draw.text((x0 + 6, y_rgb + 5), f'{lbl} f{fid} ({ts:.2f}s) | Real RGB', fill=(220, 230, 240), font=font)
                canvas.paste(rgb_im, (x0, y_rgb + title_h))

                y_stg = y_rgb + title_h + h_i
                draw.rectangle([x0, y_stg, x0 + w_i - 1, y_stg + title_h - 1], fill=(30, 38, 44))
                draw.text((x0 + 6, y_stg + 5), f'{lbl} f{fid} ({ts:.2f}s) | Staged Draft', fill=(190, 235, 220), font=font)
                canvas.paste(stg_im, (x0, y_stg + title_h))

        out_path = out_dir / f'{filename_prefix}_{s_idx:02d}.png'
        buf = io.BytesIO()
        canvas.save(buf, format='PNG', compress_level=6)
        tmp_p = out_path.with_suffix('.tmp.png')
        tmp_p.write_bytes(buf.getvalue())
        os.replace(tmp_p, out_path)
        rec = artifact(out_path)
        sheets.append(dict(
            path=rec['path'],
            sha256=rec['sha256'],
            sheet_index=s_idx,
            window_ids=covered_ids,
            missing_tile_count=missing_tiles,
        ))
    return dict(
        schema='pass1.key_process_collages.v1',
        window_count=len(windows),
        sheet_count=len(sheets),
        sheets=sheets,
    )


def build_stage3_overview(
    *,
    semantic_spec,
    key_process_windows,
    coupling_contract=None,
    object_interaction_evidence=None,
    hand_draft_diagnostics=None,
    formal_t0_unaided_verification=None,
    contact_retarget_summary=None,
    hand_edits_summary=None,
    director_notes=None,
    strategy_handoff=None,
    global_hand_plan='staging_director',
    stage3_mode='geometric_init_v1',
    compiled_model_sha256=None,
    formal_reset_state_sha256=None,
):
    """Build non-binding structured `STAGE3_OVERVIEW.json` strictly partitioned into 3 sections."""
    phase_contract = (
        coupling_contract.get('phase_interaction_contract')
        if isinstance(coupling_contract, dict) and isinstance(coupling_contract.get('phase_interaction_contract'), dict)
        else {}
    )
    phase_entities = (
        phase_contract.get('entities')
        if isinstance(phase_contract.get('entities'), dict)
        else (
            semantic_spec.get('entities')
            if isinstance(semantic_spec, dict) and isinstance(semantic_spec.get('entities'), dict)
            else {}
        )
    )
    phase_summary = {}
    for ent_name, phases in sorted(phase_entities.items()):
        p_list = phases if isinstance(phases, list) else (phases.get('phases') if isinstance(phases, dict) else [])
        rows = []
        for p in (p_list or ()):
            if not isinstance(p, dict):
                continue
            rows.append(dict(
                source_frames=p.get('source_frames'),
                reference_times_s=p.get('reference_times_s'),
                stationary=bool(p.get('stationary', False)),
                ballistic=bool(p.get('ballistic', False)),
                support_entities=list(p.get('support_entities') or ()),
                hand_interactions=copy.deepcopy(p.get('hand_interactions') or ()),
            ))
        phase_summary[str(ent_name)] = rows

    unmeasured_channels = list(
        (coupling_contract or {}).get('unmeasured_channels') or _DEFAULT_GEOMETRIC_INIT_UNMEASURED
    )
    pad_summary = None
    gap_summary = None
    if isinstance(contact_retarget_summary, dict):
        pad_summary = copy.deepcopy(contact_retarget_summary.get('pad_alignment_cos_summary'))
        gap_summary = copy.deepcopy(contact_retarget_summary.get('fingertip_obj_gap_summary'))

    diag_doc = copy.deepcopy(hand_draft_diagnostics) if isinstance(hand_draft_diagnostics, dict) else {}
    t0_doc = (
        copy.deepcopy(formal_t0_unaided_verification)
        if isinstance(formal_t0_unaided_verification, dict)
        else dict(status='not_run', ran=False, passed=None)
    )
    obj_ev_summary = None
    if isinstance(object_interaction_evidence, dict):
        obj_ev_summary = dict(
            status=object_interaction_evidence.get('status'),
            pair_count=object_interaction_evidence.get('pair_count', 0),
            warning_count=object_interaction_evidence.get('warning_count', 0),
            zero_effective_stroke_count=object_interaction_evidence.get('zero_effective_stroke_count', 0),
            pairs=[
                dict(
                    entity_pair=p.get('entity_pair'),
                    source_frames=p.get('source_frames'),
                    status=p.get('status'),
                    effective_stroke_mm=p.get('effective_stroke_mm'),
                    raw_gap_mm=p.get('raw_gap_mm'),
                )
                for p in (object_interaction_evidence.get('pairs') or ())
                if isinstance(p, dict)
            ],
        )

    section_1_objective = dict(
        authoritative_acceptance_sources=[
            'frozen_object_pose_targets',
            'phase_interaction_contract',
            'independent_unaided_native_replay',
        ],
        hand_trajectory_is_non_binding=True,
        hand_draft_is_visual_semantic_only=True,
        global_hand_plan=str(global_hand_plan),
        stage3_mode=str(stage3_mode),
        compiled_model_sha256=compiled_model_sha256,
        formal_reset_state_sha256=formal_reset_state_sha256,
        frame_range=(key_process_windows or {}).get('frame_range'),
        duration_s=(key_process_windows or {}).get('duration_s'),
        hands=list((coupling_contract or {}).get('hands') or ()),
        entities=list((coupling_contract or {}).get('entities') or sorted(phase_summary.keys())),
        phase_interaction_summary=phase_summary,
        object_interaction_evidence=obj_ev_summary,
        formal_t0_unaided_verification=t0_doc,
        hand_draft_diagnostics=diag_doc,
        unmeasured_channels=unmeasured_channels,
    )

    win_list = list((key_process_windows or {}).get('windows') or ())
    section_2_process = dict(
        window_count=len(win_list),
        key_process_config=copy.deepcopy((key_process_windows or {}).get('config') or {}),
        process_timeline=[
            dict(
                window_id=w.get('window_id'),
                event_kind=w.get('event_kind'),
                entity=w.get('entity'),
                hand=w.get('hand'),
                role=w.get('role'),
                load_groups=w.get('load_groups') or [],
                frames=w.get('frames'),
                times_s=w.get('times_s'),
                summary=w.get('summary'),
            )
            for w in win_list
        ],
    )

    d_notes = director_notes if isinstance(director_notes, dict) else {}
    s_handoff = strategy_handoff if isinstance(strategy_handoff, dict) else {}
    auto_limitations = [
        'Staged hand trajectory is a visual/semantic cross-embodiment draft only; never treat it as an executable native dynamic solution.',
        'Robot hand kinematics and fingertip geometry differ from human demonstration proportions; Pass 2 must synthesize physically feasible controls from the actual END state.',
        'Full-clip contact forces and unaided rollout dynamics remain unmeasured by Stage 3 staging.',
    ]
    if pad_summary is not None and pad_summary.get('p10_cos') is not None and float(pad_summary['p10_cos']) < 0.0:
        auto_limitations.append(
            f"Initial 28-DoF retargeting reported negative lower-tail pad alignment (p10_cos={pad_summary['p10_cos']}, median_cos={pad_summary.get('median_cos')}); verify opposing surface normals against original RGB."
        )
    if diag_doc.get('hand_sweep_failure_count'):
        auto_limitations.append(
            f"Softened hand penetration diagnostic recorded {diag_doc['hand_sweep_failure_count']} geometric sweep entry(ies) (max_penetration_m={diag_doc.get('hand_sweep_max_penetration_m')}); not hard-gated in Stage 3."
        )
    if diag_doc.get('hand_kinematics_failure_count'):
        auto_limitations.append(
            f"Softened hand kinematics diagnostic recorded {diag_doc['hand_kinematics_failure_count']} velocity/acceleration entry(ies); not hard-gated in Stage 3."
        )
    for lim in (d_notes.get('limitations') or ()):
        if isinstance(lim, str) and lim.strip() and lim.strip() not in auto_limitations:
            auto_limitations.append(lim.strip())

    section_3_adaptation = dict(
        director_edits_applied=bool(
            hand_edits_summary
            and any(bool(v) for v in (hand_edits_summary.values() if isinstance(hand_edits_summary, dict) else ()))
        ),
        hand_edits_summary=copy.deepcopy(hand_edits_summary or {}),
        pad_alignment_cos_summary=pad_summary,
        fingertip_obj_gap_summary=gap_summary,
        director_adaptation_notes=[str(x) for x in (d_notes.get('adaptation_notes') or ()) if isinstance(x, str) and x.strip()],
        director_summary=str(d_notes.get('summary') or ''),
        strategy_handoff_notes=copy.deepcopy(s_handoff) if s_handoff else None,
        limitations=auto_limitations,
    )

    return dict(
        schema=STAGE3_OVERVIEW_SCHEMA,
        non_binding=True,
        authoritative_for_acceptance=False,
        hand_draft_is_visual_semantic_only=True,
        objective_physics_and_frozen_contract_facts=section_1_objective,
        source_video_interaction_process_summary=section_2_process,
        cross_embodiment_adaptation_notes_and_limitations=section_3_adaptation,
    )


def format_stage3_overview_markdown(overview_doc) -> str:
    """Format `STAGE3_OVERVIEW.json` as a clean 3-section non-binding Markdown brief."""
    s1 = overview_doc.get('objective_physics_and_frozen_contract_facts') or {}
    s2 = overview_doc.get('source_video_interaction_process_summary') or {}
    s3 = overview_doc.get('cross_embodiment_adaptation_notes_and_limitations') or {}
    lines = [
        '# Stage 3 Overview (Non-Binding Visual & Semantic Reference)',
        '',
        '> **Notice**: `non_binding=True`, `hand_draft_is_visual_semantic_only=True`. '
        'Only frozen object targets, `phase_interaction_contract`, and independent unaided Native simulation govern acceptance.',
        '',
        '## 1. Objective Physics and Frozen Contract Facts',
        f"- `global_hand_plan`: `{s1.get('global_hand_plan')}` | `stage3_mode`: `{s1.get('stage3_mode')}`",
        f"- `frame_range`: `{s1.get('frame_range')}` | `duration_s`: `{s1.get('duration_s')}`",
        f"- `hands`: `{s1.get('hands')}` | `entities`: `{s1.get('entities')}`",
        f"- `unmeasured_channels`: `{s1.get('unmeasured_channels')}`",
        f"- `formal_t0_unaided_verification`: `status={((s1.get('formal_t0_unaided_verification') or {}).get('status'))}`, `passed={((s1.get('formal_t0_unaided_verification') or {}).get('passed'))}`",
        f"- `hand_draft_diagnostics`: `sweep_failures={((s1.get('hand_draft_diagnostics') or {}).get('hand_sweep_failure_count', 0))}`, `kinematics_failures={((s1.get('hand_draft_diagnostics') or {}).get('hand_kinematics_failure_count', 0))}`",
        '',
        '### Phase Interaction Summary',
    ]
    for ent, rows in sorted((s1.get('phase_interaction_summary') or {}).items()):
        lines.append(f'- **{ent}**: {len(rows)} phase(s)')
        for row in rows:
            lines.append(
                f"  - frames `{row.get('source_frames')}`, stationary=`{row.get('stationary')}`, "
                f"support=`{row.get('support_entities')}`, interactions=`{row.get('hand_interactions')}`"
            )
    lines.extend([
        '',
        '## 2. Source Video Interaction Process Summary',
        f"- Key process windows (`{s2.get('window_count', 0)}` total):",
    ])
    for w in (s2.get('process_timeline') or ()):
        lines.append(
            f"  - `{w.get('window_id')}` [{w.get('event_kind')}] `{w.get('entity')}` "
            f"(hand=`{w.get('hand')}`, role=`{w.get('role')}`, frames=`{w.get('frames')}`, times_s=`{w.get('times_s')}`): {w.get('summary')}"
        )
    lines.extend([
        '',
        '## 3. Cross-Embodiment Adaptation Notes and Limitations',
        f"- `director_edits_applied`: `{s3.get('director_edits_applied')}`",
        f"- `pad_alignment_cos_summary`: `{s3.get('pad_alignment_cos_summary')}`",
    ])
    if s3.get('director_summary'):
        lines.append(f"- Director summary: {s3['director_summary']}")
    for note in (s3.get('director_adaptation_notes') or ()):
        lines.append(f'- Adaptation note: {note}')
    for lim in (s3.get('limitations') or ()):
        lines.append(f'- Limitation: {lim}')
    lines.append('')
    return '\n'.join(lines)


def write_stage3_overview(output_dir, overview_doc):
    """Atomically write `STAGE3_OVERVIEW.json` and `STAGE3_OVERVIEW.md`, returning artifact bindings."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / 'STAGE3_OVERVIEW.json'
    md_path = out_dir / 'STAGE3_OVERVIEW.md'
    write(json_path, overview_doc)
    md_text = format_stage3_overview_markdown(overview_doc)
    with tempfile.NamedTemporaryFile('w', dir=out_dir, delete=False, encoding='utf-8') as stream:
        stream.write(md_text)
        tmp_md = stream.name
    os.replace(tmp_md, md_path)
    return dict(
        json=artifact(json_path),
        md=artifact(md_path),
    )


def _rotmat_to_quat_wxyz(mat):
    """Convert a valid 3x3 proper rotation matrix to canonical unit quaternion (wxyz), or None if invalid."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        return None
    if not np.allclose(arr @ arr.T, np.eye(3, dtype=np.float64), atol=2e-2):
        return None
    if float(np.linalg.det(arr)) <= 0.0:
        return None
    tr = float(arr[0, 0] + arr[1, 1] + arr[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([
            0.25 * s,
            (arr[2, 1] - arr[1, 2]) / s,
            (arr[0, 2] - arr[2, 0]) / s,
            (arr[1, 0] - arr[0, 1]) / s,
        ], dtype=np.float64)
    elif arr[0, 0] > arr[1, 1] and arr[0, 0] > arr[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + arr[0, 0] - arr[1, 1] - arr[2, 2])) * 2.0
        q = np.array([
            (arr[2, 1] - arr[1, 2]) / s,
            0.25 * s,
            (arr[0, 1] + arr[1, 0]) / s,
            (arr[0, 2] + arr[2, 0]) / s,
        ], dtype=np.float64)
    elif arr[1, 1] > arr[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + arr[1, 1] - arr[0, 0] - arr[2, 2])) * 2.0
        q = np.array([
            (arr[0, 2] - arr[2, 0]) / s,
            (arr[0, 1] + arr[1, 0]) / s,
            0.25 * s,
            (arr[1, 2] + arr[2, 1]) / s,
        ], dtype=np.float64)
    else:
        s = math.sqrt(max(1e-12, 1.0 + arr[2, 2] - arr[0, 0] - arr[1, 1])) * 2.0
        q = np.array([
            (arr[1, 0] - arr[0, 1]) / s,
            (arr[0, 2] + arr[2, 0]) / s,
            (arr[1, 2] + arr[2, 1]) / s,
            0.25 * s,
        ], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def export_intent_prior_from_reference(
    reference_npz_path,
    output_dir,
    *,
    hands=None,
    source_video_sha256=None,
    compiled_model_sha256=None,
):
    """Derive optional read-only `INTENT_PRIOR.json` / `INTENT_PRIOR.npz` without leaking `q_staged`."""
    ref_path = Path(reference_npz_path).resolve()
    if not ref_path.is_file():
        return dict(available=False, reason='reference_npz_missing', json=None, npz=None)

    with np.load(ref_path, allow_pickle=False) as z:
        files = set(z.files)
        raw_ts = z['timestamps'] if 'timestamps' in files else (z['reference_time_s'] if 'reference_time_s' in files else None)
        if raw_ts is None:
            return dict(available=False, reason='timestamps_missing', json=None, npz=None)
        ts = np.asarray(raw_ts, dtype=np.float64).reshape(-1)
        if len(ts) == 0 or not np.isfinite(ts).all():
            return dict(available=False, reason='timestamps_invalid', json=None, npz=None)
        rel_ts = ts - ts[0]
        src_frame_key = 'source_frames' if 'source_frames' in files else ('source_frame' if 'source_frame' in files else None)
        src_frames = np.asarray(z[src_frame_key], dtype=np.int64).reshape(-1) if src_frame_key else None

        sides_key = 'synced_hand_sides' if 'synced_hand_sides' in files else ('synced_human_sides' if 'synced_human_sides' in files else None)
        inferred_hands = list(hands or ())
        if not inferred_hands and sides_key is not None:
            inferred_hands = [str(s) for s in z[sides_key].tolist()]
        if not inferred_hands:
            return dict(available=False, reason='hands_missing', json=None, npz=None)

        npz_payload = {'reference_time_s': rel_ts}
        if src_frames is not None and len(src_frames) == len(rel_ts):
            npz_payload['source_frame'] = src_frames

        # Prefer canonical bimanual_reference.py retarget.npz keys (`keypoints_synced`, `wrist_synced`,
        # `hand_valid`, `source_frames`, `synced_hand_sides`) with fallback to `synced_human_*`.
        kp_key = 'keypoints_synced' if 'keypoints_synced' in files else ('synced_human_keypoints' if 'synced_human_keypoints' in files else None)
        valid_key = 'hand_valid' if 'hand_valid' in files else ('synced_human_valid' if 'synced_human_valid' in files else None)
        wrist_key = 'wrist_synced' if 'wrist_synced' in files else ('synced_human_wrist' if 'synced_human_wrist' in files else None)

        unmeasured = []
        has_synced_kp = kp_key is not None and valid_key is not None
        has_synced_wrist = wrist_key is not None
        compute_basis = None
        compute_prox = None
        if has_synced_kp:
            try:
                from library.contact_retarget_28dof import _compute_anatomical_basis, _fingertip_proximal_dirs
                compute_basis = _compute_anatomical_basis
                compute_prox = _fingertip_proximal_dirs
            except Exception:
                compute_basis = None
                compute_prox = None

        kp_all = np.asarray(z[kp_key], dtype=np.float64) if has_synced_kp else None
        kp_valid_all = np.asarray(z[valid_key], dtype=bool) if has_synced_kp else None
        wrist_all = np.asarray(z[wrist_key], dtype=np.float64) if has_synced_wrist else None
        synced_sides = [str(s) for s in z[sides_key].tolist()] if sides_key is not None else inferred_hands

        any_hand_measured = False
        for side in inferred_hands:
            side_s = str(side)
            if has_synced_kp and side_s in synced_sides:
                hi = synced_sides.index(side_s)
                if kp_all.ndim == 4 and kp_all.shape[0] == len(rel_ts) and hi < kp_all.shape[1]:
                    h_kp = kp_all[:, hi]
                    finite_kp = np.isfinite(h_kp).all(axis=(1, 2))
                    h_val = (
                        kp_valid_all[:, hi].copy() & finite_kp
                        if (kp_valid_all.ndim == 2 and kp_valid_all.shape[0] == len(rel_ts) and hi < kp_valid_all.shape[1])
                        else finite_kp
                    )
                    if has_synced_wrist and wrist_all.ndim == 4 and wrist_all.shape[0] == len(rel_ts) and hi < wrist_all.shape[1]:
                        wrist_pos = wrist_all[:, hi, :3, 3].copy()
                        wrist_mats = wrist_all[:, hi, :3, :3]
                        h_val = h_val & np.isfinite(wrist_pos).all(axis=1)
                    else:
                        wrist_pos = h_kp[:, 0, :].copy()
                        wrist_mats = None
                        h_val = h_val & np.isfinite(wrist_pos).all(axis=1)

                    npz_payload[f'{side_s}_keypoints_world'] = h_kp
                    npz_payload[f'{side_s}_wrist_pos'] = wrist_pos

                    palm_quats = np.zeros((len(rel_ts), 4), dtype=np.float64)
                    palm_quats[:, 0] = 1.0
                    wrist_quats = np.zeros((len(rel_ts), 4), dtype=np.float64)
                    wrist_quats[:, 0] = 1.0

                    if compute_basis is not None and compute_prox is not None:
                        bases = np.repeat(np.eye(3, dtype=np.float64)[None], len(rel_ts), axis=0)
                        prox = np.zeros((len(rel_ts), 5, 3), dtype=np.float64)
                        basis_ok = np.zeros(len(rel_ts), dtype=bool)
                        for fi in range(len(rel_ts)):
                            if not bool(h_val[fi]):
                                continue
                            b = compute_basis(h_kp[fi], side_s)
                            if b is not None and np.isfinite(b).all():
                                q_b = _rotmat_to_quat_wxyz(b)
                                if q_b is not None:
                                    bases[fi] = b
                                    palm_quats[fi] = q_b
                                    basis_ok[fi] = True
                            p_dirs = compute_prox(h_kp[fi])
                            if p_dirs is not None and np.isfinite(p_dirs).all():
                                prox[fi] = p_dirs
                        h_val = h_val & basis_ok
                        npz_payload[f'{side_s}_palm_basis'] = bases
                        npz_payload[f'{side_s}_palm_wxyz'] = palm_quats
                        npz_payload[f'{side_s}_finger_proximal_dirs'] = prox

                    if wrist_mats is not None:
                        wrist_quat_ok = np.ones(len(rel_ts), dtype=bool)
                        for fi in range(len(rel_ts)):
                            if not bool(h_val[fi]):
                                continue
                            q_w = _rotmat_to_quat_wxyz(wrist_mats[fi])
                            if q_w is not None:
                                wrist_quats[fi] = q_w
                            else:
                                wrist_quat_ok[fi] = False
                        h_val = h_val & wrist_quat_ok
                        npz_payload[f'{side_s}_wrist_wxyz'] = wrist_quats
                    elif f'{side_s}_palm_wxyz' in npz_payload:
                        npz_payload[f'{side_s}_wrist_wxyz'] = palm_quats.copy()

                    npz_payload[f'{side_s}_hand_valid'] = h_val
                    if bool(np.any(h_val)):
                        any_hand_measured = True
                    else:
                        unmeasured.append(f'{side_s}:no_valid_synced_frames')
                    continue
            # Honest unmeasured fallback when synced human keypoints are absent (never copy q_command / staged).
            npz_payload[f'{side_s}_hand_valid'] = np.zeros(len(rel_ts), dtype=bool)
            unmeasured.append(f'{side_s}:synced_keypoints_missing')

        if not any_hand_measured:
            unmeasured.append('all_hands_unmeasured_in_reference_npz')

        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / 'INTENT_PRIOR.npz'
        json_path = out_dir / 'INTENT_PRIOR.json'
        with tempfile.NamedTemporaryFile(dir=out_dir, suffix='.npz', delete=False) as tf:
            tmp_npz = Path(tf.name)
        np.savez_compressed(tmp_npz, **npz_payload)
        os.replace(tmp_npz, npz_path)
        npz_rec = artifact(npz_path)

        meta_doc = dict(
            schema=INTENT_PRIOR_SCHEMA,
            source='INTENT_PRIOR',
            non_binding=True,
            hands=[str(h) for h in inferred_hands],
            arrays_path='INTENT_PRIOR.npz',
            arrays_sha256=npz_rec['sha256'],
            source_video_sha256=source_video_sha256,
            compiled_model_sha256=compiled_model_sha256,
            any_hand_measured=bool(any_hand_measured),
            unmeasured_channels=unmeasured,
        )
        write(json_path, meta_doc)
        json_rec = artifact(json_path)
        return dict(
            available=True,
            any_hand_measured=bool(any_hand_measured),
            unmeasured_channels=unmeasured,
            json=json_rec,
            npz=npz_rec,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    runner = sub.add_parser('ground')
    for name in ('frontend', 'deployment', 'hints', 'semantic', 'state', 'output', 'model-cache'):
        runner.add_argument('--' + name, type=Path, required=True)
    runner.add_argument('--skip-video-render', action='store_true',
                        help='Defer full-timeline MP4 preview video rendering until publish()')
    runner.add_argument('--stage3-mode', choices=list(VALID_STAGE3_MODES), default='privileged_rehearsal',
                        help='Stage 3 verification mode (default: privileged_rehearsal; opt-in: geometric_init_v1)')
    runner.add_argument('--retarget-mode', choices=['auto', 'contact_28dof', 'legacy_video'], default=None,
                        help='Pass 1 hand retargeting mode (default: auto; contact_28dof or legacy_video)')
    runner.add_argument('--physics-contact-profile', default=None,
                        help='Optional explicit physics_contact_profile (e.g. sharpa_se_pyrua_r49.v1)')
    runner.add_argument('--retarget-constraints-profile', default=None,
                        help='Optional explicit retarget_constraints_profile (e.g. demo2skill_finger_first_v1)')
    runner.add_argument('--allow-hand-draft-diagnostics', action='store_true',
                        help='In geometric_init_v1 global-draft mode, downgrade full-clip future hand kinematics/sweep failures to explicit diagnostics while keeping scene/reset/non-hand checks hard-gated')
    pause = sub.add_parser('pause')
    for name in ('frontend', 'deployment', 'hints', 'output'):
        pause.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'pause':
        args.output.mkdir(parents=True, exist_ok=True)
        write(args.output / 'RESULT.json', dict(status='awaiting_agent_authoring'))
        return 3
    logging.basicConfig(level=logging.INFO)
    cli_ground_kwargs = dict(
        render_videos=not args.skip_video_render,
        stage3_mode=args.stage3_mode,
        retarget_mode=args.retarget_mode,
    )
    if args.physics_contact_profile is not None:
        cli_ground_kwargs['physics_contact_profile'] = args.physics_contact_profile
    if args.retarget_constraints_profile is not None:
        cli_ground_kwargs['retarget_constraints_profile'] = args.retarget_constraints_profile
    if args.allow_hand_draft_diagnostics:
        cli_ground_kwargs['allow_hand_draft_diagnostics'] = True
    ground(args.frontend, args.deployment, args.hints, args.semantic, args.state, args.output, args.model_cache,
           **cli_ground_kwargs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
