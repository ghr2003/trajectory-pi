"""Source-pixel overlays and geometry measurements of one materialized state."""
from copy import copy, deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from frontend.components import artifact, checked, read
from pass1.geometry.appearance import load_obj
from pass1.geometry.mesh_io import thin_principal_axis
from semantic_grounding import axes_of, camera_points, owned_pixels, project
from .mesh_edits import components
from .native_scene import NativeScene, authored_kinematics


VIEWS = ('rgb_solid_overlay', 'ortho_front', 'ortho_side', 'ortho_top', 'entity_ortho_rulers', 'collision_parts_ortho')
MAX_RENDER_IMAGES_PER_CALL = 8
AGENT_NEAR_PAIR_DISTANCE_M = 0.025
OBJECT_NEAR_PAIR_DISTANCE_M = 0.05
AGENT_MAX_SWEEP_FAILURES = 15
AGENT_MAX_PAIR_EXTREMA = 25
AGENT_MAX_COLLISION_PARTS_DETAIL = 24
PASSIVE_SUPPORT_DROP_TOLERANCE_M = 0.006
PASSIVE_SUPPORT_TILT_TOLERANCE_RAD = 0.10
LANDING_EXTRA_SETTLE_S = 0.15
LANDING_STATIC_PENETRATION_WARN_MM = 5.0
LANDING_SETTLE_TILT_WARN_RAD = 0.15
LANDING_SETTLE_DRIFT_WARN_MM = 15.0
_COLLISION_PART_PALETTE = (
    (0.90, 0.22, 0.21, 1.0),
    (0.12, 0.53, 0.90, 1.0),
    (0.18, 0.72, 0.34, 1.0),
    (0.96, 0.72, 0.10, 1.0),
    (0.67, 0.28, 0.85, 1.0),
    (0.05, 0.75, 0.78, 1.0),
    (0.96, 0.48, 0.12, 1.0),
    (0.55, 0.78, 0.16, 1.0),
    (0.92, 0.28, 0.62, 1.0),
    (0.16, 0.62, 0.56, 1.0),
    (0.84, 0.56, 0.34, 1.0),
    (0.45, 0.52, 0.94, 1.0),
)


def round_floats(value, digits=4):
    """Recursively round floats to compact precision for LLM-facing RPC payloads."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return round(v, digits) if math.isfinite(v) else v
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(v, digits) for v in value]
    return value


def _compact_pair_row(row):
    keep = ('hand', 'region', 'entity', 'a', 'b', 'source_frame', 'reference_time_s',
            'min_signed_distance_m', 'geoms', 'object_local_m', 'end_clearance_m', 'status')
    return {k: row[k] for k in keep if k in row}


def _is_hand_actor(label, hand_names=None):
    text = str(label or '')
    if hand_names is not None:
        names = {str(h) for h in hand_names if h}
        for h in names:
            if text == h or text == f'hand_{h}' or text.startswith(f'{h}.'):
                return True
        return False
    return (text.startswith('hand_') or text.startswith('left.') or text.startswith('right.')
            or text in ('left', 'right'))


def _pair_involves_hand(pair, hand_names=None):
    if not isinstance(pair, dict):
        return False
    if pair.get('hand'):
        return True
    for key in ('a', 'b', 'entity'):
        val = pair.get(key)
        if val and _is_hand_actor(val, hand_names):
            return True
    for key in ('entities', 'actors'):
        if any(_is_hand_actor(item, hand_names) for item in pair.get(key, ())):
            return True
    return False


def object_only_penetration_sweep(sweep, *, max_failures=AGENT_MAX_SWEEP_FAILURES, hand_names=None):
    """Filter penetration_sweep to non-robot (object-object and object-static) contacts only."""
    if not isinstance(sweep, dict):
        return dict(passed=True, native_samples=0, max_penetration_m=0.0, max_excess_m=0.0,
                    total_failure_pairs=0, total_part_failures=0, failures=[])
    raw_pairs = [
        row for row in sweep.get('pairs', ())
        if not any(_is_hand_actor(e, hand_names) for e in row.get('entities', ()))
    ]
    raw_failures = [
        row for row in sweep.get('failures', ())
        if not any(_is_hand_actor(e, hand_names) for e in row.get('entities', ()))
    ]
    part_failures = sweep.get('part_failures')
    if isinstance(part_failures, list):
        obj_parts = [
            row for row in part_failures
            if not any(_is_hand_actor(a, hand_names) for a in row.get('actors', ()))
        ]
        compact_failures = [
            {k: row[k] for k in (
                'actors', 'affected_frames', 'worst_frame', 'reference_time_s',
                'signed_gap_m', 'limit_m', 'excess_m', 'escape_world_dir', 'geoms', 'whitebox_hint',
            ) if k in row}
            for row in sorted(obj_parts, key=lambda r: -float(r.get('excess_m', 0.)))[:max_failures]
        ]
        total_part_failures = len(obj_parts)
        max_excess = max((float(r.get('excess_m', 0.)) for r in obj_parts),
                         default=max((float(r.get('excess_m', 0.)) for r in raw_failures), default=0.0))
    else:
        compact_failures = sorted(raw_failures, key=lambda r: -float(r.get('excess_m', 0.)))[:max_failures]
        total_part_failures = len(raw_failures)
        max_excess = max((float(r.get('excess_m', 0.)) for r in raw_failures), default=0.0)
    max_pen = max((-float(r.get('signed_gap_m', 0.)) for r in (raw_pairs or raw_failures)), default=0.0)
    return dict(
        passed=bool(max_excess <= 0.0),
        native_samples=sweep.get('native_samples'),
        max_penetration_m=max_pen,
        max_excess_m=max_excess,
        total_failure_pairs=len(raw_failures),
        total_part_failures=total_part_failures,
        failures=compact_failures,
    )


def summarize_geometry_for_agent(measurement, frames, *, source_frames=None, clock=None,
                                 stage_scope=None, hand_names=None):
    """Build a compact stage summary while keeping the measured data on disk."""
    frames_set = set(map(int, frames))
    src_frames = list(map(int, source_frames)) if source_frames is not None else None
    src_clock = np.asarray(clock, dtype=float) if clock is not None else None

    def time_to_frame(t_s):
        if src_frames is None or src_clock is None or not len(src_clock):
            return None
        return int(src_frames[int(np.argmin(np.abs(src_clock - float(t_s))))])

    # 1. Meshes: keep bounds, connected component details, spikes, and compact silhouette stats.
    meshes_summary = {}
    for name, info in measurement.get('meshes', {}).items():
        sil = info.get('silhouette', ())
        errs = [float(np.linalg.norm(r['span_difference_px'])) for r in sil if r.get('span_difference_px') is not None]
        sil_summary = None
        if errs:
            worst_i = int(np.argmax(errs))
            sil_summary = dict(
                observed_frames=len(errs),
                median_span_error_px=float(np.median(errs)),
                peak_span_error_px=float(errs[worst_i]),
                worst_frame=int(sil[worst_i]['source_frame']),
            )
        mesh_entry = dict(
            local_bounds_m=info.get('local_bounds_m'),
            local_extents_m=info.get('local_extents_m'),
            connected_components=info.get('connected_components'),
            components_detail=info.get('components_detail'),
            collision_parts=info.get('collision_parts'),
            reprojection_spike_frames=info.get('reprojection_spike_frames', []),
            silhouette_summary=sil_summary,
        )
        for sup_key in (
            'support_entity',
            'thin_axis_support_angle_deg',
            'visual_min_signed_clearance_m',
            'collision_min_signed_clearance_m',
        ):
            if sup_key in info:
                mesh_entry[sup_key] = info[sup_key]
        meshes_summary[name] = mesh_entry

    resolved_support_entity = measurement.get('support_entity')
    if resolved_support_entity is None:
        for info in measurement.get('meshes', {}).values():
            if isinstance(info, dict) and info.get('support_entity'):
                resolved_support_entity = info['support_entity']
                break

    if stage_scope == 'mesh':
        physical_params = {}
        for name, info in measurement.get('meshes', {}).items():
            if info.get('physical_parameters') is not None:
                meshes_summary[name]['physical_parameters'] = info['physical_parameters']
                physical_params[name] = info['physical_parameters']
            raw_parts = info.get('collision_parts_detail')
            if isinstance(raw_parts, list) and raw_parts:
                if len(raw_parts) > AGENT_MAX_COLLISION_PARTS_DETAIL:
                    top_parts = sorted(
                        raw_parts,
                        key=lambda row: (-float(row.get('volume_fraction', 0.0)), str(row.get('part', ''))),
                    )[:AGENT_MAX_COLLISION_PARTS_DETAIL]
                    top_parts.sort(key=lambda row: str(row.get('part', '')))
                    meshes_summary[name]['collision_parts_detail'] = top_parts
                    meshes_summary[name]['collision_parts_detail_truncated'] = len(raw_parts) - len(top_parts)
                else:
                    meshes_summary[name]['collision_parts_detail'] = sorted(
                        raw_parts, key=lambda row: str(row.get('part', ''))
                    )
        out_mesh = dict(
            stage_scope='mesh',
            source_samples=measurement.get('source_samples'),
            meshes=meshes_summary,
            object_settling_preview=measurement.get('object_settling_preview'),
        )
        obj_settling_prev_mesh = measurement.get('object_settling_preview')
        rest_sup_diag_mesh = measurement.get('resting_support_diagnostics')
        if rest_sup_diag_mesh is None and isinstance(obj_settling_prev_mesh, dict):
            rest_sup_diag_mesh = obj_settling_prev_mesh.get('resting_support_diagnostics')
        if rest_sup_diag_mesh is not None:
            out_mesh['resting_support_diagnostics'] = rest_sup_diag_mesh
        if resolved_support_entity is not None:
            out_mesh['support_entity'] = resolved_support_entity
        if physical_params:
            out_mesh['physical_parameters'] = physical_params
        return round_floats(out_mesh, digits=4)

    if stage_scope == 'object_semantic':
        obj_sweep = object_only_penetration_sweep(measurement.get('penetration_sweep', {}), hand_names=hand_names)
        obj_rows = []
        for row in measurement.get('rows', ()):
            if row.get('source_frame') not in frames_set:
                continue
            near_pairs = [
                _compact_pair_row(p) for p in row.get('pairs', ())
                if not _pair_involves_hand(p, hand_names)
                and p.get('min_signed_distance_m') is not None
                and float(p['min_signed_distance_m']) <= OBJECT_NEAR_PAIR_DISTANCE_M
            ]
            near_pairs.sort(key=lambda p: float(p['min_signed_distance_m']))
            obj_rows.append(dict(
                source_frame=row['source_frame'],
                reference_time_s=row.get('reference_time_s'),
                near_pairs=near_pairs,
            ))
        obj_extrema = [
            _compact_pair_row(p) for p in measurement.get('pair_extrema', ())
            if not _pair_involves_hand(p, hand_names)
            and p.get('min_signed_distance_m') is not None
            and float(p['min_signed_distance_m']) <= OBJECT_NEAR_PAIR_DISTANCE_M
        ]
        obj_extrema.sort(key=lambda p: float(p['min_signed_distance_m']))
        obj_extrema = obj_extrema[:AGENT_MAX_PAIR_EXTREMA]
        out_obj = dict(
            stage_scope='object_semantic',
            source_samples=measurement.get('source_samples'),
            meshes=meshes_summary,
            object_settling_preview=measurement.get('object_settling_preview'),
            passive_support_settling=measurement.get('passive_support_settling'),
            penetration_sweep=obj_sweep,
            stationary_phase_drift=measurement.get('stationary_phase_drift'),
            grasped_object_kinematics=measurement.get('grasped_object_kinematics'),
            phase_transition_continuity=measurement.get('phase_transition_continuity'),
            video_deviation=dict(objects=(measurement.get('video_deviation') or {}).get('objects', {})),
            near_field_interactions=measurement.get('near_field_interactions'),
            rows=obj_rows,
            pair_extrema=obj_extrema,
        )
        if resolved_support_entity is not None:
            out_obj['support_entity'] = resolved_support_entity
        obj_settling_prev = measurement.get('object_settling_preview')
        rest_sup_diag = measurement.get('resting_support_diagnostics')
        if rest_sup_diag is None and isinstance(obj_settling_prev, dict):
            rest_sup_diag = obj_settling_prev.get('resting_support_diagnostics')
        if rest_sup_diag is not None:
            out_obj['resting_support_diagnostics'] = rest_sup_diag
        return round_floats(out_obj, digits=4)

    # 2. Penetration sweep: prefer body-tree part_failures (with whitebox_hint) aggregated across the full timeline.
    is_hand_stage = (stage_scope == 'hand_rehearsal')
    max_sweep = 10 if is_hand_stage else AGENT_MAX_SWEEP_FAILURES
    max_extrema = 12 if is_hand_stage else AGENT_MAX_PAIR_EXTREMA
    max_row_pairs = 6 if is_hand_stage else None

    sweep = measurement.get('penetration_sweep', {})
    raw_failures = sweep.get('failures', [])
    part_failures = sweep.get('part_failures')
    if isinstance(part_failures, list):
        compact_failures = [
            {k: row[k] for k in (
                'actors', 'affected_frames', 'worst_frame', 'reference_time_s',
                'signed_gap_m', 'limit_m', 'excess_m', 'escape_world_dir', 'geoms', 'whitebox_hint',
            ) if k in row}
            for row in sorted(part_failures, key=lambda r: -float(r.get('excess_m', 0.)))[:max_sweep]
        ]
        total_part_failures = len(part_failures)
    else:
        dedup = {}
        for row in raw_failures:
            ents = tuple(sorted(row.get('entities', ())))
            geoms = tuple(sorted(str(g) for g in row.get('geoms', ())))
            key = (ents, geoms)
            if key not in dedup or row.get('excess_m', 0.) > dedup[key].get('excess_m', 0.):
                dedup[key] = row
        top_failures = sorted(dedup.values(), key=lambda r: -float(r.get('excess_m', 0.)))[:max_sweep]
        compact_failures = []
        for row in top_failures:
            item = dict(
                entities=row.get('entities'),
                geoms=row.get('geoms'),
                signed_gap_m=row.get('signed_gap_m'),
                limit_m=row.get('limit_m'),
                excess_m=row.get('excess_m'),
                reference_time_s=row.get('reference_time_s'),
            )
            fid = row.get('source_frame')
            if fid is None and row.get('reference_time_s') is not None:
                fid = time_to_frame(row['reference_time_s'])
            if fid is not None:
                item['source_frame'] = int(fid)
            compact_failures.append(item)
        total_part_failures = len(dedup)
    sweep_summary = dict(
        passed=bool(sweep.get('passed')),
        native_samples=sweep.get('native_samples'),
        max_penetration_m=sweep.get('max_penetration_m'),
        max_excess_m=sweep.get('max_excess_m'),
        total_failure_pairs=len(raw_failures),
        total_part_failures=total_part_failures,
        failures=compact_failures,
    )

    # 3. Rows: requested frames only, pairs with signed distance <= 25 mm only.
    compact_rows = []
    for row in measurement.get('rows', ()):
        if row.get('source_frame') not in frames_set:
            continue
        near_pairs = [
            _compact_pair_row(p) for p in row.get('pairs', ())
            if p.get('min_signed_distance_m') is not None and float(p['min_signed_distance_m']) <= AGENT_NEAR_PAIR_DISTANCE_M
        ]
        near_pairs.sort(key=lambda p: float(p['min_signed_distance_m']))
        if max_row_pairs is not None:
            near_pairs = near_pairs[:max_row_pairs]
        compact_rows.append(dict(
            source_frame=row['source_frame'],
            reference_time_s=row.get('reference_time_s'),
            near_pairs=near_pairs,
        ))

    # 4. Pair extrema: only near/penetrating pairs <= 25 mm, sorted worst-first.
    near_extrema = [
        _compact_pair_row(p) for p in measurement.get('pair_extrema', ())
        if p.get('min_signed_distance_m') is not None and float(p['min_signed_distance_m']) <= AGENT_NEAR_PAIR_DISTANCE_M
    ]
    near_extrema.sort(key=lambda p: float(p['min_signed_distance_m']))
    near_extrema = near_extrema[:max_extrema]

    # 5. Initial calibration: concise status & key diagnostics (including decoupled object_settling_preview on failure).
    cal = measurement.get('initial_calibration', {})
    if isinstance(cal, dict):
        cal_keep = ('passed', 'error', 'reason', 'geoms', 'signed_gap_m', 'limit_m',
                    'final_max_penetration_m', 'entity_corrections', 'support', 'sustained_rest_duration_s',
                    'object_settling_preview')
        cal_summary = {k: cal[k] for k in cal_keep if k in cal}
        if ('object_settling_preview' not in cal_summary
                and cal.get('passed') is False
                and measurement.get('object_settling_preview') is not None):
            cal_summary['object_settling_preview'] = measurement['object_settling_preview']
    else:
        cal_summary = cal

    if is_hand_stage:
        meshes_out = {
            name: dict(local_bounds_m=info.get('local_bounds_m'), local_extents_m=info.get('local_extents_m'))
            for name, info in meshes_summary.items()
        }
    else:
        meshes_out = meshes_summary

    out_default = dict(
        source_samples=measurement.get('source_samples'),
        initial_calibration=cal_summary,
        penetration_sweep=sweep_summary,
        video_deviation=measurement.get('video_deviation'),
        meshes=meshes_out,
        pair_extrema=near_extrema,
        rows=compact_rows,
        unmeasured_pair_count=len(measurement.get('unmeasured_pairs', ())),
    )
    if resolved_support_entity is not None:
        out_default['support_entity'] = resolved_support_entity
    return round_floats(out_default, digits=4)


def profile(vertices, faces):
    from scipy.spatial import cKDTree

    axes = axes_of(vertices)
    center = vertices.mean(axis=0)
    local = (vertices - center) @ axes
    sections = {}
    for axis in range(3):
        coordinate = local[:, axis]
        levels = np.linspace(coordinate.min(), coordinate.max(), 9)
        rows = []
        for begin, end in zip(levels[:-1], levels[1:], strict=True):
            section = local[(coordinate >= begin) & (coordinate <= end)]
            rows.append(dict(axis_range_m=[float(begin), float(end)], sample_count=len(section),
                             extents_m=np.ptp(section, axis=0).tolist() if len(section) else None))
        sections[str(axis)] = rows

    count, face_labels, unique, vertex_labels = components(vertices, faces)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    volumes = np.abs(np.bincount(face_labels, weights=np.einsum('ij,ij->i', a, np.cross(b, c)) / 6., minlength=count))
    face_counts = np.bincount(face_labels, minlength=count)
    total_vol = float(volumes.sum())
    main = int(np.lexsort((face_counts, volumes))[-1])
    nearest = np.full(count, np.inf)
    tree = cKDTree(unique[vertex_labels == main])
    np.minimum.at(nearest, vertex_labels, tree.query(unique)[0])
    order = sorted(range(count), key=lambda idx: (-float(volumes[idx]), -int(face_counts[idx])))
    details = []
    for idx in order:
        pts = unique[vertex_labels == idx]
        details.append(dict(
            component_index=int(idx),
            is_main=bool(idx == main),
            face_count=int(face_counts[idx]),
            volume_fraction=float(volumes[idx] / total_vol) if total_vol > 0. else float(face_counts[idx] / len(faces)),
            bbox_m=[pts.min(axis=0).tolist(), pts.max(axis=0).tolist()],
            min_distance_to_main_m=0. if idx == main else float(nearest[idx]),
        ))

    return dict(local_bounds_m=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
                local_extents_m=np.ptp(vertices, axis=0).tolist(), principal_axes_local=axes.tolist(),
                principal_sections=sections, connected_components=int(count), components_detail=details)


def _entity_collision_parts_info(model, entity, mapping, dynamics, collisions):
    """Collect body-local physical parameters and per-part collision metadata for one free entity."""
    import mujoco

    ent_map = (mapping or {}).get(entity) or {}
    ent_dyn = (dynamics or {}).get(entity) or {}
    ent_col = (collisions or {}).get(entity) or {}
    col_geom_names = list(ent_map.get('collision_geoms') or ())
    col_part_refs = list(ent_col.get('parts') or ())

    dyn_vols = ent_dyn.get('part_volume_m3') if isinstance(ent_dyn.get('part_volume_m3'), list) else None
    dyn_masses = ent_dyn.get('part_mass_kg') if isinstance(ent_dyn.get('part_mass_kg'), list) else None
    dyn_names = ent_dyn.get('part_names') if isinstance(ent_dyn.get('part_names'), list) else None
    dyn_centroids = (
        ent_dyn.get('part_centroids_local_m')
        if isinstance(ent_dyn.get('part_centroids_local_m'), list)
        else None
    )

    if dyn_vols:
        n_parts = len(dyn_vols)
    elif col_part_refs:
        n_parts = len(col_part_refs)
    else:
        n_parts = len(col_geom_names)

    body_id = None
    if model is not None and ent_map.get('body_name'):
        try:
            body_id = int(model.body(ent_map['body_name']).id)
        except KeyError:
            body_id = None

    part_rows = []
    volumes = []
    masses = []
    for i in range(n_parts):
        if dyn_names and i < len(dyn_names):
            part_name = str(dyn_names[i])
        elif i < len(col_part_refs) and isinstance(col_part_refs[i], dict) and col_part_refs[i].get('path'):
            part_name = Path(col_part_refs[i]['path']).stem
        else:
            part_name = f'part_{i:03d}'

        geom_name = col_geom_names[i] if i < len(col_geom_names) else None
        geom_id = None
        if model is not None and geom_name:
            try:
                geom_id = int(model.geom(geom_name).id)
            except KeyError:
                geom_id = None

        verts_local = None
        if geom_id is not None and int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[geom_id])
            if mesh_id >= 0 and int(model.mesh_vertnum[mesh_id]) > 0:
                start = int(model.mesh_vertadr[mesh_id])
                count = int(model.mesh_vertnum[mesh_id])
                raw_v = np.asarray(model.mesh_vert[start:start + count], dtype=float)
                grot = np.empty(9, dtype=float)
                mujoco.mju_quat2Mat(grot, np.asarray(model.geom_quat[geom_id], dtype=float))
                verts_local = raw_v @ grot.reshape(3, 3).T + np.asarray(model.geom_pos[geom_id], dtype=float)

        part_path = None
        if i < len(col_part_refs) and isinstance(col_part_refs[i], dict) and col_part_refs[i].get('path'):
            cand = Path(col_part_refs[i]['path'])
            if cand.is_file():
                part_path = cand

        if verts_local is None and part_path is not None:
            try:
                from scene_adapter.adapter import obj_vertices
                verts_local = obj_vertices(part_path)
            except Exception:
                verts_local = None

        if verts_local is not None and len(verts_local):
            lo = verts_local.min(axis=0)
            hi = verts_local.max(axis=0)
            bounds_m = [[float(lo[d]), float(hi[d])] for d in range(3)]
        elif geom_id is not None:
            gp = np.asarray(model.geom_pos[geom_id], dtype=float)
            rb = float(model.geom_rbound[geom_id])
            bounds_m = [[float(gp[d] - rb), float(gp[d] + rb)] for d in range(3)]
        else:
            bounds_m = None

        moment_cache = None
        if dyn_centroids and i < len(dyn_centroids):
            centroid = [float(c) for c in dyn_centroids[i]]
        else:
            if part_path is not None:
                try:
                    from scene_adapter.authored_geometry import convex_volume_moments
                    moment_cache = convex_volume_moments(part_path)
                except Exception:
                    moment_cache = None
            if moment_cache is not None:
                centroid = [float(c) for c in moment_cache[1]]
            elif verts_local is not None and len(verts_local):
                centroid = [float(c) for c in verts_local.mean(axis=0)]
            elif bounds_m is not None:
                centroid = [0.5 * (lo + hi) for lo, hi in bounds_m]
            else:
                centroid = [0.0, 0.0, 0.0]

        if dyn_vols and i < len(dyn_vols):
            vol = float(dyn_vols[i])
        else:
            if moment_cache is None and part_path is not None:
                try:
                    from scene_adapter.authored_geometry import convex_volume_moments
                    moment_cache = convex_volume_moments(part_path)
                except Exception:
                    moment_cache = None
            if moment_cache is not None:
                vol = float(moment_cache[0])
            elif bounds_m is not None:
                vol = float(max(bounds_m[0][1] - bounds_m[0][0], 0.0)
                            * max(bounds_m[1][1] - bounds_m[1][0], 0.0)
                            * max(bounds_m[2][1] - bounds_m[2][0], 0.0))
            else:
                vol = 0.0
        volumes.append(vol)
        masses.append(float(dyn_masses[i]) if (dyn_masses and i < len(dyn_masses)) else None)
        part_rows.append(dict(
            part=part_name,
            part_index=i,
            geom_name=geom_name,
            centroid_local_m=centroid,
            bounds_m=bounds_m,
            volume_m3=vol,
        ))

    total_vol = float(sum(v for v in volumes if v > 0.0))
    if total_vol <= 0.0 and 'collision_volume_m3' in ent_dyn:
        total_vol = float(ent_dyn['collision_volume_m3'])
    has_all_masses = bool(masses) and all(m is not None for m in masses)
    total_part_mass = float(sum(masses)) if has_all_masses else 0.0

    detailed = []
    for i, row in enumerate(part_rows):
        vol_frac = (volumes[i] / total_vol) if total_vol > 0.0 else (1.0 / max(n_parts, 1))
        mass_frac = (
            (masses[i] / total_part_mass)
            if (has_all_masses and total_part_mass > 0.0)
            else vol_frac
        )
        detailed.append(dict(
            part=row['part'],
            part_index=row['part_index'],
            geom_name=row['geom_name'],
            volume_fraction=float(vol_frac),
            mass_fraction=float(mass_frac),
            centroid_local_m=row['centroid_local_m'],
            bounds_m=row['bounds_m'],
        ))

    mass_kg = (
        float(model.body_mass[body_id])
        if body_id is not None
        else (float(ent_dyn['mass_kg']) if 'mass_kg' in ent_dyn else None)
    )
    com_local = (
        model.body_ipos[body_id].tolist()
        if body_id is not None
        else (list(ent_dyn['center']) if 'center' in ent_dyn else None)
    )
    coll_vol = (
        float(ent_dyn['collision_volume_m3'])
        if 'collision_volume_m3' in ent_dyn
        else (total_vol if total_vol > 0.0 else None)
    )
    physical_parameters = dict(
        mass_kg=mass_kg,
        center_of_mass_m=com_local,
        collision_volume_m3=coll_vol,
        part_count=int(n_parts),
    )
    return physical_parameters, detailed


def _project_orthographic_points(world_pts, focus_pts, direction, framing, panel_size):
    """Project world 3D points into pixel (u, v, depth) matching review_views.set_orthographic."""
    forward = np.asarray(direction, dtype=float)
    forward /= np.linalg.norm(forward)
    upward = [0., 1., 0.] if abs(forward[2]) > .95 else [0., 0., 1.]
    right = np.cross(forward, upward)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    center = (focus_pts.min(0) + focus_pts.max(0)) / 2.0
    relative = focus_pts - center
    width, height = panel_size
    half = max(.02, np.max(np.abs(relative @ up)), np.max(np.abs(relative @ right)) * height / width) * framing
    half_x = half * (width / height)
    pts = np.asarray(world_pts, dtype=float).reshape(-1, 3)
    dt = pts - center
    u = (0.5 + (dt @ right) / (2.0 * half_x)) * width - 0.5
    v = (0.5 - (dt @ up) / (2.0 * half)) * height - 0.5
    depth = dt @ forward
    return np.column_stack((u, v, depth))


def _render_collision_parts_ortho_tile(renderer, model, name, pose, vertices, phys, parts_detail, grid_panel):
    """Render one entity's 3-axis collision-part orthographic sheet with part labels, CoM crosshair, and legend."""
    from PIL import Image, ImageDraw
    from .review_views import orthographic_panel

    width, height = grid_panel
    points = vertices @ pose[:3, :3].T + pose[:3, 3]
    header_h = 44
    max_legend_items = 24
    if len(parts_detail) > max_legend_items:
        legend_items = sorted(
            sorted(parts_detail, key=lambda r: (-float(r['volume_fraction']), r['part_index']))[:max_legend_items],
            key=lambda r: r['part_index'],
        )
        truncated_count = len(parts_detail) - len(legend_items)
    else:
        legend_items = sorted(parts_detail, key=lambda r: r['part_index'])
        truncated_count = 0

    legend_cols = 6
    legend_rows = max(1, math.ceil((len(legend_items) + (1 if truncated_count else 0)) / legend_cols))
    legend_row_h = 22
    legend_h = legend_rows * legend_row_h + 16
    tile = Image.new('RGB', (width * 3, header_h + height + legend_h), '#1b2026')
    draw = ImageDraw.Draw(tile)

    mass_val = phys.get('mass_kg')
    com_local = phys.get('center_of_mass_m')
    mass_str = f'{float(mass_val):.3f} kg' if mass_val is not None else 'n/a'
    com_str = (
        f'[{com_local[0]:+.3f}, {com_local[1]:+.3f}, {com_local[2]:+.3f}] m'
        if isinstance(com_local, (list, tuple)) and len(com_local) == 3
        else 'n/a'
    )

    centroids_world = (
        np.asarray([pose[:3, :3] @ np.asarray(r['centroid_local_m'], dtype=float) + pose[:3, 3] for r in parts_detail], dtype=float)
        if parts_detail
        else np.empty((0, 3), dtype=float)
    )
    com_world = (
        (pose[:3, :3] @ np.asarray(com_local, dtype=float) + pose[:3, 3])[None, :]
        if isinstance(com_local, (list, tuple)) and len(com_local) == 3
        else None
    )

    for axis_idx, axis in enumerate(np.eye(3)):
        direction = pose[:3, :3] @ axis
        panel_img = orthographic_panel(renderer, points, direction, 1.14, grid_panel)
        pdraw = ImageDraw.Draw(panel_img)

        # Draw collision part centroid indices prioritized by volume so crowded small hulls do not overlap.
        if len(centroids_world):
            proj = _project_orthographic_points(centroids_world, points, direction, 1.14, grid_panel)
            order = sorted(range(len(parts_detail)), key=lambda idx: (-float(parts_detail[idx]['volume_fraction']), idx))
            placed = []
            many_parts = len(parts_detail) > 12
            min_sep = 16.0 if many_parts else 13.0
            for idx in order:
                row = parts_detail[idx]
                u, v = float(proj[idx, 0]), float(proj[idx, 1])
                if not (0.0 <= u < width and 0.0 <= v < height):
                    continue
                if any(math.hypot(u - pu, v - pv) < min_sep for pu, pv in placed):
                    if many_parts:
                        continue
                    shifted = None
                    for du, dv in ((0.0, -14.0), (14.0, 0.0), (0.0, 14.0), (-14.0, 0.0)):
                        nu = float(np.clip(u + du, 10.0, width - 14.0))
                        nv = float(np.clip(v + dv, 10.0, height - 14.0))
                        if not any(math.hypot(nu - pu, nv - pv) < min_sep for pu, pv in placed):
                            shifted = (nu, nv)
                            break
                    if shifted is None:
                        continue
                    u, v = shifted
                placed.append((u, v))
                pidx = int(row['part_index'])
                rgba = _COLLISION_PART_PALETTE[pidx % len(_COLLISION_PART_PALETTE)]
                swatch = tuple(int(round(c * 255)) for c in rgba[:3])
                label = str(pidx)
                r_box = 8 if len(label) == 1 else 11
                pdraw.rounded_rectangle(
                    (u - r_box, v - 7, u + r_box, v + 7),
                    radius=3, fill=(16, 20, 24), outline=swatch, width=2,
                )
                pdraw.text((u - (3 if len(label) == 1 else 6), v - 5), label, fill='white')

        # Draw crisp total CoM crosshair marker.
        if com_world is not None:
            com_uv = _project_orthographic_points(com_world, points, direction, 1.14, grid_panel)[0]
            cu = float(np.clip(com_uv[0], 12.0, width - 12.0))
            cv = float(np.clip(com_uv[1], 12.0, height - 12.0))
            pdraw.ellipse((cu - 7, cv - 7, cu + 7, cv + 7), outline='black', width=3)
            pdraw.ellipse((cu - 6, cv - 6, cu + 6, cv + 6), outline='#ffe047', width=2)
            pdraw.line((cu - 11, cv, cu + 11, cv), fill='black', width=3)
            pdraw.line((cu, cv - 11, cu, cv + 11), fill='black', width=3)
            pdraw.line((cu - 10, cv, cu + 10, cv), fill='#ffe047', width=2)
            pdraw.line((cu, cv - 10, cu, cv + 10), fill='#ffe047', width=2)
            pdraw.text((min(cu + 9, width - 34), max(cv - 12, 4)), 'CoM',
                       fill='#ffe047', stroke_width=2, stroke_fill='black')

        tile.paste(panel_img, (axis_idx * width, header_h))
        draw.text(
            (axis_idx * width + 8, 8),
            f'{name} collision parts (local {"XYZ"[axis_idx]}) | mass={mass_str} | CoM={com_str}',
            fill='white',
        )

    # Compact legend strip at bottom showing part index -> volume % and current mass %.
    legend_y0 = header_h + height
    draw.rectangle((0, legend_y0, width * 3, legend_y0 + legend_h), fill='#15191e')
    col_w = (width * 3 - 16) // legend_cols
    for slot, row in enumerate(legend_items):
        col = slot % legend_cols
        r_idx = slot // legend_cols
        x0 = 8 + col * col_w
        y0 = legend_y0 + 8 + r_idx * legend_row_h
        pidx = int(row['part_index'])
        rgba = _COLLISION_PART_PALETTE[pidx % len(_COLLISION_PART_PALETTE)]
        swatch = tuple(int(round(c * 255)) for c in rgba[:3])
        draw.rectangle((x0, y0 + 2, x0 + 12, y0 + 14), fill=swatch, outline='white', width=1)
        vol_pct = 100.0 * float(row['volume_fraction'])
        mass_pct = 100.0 * float(row['mass_fraction'])
        draw.text((x0 + 17, y0 + 2), f'{pidx} ({row["part"]}): V{vol_pct:.1f}% M{mass_pct:.1f}%', fill='#e6edf3')
    if truncated_count:
        slot = len(legend_items)
        x0 = 8 + (slot % legend_cols) * col_w
        y0 = legend_y0 + 8 + (slot // legend_cols) * legend_row_h
        draw.text((x0, y0 + 2), f'+{truncated_count} smaller parts', fill='#9aa5b1')
    return tile


def _resolve_support_entity(inputs, products, document):
    """Identify the actual registered support-plane entity name when present."""
    entities = document.get('entities') or {}
    def _match(candidate):
        if not isinstance(candidate, str) or not candidate.strip():
            return None
        if candidate in entities:
            return candidate
        for ename, spec in entities.items():
            if isinstance(spec, dict) and spec.get('asset_id') == candidate:
                return ename
        return candidate

    if inputs is not None and document.get('hints'):
        try:
            hints_doc = read(inputs.artifact(document['hints']))
            reg_id = ((hints_doc.get('registration') or {}).get('support_plane') or {}).get('entity_id')
            matched = _match(reg_id)
            if matched is not None:
                return matched
        except Exception:
            pass

    plane_fit_id = ((products.get('prepared') or {}).get('plane_fit') or {}).get('entity_id')
    matched = _match(plane_fit_id)
    if matched is not None:
        return matched

    for ename, spec in entities.items():
        if isinstance(spec, dict) and spec.get('collision_representation') == 'support_plane':
            return ename

    if products.get('support_plane_world') is not None:
        surfaces = [
            ename for ename, spec in entities.items()
            if isinstance(spec, dict) and spec.get('kind') == 'static' and spec.get('role') == 'work_surface'
        ]
        if len(surfaces) == 1:
            return surfaces[0]
    return None


def _pose_model_at_opening_frame(model, document, products, mapping):
    """Build an MjData posed at opening frame 0 for exact world collision-geom queries."""
    if model is None:
        return None
    import mujoco
    from library.model import set_free

    data = mujoco.MjData(model)
    fit = products.get('fit') or {}
    raw_ids = fit.get('object_ids')
    fit_ids = [] if raw_ids is None else list(map(str, raw_ids))
    tracks = fit.get('T_world_object')
    for ename, spec in (document.get('entities') or {}).items():
        ent_map = (mapping or {}).get(ename) or {}
        if ent_map.get('kind') != 'free' or not ent_map.get('body_name'):
            continue
        asset_id = spec.get('asset_id')
        if asset_id not in fit_ids or tracks is None:
            continue
        try:
            body_id = int(model.body(ent_map['body_name']).id)
        except KeyError:
            continue
        jnt_num = int(model.body_jntnum[body_id])
        if jnt_num <= 0:
            continue
        jid = int(model.body_jntadr[body_id])
        if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        pose0 = np.asarray(tracks[fit_ids.index(asset_id), 0], dtype=float)
        set_free(model, data, jid, pose0, native=True)
    mujoco.mj_forward(model, data)
    return data


def _geom_min_signed_clearance_to_plane(model, data, geom_names, normal, offset):
    """Exact minimum signed clearance (meters) from compiled MuJoCo collision geoms to support plane."""
    if model is None or data is None or not geom_names:
        return None
    import mujoco

    best = None
    for gname in geom_names:
        try:
            gid = int(model.geom(gname).id)
        except KeyError:
            continue
        gtype = int(model.geom_type[gid])
        gpos = np.asarray(data.geom_xpos[gid], dtype=float)
        gmat = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
        center_h = float(gpos @ normal + offset)
        h = None
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[gid])
            if mesh_id >= 0 and int(model.mesh_vertnum[mesh_id]) > 0:
                start = int(model.mesh_vertadr[mesh_id])
                count = int(model.mesh_vertnum[mesh_id])
                raw_v = np.asarray(model.mesh_vert[start:start + count], dtype=float)
                world_v = raw_v @ gmat.T + gpos
                h = float(np.min(world_v @ normal + offset))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            sx, sy, sz = np.asarray(model.geom_size[gid], dtype=float)
            h = center_h - float(
                sx * abs(float(gmat[:, 0] @ normal))
                + sy * abs(float(gmat[:, 1] @ normal))
                + sz * abs(float(gmat[:, 2] @ normal))
            )
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            h = center_h - float(model.geom_size[gid, 0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r, hl = float(model.geom_size[gid, 0]), float(model.geom_size[gid, 1])
            h = center_h - hl * abs(float(gmat[:, 2] @ normal)) - r
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r, hl = float(model.geom_size[gid, 0]), float(model.geom_size[gid, 1])
            cz = abs(float(gmat[:, 2] @ normal))
            h = center_h - hl * cz - r * math.sqrt(max(0.0, 1.0 - cz * cz))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            s = np.asarray(model.geom_size[gid], dtype=float)
            h = center_h - float(np.linalg.norm(s * (gmat.T @ normal)))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            h = center_h
        if h is not None and math.isfinite(h):
            best = h if best is None else min(best, h)
    return best


def _entity_support_metrics(vertices, faces, pose_world, model, data, col_geom_names,
                            support_plane_world, support_entity):
    """Compute entity thin-axis angle and visual/collision signed clearances to support plane."""
    result = dict(
        support_entity=support_entity,
        thin_axis_support_angle_deg=None,
        visual_min_signed_clearance_m=None,
        collision_min_signed_clearance_m=None,
    )
    if support_plane_world is None:
        return result
    plane = np.asarray(support_plane_world, dtype=float).reshape(4)
    n_norm = float(np.linalg.norm(plane[:3]))
    if n_norm <= 1e-12 or not np.isfinite(plane).all():
        return result
    normal = plane[:3] / n_norm
    offset = float(plane[3]) / n_norm
    pose = np.asarray(pose_world, dtype=float).reshape(4, 4)

    v = np.asarray(vertices, dtype=float)
    if v.ndim == 2 and v.shape[1] == 3 and len(v) >= 3:
        thin_local = thin_principal_axis(v, faces)
        thin_world = pose[:3, :3] @ thin_local
        tw_norm = float(np.linalg.norm(thin_world))
        if tw_norm > 1e-12:
            thin_world = thin_world / tw_norm
            result['thin_axis_support_angle_deg'] = float(
                np.degrees(np.arccos(np.clip(abs(float(thin_world @ normal)), 0.0, 1.0)))
            )
        world_vis = v @ pose[:3, :3].T + pose[:3, 3]
        result['visual_min_signed_clearance_m'] = float(np.min(world_vis @ normal + offset))

    result['collision_min_signed_clearance_m'] = _geom_min_signed_clearance_to_plane(
        model, data, col_geom_names, normal, offset
    )
    return result


def geometry_probe(assembly, *, base_state_cache=None):
    inputs, products, model, _, _, mapping, *extra = assembly
    dynamics = extra[0] if len(extra) > 0 and isinstance(extra[0], dict) else {}
    collisions = extra[1] if len(extra) > 1 and isinstance(extra[1], dict) else {}
    document = inputs.document
    fit, prepared = products['fit'], products['prepared']
    from scene_adapter.adapter import npz
    prepared_path = inputs.artifact(document['prepared'])
    arrays = npz(inputs.child(prepared_path, 'INPUT.npz', prepared['arrays_sha256']),
                 ('photo_owned', 'image_size_wh', 'K'))
    object_ids = list(map(str, fit['object_ids']))
    prepared_ids = [row['id'] for row in prepared['objects']]
    assets = {asset['id']: asset for asset in products['assets']['objects']}
    support_entity = _resolve_support_entity(inputs, products, document)
    support_plane_world = products.get('support_plane_world')
    opening_data = _pose_model_at_opening_frame(model, document, products, mapping) if support_plane_world is not None else None
    use_cache = isinstance(base_state_cache, dict)
    gp_cache = base_state_cache.setdefault('geometry_probe', {}) if use_cache else None
    profile_cache = gp_cache.setdefault('profiles', {}) if use_cache else None
    sil_cache = gp_cache.setdefault('silhouettes', {}) if use_cache else None
    frames_arr = np.asarray(products['frames'], dtype=np.int64)
    cam_hash = None
    if use_cache:
        h = hashlib.sha256()
        h.update(str(prepared.get('arrays_sha256', '')).encode('utf-8'))
        h.update(np.ascontiguousarray(frames_arr, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(fit['T_world_camera'], dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(arrays['K'], dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(arrays['image_size_wh'], dtype=np.int64).tobytes())
        cam_hash = h.hexdigest()
    results = {}
    for name in document['entities']:
        asset_id = document['entities'][name]['asset_id']
        oi = object_ids.index(asset_id)
        track = np.asarray(fit['T_world_object'][oi], dtype=np.float64)
        asset = assets[asset_id]
        asset_sha = str(asset['sha256'])
        obj = load_obj(inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']}))
        vertices = obj['vertices']
        faces = np.asarray([[corner[0] for corner in row['corners']] for row in obj['faces']])
        if use_cache and asset_sha in profile_cache:
            output = {
                k: (list(v) if isinstance(v, list) else v)
                for k, v in profile_cache[asset_sha].items()
            }
        else:
            output = profile(vertices, faces)
            if use_cache:
                if len(profile_cache) >= 32:
                    profile_cache.clear()
                profile_cache[asset_sha] = {
                    k: (list(v) if isinstance(v, list) else v)
                    for k, v in output.items()
                }
        prev_obs_rows = None
        dirty_ent = None
        sil_ctx = None
        if use_cache:
            obs_mask_hash = hashlib.sha256(
                np.ascontiguousarray(fit['object_observed_mask'][oi], dtype=np.bool_).tobytes()
            ).hexdigest()
            sil_ctx = (name, asset_sha, cam_hash, obs_mask_hash, int(len(track)))
            prev_entry, d_mask, _d_frac = _select_best_cache_entry(
                sil_cache.get(name),
                context_key=sil_ctx,
                cur_tracks={name: track},
            )
            if prev_entry is not None and d_mask is not None:
                prev_obs_rows = prev_entry['obs_rows']
                dirty_ent = d_mask
        rows = []
        obs_rows_map = {}
        for i, observation in enumerate(prepared['observations']):
            when = observation['time']
            if (prepared_ids[observation['object']] != asset_id or not fit['object_observed_mask'][oi, when]):
                continue
            if prev_obs_rows is not None and not dirty_ent[when] and i in prev_obs_rows:
                cached_row = prev_obs_rows[i]
                obs_rows_map[i] = cached_row
                if cached_row is not None:
                    rows.append(dict(cached_row))
                continue
            pixels = owned_pixels(arrays['photo_owned'][i], arrays['image_size_wh'])
            if not len(pixels):
                obs_rows_map[i] = None
                continue
            pose = track[when]
            world = vertices @ pose[:3, :3].T + pose[:3, 3]
            camera = camera_points(world, fit['T_world_camera'][when])
            if np.any(camera[:, 2] <= 0.):
                obs_rows_map[i] = None
                continue
            projection = project(camera, arrays['K'])
            observed, predicted = np.ptp(pixels, axis=0), np.ptp(projection, axis=0)
            row_val = dict(source_frame=int(products['frames'][when]), mask_span_px=observed.tolist(),
                           projection_span_px=predicted.tolist(), span_difference_px=(predicted - observed).tolist())
            obs_rows_map[i] = row_val
            rows.append(dict(row_val))
        if use_cache:
            sil_cache[name] = _update_cache_entries(
                sil_cache.get(name),
                dict(context_key=sil_ctx, tracks={name: track.copy()}, obs_rows=obs_rows_map),
                context_key=sil_ctx,
            )
        error = np.array([np.linalg.norm(row['span_difference_px']) for row in rows])
        spikes = []
        if len(error) >= 3:
            center = np.median(error)
            spread = np.median(np.abs(error - center))
            spikes = [row['source_frame'] for row, value in zip(rows, error, strict=True)
                      if value > center + max(1., 3. * 1.4826 * spread)]
        output.update(silhouette=rows, reprojection_spike_frames=spikes,
                      collision_parts=len(mapping[name]['collision_geoms']))
        output.update(_entity_support_metrics(
            vertices, faces, track[0], model, opening_data,
            mapping.get(name, {}).get('collision_geoms', ()),
            support_plane_world, support_entity,
        ))
        if document['entities'][name].get('kind') == 'free' or mapping.get(name, {}).get('kind') == 'free':
            phys, detailed = _entity_collision_parts_info(model, name, mapping, dynamics, collisions)
            output['physical_parameters'] = phys
            output['collision_parts_detail'] = [
                dict(
                    part=row['part'],
                    volume_fraction=row['volume_fraction'],
                    mass_fraction=row['mass_fraction'],
                    centroid_local_m=row['centroid_local_m'],
                    bounds_m=row['bounds_m'],
                )
                for row in sorted(detailed, key=lambda r: str(r['part']))
            ]
        results[name] = output
    return results


def _draw_overlay(image, mask, axes, camera, intrinsic, scale):
    from PIL import Image, ImageDraw, ImageFilter

    edges = np.asarray(mask.filter(ImageFilter.MaxFilter(3))) > np.asarray(mask.filter(ImageFilter.MinFilter(3)))
    if edges.any():
        edge_image = Image.fromarray(np.uint8(edges) * 255)
        image.paste((243, 255, 244), (0, 0, *image.size), edge_image)
    painter = ImageDraw.Draw(image)
    colors = ('#ff5252', '#71e66d', '#58b5ff')
    for name, pose, vertices in axes:
        origin = pose[:3, 3]
        for dim, axis in enumerate(pose[:3, :3].T):
            length = np.clip(np.max(np.abs(vertices[:, dim])), .02, .12)
            meters = np.arange(0., length + 1.e-9, .01)
            xyz = origin + meters[:, None] * axis
            points = camera_points(xyz, camera)
            if np.any(points[:, 2] <= 0.):
                continue
            uv = project(points, intrinsic) * scale
            painter.line([tuple(row) for row in uv], fill=colors[dim], width=3)
            for i, (x, y) in enumerate(uv[1:], 1):
                painter.ellipse((x-2, y-2, x+2, y+2), fill=colors[dim])
                if i % 2 == 0 or i == len(uv) - 1:
                    painter.text((x + 4, y + 3), f'{i} cm', fill=colors[dim], stroke_width=1, stroke_fill='black')
            painter.text(tuple(uv[-1] + [4, -10]), 'XYZ'[dim], fill=colors[dim], stroke_width=1, stroke_fill='black')
        center = camera_points(origin[None], camera)
        if center[0, 2] > 0.:
            painter.text(tuple(project(center, intrinsic)[0] * scale + [4., 4.]), name,
                         fill='white', stroke_width=1, stroke_fill='black')
    return image


def _entity_closeup_focus(scene, entity, contacts, queries, fallback_points, *, radius_m=0.055):
    best = None
    best_meta = None
    for (actor, region), pads in scene.regions.items():
        result = scene.pair_gap(pads['geom_ids'], scene.by_entity[entity], contacts, queries)
        if result and (best is None or abs(result['min_signed_distance_m']) < abs(best['min_signed_distance_m'])):
            best = result
            best_meta = (actor, region, result['min_signed_distance_m'])
    if best is None:
        return fallback_points, f'Contact: {entity} (no hand witness)'
    pts = np.asarray(best['points_world_m'], dtype=float)
    center = pts.mean(axis=0)
    offsets = np.array([[dx, dy, dz] for dx in (-radius_m, radius_m)
                        for dy in (-radius_m, radius_m) for dz in (-radius_m, radius_m)])
    actor, region, gap_m = best_meta
    label = f'Contact: {entity} ({actor} {region} {gap_m * 1000.:+.1f} mm)'
    return np.vstack((pts, center + offsets)), label


def render_reconstruction(assembly, output, frames, views, focus_entity=None, *, include_hands=True):
    import mujoco
    from PIL import Image, ImageDraw
    from final_video import source_projection
    from pass1.geometry.video_frames import inspect
    from .review_views import camera_overlay, geom_points, orthographic_panel
    from .trajectory_edits import frame_index

    inputs, products, model, _, records, mapping, *extra = assembly
    dynamics = extra[0] if len(extra) > 0 and isinstance(extra[0], dict) else {}
    collisions = extra[1] if len(extra) > 1 and isinstance(extra[1], dict) else {}
    document = inputs.document
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if focus_entity is not None and focus_entity not in document['entities']:
        raise ValueError('Unknown focus entity')
    if not views or len(views) != len(set(views)) or not set(views) <= {*VIEWS, 'synchronized_review'}:
        raise ValueError('Specify distinct reconstruction review views')
    if len(frames) * len(views) > MAX_RENDER_IMAGES_PER_CALL:
        raise ValueError(f'At most {MAX_RENDER_IMAGES_PER_CALL} images (len(frames) * len(views)) may be rendered per call')
    scene = NativeScene(model, document, products, mapping, records)
    indexes = [frame_index(products['frames'], frame) for frame in frames]
    raw = inspect(products['video'], output/'source_rgb', frames=frames)
    by_frame = {row['frame']: row for row in raw['frames']}
    f = read(checked(document['frontend_manifest']))
    k = np.asarray(read(checked(f['artifacts']['intrinsics']))['camera_matrix']['matrix_3x3'])
    size = tuple(document['source']['image_size_wh'])
    # Keep 3-column contact/ruler sheets <= 1920 px wide (640x400 per tile) so vision clients do not downscale closeups.
    grid_views = {'synchronized_review', 'entity_ortho_rulers', 'collision_parts_ortho'}
    single_panel = (min(1920, max(640, size[0])), min(1080, max(400, size[1])))
    grid_panel = (640, 400)
    needs_single = any(v not in grid_views for v in views)
    needs_grid = any(v in grid_views for v in views)
    single_proj = source_projection(k, size, single_panel)
    grid_proj = source_projection(k, size, grid_panel)
    max_w = single_panel[0] if needs_single else grid_panel[0]
    max_h = single_panel[1] if needs_single else grid_panel[1]
    settings = (model.vis.global_.offwidth, model.vis.global_.offheight)
    model.vis.global_.offwidth = max(settings[0], max_w)
    model.vis.global_.offheight = max(settings[1], max_h)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    saved_geom_groups = None
    hidden_geoms = set()
    if not include_hands:
        hand_bodies = set()
        for row in mapping.values():
            if row['kind'] != 'robot':
                continue
            root = int(model.body(row['body_name']).id)
            hand_bodies.add(root)
            for body in range(root + 1, model.nbody):
                if int(model.body_parentid[body]) in hand_bodies:
                    hand_bodies.add(body)
        hidden_geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in hand_bodies}
        if hidden_geoms:
            saved_geom_groups = model.geom_group.copy()
            for g in hidden_geoms:
                model.geom_group[g] = 3
    geoms = [geom for geom in range(model.ngeom) if model.geom_group[geom] != 3
             and model.geom_bodyid[geom] > 0 and geom not in hidden_geoms]
    display = scene.sample(scene.clock[indexes])
    cameras = products['fit']['T_world_camera']
    receipts = []
    single_renderer = mujoco.Renderer(model, width=single_panel[0], height=single_panel[1]) if needs_single else None
    grid_renderer = mujoco.Renderer(model, width=grid_panel[0], height=grid_panel[1]) if needs_grid else None
    try:
        for n, (frame, index) in enumerate(zip(frames, indexes, strict=True)):
            scene.pose(n, display)
            mujoco.mj_forward(model, scene.data)
            if single_renderer is not None:
                single_renderer.update_scene(scene.data, scene_option=option)
            if grid_renderer is not None:
                grid_renderer.update_scene(scene.data, scene_option=option)
            focused = [focus_entity] if focus_entity is not None else list(scene.object_joints)
            axes = [(name, scene.object_tracks[name][index], products['semantic_vertices'][name])
                    for name in focused]
            entity_points = {
                name: mesh @ pose[:3, :3].T + pose[:3, 3]
                for name, pose, mesh in axes
            }
            focus = np.concatenate(list(entity_points.values())) if axes else geom_points(model, scene.data, geoms)
            for view in views:
                if view == 'rgb_solid_overlay':
                    inner, focal, affine = single_proj
                    with Image.open(checked(by_frame[frame])) as raw_image:
                        source = raw_image.convert('RGB').resize(inner)
                    overlay, mask = camera_overlay(single_renderer, source, cameras[index], inner, focal, affine,
                                                   geoms, panel_size=single_panel, return_mask=True)
                    image = _draw_overlay(overlay, mask, axes, cameras[index], k,
                                          np.asarray(inner) / np.asarray(size))
                elif view == 'synchronized_review':
                    inner, focal, affine = grid_proj
                    with Image.open(checked(by_frame[frame])) as raw_image:
                        source = raw_image.convert('RGB').resize(inner)
                    overlay, mask = camera_overlay(grid_renderer, source, cameras[index], inner, focal, affine,
                                                   geoms, panel_size=grid_panel, return_mask=True)
                    image = _draw_overlay(overlay, mask, axes, cameras[index], k,
                                          np.asarray(inner) / np.asarray(size))
                    front = orthographic_panel(grid_renderer, focus, (0., 1., -.15), 1.15, grid_panel)
                    side = orthographic_panel(grid_renderer, focus, (-1., 0., -.15), 1.15, grid_panel)
                    contacts, queries = scene.collision_witnesses(), {}
                    closeups = []
                    for name in focused:
                        if include_hands:
                            close_focus, label = _entity_closeup_focus(
                                scene, name, contacts, queries, entity_points.get(name, focus))
                        else:
                            close_focus = entity_points.get(name, focus)
                            label = f'Object: {name} (hands hidden)'
                        closeups.append((label, orthographic_panel(grid_renderer, close_focus, (-.56, .64, -.51), 1.25, grid_panel)))
                    tiles = [('Original RGB', source), ('Camera overlay', image), ('Front', front), ('Side', side), *closeups]
                    cols = 3
                    rows_count = math.ceil(len(tiles) / cols)
                    sheet = Image.new('RGB', (grid_panel[0] * cols, (grid_panel[1] + 28) * rows_count), '#20262a')
                    caption = ImageDraw.Draw(sheet)
                    for slot, (name, tile) in enumerate(tiles):
                        x, y = (slot % cols) * grid_panel[0], (slot // cols) * (grid_panel[1] + 28)
                        caption.text((x + 8, y + 8), name, fill='white')
                        sheet.paste(tile, (x + (grid_panel[0] - tile.width) // 2, y + 28 + (grid_panel[1] - tile.height) // 2))
                    image = sheet
                elif view == 'entity_ortho_rulers':
                    tiles = []
                    for name, pose, vertices in axes:
                        extents = np.stack((vertices.min(axis=0), vertices.max(axis=0)), axis=1)
                        points = vertices @ pose[:3, :3].T + pose[:3, 3]
                        tile = Image.new('RGB', (grid_panel[0] * 3, grid_panel[1] + 42), '#1b2026')
                        for i, axis in enumerate(np.eye(3)):
                            panel_img = orthographic_panel(grid_renderer, points, pose[:3, :3] @ axis, 1.14, grid_panel)
                            tile.paste(panel_img, (i * grid_panel[0], 42))
                            limits = ', '.join(f'{key} [{lo:.3f}, {hi:.3f}] m' for key, (lo, hi) in zip('XYZ', extents))
                            ImageDraw.Draw(tile).text((i * grid_panel[0] + 8, 8), f'{name} local {"XYZ"[i]} | {limits}', fill='white')
                        tiles.append(tile)
                    if not tiles:
                        continue
                    image = Image.new('RGB', (tiles[0].width, sum(tile.height for tile in tiles)))
                    vertical = 0
                    for tile in tiles:
                        image.paste(tile, (0, vertical))
                        vertical += tile.height
                elif view == 'collision_parts_ortho':
                    saved_rgba = model.geom_rgba.copy()
                    saved_groups = model.geom_group.copy()
                    saved_matid = model.geom_matid.copy()
                    tiles = []
                    try:
                        for name, pose, vertices in axes:
                            ent_map = mapping.get(name) or {}
                            phys, parts_detail = _entity_collision_parts_info(
                                model, name, mapping, dynamics, collisions
                            )
                            model.geom_group[:] = saved_groups
                            model.geom_rgba[:] = saved_rgba
                            model.geom_matid[:] = saved_matid
                            for other in focused:
                                for vname in (mapping.get(other) or {}).get('visual_geoms', ()):
                                    try:
                                        model.geom_group[int(model.geom(vname).id)] = 3
                                    except KeyError:
                                        pass
                            col_geom_names = list(ent_map.get('collision_geoms') or ())
                            part_count = len(parts_detail) if parts_detail else len(col_geom_names)
                            for part_idx in range(min(part_count, len(col_geom_names))):
                                try:
                                    gid = int(model.geom(col_geom_names[part_idx]).id)
                                except KeyError:
                                    continue
                                model.geom_group[gid] = 0
                                model.geom_matid[gid] = -1
                                model.geom_rgba[gid] = _COLLISION_PART_PALETTE[
                                    part_idx % len(_COLLISION_PART_PALETTE)
                                ]
                            grid_renderer.update_scene(scene.data, scene_option=option)
                            tiles.append(_render_collision_parts_ortho_tile(
                                grid_renderer, model, name, pose, vertices, phys, parts_detail, grid_panel
                            ))
                    finally:
                        model.geom_rgba[:] = saved_rgba
                        model.geom_group[:] = saved_groups
                        model.geom_matid[:] = saved_matid
                        grid_renderer.update_scene(scene.data, scene_option=option)
                    if not tiles:
                        continue
                    image = Image.new('RGB', (tiles[0].width, sum(tile.height for tile in tiles)))
                    vertical = 0
                    for tile in tiles:
                        image.paste(tile, (0, vertical))
                        vertical += tile.height
                else:
                    direction = {'ortho_front': (0., 1., -.15), 'ortho_side': (-1., 0., -.15),
                                 'ortho_top': (0., 0., -1.)}[view]
                    image = orthographic_panel(single_renderer, focus, direction, 1.15, single_panel)
                path = output / f'{frame}_{view}.jpg'
                image.save(path, quality=92, subsampling=0)
                receipts.append(dict(artifact(path), frame=frame, source_pts_s=by_frame[frame]['pts_s'], view=view))
    finally:
        if single_renderer is not None:
            single_renderer.close()
        if grid_renderer is not None:
            grid_renderer.close()
        if saved_geom_groups is not None:
            model.geom_group[:] = saved_geom_groups
        model.vis.global_.offwidth, model.vis.global_.offheight = settings
    return receipts


def _collect_body_collision_world_points(model, data, body_id, col_geom_names, up_vec):
    """Collect world-frame support/collision boundary points for one free body tree."""
    import mujoco

    geom_ids = []
    for gname in (col_geom_names or ()):
        try:
            gid = int(model.geom(gname).id)
        except KeyError:
            continue
        if gid not in geom_ids:
            geom_ids.append(gid)
    if not geom_ids:
        tree_bodies = _collect_body_tree(model, int(body_id))
        geom_ids = [
            g for g in range(int(model.ngeom))
            if int(model.geom_bodyid[g]) in tree_bodies
            and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
        ]
        if not geom_ids:
            geom_ids = [
                g for g in range(int(model.ngeom))
                if int(model.geom_bodyid[g]) in tree_bodies
            ]

    up = np.asarray(up_vec, dtype=np.float64).reshape(3)
    pts_list = []
    ring_angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    cos_a = np.cos(ring_angles)
    sin_a = np.sin(ring_angles)

    for gid in geom_ids:
        gtype = int(model.geom_type[gid])
        gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        gmat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[gid])
            if mesh_id >= 0 and int(model.mesh_vertnum[mesh_id]) > 0:
                start = int(model.mesh_vertadr[mesh_id])
                count = int(model.mesh_vertnum[mesh_id])
                raw_v = np.asarray(model.mesh_vert[start:start + count], dtype=np.float64)
                pts_list.append(raw_v @ gmat.T + gpos)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            sx, sy, sz = np.asarray(model.geom_size[gid], dtype=np.float64)
            corners = np.array(
                [[dx, dy, dz] for dx in (-sx, sx) for dy in (-sy, sy) for dz in (-sz, sz)],
                dtype=np.float64,
            )
            pts_list.append(corners @ gmat.T + gpos)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r, hl = float(model.geom_size[gid, 0]), float(model.geom_size[gid, 1])
            top_ring = np.column_stack((r * cos_a, r * sin_a, np.full_like(cos_a, hl)))
            bot_ring = np.column_stack((r * cos_a, r * sin_a, np.full_like(cos_a, -hl)))
            pts_list.append(np.vstack((bot_ring, top_ring)) @ gmat.T + gpos)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r, hl = float(model.geom_size[gid, 0]), float(model.geom_size[gid, 1])
            p0 = gpos - hl * gmat[:, 2] - r * up
            p1 = gpos + hl * gmat[:, 2] - r * up
            pts_list.append(np.vstack((p0, p1)))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(model.geom_size[gid, 0])
            pts_list.append((gpos - r * up)[None, :])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            s = np.asarray(model.geom_size[gid], dtype=np.float64)
            d_loc = gmat.T @ (-up)
            denom = float(np.linalg.norm(s * d_loc))
            if denom > 1e-12:
                pt_loc = (s * s * d_loc) / denom
                pts_list.append((gpos + gmat @ pt_loc)[None, :])
    if not pts_list:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(pts_list)


_GEOMETRIC_BOTTOM_BAND_TOLERANCE_M = 0.003
_POSE_RETEST_SETTLE_BUDGET_S = 1.8
_POSE_RETEST_PASS_GUIDANCE = 'Found a sustained-rest initial pose for the same mesh reusable in Stage 2.'
_POSE_RETEST_FAIL_GUIDANCE = (
    'Same mesh did not reach sustained rest under the one-shot pose re-test; inspect support face/geometry.'
)


def _compute_2d_support_margin_mm(com_2d, pts_2d):
    """Compute signed 2D support margin (mm) from COM to active support contact geometry."""
    from .p1_helpers import _polygon_2d_hull_stats

    if len(pts_2d) == 0:
        return None, 0, 'none', 0.0

    fp = _polygon_2d_hull_stats(pts_2d)
    hull_v = np.asarray(fp['hull_vertices_2d'], dtype=np.float64)
    k_verts = int(fp['vertex_count'])
    area_cm2 = round(float(fp['area_cm2']), 4)

    if k_verts == 1:
        dist_m = float(np.linalg.norm(com_2d - hull_v[0]))
        return round(-dist_m * 1000.0, 3), 1, 'point', 0.0

    if k_verts == 2:
        a, b = hull_v[0], hull_v[1]
        seg = b - a
        seg_len2 = float(np.dot(seg, seg))
        t = float(np.clip(np.dot(com_2d - a, seg) / max(seg_len2, 1e-18), 0.0, 1.0))
        closest = a + t * seg
        dist_m = float(np.linalg.norm(com_2d - closest))
        return round(-dist_m * 1000.0, 3), 2, 'segment', 0.0

    p_next = np.roll(hull_v, -1, axis=0)
    edges = p_next - hull_v
    edge_lens = np.linalg.norm(edges, axis=1)
    out_normals = np.column_stack((edges[:, 1], -edges[:, 0])) / np.maximum(edge_lens[:, None], 1e-18)
    rel = com_2d[None, :] - hull_v
    halfspace_s = np.einsum('ij,ij->i', rel, out_normals)
    if bool(np.all(halfspace_s <= 1e-12)):
        signed_margin_m = float(max(0.0, np.min(-halfspace_s)))
    else:
        t_proj = np.clip(
            np.einsum('ij,ij->i', rel, edges) / np.maximum(edge_lens * edge_lens, 1e-18),
            0.0,
            1.0,
        )
        closest_pts = hull_v + t_proj[:, None] * edges
        seg_dists = np.linalg.norm(com_2d[None, :] - closest_pts, axis=1)
        signed_margin_m = -float(np.min(seg_dists))
    return round(signed_margin_m * 1000.0, 3), k_verts, 'polygon', area_cm2


def _measure_support_contacts(model, data, entity_entry, gravity=None, *, max_contacts=32):
    """Measure active MuJoCo support contacts for one entity with a mass-scaled force threshold."""
    import mujoco
    from .p1_helpers import _horizontal_basis

    g = np.asarray(model.opt.gravity if gravity is None else gravity, dtype=np.float64).reshape(3)
    g_norm = float(np.linalg.norm(g))
    if not bool(np.isfinite(g).all()) or g_norm <= 1e-12:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        g_norm = 0.0
    else:
        up = -g / g_norm
    e1, e2, up = _horizontal_basis(up)

    root_body = int(entity_entry['body'])
    entity_bodies = set(entity_entry['bodies'])
    support_bodies = set(entity_entry['support_bodies'])
    sub_mass = float(model.body_subtreemass[root_body])
    mass_kg = sub_mass if sub_mass > 0.0 else float(sum(model.body_mass[b] for b in entity_bodies))
    entity_weight_n = max(0.0, mass_kg * g_norm)
    force_threshold_n = max(1e-6, 1e-3 * entity_weight_n)

    if sub_mass > 0.0:
        com_w = np.asarray(data.subtree_com[root_body], dtype=np.float64).copy()
    else:
        com_w = np.asarray(data.xipos[root_body], dtype=np.float64).copy()
    com_2d = np.array([float(com_w @ e1), float(com_w @ e2)], dtype=np.float64)

    active = []
    total_normal_n = 0.0
    total_world_force = np.zeros(3, dtype=np.float64)
    force6 = np.empty(6, dtype=np.float64)
    for idx in range(int(data.ncon)):
        contact = data.contact[idx]
        if contact.efc_address < 0:
            continue
        first = int(model.geom_bodyid[int(contact.geom[0])])
        second = int(model.geom_bodyid[int(contact.geom[1])])
        if first in support_bodies and second in entity_bodies:
            sign = 1.0
        elif first in entity_bodies and second in support_bodies:
            sign = -1.0
        else:
            continue
        mujoco.mj_contactForce(model, data, idx, force6)
        fn = max(0.0, float(force6[0]))
        if not math.isfinite(fn) or fn <= force_threshold_n:
            continue
        world_force = sign * (contact.frame.reshape(3, 3).T @ force6[:3])
        pos_w = np.asarray(contact.pos, dtype=np.float64).reshape(3)
        p2 = np.array([float(pos_w @ e1), float(pos_w @ e2)], dtype=np.float64)
        total_normal_n += fn
        total_world_force += world_force
        active.append((fn, p2, pos_w, float(contact.dist)))

    active.sort(key=lambda row: -row[0])
    pts_2d = np.vstack([row[1] for row in active]) if active else np.empty((0, 2), dtype=np.float64)
    margin_mm, hull_k, support_geom, area_cm2 = _compute_2d_support_margin_mm(com_2d, pts_2d)

    serialized = [
        dict(
            force_n=round(fn, 6),
            xy_m=[round(float(p2[0]), 6), round(float(p2[1]), 6)],
            pos_world_m=[round(float(pw[0]), 6), round(float(pw[1]), 6), round(float(pw[2]), 6)],
            dist_m=round(dist, 6),
        )
        for fn, p2, pw, dist in active[:max_contacts]
    ]
    grav_opposing_n = float(total_world_force @ up)
    ratio = round(total_normal_n / entity_weight_n, 4) if entity_weight_n > 1e-12 else None
    out = dict(
        count=int(len(active)),
        contacts=serialized,
        support_force_n=round(total_normal_n, 6),
        gravity_opposing_force_n=round(grav_opposing_n, 6),
        entity_weight_n=round(entity_weight_n, 6),
        support_force_ratio=ratio,
        force_threshold_n=round(force_threshold_n, 6),
        measured_support_margin_mm=margin_mm,
        hull_vertex_count=int(hull_k),
        support_geometry=support_geom,
        support_area_cm2=area_cm2,
        com_xy_m=[round(float(com_2d[0]), 6), round(float(com_2d[1]), 6)],
    )
    if len(active) > max_contacts:
        out['contacts_truncated'] = int(len(active) - max_contacts)
    return out


def _run_gravity_pose_retest(model, initial_qpos, entity_name, entity_entry, config, *,
                             settle_budget_s=_POSE_RETEST_SETTLE_BUDGET_S):
    """One-shot gravity-settled pose re-test probe on the isolated mesh + static support.

    Steps the isolated free object under natural gravity to find a candidate resting pose,
    then re-tests that candidate pose from zero velocity using the exact frozen sustained-rest
    criterion from `export_original_reset.py`.
    """
    import mujoco
    from measurement_adapter.export_original_reset import (
        InitialCalibrationError,
        _apply_normal_correction,
        _gap_row,
        _support_load,
        _support_speeds,
        _support_witness,
    )

    free_joints = [
        j for j in entity_entry['joints']
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if not free_joints:
        return dict(attempted=False, passed=False, reason='Entity has no free joint for pose re-test.')

    iso_model = copy(model)
    active_bodies = set(entity_entry['bodies']) | set(entity_entry['support_bodies'])
    disabled_geoms = {
        g for g in range(int(iso_model.ngeom))
        if int(iso_model.geom_bodyid[g]) not in active_bodies
    }
    for g in disabled_geoms:
        iso_model.geom_contype[g] = 0
        iso_model.geom_conaffinity[g] = 0
    for pidx in range(int(iso_model.npair)):
        if int(iso_model.pair_geom1[pidx]) in disabled_geoms or int(iso_model.pair_geom2[pidx]) in disabled_geoms:
            iso_model.pair_margin[pidx] = -100.0

    target_qpos = np.zeros(iso_model.nq, dtype=bool)
    target_qpos[entity_entry['qpos']] = True
    target_dofs = np.zeros(iso_model.nv, dtype=bool)
    target_dofs[entity_entry['dofs']] = True
    locked_qpos = np.asarray(initial_qpos, dtype=np.float64).copy()

    iso_data = mujoco.MjData(iso_model)
    iso_data.qpos[:] = locked_qpos
    iso_data.qvel[:] = 0.0
    iso_data.qfrc_applied[:] = 0.0
    iso_data.xfrc_applied[:] = 0.0
    iso_data.qacc_warmstart[:] = 0.0
    iso_data.time = 0.0
    mujoco.mj_forward(iso_model, iso_data)

    dt = float(iso_model.opt.timestep)
    gravity = np.asarray(iso_model.opt.gravity, dtype=np.float64).reshape(3)
    lin_tol = float(config['settle_linear_speed_tolerance_m_s'])
    ang_tol = float(config['settle_angular_speed_tolerance_rad_s'])
    depth_limit = float(config['penetration_tolerance_m'])
    settled_limit = float(config.get('settled_penetration_limit_m', depth_limit))
    support_gap_tol = float(config['support_gap_tolerance_m'])
    support_search = float(config.get('support_search_distance_m', config['max_translation_correction_m']))
    support_search += support_gap_tol
    required_stable_steps = (
        int(math.ceil(float(config['settle_sustain_s']) / dt))
        if 'settle_sustain_s' in config
        else 0
    )
    verify_required_steps = required_stable_steps if required_stable_steps > 0 else max(1, int(math.ceil(0.05 / dt)))
    single_map = {entity_name: entity_entry}

    def within_speed(speeds):
        return (
            float(speeds['linear_m_s']) <= lin_tol
            and float(speeds['angular_rad_s']) <= ang_tol
        )

    def entity_depth():
        return max((max(0.0, -float(iso_data.contact[i].dist)) for i in range(int(iso_data.ncon))), default=0.0)

    def has_support_load():
        load, force = _support_load(iso_model, iso_data, entity_entry)
        return bool(load > 0.0 and float(force @ -gravity) > 0.0)

    # Gently lift initial penetration before dropping under gravity so a sunk pose does not rebound artificially.
    max_proj = int(config.get('max_projection_iterations', 16))
    for _ in range(max_proj):
        pen = next((iso_data.contact[i] for i in range(int(iso_data.ncon)) if iso_data.contact[i].dist < -depth_limit), None)
        if pen is None:
            break
        first, second = int(pen.geom[0]), int(pen.geom[1])
        normal = pen.frame[:3].copy()
        point = pen.pos.copy()
        row = _gap_row(
            iso_model, iso_data,
            int(iso_model.geom_bodyid[first]), int(iso_model.geom_bodyid[second]),
            point, point, normal,
        )
        try:
            _apply_normal_correction(iso_model, iso_data, row, -float(pen.dist), target_dofs)
        except InitialCalibrationError:
            break
    iso_data.qpos[~target_qpos] = locked_qpos[~target_qpos]
    iso_data.qvel[:] = 0.0
    iso_data.qacc_warmstart[:] = 0.0
    iso_data.time = 0.0
    mujoco.mj_forward(iso_model, iso_data)

    # Phase 1: natural gravity settling rollout (bounded, early-stopped once sustained rest is reached).
    max_settle_steps = max(verify_required_steps, int(math.floor(float(settle_budget_s) / dt + 1e-9)))
    p1_stable_steps = 0
    p1_steps = 0
    p1_nonfinite = False
    for p1_steps in range(1, max_settle_steps + 1):
        iso_data.qpos[~target_qpos] = locked_qpos[~target_qpos]
        iso_data.qvel[~target_dofs] = 0.0
        iso_data.qacc_warmstart[~target_dofs] = 0.0
        mujoco.mj_step(iso_model, iso_data)
        if not np.isfinite(iso_data.qpos).all() or not np.isfinite(iso_data.qvel).all():
            p1_nonfinite = True
            break
        iso_data.qpos[~target_qpos] = locked_qpos[~target_qpos]
        iso_data.qvel[~target_dofs] = 0.0
        # Fast pre-filter for single free joint: if root speed already exceeds tolerance, reset streak without mj_forward.
        root_dof = int(iso_model.jnt_dofadr[free_joints[0]])
        root_lin = float(np.linalg.norm(iso_data.qvel[root_dof:root_dof + 3]))
        root_ang = float(np.linalg.norm(iso_data.qvel[root_dof + 3:root_dof + 6]))
        if root_lin > lin_tol or root_ang > ang_tol:
            p1_stable_steps = 0
            continue
        mujoco.mj_forward(iso_model, iso_data)
        speeds = _support_speeds(iso_model, iso_data, single_map)[entity_name]
        still = within_speed(speeds) and entity_depth() <= settled_limit and has_support_load()
        p1_stable_steps = p1_stable_steps + 1 if still else 0
        if p1_stable_steps >= verify_required_steps:
            break

    if p1_nonfinite:
        return dict(
            attempted=True,
            passed=False,
            retest_elapsed_s=round(p1_steps * dt, 4),
            sustained_rest_duration_s=0.0,
            tail_linear_m_s=None,
            tail_angular_rad_s=None,
            measured_support_contacts=None,
            guidance=_POSE_RETEST_FAIL_GUIDANCE,
        )

    mujoco.mj_forward(iso_model, iso_data)
    p1_end_speeds = _support_speeds(iso_model, iso_data, single_map)[entity_name]
    p1_settled = p1_stable_steps >= verify_required_steps
    p1_low_speed_at_end = within_speed(p1_end_speeds)
    if not p1_settled and not p1_low_speed_at_end:
        end_contacts = _measure_support_contacts(iso_model, iso_data, entity_entry, gravity)
        return dict(
            attempted=True,
            passed=False,
            retest_elapsed_s=round(p1_steps * dt, 4),
            sustained_rest_duration_s=round(p1_stable_steps * dt, 4),
            tail_linear_m_s=round(float(p1_end_speeds['linear_m_s']), 6),
            tail_angular_rad_s=round(float(p1_end_speeds['angular_rad_s']), 6),
            measured_support_contacts=end_contacts,
            guidance=_POSE_RETEST_FAIL_GUIDANCE,
        )

    # Phase 2: re-test the settled candidate pose from strictly zero velocity using the exact
    # frozen sustained-rest criterion from export_original_reset.py (lines 443-500).
    candidate_qpos = iso_data.qpos.copy()
    iso_data.qpos[:] = candidate_qpos
    iso_data.qvel[:] = 0.0
    iso_data.qfrc_applied[:] = 0.0
    iso_data.xfrc_applied[:] = 0.0
    iso_data.qacc_warmstart[:] = 0.0
    iso_data.time = 0.0
    mujoco.mj_forward(iso_model, iso_data)

    verify_budget_s = min(float(config['settle_duration_s']), max(0.30, 2.5 * verify_required_steps * dt))
    max_verify_steps = max(verify_required_steps, int(math.floor(verify_budget_s / dt + 1e-9)))
    stable_steps = 0
    verify_steps = 0
    p2_nonfinite = False
    for verify_steps in range(1, max_verify_steps + 1):
        iso_data.qpos[~target_qpos] = locked_qpos[~target_qpos]
        iso_data.qvel[~target_dofs] = 0.0
        iso_data.qacc_warmstart[~target_dofs] = 0.0
        mujoco.mj_forward(iso_model, iso_data)
        mujoco.mj_step(iso_model, iso_data)
        if not np.isfinite(iso_data.qpos).all() or not np.isfinite(iso_data.qvel).all():
            p2_nonfinite = True
            break
        iso_data.qpos[~target_qpos] = locked_qpos[~target_qpos]
        iso_data.qvel[~target_dofs] = 0.0
        mujoco.mj_forward(iso_model, iso_data)
        speeds = _support_speeds(iso_model, iso_data, single_map)[entity_name]
        still = within_speed(speeds)
        if still and entity_depth() <= settled_limit:
            still = has_support_load()
        else:
            still = False
        stable_steps = stable_steps + 1 if still else 0
        if stable_steps >= verify_required_steps:
            break

    total_elapsed_s = round((p1_steps + verify_steps) * dt, 4)
    if p2_nonfinite:
        return dict(
            attempted=True,
            passed=False,
            retest_elapsed_s=total_elapsed_s,
            sustained_rest_duration_s=round(stable_steps * dt, 4),
            tail_linear_m_s=None,
            tail_angular_rad_s=None,
            measured_support_contacts=None,
            guidance=_POSE_RETEST_FAIL_GUIDANCE,
        )

    mujoco.mj_forward(iso_model, iso_data)
    tail_speeds = _support_speeds(iso_model, iso_data, single_map)[entity_name]
    p2_ok = within_speed(tail_speeds) and (stable_steps >= verify_required_steps)
    end_contacts = _measure_support_contacts(iso_model, iso_data, entity_entry, gravity)

    if p2_ok:
        # Mirror export_original_reset.py lines 478-500 final zero-velocity support & penetration checks.
        iso_data.time = 0.0
        iso_data.qvel[:] = 0.0
        iso_data.qfrc_applied[:] = 0.0
        iso_data.xfrc_applied[:] = 0.0
        iso_data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(iso_model, iso_data)
        final_depth = entity_depth()
        if final_depth > settled_limit:
            p2_ok = False
        if p2_ok:
            try:
                gap, _, _, _ = _support_witness(iso_model, iso_data, entity_entry, support_search)
                if abs(float(gap)) > max(support_gap_tol, settled_limit):
                    p2_ok = False
            except InitialCalibrationError:
                p2_ok = False
        if p2_ok and not has_support_load():
            p2_ok = False
        end_contacts = _measure_support_contacts(iso_model, iso_data, entity_entry, gravity)

    if p2_ok:
        qadr = int(iso_model.jnt_qposadr[free_joints[0]])
        dadr = int(iso_model.jnt_dofadr[free_joints[0]])
        pos_m = [round(float(v), 6) for v in iso_data.qpos[qadr:qadr + 3]]
        qraw = np.asarray(iso_data.qpos[qadr + 3:qadr + 7], dtype=np.float64)
        qnorm = float(np.linalg.norm(qraw))
        qraw = (qraw / qnorm) if qnorm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        quat_wxyz = [round(float(v), 6) for v in qraw]
        tangent = np.empty(iso_model.nv, dtype=np.float64)
        mujoco.mj_differentiatePos(iso_model, tangent, 1.0, locked_qpos, iso_data.qpos)
        delta_pos_mm = round(float(np.linalg.norm(tangent[dadr:dadr + 3])) * 1000.0, 3)
        delta_rot_deg = round(math.degrees(float(np.linalg.norm(tangent[dadr + 3:dadr + 6]))), 3)
        return dict(
            attempted=True,
            passed=True,
            retest_elapsed_s=total_elapsed_s,
            sustained_rest_duration_s=round(stable_steps * dt, 4),
            stable_pose_xyz_wxyz=pos_m + quat_wxyz,
            pos_m=pos_m,
            quat_wxyz=quat_wxyz,
            delta_pos_mm=delta_pos_mm,
            delta_rot_deg=delta_rot_deg,
            tail_linear_m_s=round(float(tail_speeds['linear_m_s']), 6),
            tail_angular_rad_s=round(float(tail_speeds['angular_rad_s']), 6),
            measured_support_contacts=end_contacts,
            guidance=_POSE_RETEST_PASS_GUIDANCE,
        )

    return dict(
        attempted=True,
        passed=False,
        retest_elapsed_s=total_elapsed_s,
        sustained_rest_duration_s=round(stable_steps * dt, 4),
        tail_linear_m_s=round(float(tail_speeds['linear_m_s']), 6),
        tail_angular_rad_s=round(float(tail_speeds['angular_rad_s']), 6),
        measured_support_contacts=end_contacts,
        guidance=_POSE_RETEST_FAIL_GUIDANCE,
    )


def compute_t0_resting_support_diagnostics(model, data, document, products, mapping, *,
                                           config=None, dynamic_passed=None):
    """Compute pure-geometry T=0 bottom-band support diagnostics for statically supported free objects."""
    import mujoco
    from .p1_helpers import diagnose_t0_resting_support

    if model is None or data is None:
        return {}
    gravity = np.asarray(model.opt.gravity, dtype=np.float64).reshape(3)
    g_norm = float(np.linalg.norm(gravity))
    if not bool(np.isfinite(gravity).all()) or g_norm <= 1e-12:
        return {}
    up = -gravity / g_norm

    support_plane_z = None
    spw = products.get('support_plane_world') if isinstance(products, dict) else None
    if spw is not None:
        try:
            plane = np.asarray(spw, dtype=np.float64).reshape(4)
            n_norm = float(np.linalg.norm(plane[:3]))
            if bool(np.isfinite(plane).all()) and n_norm > 1e-12:
                normal = plane[:3] / n_norm
                offset = float(plane[3]) / n_norm
                dot_up = float(normal @ up)
                if dot_up > 0.99:
                    support_plane_z = -offset
                elif dot_up < -0.99:
                    support_plane_z = offset
        except Exception:
            support_plane_z = None
    if support_plane_z is None:
        for gid in range(int(model.ngeom)):
            if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            gmat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            if abs(float(gmat[:, 2] @ up)) > 0.99:
                gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
                support_plane_z = float(gpos @ up)
                break

    free_or_robot_bodies = {
        str(row['body_name'])
        for row in (mapping or {}).values()
        if isinstance(row, dict) and row.get('kind') in ('free', 'robot') and row.get('body_name')
    }
    cfg_entities = (config.get('entities') if isinstance(config, dict) else None) or {}
    diagnostics = {}
    for entity, ent_spec in (document.get('entities') or {}).items():
        ent_map = (mapping or {}).get(entity) or {}
        is_free = ent_map.get('kind') == 'free' or (isinstance(ent_spec, dict) and ent_spec.get('kind') == 'free')
        if not is_free:
            continue
        cfg_row = cfg_entities.get(entity) if isinstance(cfg_entities, dict) else None
        if isinstance(cfg_row, dict) and isinstance(cfg_row.get('initial_support'), dict):
            init_sup = cfg_row['initial_support']
        elif isinstance(ent_spec, dict) and isinstance(ent_spec.get('initial_support'), dict):
            init_sup = ent_spec['initial_support']
        else:
            continue
        if init_sup.get('mode') != 'environment':
            continue
        sup_bodies = [str(b) for b in (init_sup.get('support_body_names') or ()) if b]
        if sup_bodies and all(sb in free_or_robot_bodies for sb in sup_bodies):
            continue
        body_name = ent_map.get('body_name') or (
            cfg_row.get('body_name') if isinstance(cfg_row, dict) else None
        ) or f'rgb_entity_{entity}'
        try:
            body_id = int(model.body(body_name).id)
        except KeyError:
            continue
        if float(model.body_subtreemass[body_id]) > 0.0:
            com_w = np.asarray(data.subtree_com[body_id], dtype=np.float64).copy()
        else:
            com_w = np.asarray(data.xipos[body_id], dtype=np.float64).copy()
        bottom_pts_w = _collect_body_collision_world_points(
            model, data, body_id, ent_map.get('collision_geoms'), up
        )
        row = diagnose_t0_resting_support(
            com_w,
            bottom_pts_w,
            gravity_world=gravity,
            support_plane_z=support_plane_z,
            bottom_tolerance_m=_GEOMETRIC_BOTTOM_BAND_TOLERANCE_M,
        )
        row['geometric_bottom_band_margin_mm'] = row.get('signed_margin_mm')
        row['geometric_bottom_band_margin_m'] = row.get('signed_margin_m')
        row['geometric_bottom_band_tolerance_mm'] = round(_GEOMETRIC_BOTTOM_BAND_TOLERANCE_M * 1000.0, 3)
        if dynamic_passed is False and row.get('will_tip_or_rock') is False:
            row.pop('will_tip_or_rock', None)
        diagnostics[entity] = row
    return diagnostics


def _object_settling_preview(model, document, products, mapping, records, meshes_info, *, return_settled=False):
    """Read-only T=0 settling preview on a temporary model copy with hand collisions disabled."""
    import mujoco
    from measurement_adapter.export_original_reset import (
        InitialCalibrationError, _support_load, _support_speeds, _validate_config, calibrate_initial_state,
    )
    from scene_adapter.adapter import authored_reset_inputs

    preview_model = copy(model)
    preview_data, preview_config = authored_reset_inputs(preview_model, document, products, mapping, records)
    hand_bodies = set()
    for row in mapping.values():
        if row['kind'] != 'robot':
            continue
        root = int(preview_model.body(row['body_name']).id)
        hand_bodies.add(root)
        for body in range(root + 1, preview_model.nbody):
            if int(preview_model.body_parentid[body]) in hand_bodies:
                hand_bodies.add(body)
    hand_geoms = {g for g in range(preview_model.ngeom) if int(preview_model.geom_bodyid[g]) in hand_bodies}
    for g in hand_geoms:
        preview_model.geom_contype[g] = 0
        preview_model.geom_conaffinity[g] = 0
    for idx in range(preview_model.npair):
        if int(preview_model.pair_geom1[idx]) in hand_geoms or int(preview_model.pair_geom2[idx]) in hand_geoms:
            preview_model.pair_margin[idx] = -100.0

    disconnected_warnings = []
    for name, info in (meshes_info or {}).items():
        cc = int(info.get('connected_components', 1) or 1)
        if cc > 1:
            disconnected_warnings.append(dict(
                entity=name,
                connected_components=cc,
                hint='Inspect components_detail and consider prune_disconnected for floating noise islands before tuning initial height.',
            ))

    initial_qpos = preview_data.qpos.copy()
    resting_support_diagnostics = compute_t0_resting_support_diagnostics(
        preview_model, preview_data, document, products, mapping, config=preview_config,
    )
    gravity = np.asarray(preview_model.opt.gravity, dtype=np.float64).reshape(3)
    try:
        report = calibrate_initial_state(preview_model, preview_data, preview_config)
        measured_support_contacts = {}
        try:
            entities, _, _ = _validate_config(preview_model, preview_config)
            supported = {n: e for n, e in entities.items() if e['mode'] == 'environment'}
            if np.isfinite(preview_data.qpos).all() and np.isfinite(preview_data.qvel).all():
                mujoco.mj_forward(preview_model, preview_data)
                for name, entity in supported.items():
                    contacts_summary = _measure_support_contacts(preview_model, preview_data, entity, gravity)
                    measured_support_contacts[name] = contacts_summary
                    rs = (report.get('support', {}).get(name) or {}).get('residual_speed')
                    if isinstance(rs, dict):
                        tail_lin = round(float(rs.get('linear_m_s', 0.0)), 6)
                        tail_ang = round(float(rs.get('angular_rad_s', 0.0)), 6)
                    else:
                        live_spd = _support_speeds(preview_model, preview_data, {name: entity})[name]
                        tail_lin = round(float(live_spd['linear_m_s']), 6)
                        tail_ang = round(float(live_spd['angular_rad_s']), 6)
                    diag_row = resting_support_diagnostics.get(name)
                    if isinstance(diag_row, dict):
                        diag_row['dynamic_settling_passed'] = True
                        diag_row['tail_linear_m_s'] = tail_lin
                        diag_row['tail_angular_rad_s'] = tail_ang
                        diag_row['measured_support_contacts'] = contacts_summary
        except Exception:
            pass
        result = dict(
            passed=True,
            note='Read-only object settling check with hand collisions excluded.',
            entity_corrections=report.get('entity_corrections', {}),
            support={
                name: dict(
                    signed_gap_m=row.get('signed_gap_m'),
                    normal_force_n=row.get('normal_force_n'),
                    residual_speed=row.get('residual_speed'),
                )
                for name, row in report.get('support', {}).items()
            },
            sustained_rest_duration_s=report.get('sustained_rest_duration_s'),
            measured_support_contacts=measured_support_contacts,
            resting_support_diagnostics=resting_support_diagnostics,
            disconnected_mesh_warnings=disconnected_warnings,
        )
        return (result, (preview_model, preview_data, preview_config)) if return_settled else result
    except InitialCalibrationError as preview_error:
        # Never fabricate `will_tip_or_rock=False` when T=0 dynamic settling failed.
        for diag_row in resting_support_diagnostics.values():
            if isinstance(diag_row, dict) and diag_row.get('will_tip_or_rock') is False:
                diag_row.pop('will_tip_or_rock', None)

        residual_speeds = {}
        entity_drift = {}
        measured_support_contacts = {}
        pose_retest = {}
        error_report = preview_error.report()
        error_reason = str(error_report.get('reason') or '')
        try:
            entities, _, _ = _validate_config(preview_model, preview_config)
            supported = {n: e for n, e in entities.items() if e['mode'] == 'environment'}
            data_finite = bool(np.isfinite(preview_data.qpos).all() and np.isfinite(preview_data.qvel).all())
            if data_finite:
                mujoco.mj_forward(preview_model, preview_data)
                residual_speeds = _support_speeds(preview_model, preview_data, supported)
                tangent = np.empty(preview_model.nv)
                mujoco.mj_differentiatePos(preview_model, tangent, 1., initial_qpos, preview_data.qpos)
                for name, entity in supported.items():
                    trans, rot = [], []
                    for j in entity['joints']:
                        adr = int(preview_model.jnt_dofadr[j])
                        if preview_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                            trans.append(float(np.linalg.norm(tangent[adr:adr + 3])))
                            rot.append(float(np.linalg.norm(tangent[adr + 3:adr + 6])))
                    entity_drift[name] = dict(translation_m=max(trans, default=0.), rotation_rad=max(rot, default=0.))
                    measured_support_contacts[name] = _measure_support_contacts(
                        preview_model, preview_data, entity, gravity,
                    )

            lin_tol = float(preview_config['settle_linear_speed_tolerance_m_s'])
            ang_tol = float(preview_config['settle_angular_speed_tolerance_rad_s'])
            max_trans = float(preview_config['max_translation_correction_m'])
            max_rot = float(preview_config['max_rotation_correction_rad'])
            allow_env_pose = bool(preview_config.get('allow_environment_pose_correction', False))

            free_supported = [
                name for name, entity in supported.items()
                if any(int(preview_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for j in entity['joints'])
            ]
            flagged_entities = set()
            for name in free_supported:
                spd = residual_speeds.get(name) or {}
                drift = entity_drift.get(name) or {}
                speed_fail = (
                    float(spd.get('linear_m_s', 0.0)) > lin_tol
                    or float(spd.get('angular_rad_s', 0.0)) > ang_tol
                )
                drift_fail = (
                    not allow_env_pose
                    and (
                        float(drift.get('translation_m', 0.0)) > max_trans
                        or float(drift.get('rotation_rad', 0.0)) > max_rot
                    )
                )
                load_fail = False
                if data_finite:
                    nload, sforce = _support_load(preview_model, preview_data, supported[name])
                    load_fail = not (nload > 0.0 and float(sforce @ -gravity) > 0.0)
                named_in_error = bool(error_report.get('entity') == name or name in error_reason)
                if speed_fail or drift_fail or load_fail or named_in_error or not data_finite:
                    flagged_entities.add(name)

            probe_targets = (
                list(free_supported)
                if (len(free_supported) == 1 or not flagged_entities)
                else [name for name in free_supported if name in flagged_entities]
            )
            for name in probe_targets:
                pose_retest[name] = _run_gravity_pose_retest(
                    preview_model, initial_qpos, name, supported[name], preview_config,
                )

            for name in supported:
                diag_row = resting_support_diagnostics.setdefault(name, {})
                diag_row['dynamic_settling_passed'] = bool(name not in probe_targets)
                if name in residual_speeds:
                    diag_row['tail_linear_m_s'] = round(float(residual_speeds[name]['linear_m_s']), 6)
                    diag_row['tail_angular_rad_s'] = round(float(residual_speeds[name]['angular_rad_s']), 6)
                if name in measured_support_contacts:
                    diag_row['measured_support_contacts'] = measured_support_contacts[name]
                if name in pose_retest:
                    diag_row['pose_retest'] = pose_retest[name]
                if diag_row.get('will_tip_or_rock') is False:
                    diag_row.pop('will_tip_or_rock', None)
        except Exception:
            pass

        any_retest_passed = any(
            isinstance(r, dict) and r.get('attempted') and r.get('passed') is True
            for r in pose_retest.values()
        )
        any_retest_failed = any(
            isinstance(r, dict) and r.get('attempted') and r.get('passed') is False
            for r in pose_retest.values()
        )
        if any_retest_passed and not any_retest_failed:
            hint = (
                'One-shot pose re-test found a sustained-rest initial pose for the same mesh reusable in Stage 2; '
                'inspect pose_retest, measured_support_contacts, and disconnected_mesh_warnings before editing geometry.'
            )
        elif any_retest_failed:
            hint = (
                'Inspect measured_support_contacts, pose_retest, disconnected_mesh_warnings, '
                'and support face/geometry or initial object height/orientation.'
            )
        else:
            hint = (
                'Check disconnected mesh components (connected_components > 1 via prune_disconnected) '
                'and initial object height/orientation relative to support surface.'
            )

        result = dict(
            passed=False,
            note='Read-only object settling check with hand collisions excluded: supported objects fail T=0 settling.',
            error=error_report,
            residual_speeds=residual_speeds,
            entity_drift=entity_drift,
            measured_support_contacts=measured_support_contacts,
            pose_retest=pose_retest,
            resting_support_diagnostics=resting_support_diagnostics,
            disconnected_mesh_warnings=disconnected_warnings,
            hint=hint,
        )
        return (result, None) if return_settled else result


def measure_stationary_phase_drift(model, document, products, mapping, records, *, settled_state=None):
    """Measure max world pose drift within every declared stationary:true phase after opening reset sync."""
    from scipy.spatial.transform import Rotation
    from scene_adapter.settled_reference import synchronize_formal_reset
    from .trajectory_edits import frame_index

    ref_cfg = document.get('reference_config', {})
    ref_eval = ref_cfg.get('reference_evaluation', {})
    preview_pol = ref_cfg.get('coupling_policy', {}).get('preview', {})
    pos_tol = float(ref_eval.get('stationary_position_tolerance_m',
                                 preview_pol.get('stationary_position_tolerance_m', 0.012)))
    rot_tol = float(ref_eval.get('stationary_rotation_tolerance_rad',
                                 preview_pol.get('stationary_rotation_tolerance_rad', 0.18)))

    semantic_entities = (
        document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    if not isinstance(semantic_entities, dict) or not semantic_entities:
        return dict(passed=True, position_tolerance_m=pos_tol, rotation_tolerance_rad=rot_tol, phases=[], failures=[])

    sim_fit = {**products['fit'], 'T_world_object': products['fit']['T_world_object'].copy()}
    sim_products = {**products, 'fit': sim_fit}
    if settled_state is not None:
        settled_model, settled_data, settled_config = settled_state
        try:
            synchronize_formal_reset(settled_model, settled_data, document, sim_products, mapping, settled_config)
        except Exception:
            pass

    frames = np.asarray(products['frames'], dtype=int)
    ids = list(map(str, sim_fit['object_ids']))
    phase_rows = []
    failures = []
    for entity, body in sorted(semantic_entities.items()):
        if entity not in document['entities'] or mapping.get(entity, {}).get('kind') != 'free':
            continue
        asset_id = document['entities'][entity]['asset_id']
        if asset_id not in ids:
            continue
        track = sim_fit['T_world_object'][ids.index(asset_id)]
        for idx, phase in enumerate(body.get('phases', ()) if isinstance(body, dict) else ()):
            if not isinstance(phase, dict) or not phase.get('stationary'):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            try:
                start = frame_index(frames, int(bounds[0]))
                end = frame_index(frames, int(bounds[1]))
            except Exception:
                continue
            if start > end:
                continue
            seg = track[start:end + 1]
            pos_drift = np.linalg.norm(seg[:, :3, 3] - seg[0, :3, 3], axis=1)
            rot_drift = Rotation.from_matrix(seg[:, :3, :3] @ seg[0, :3, :3].T).magnitude()
            worst_pos_i = int(np.argmax(pos_drift))
            worst_rot_i = int(np.argmax(rot_drift))
            max_pos = float(pos_drift[worst_pos_i])
            max_rot = float(rot_drift[worst_rot_i])
            ok = bool(max_pos <= pos_tol and max_rot <= rot_tol)
            row = dict(
                entity=entity,
                phase_index=idx,
                source_frames=[int(frames[start]), int(frames[end])],
                max_position_drift_m=max_pos,
                worst_position_frame=int(frames[start + worst_pos_i]),
                max_rotation_drift_rad=max_rot,
                worst_rotation_frame=int(frames[start + worst_rot_i]),
                passed=ok,
            )
            phase_rows.append(row)
            if not ok:
                failures.append(row)
    return dict(
        passed=not failures,
        position_tolerance_m=pos_tol,
        rotation_tolerance_rad=rot_tol,
        phases=phase_rows,
        failures=failures,
    )


def _resolve_phase_support_entities(sem_phases, source_frame, *, window_frames=None):
    """Resolve support_entities using half-open [start, end) phases (closed on the final phase), matching active_phases."""
    valid_phases = [
        ph for ph in (sem_phases or ())
        if isinstance(ph, dict)
        and isinstance(ph.get('source_frames'), (list, tuple))
        and len(ph['source_frames']) == 2
    ]
    if not valid_phases:
        return []
    last_idx = len(valid_phases) - 1
    frame_val = int(source_frame)
    for idx, ph in enumerate(valid_phases):
        lo, hi = int(ph['source_frames'][0]), int(ph['source_frames'][1])
        in_phase = (lo <= frame_val <= hi) if idx == last_idx else (lo <= frame_val < hi)
        if in_phase:
            supports = list(ph.get('support_entities') or ())
            if supports or window_frames is None:
                return supports
            break
    if window_frames is not None:
        w_lo, w_hi = int(window_frames[0]), int(window_frames[1])
        if w_lo < w_hi:
            for idx, ph in enumerate(valid_phases):
                lo, hi = int(ph['source_frames'][0]), int(ph['source_frames'][1])
                in_phase = (lo <= w_lo <= hi) if idx == last_idx else (lo <= w_lo < hi)
                if in_phase:
                    return list(ph.get('support_entities') or ())
    return []


def settle_free_entity_at_frame(model, document, products, mapping, records, entity, frame_idx, *,
                                support_entities=None,
                                max_translation_correction_m=0.08,
                                max_rotation_correction_rad=0.35):
    """Run hand-excluded pure-object static settling for one free entity at a chosen source-frame index."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from library.model import body_pose, set_free
    from measurement_adapter.export_original_reset import InitialCalibrationError, calibrate_initial_state
    from scene_adapter.adapter import authored_reset_inputs

    if entity not in mapping or mapping[entity].get('kind') != 'free':
        raise ValueError(f'settle_free_entity_at_frame requires a free entity, got {entity!r}')
    ids = list(map(str, products['fit']['object_ids']))
    frames = np.asarray(products['frames'], dtype=int)
    idx = int(frame_idx)
    if not 0 <= idx < len(frames):
        raise ValueError(f'frame_idx {idx} out of range for {len(frames)} frames')
    source_frame = int(frames[idx])

    preview_model = copy(model)
    preview_data, preview_config = authored_reset_inputs(preview_model, document, products, mapping, records)

    # Exclude all hand geoms/pairs identically to _object_settling_preview.
    hand_bodies = set()
    for row in mapping.values():
        if row['kind'] != 'robot':
            continue
        root = int(preview_model.body(row['body_name']).id)
        hand_bodies.add(root)
        for body in range(root + 1, preview_model.nbody):
            if int(preview_model.body_parentid[body]) in hand_bodies:
                hand_bodies.add(body)
    hand_geoms = {g for g in range(preview_model.ngeom) if int(preview_model.geom_bodyid[g]) in hand_bodies}
    for g in hand_geoms:
        preview_model.geom_contype[g] = 0
        preview_model.geom_conaffinity[g] = 0
    for pidx in range(preview_model.npair):
        if int(preview_model.pair_geom1[pidx]) in hand_geoms or int(preview_model.pair_geom2[pidx]) in hand_geoms:
            preview_model.pair_margin[pidx] = -100.0

    # Pose every free entity at the target frame index.
    anchor_pose = None
    for name, spec in document['entities'].items():
        if mapping[name]['kind'] != 'free':
            continue
        body_id = int(preview_model.body(mapping[name]['body_name']).id)
        joint_id = int(preview_model.body_jntadr[body_id])
        pose = products['fit']['T_world_object'][ids.index(spec['asset_id']), idx]
        set_free(preview_model, preview_data, joint_id, pose, native=True)
        if name == entity:
            anchor_pose = np.array(pose, dtype=float, copy=True)
    preview_data.time = 0.0
    preview_data.qvel[:] = 0.0
    preview_data.qfrc_applied[:] = 0.0
    preview_data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(preview_model, preview_data)

    # Resolve support body names for `entity` at this frame (explicit -> semantic phase -> T=0 -> all static bodies).
    def _to_body_names(names):
        out = []
        for s in (names or ()):
            if s == entity:
                continue
            if s in mapping:
                if mapping[s]['kind'] == 'robot':
                    continue
                bname = mapping[s]['body_name']
            else:
                bname = str(s)
            if bname not in out:
                out.append(bname)
        return out

    support_body_names = _to_body_names(support_entities)
    if not support_body_names:
        sem_phases = (
            document.get('authoring_state', {})
            .get('spec', {})
            .get('semantic_spec', {})
            .get('entities', {})
            .get(entity, {})
            .get('phases', ())
        )
        support_body_names = _to_body_names(_resolve_phase_support_entities(sem_phases, source_frame))
    if not support_body_names:
        init_sup = document['entities'][entity].get('initial_support', {})
        support_body_names = _to_body_names(init_sup.get('support_body_names'))
    if not support_body_names:
        support_body_names = _to_body_names([
            name for name, row in mapping.items() if row.get('kind') == 'static'
        ])
    if not support_body_names:
        return dict(
            converged=False,
            entity=entity,
            source_frame=source_frame,
            support_body_names=[],
            error=dict(passed=False, reason='No valid support body available for static settling.'),
        )

    # Only `entity` settles under gravity; other free entities are frozen at their frame poses (acting as containers/supports).
    frozen_entities = []
    frozen_initial_poses = {}
    for name, cfg_row in preview_config['entities'].items():
        if name == entity:
            cfg_row['initial_support'] = dict(mode='environment', support_body_names=list(support_body_names))
        elif name in mapping and mapping[name]['kind'] == 'free':
            cfg_row['initial_support'] = dict(mode='hand_held', support_body_names=[])
            frozen_entities.append(name)
            frozen_initial_poses[name] = body_pose(preview_data, int(preview_model.body(mapping[name]['body_name']).id))

    preview_config['max_translation_correction_m'] = float(max_translation_correction_m)
    preview_config['max_rotation_correction_rad'] = float(max_rotation_correction_rad)
    preview_config['support_search_distance_m'] = max(
        float(preview_config.get('support_search_distance_m', 0.0)),
        float(max_translation_correction_m),
    )
    preview_config['allow_environment_pose_correction'] = False

    try:
        report = calibrate_initial_state(
            preview_model, preview_data, preview_config, frozen_entities=tuple(frozen_entities))
        settled_pose = body_pose(preview_data, int(preview_model.body(mapping[entity]['body_name']).id))
        dt = settled_pose[:3, 3] - anchor_pose[:3, 3]
        dr = Rotation.from_matrix(settled_pose[:3, :3] @ anchor_pose[:3, :3].T).as_rotvec()
        max_frozen_drift_m = 0.0
        max_frozen_rot_rad = 0.0
        for fname, init_pose in frozen_initial_poses.items():
            cur_pose = body_pose(preview_data, int(preview_model.body(mapping[fname]['body_name']).id))
            max_frozen_drift_m = max(max_frozen_drift_m, float(np.linalg.norm(cur_pose[:3, 3] - init_pose[:3, 3])))
            max_frozen_rot_rad = max(
                max_frozen_rot_rad,
                float(np.linalg.norm(Rotation.from_matrix(cur_pose[:3, :3] @ init_pose[:3, :3].T).as_rotvec())),
            )
        return dict(
            converged=True,
            entity=entity,
            source_frame=source_frame,
            support_body_names=support_body_names,
            frozen_entities=frozen_entities,
            max_frozen_entity_drift_m=max_frozen_drift_m,
            max_frozen_entity_rotation_rad=max_frozen_rot_rad,
            anchor_pose=anchor_pose,
            settled_pose=settled_pose,
            translation_m=dt,
            rotvec_rad=dr,
            drop_translation_m=float(np.linalg.norm(dt)),
            tilt_rotation_rad=float(np.linalg.norm(dr)),
            support=report.get('support', {}).get(entity),
            entity_correction=report.get('entity_corrections', {}).get(entity),
        )
    except InitialCalibrationError as exc:
        return dict(
            converged=False,
            entity=entity,
            source_frame=source_frame,
            support_body_names=support_body_names,
            frozen_entities=frozen_entities,
            error=exc.report(),
        )


def measure_passive_support_settling(model, document, products, mapping, records, *,
                                     drop_tolerance_m=PASSIVE_SUPPORT_DROP_TOLERANCE_M,
                                     tilt_tolerance_rad=PASSIVE_SUPPORT_TILT_TOLERANCE_RAD):
    """Gate 6 for Stage 2: verify every non-opening hand-free stationary supported phase rests stably."""
    from .trajectory_edits import frame_index

    semantic_entities = (
        document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    if not isinstance(semantic_entities, dict) or not semantic_entities:
        return dict(
            passed=True,
            drop_tolerance_m=float(drop_tolerance_m),
            tilt_tolerance_rad=float(tilt_tolerance_rad),
            phases=[],
            failures=[],
        )

    frames = np.asarray(products['frames'], dtype=int)
    first_frame = int(frames[0]) if len(frames) else 0
    phase_rows = []
    failures = []
    for entity, body in sorted(semantic_entities.items()):
        if entity not in document['entities'] or mapping.get(entity, {}).get('kind') != 'free':
            continue
        for idx, phase in enumerate(body.get('phases', ()) if isinstance(body, dict) else ()):
            if not isinstance(phase, dict):
                continue
            if phase.get('stationary') is not True:
                continue
            if len(phase.get('hand_interactions') or ()) != 0:
                continue
            supports = list(phase.get('support_entities') or ())
            if not supports:
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            start_frame, end_frame = int(bounds[0]), int(bounds[1])
            if start_frame <= 0 or start_frame <= first_frame:
                continue
            try:
                start_idx = frame_index(frames, start_frame)
            except Exception:
                continue
            res = settle_free_entity_at_frame(
                model, document, products, mapping, records, entity, start_idx,
                support_entities=supports,
                max_translation_correction_m=0.08,
                max_rotation_correction_rad=0.35,
            )
            converged = bool(res.get('converged'))
            drop_m = float(res['drop_translation_m']) if converged else None
            tilt_rad = float(res['tilt_rotation_rad']) if converged else None
            ok = bool(converged and drop_m <= drop_tolerance_m and tilt_rad <= tilt_tolerance_rad)
            row = dict(
                entity=entity,
                phase_index=idx,
                source_frames=[start_frame, end_frame],
                support_entities=supports,
                converged=converged,
                drop_translation_m=drop_m,
                tilt_rotation_rad=tilt_rad,
                max_frozen_entity_drift_m=float(res.get('max_frozen_entity_drift_m', 0.0)),
                passed=ok,
            )
            if not converged and 'error' in res:
                row['error'] = res['error']
            phase_rows.append(row)
            if not ok:
                fail_row = dict(
                    entity=entity,
                    phase_index=idx,
                    source_frames=[start_frame, end_frame],
                    support_entities=supports,
                    converged=converged,
                    drop_translation_m=drop_m,
                    tilt_rotation_rad=tilt_rad,
                    hint=(
                        "Use propose_object_clearance with kind='propose_support_settle' on this stationary window "
                        "BEFORE pose_interpolations into start_frame."
                    ),
                )
                if not converged and 'error' in res:
                    fail_row['error'] = res['error']
                failures.append(fail_row)

    return dict(
        passed=not failures,
        drop_tolerance_m=float(drop_tolerance_m),
        tilt_tolerance_rad=float(tilt_tolerance_rad),
        phases=phase_rows,
        failures=failures,
    )


def synchronize_settled_object_tracks(model, document, products, mapping, records, meshes_info=None):
    """Synchronize products['fit']['T_world_object'] in-place using pure-object T=0 settling."""
    from scene_adapter.settled_reference import synchronize_formal_reset

    obj_preview, settled_state = _object_settling_preview(
        model, document, products, mapping, records, meshes_info, return_settled=True)
    if settled_state is not None:
        settled_model, settled_data, settled_config = settled_state
        sync_report = synchronize_formal_reset(
            settled_model, settled_data, document, products, mapping, settled_config)
        return True, obj_preview, settled_state, sync_report
    return False, obj_preview, None, {}


def measure_grasped_object_kinematics(document, products, mapping, *, settled_state=None):
    """Validate that grasped free objects stay within physical linear/angular kinematics limits."""
    from scipy.spatial.transform import Rotation
    from scene_adapter.settled_reference import synchronize_formal_reset
    from .trajectory_edits import frame_index

    limits = dict(
        max_linear_speed_m_s=1.4,
        max_linear_acceleration_m_s2=32.0,
        max_angular_speed_rad_s=3.8,
        max_angular_acceleration_rad_s2=90.0,
    )
    semantic_entities = (
        document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    if not isinstance(semantic_entities, dict) or not semantic_entities:
        return dict(passed=True, limits=limits, phases=[], failures=[])

    sim_fit = {**products['fit'], 'T_world_object': products['fit']['T_world_object'].copy()}
    sim_products = {**products, 'fit': sim_fit}
    if settled_state is not None:
        settled_model, settled_data, settled_config = settled_state
        try:
            synchronize_formal_reset(settled_model, settled_data, document, sim_products, mapping, settled_config)
        except Exception:
            pass

    frames = np.asarray(products['frames'], dtype=int)
    times = np.asarray(products['time_s'], dtype=float)
    ids = list(map(str, sim_fit['object_ids']))
    dt_full = np.diff(times)
    valid_clock = bool(len(dt_full) and np.all(dt_full > 0.))
    midpoint_full = ((dt_full[1:] + dt_full[:-1]) / 2.)[:, None] if len(dt_full) >= 2 else None
    phase_rows = []
    failures = []
    for entity, body in sorted(semantic_entities.items()):
        if entity not in document['entities'] or mapping.get(entity, {}).get('kind') != 'free':
            continue
        asset_id = document['entities'][entity]['asset_id']
        if asset_id not in ids or not valid_clock:
            continue
        track = sim_fit['T_world_object'][ids.index(asset_id)]
        # Compute full-timeline 1st/2nd derivatives first so boundary kinks between adjacent grasp phases are captured.
        lin_vel_full = np.diff(track[:, :3, 3], axis=0) / dt_full[:, None]
        lin_speed_full = np.linalg.norm(lin_vel_full, axis=1)
        orientations_full = Rotation.from_matrix(track[:, :3, :3])
        ang_vel_full = (orientations_full[1:] * orientations_full[:-1].inv()).as_rotvec() / dt_full[:, None]
        ang_speed_full = np.linalg.norm(ang_vel_full, axis=1)
        if midpoint_full is not None:
            lin_acc_full = np.linalg.norm(np.diff(lin_vel_full, axis=0) / midpoint_full, axis=1)
            ang_acc_full = np.linalg.norm(np.diff(ang_vel_full, axis=0) / midpoint_full, axis=1)
        else:
            lin_acc_full = np.zeros(0, dtype=float)
            ang_acc_full = np.zeros(0, dtype=float)

        # Merge contiguous airborne-held (grasp/support/bimanual_grasp/regrasp) phases on the same entity before slicing peaks.
        from library.phase_interactions import AIRBORNE_ROLES
        grasp_spans = []
        for idx, phase in enumerate(body.get('phases', ()) if isinstance(body, dict) else ()):
            if not isinstance(phase, dict):
                continue
            interactions = phase.get('hand_interactions') or ()
            if not any(isinstance(row, dict) and row.get('role') in AIRBORNE_ROLES for row in interactions):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            try:
                start = frame_index(frames, int(bounds[0]))
                end = frame_index(frames, int(bounds[1]))
            except Exception:
                continue
            if end <= start:
                continue
            if grasp_spans and start <= grasp_spans[-1][1] + 1:
                grasp_spans[-1] = (grasp_spans[-1][0], max(grasp_spans[-1][1], end), [*grasp_spans[-1][2], idx])
            else:
                grasp_spans.append((start, end, [idx]))

        for start, end, p_indices in grasp_spans:
            s_vel = max(0, start - 1)
            e_vel = min(len(lin_speed_full), end + 1)
            lin_speed = lin_speed_full[s_vel:e_vel]
            ang_speed = ang_speed_full[s_vel:e_vel]
            # Acceleration slice covers boundary handoff triples (start-1,start,start+1) through (end-1,end,end+1).
            s_acc = max(0, start - 1)
            e_acc = min(len(lin_acc_full), end)
            lin_acc = lin_acc_full[s_acc:e_acc] if len(lin_acc_full) else np.zeros(0, dtype=float)
            ang_acc = ang_acc_full[s_acc:e_acc] if len(lin_acc_full) else np.zeros(0, dtype=float)
            def _merge_index_ranges(indices, base_idx, span_len):
                spans = []
                for rel_i in indices:
                    lo_i = max(0, min(len(frames) - 1, int(base_idx + rel_i)))
                    hi_i = max(lo_i, min(len(frames) - 1, int(base_idx + rel_i + span_len - 1)))
                    f0, f1 = int(frames[lo_i]), int(frames[hi_i])
                    if spans and lo_i <= spans[-1][2] + 1:
                        spans[-1] = (spans[-1][0], max(spans[-1][1], f1), max(spans[-1][2], hi_i))
                    else:
                        spans.append((f0, f1, hi_i))
                return [[a, b] for a, b, _ in spans]

            measures = dict(
                max_linear_speed_m_s=(lin_speed, s_vel, 2, 'translation'),
                max_linear_acceleration_m_s2=(lin_acc, s_acc, 3, 'translation'),
                max_angular_speed_rad_s=(ang_speed, s_vel, 2, 'rotation'),
                max_angular_acceleration_rad_s2=(ang_acc, s_acc, 3, 'rotation'),
            )
            phase_row = dict(
                entity=entity,
                phase_index=p_indices[0],
                phase_indices=p_indices,
                source_frames=[int(frames[start]), int(frames[end])],
            )
            phase_failed = False
            channel_ranges = {'translation': [], 'rotation': []}
            for metric, (vals, base_idx, span_len, channel) in measures.items():
                peak = float(vals.max(initial=0.))
                phase_row[metric] = peak
                limit = limits[metric]
                if peak > limit and len(vals):
                    phase_failed = True
                    worst = int(np.argmax(vals))
                    over_indices = [int(k) for k in np.flatnonzero(vals > limit)]
                    ranges = _merge_index_ranges(over_indices, base_idx, span_len)
                    channel_ranges[channel].extend(ranges)
                    failures.append(dict(
                        entity=entity,
                        phase_index=p_indices[0],
                        phase_indices=p_indices,
                        source_frames=[int(frames[start]), int(frames[end])],
                        metric=metric,
                        channel=channel,
                        measured=peak,
                        limit=limit,
                        worst_source_frames=[int(f) for f in frames[base_idx + worst:base_idx + worst + span_len]],
                        violating_sample_count=len(over_indices),
                        violating_frame_ranges=ranges,
                    ))

            def _union_frame_ranges(raw_ranges):
                if not raw_ranges:
                    return []
                ordered = sorted((int(a), int(b)) for a, b in raw_ranges)
                merged = [list(ordered[0])]
                for a, b in ordered[1:]:
                    if a <= merged[-1][1] + 1:
                        merged[-1][1] = max(merged[-1][1], b)
                    else:
                        merged.append([a, b])
                return merged

            trans_ranges = _union_frame_ranges(channel_ranges['translation'])
            rot_ranges = _union_frame_ranges(channel_ranges['rotation'])
            phase_row['channel_status'] = dict(
                translation_passed=not trans_ranges,
                rotation_passed=not rot_ranges,
                translation_violating_ranges=trans_ranges,
                rotation_violating_ranges=rot_ranges,
            )
            phase_row['passed'] = not phase_failed
            phase_rows.append(phase_row)
    return dict(passed=not failures, limits=limits, phases=phase_rows, failures=failures)


def _macro_axis_excursion(points_3d, axis_unit, sigma_frames, hysteresis_m=0.008):
    """White-box low-frequency excursion & reversal count along a unit axis (separates strokes from 30 Hz jitter)."""
    from .trajectory_edits import gaussian_smooth_array

    pts = np.asarray(points_3d, dtype=float)
    if len(pts) < 2:
        return 0.0, 0
    proj = (pts - pts[0]) @ np.asarray(axis_unit, dtype=float)
    trend = gaussian_smooth_array(proj, sigma_frames) if len(proj) >= 4 and sigma_frames > 0.0 else proj
    extrema = [float(trend[0])]
    direction = 0
    candidate = float(trend[0])
    for val in trend[1:]:
        v = float(val)
        if direction == 0:
            if v - extrema[-1] >= hysteresis_m:
                direction = 1
                candidate = v
            elif extrema[-1] - v >= hysteresis_m:
                direction = -1
                candidate = v
        elif direction > 0:
            if v > candidate:
                candidate = v
            elif candidate - v >= hysteresis_m:
                extrema.append(candidate)
                direction = -1
                candidate = v
        else:
            if v < candidate:
                candidate = v
            elif v - candidate >= hysteresis_m:
                extrema.append(candidate)
                direction = 1
                candidate = v
    if direction != 0:
        extrema.append(candidate)
    if len(extrema) < 2:
        span = float(np.ptp(trend)) if len(trend) else 0.0
        return (span if span >= hysteresis_m else 0.0), 0
    excursion = float(sum(abs(b - a) for a, b in zip(extrema[:-1], extrema[1:], strict=True)))
    reversals = max(0, len(extrema) - 2)
    return excursion, reversals


def _distal_principal_endpoints(mesh_info):
    """Return generic local-frame endpoints along the mesh principal axis (task-agnostic lever-arm probes)."""
    if not isinstance(mesh_info, dict):
        return []
    bounds = mesh_info.get('local_bounds_m')
    axes = mesh_info.get('principal_axes_local')
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
        return []
    bmin = np.asarray(bounds[0], dtype=float)
    bmax = np.asarray(bounds[1], dtype=float)
    if bmin.shape != (3,) or bmax.shape != (3,) or float(np.linalg.norm(bmax - bmin)) < 0.02:
        return []
    center = 0.5 * (bmin + bmax)
    if isinstance(axes, (list, tuple)) and len(axes) == 3:
        u0 = np.asarray([row[0] for row in axes], dtype=float)
        nrm = float(np.linalg.norm(u0))
        u0 = u0 / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0])
    else:
        ext = bmax - bmin
        u0 = np.zeros(3, dtype=float)
        u0[int(np.argmax(ext))] = 1.0
    corners = np.array([[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])], dtype=float)
    s = (corners - center) @ u0
    p_neg = center + float(s.min()) * u0
    p_pos = center + float(s.max()) * u0
    return [p_neg, p_pos]


def _compute_track_motion_fidelity(cur_track, raw_track, active_indices, dt_median, *, mesh_info=None, neighbor_tracks=None):
    """Compute white-box origin + distal-point path retention and macro reciprocating excursion."""
    idx = np.asarray(active_indices, dtype=int)
    if len(idx) < 3:
        return None
    cur_sub = cur_track[idx]
    raw_sub = raw_track[idx]
    sigma_trend = max(1.0, min(3.0, 0.05 / max(float(dt_median), 1e-3)))

    def _path_len(pts):
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) >= 2 else 0.0

    def _dominant_axis(pts):
        centered = pts - pts.mean(axis=0, keepdims=True)
        if float(np.linalg.norm(centered)) < 1e-6:
            return np.array([1.0, 0.0, 0.0])
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return vt[0]

    def _world_pt(track, local_pt):
        return np.einsum('nij,j->ni', track[:, :3, :3], local_pt) + track[:, :3, 3]

    def _summarize_pair(cur_pts, raw_pts):
        raw_len = _path_len(raw_pts)
        cur_len = _path_len(cur_pts)
        axis = _dominant_axis(raw_pts)
        raw_exc, raw_rev = _macro_axis_excursion(raw_pts, axis, sigma_trend)
        cur_exc, cur_rev = _macro_axis_excursion(cur_pts, axis, sigma_trend)
        return dict(
            raw_path_m=raw_len,
            authored_path_m=cur_len,
            path_retention_ratio=(cur_len / raw_len) if raw_len > 0.005 else None,
            raw_macro_excursion_m=raw_exc,
            authored_macro_excursion_m=cur_exc,
            macro_excursion_retention_ratio=(cur_exc / raw_exc) if raw_exc > 0.008 else None,
            raw_reversals=int(raw_rev),
            authored_reversals=int(cur_rev),
        )

    origin_world = _summarize_pair(cur_sub[:, :3, 3], raw_sub[:, :3, 3])
    out = dict(
        origin_path_length_raw_m=origin_world['raw_path_m'],
        origin_path_length_authored_m=origin_world['authored_path_m'],
        origin_path_retention_ratio=origin_world['path_retention_ratio'],
        dominant_axis_excursion_raw_m=origin_world['raw_macro_excursion_m'],
        dominant_axis_excursion_authored_m=origin_world['authored_macro_excursion_m'],
        dominant_axis_excursion_retention_ratio=origin_world['macro_excursion_retention_ratio'],
        turning_points_raw=origin_world['raw_reversals'],
        turning_points_authored=origin_world['authored_reversals'],
    )
    endpoints = _distal_principal_endpoints(mesh_info)
    if endpoints:
        distal_stats = [_summarize_pair(_world_pt(cur_sub, pt), _world_pt(raw_sub, pt)) for pt in endpoints]
        ratios = [s['path_retention_ratio'] for s in distal_stats if s['path_retention_ratio'] is not None]
        if ratios:
            worst_i = int(np.argmin(ratios))
            out['distal_min_path_retention_ratio'] = float(ratios[worst_i])
            out['distal_path_length_raw_m'] = distal_stats[worst_i]['raw_path_m']
            out['distal_path_length_authored_m'] = distal_stats[worst_i]['authored_path_m']

    if neighbor_tracks:
        best_nb = None
        best_min_dist = 0.25
        for nb_name, (nb_cur, nb_raw) in neighbor_tracks.items():
            nb_raw_sub = nb_raw[idx]
            probe_pts = [raw_sub[:, :3, 3]] + ([_world_pt(raw_sub, pt) for pt in endpoints] if endpoints else [])
            min_d = min(float(np.linalg.norm(p - nb_raw_sub[:, :3, 3], axis=1).min()) for p in probe_pts)
            if min_d < best_min_dist:
                best_min_dist = min_d
                best_nb = (nb_name, nb_cur[idx], nb_raw_sub)
        if best_nb is not None:
            nb_name, nb_cur_sub, nb_raw_sub = best_nb

            def _in_nb_frame(pts_world, nb_tr):
                rel = pts_world - nb_tr[:, :3, 3]
                return np.einsum('nji,nj->ni', nb_tr[:, :3, :3], rel)

            rel_origin = _summarize_pair(
                _in_nb_frame(cur_sub[:, :3, 3], nb_cur_sub),
                _in_nb_frame(raw_sub[:, :3, 3], nb_raw_sub),
            )
            rel_entry = dict(
                reference_entity=nb_name,
                origin_path_length_raw_m=rel_origin['raw_path_m'],
                origin_path_length_authored_m=rel_origin['authored_path_m'],
                origin_path_retention_ratio=rel_origin['path_retention_ratio'],
                macro_excursion_retention_ratio=rel_origin['macro_excursion_retention_ratio'],
                turning_points_raw=rel_origin['raw_reversals'],
                turning_points_authored=rel_origin['authored_reversals'],
            )
            if endpoints:
                raw_ep_world = [_world_pt(raw_sub, pt) for pt in endpoints]
                ep_dists = [float(np.median(np.linalg.norm(w - nb_raw_sub[:, :3, 3], axis=1))) for w in raw_ep_world]
                work_i = int(np.argmin(ep_dists))
                rel_work = _summarize_pair(
                    _in_nb_frame(_world_pt(cur_sub, endpoints[work_i]), nb_cur_sub),
                    _in_nb_frame(raw_ep_world[work_i], nb_raw_sub),
                )
                rel_entry['working_end_path_length_raw_m'] = rel_work['raw_path_m']
                rel_entry['working_end_path_length_authored_m'] = rel_work['authored_path_m']
                rel_entry['working_end_path_retention_ratio'] = rel_work['path_retention_ratio']
                rel_entry['working_end_macro_excursion_retention_ratio'] = rel_work['macro_excursion_retention_ratio']
                rel_entry['working_end_turning_points_raw'] = rel_work['raw_reversals']
                rel_entry['working_end_turning_points_authored'] = rel_work['authored_reversals']
            out['relative_to_nearest_free_entity'] = rel_entry
    return out


def _hand_joint_region(joint_name):
    """Map an arbitrary hand joint name to an embodiment-agnostic finger/palm region bucket."""
    low = str(joint_name or '').lower()
    for region in ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm'):
        if region in low:
            return region
    if 'little' in low:
        return 'pinky'
    return 'other'


def _wrist_smoothness_stats(pos, dt_med):
    """Compute finite-difference 2nd-derivative (m/s^2) and jerk (m/s^3) p95/max for a wrist position sequence."""
    arr = np.asarray(pos, dtype=float)
    dt = max(float(dt_med), 1e-4)
    out = dict(
        d2_p95_m_s2=0.0,
        d2_max_m_s2=0.0,
        jerk_p95_m_s3=0.0,
        jerk_max_m_s3=0.0,
    )
    if arr.ndim != 2 or len(arr) < 3:
        return out
    d2 = np.linalg.norm(np.diff(arr, n=2, axis=0), axis=1) / (dt * dt)
    out['d2_p95_m_s2'] = float(np.percentile(d2, 95))
    out['d2_max_m_s2'] = float(d2.max())
    if len(arr) >= 4:
        jerk = np.linalg.norm(np.diff(arr, n=3, axis=0), axis=1) / (dt ** 3)
        out['jerk_p95_m_s3'] = float(np.percentile(jerk, 95))
        out['jerk_max_m_s3'] = float(jerk.max())
    return out


def _split_contiguous_runs(indices):
    """Split a sorted integer index list into maximal contiguous runs."""
    if not indices:
        return []
    runs = []
    start = prev = int(indices[0])
    cur = [start]
    for raw in indices[1:]:
        idx = int(raw)
        if idx == prev + 1:
            cur.append(idx)
        else:
            runs.append(cur)
            cur = [idx]
        prev = idx
    runs.append(cur)
    return runs


def _wrist_smoothness_stats_on_runs(pos, runs, dt):
    """Compute pooled finite-difference acceleration/jerk stats across contiguous index runs (length >= 3)."""
    d2_parts = []
    jerk_parts = []
    dt = max(float(dt), 1e-4)
    for run in runs:
        if len(run) < 3:
            continue
        arr = np.asarray(pos[run], dtype=float)
        d2_parts.append(np.linalg.norm(np.diff(arr, n=2, axis=0), axis=1) / (dt * dt))
        if len(run) >= 4:
            jerk_parts.append(np.linalg.norm(np.diff(arr, n=3, axis=0), axis=1) / (dt ** 3))
    if not d2_parts:
        return None
    d2 = np.concatenate(d2_parts)
    out = dict(
        d2_p95_m_s2=float(np.percentile(d2, 95)),
        d2_max_m_s2=float(d2.max()),
        jerk_p95_m_s3=0.0,
        jerk_max_m_s3=0.0,
    )
    if jerk_parts:
        jk = np.concatenate(jerk_parts)
        out['jerk_p95_m_s3'] = float(np.percentile(jk, 95))
        out['jerk_max_m_s3'] = float(jk.max())
    return out


VIDEO_CONFIDENCE_MIN = 0.25


def measure_hand_video_fidelity(document, products, *, semantic_spec=None):
    """Post-merge hand fidelity scorecard vs frozen raw video (contiguous segments, worst finger region, smoothness, confidence)."""
    from scipy.spatial.transform import Rotation
    from .trajectory_edits import frame_index

    frames = np.asarray(products.get('frames', ()), dtype=int)
    times = np.asarray(products.get('time_s', ()), dtype=float)
    dt_median = float(np.median(np.diff(times))) if len(times) >= 2 else (1.0 / 30.0)
    if semantic_spec is None:
        semantic_spec = (
            document.get('authoring_state', {})
            .get('spec', {})
            .get('semantic_spec', {})
        )
    semantic_entities = semantic_spec.get('entities', {}) if isinstance(semantic_spec, dict) else {}

    hand_report = {}
    for side, hand in sorted((products.get('hands') or {}).items()):
        cur = hand.get('wrist')
        raw = hand.get('wrist_raw_video')
        if cur is None or raw is None or cur.shape != raw.shape or not len(cur) or not len(frames):
            continue
        T = len(cur)
        cur_p = cur[:, :3, 3]
        raw_p = raw[:, :3, 3]
        pos_err = np.linalg.norm(cur_p - raw_p, axis=1)
        rot_err = Rotation.from_matrix(cur[:, :3, :3] @ raw[:, :3, :3].transpose(0, 2, 1)).magnitude()
        worst_i = int(np.argmax(pos_err))

        q_cur = hand.get('q')
        q_raw = hand.get('q_video')
        if q_raw is None:
            q_raw = hand.get('q_raw_retarget')
        has_q = (
            q_cur is not None and q_raw is not None
            and np.asarray(q_cur).shape == np.asarray(q_raw).shape
            and np.asarray(q_cur).ndim == 2
            and np.asarray(q_cur).shape[0] == T
            and np.asarray(q_cur).shape[1] > 0
        )
        if has_q:
            q_cur_arr = np.asarray(q_cur, dtype=float)
            q_raw_arr = np.asarray(q_raw, dtype=float)
            dq_deg = np.degrees(np.abs(q_cur_arr - q_raw_arr))
            per_frame_q_rms_deg = np.sqrt(np.mean(dq_deg * dq_deg, axis=1))
            jnames = list(hand.get('joint_names') or ())
            region_cols = {}
            for col in range(q_cur_arr.shape[1]):
                rname = _hand_joint_region(jnames[col] if col < len(jnames) else '')
                region_cols.setdefault(rname, []).append(col)
        else:
            q_cur_arr = q_raw_arr = dq_deg = per_frame_q_rms_deg = None
            jnames = []
            region_cols = {}

        conf = hand.get('confidence')
        conf_arr = None
        if conf is not None:
            c_np = np.asarray(conf, dtype=float).reshape(-1)
            if len(c_np) == T and np.isfinite(c_np).any():
                conf_arr = c_np

        # Derive category-free contiguous semantic segments: approach / active(_k) / idle_between(_k) / withdrawal / idle_all.
        active_set = set()
        if isinstance(semantic_entities, dict):
            for ent_spec in semantic_entities.values():
                if not isinstance(ent_spec, dict):
                    continue
                for phase in (ent_spec.get('phases') or ()):
                    if not isinstance(phase, dict):
                        continue
                    if not any(
                        isinstance(hi, dict) and hi.get('hand') == side
                        for hi in (phase.get('hand_interactions') or ())
                    ):
                        continue
                    bounds = phase.get('source_frames')
                    if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                        try:
                            s_i = frame_index(frames, int(bounds[0]))
                            e_i = frame_index(frames, int(bounds[1]))
                            if e_i >= s_i:
                                active_set.update(range(s_i, e_i + 1))
                        except Exception:
                            continue

        seg_indices = {}
        if active_set:
            first_act = min(active_set)
            last_act = max(active_set)
            if first_act > 0:
                seg_indices['approach'] = list(range(0, first_act))
            act_runs = _split_contiguous_runs(sorted(active_set))
            if len(act_runs) == 1:
                seg_indices['active'] = act_runs[0]
            else:
                for k, run in enumerate(act_runs):
                    seg_indices[f'active_{k}'] = run
            between = [i for i in range(first_act, last_act + 1) if i not in active_set]
            if between:
                btw_runs = _split_contiguous_runs(between)
                if len(btw_runs) == 1:
                    seg_indices['idle_between'] = btw_runs[0]
                else:
                    for k, run in enumerate(btw_runs):
                        seg_indices[f'idle_between_{k}'] = run
            if last_act < T - 1:
                seg_indices['withdrawal'] = list(range(last_act + 1, T))
        else:
            seg_indices['idle_all'] = list(range(T))

        segments = {}
        for seg_name, idxs in seg_indices.items():
            idx_arr = np.asarray(idxs, dtype=int)
            seg_row = dict(
                frames=[int(frames[idx_arr[0]]), int(frames[idx_arr[-1]])],
                count=int(len(idx_arr)),
            )
            if conf_arr is not None:
                c_seg = conf_arr[idx_arr]
                finite_c = c_seg[np.isfinite(c_seg)]
                seg_row['median_confidence'] = round(float(np.median(finite_c)), 3) if len(finite_c) else None
                valid_mask = np.isfinite(c_seg) & (c_seg >= VIDEO_CONFIDENCE_MIN)
                eval_idx = idx_arr[valid_mask]
                seg_row['valid_frame_count'] = int(len(eval_idx))
                seg_row['valid_frame_ratio'] = round(float(len(eval_idx)) / float(len(idx_arr)), 3)
                seg_row['unmeasured'] = bool(len(eval_idx) == 0)
            else:
                eval_idx = idx_arr
                seg_row['valid_frame_count'] = int(len(eval_idx))
                seg_row['valid_frame_ratio'] = 1.0
                seg_row['unmeasured'] = False

            if seg_row['unmeasured']:
                segments[seg_name] = seg_row
                continue

            seg_pos = pos_err[eval_idx]
            seg_rot = rot_err[eval_idx]
            seg_w_i = int(eval_idx[int(np.argmax(seg_pos))])
            seg_row.update(
                median_pos_dev_mm=round(float(np.median(seg_pos)) * 1000.0, 2),
                p95_pos_dev_mm=round(float(np.percentile(seg_pos, 95)) * 1000.0, 2),
                max_pos_dev_mm=round(float(seg_pos.max()) * 1000.0, 2),
                worst_source_frame=int(frames[seg_w_i]),
                median_rot_dev_deg=round(float(np.degrees(np.median(seg_rot))), 2),
                max_rot_dev_deg=round(float(np.degrees(seg_rot.max())), 2),
            )

            eval_runs = _split_contiguous_runs(eval_idx.tolist())
            if len(eval_idx) >= 2:
                vid_path_m = 0.0
                cur_path_m = 0.0
                for run in eval_runs:
                    if len(run) >= 2:
                        r_arr = np.asarray(run, dtype=int)
                        vid_path_m += float(np.linalg.norm(np.diff(raw_p[r_arr], axis=0), axis=1).sum())
                        cur_path_m += float(np.linalg.norm(np.diff(cur_p[r_arr], axis=0), axis=1).sum())
                vid_disp_vec = raw_p[eval_idx[-1]] - raw_p[eval_idx[0]]
                cur_disp_vec = cur_p[eval_idx[-1]] - cur_p[eval_idx[0]]
                vid_disp_m = float(np.linalg.norm(vid_disp_vec))
                cur_disp_m = float(np.linalg.norm(cur_disp_vec))
                seg_row['video_path_mm'] = round(vid_path_m * 1000.0, 2)
                seg_row['authored_path_mm'] = round(cur_path_m * 1000.0, 2)
                seg_row['path_ratio'] = round(cur_path_m / vid_path_m, 3) if vid_path_m >= 0.03 else None
                seg_row['video_displacement_mm'] = round(vid_disp_m * 1000.0, 2)
                seg_row['authored_displacement_mm'] = round(cur_disp_m * 1000.0, 2)
                seg_row['displacement_ratio'] = round(cur_disp_m / vid_disp_m, 3) if vid_disp_m >= 0.03 else None
                seg_row['direction_cosine'] = (
                    round(float(np.dot(cur_disp_vec, vid_disp_vec) / (cur_disp_m * vid_disp_m)), 3)
                    if (vid_disp_m >= 0.02 and cur_disp_m >= 0.02)
                    else None
                )
                sm_cur = _wrist_smoothness_stats_on_runs(cur_p, eval_runs, dt_median)
                sm_vid = _wrist_smoothness_stats_on_runs(raw_p, eval_runs, dt_median)
                if sm_cur is not None and sm_vid is not None:
                    seg_row['wrist_d2_p95_m_s2'] = round(sm_cur['d2_p95_m_s2'], 3)
                    seg_row['video_wrist_d2_p95_m_s2'] = round(sm_vid['d2_p95_m_s2'], 3)
                    seg_row['wrist_jerk_p95_m_s3'] = round(sm_cur['jerk_p95_m_s3'], 2)
                    seg_row['video_wrist_jerk_p95_m_s3'] = round(sm_vid['jerk_p95_m_s3'], 2)

            if has_q:
                seg_dq = dq_deg[eval_idx]
                seg_rms = per_frame_q_rms_deg[eval_idx]
                seg_row['median_joint_rms_dev_deg'] = round(float(np.median(seg_rms)), 2)
                seg_row['max_joint_dev_deg'] = round(float(seg_dq.max()), 2)
                if len(eval_idx) >= 2:
                    vid_span_deg = np.degrees(np.ptp(q_raw_arr[eval_idx], axis=0))
                    cur_span_deg = np.degrees(np.ptp(q_cur_arr[eval_idx], axis=0))
                    vid_p90 = float(np.percentile(vid_span_deg, 90))
                    cur_p90 = float(np.percentile(cur_span_deg, 90))
                    seg_row['video_q_span_p90_deg'] = round(vid_p90, 2)
                    seg_row['authored_q_span_p90_deg'] = round(cur_p90, 2)
                    seg_row['q_variation_ratio'] = round(cur_p90 / vid_p90, 3) if vid_p90 >= 8.0 else None
                reg_med = {}
                reg_max = {}
                worst_reg = None
                for rname, cols in sorted(region_cols.items()):
                    r_dq = seg_dq[:, cols]
                    r_med_rms = float(np.median(np.sqrt(np.mean(r_dq ** 2, axis=1))))
                    r_max_per_f = np.max(r_dq, axis=1)
                    peak_flat = int(np.argmax(r_dq))
                    pf_i, pj_i = divmod(peak_flat, len(cols))
                    r_peak_deg = float(r_dq[pf_i, pj_i])
                    r_peak_col = cols[pj_i]
                    r_peak_joint = jnames[r_peak_col] if r_peak_col < len(jnames) else f'joint_{r_peak_col}'
                    r_peak_frame = int(frames[eval_idx[pf_i]])
                    r_exc30_s = round(float(np.sum(r_max_per_f >= 30.0) * dt_median), 3)
                    reg_med[rname] = round(r_med_rms, 2)
                    reg_max[rname] = round(r_peak_deg, 2)
                    cand_w = dict(
                        region=rname,
                        median_rms_dev_deg=round(r_med_rms, 2),
                        max_joint_dev_deg=round(r_peak_deg, 2),
                        peak_joint=r_peak_joint,
                        peak_source_frame=r_peak_frame,
                        exceed_30deg_duration_s=r_exc30_s,
                    )
                    if worst_reg is None or (r_peak_deg, r_med_rms) > (
                        worst_reg['max_joint_dev_deg'], worst_reg['median_rms_dev_deg']
                    ):
                        worst_reg = cand_w
                seg_row['region_median_dev_deg'] = reg_med
                seg_row['region_max_dev_deg'] = reg_max
                if worst_reg is not None:
                    seg_row['worst_region'] = worst_reg
            segments[seg_name] = seg_row

        sm_full_cur = _wrist_smoothness_stats(cur_p, dt_median)
        sm_full_vid = _wrist_smoothness_stats(raw_p, dt_median)
        end_conf = None
        end_unmeasured = False
        if conf_arr is not None:
            if np.isfinite(conf_arr[-1]):
                end_conf = round(float(conf_arr[-1]), 3)
                end_unmeasured = bool(end_conf < VIDEO_CONFIDENCE_MIN)
            else:
                end_unmeasured = True
        end_pose = dict(
            frame=int(frames[-1]),
            in_active_phase=bool((T - 1) in active_set),
            unmeasured=end_unmeasured,
        )
        if conf_arr is not None:
            end_pose['confidence'] = end_conf
        if not end_unmeasured:
            end_pose['wrist_pos_dev_mm'] = round(float(pos_err[-1]) * 1000.0, 2)
            end_pose['wrist_rot_dev_deg'] = round(float(np.degrees(rot_err[-1])), 2)
            if has_q:
                end_pose['joint_rms_dev_deg'] = round(float(per_frame_q_rms_deg[-1]), 2)
                end_pose['joint_max_dev_deg'] = round(float(dq_deg[-1].max()), 2)
                end_worst = None
                for rname, cols in sorted(region_cols.items()):
                    r_end = dq_deg[-1, cols]
                    r_rms = float(np.sqrt(np.mean(r_end ** 2)))
                    pj_i = int(np.argmax(r_end))
                    r_peak = float(r_end[pj_i])
                    p_col = cols[pj_i]
                    p_jname = jnames[p_col] if p_col < len(jnames) else f'joint_{p_col}'
                    cand_ew = dict(
                        region=rname,
                        rms_dev_deg=round(r_rms, 2),
                        max_joint_dev_deg=round(r_peak, 2),
                        peak_joint=p_jname,
                    )
                    if end_worst is None or (r_peak, r_rms) > (
                        end_worst['max_joint_dev_deg'], end_worst['rms_dev_deg']
                    ):
                        end_worst = cand_ew
                if end_worst is not None:
                    end_pose['worst_region'] = end_worst

        entry = dict(
            max_position_deviation_m=float(pos_err[worst_i]),
            median_position_deviation_m=float(np.median(pos_err)),
            worst_source_frame=int(frames[worst_i]),
            max_rotation_deviation_rad=float(rot_err.max()),
            smoothness=dict(
                wrist_d2_p95_m_s2=round(sm_full_cur['d2_p95_m_s2'], 3),
                video_wrist_d2_p95_m_s2=round(sm_full_vid['d2_p95_m_s2'], 3),
                wrist_jerk_p95_m_s3=round(sm_full_cur['jerk_p95_m_s3'], 2),
                video_wrist_jerk_p95_m_s3=round(sm_full_vid['jerk_p95_m_s3'], 2),
            ),
            end_pose=end_pose,
            segments=segments,
        )
        if has_q:
            entry['median_joint_rms_dev_deg'] = round(float(np.median(per_frame_q_rms_deg)), 2)
            entry['max_joint_dev_deg'] = round(float(dq_deg.max()), 2)
            entry['finger_median_dev_deg'] = {
                rname: round(float(np.median(np.sqrt(np.mean(dq_deg[:, cols] ** 2, axis=1)))), 2)
                for rname, cols in sorted(region_cols.items())
            }
        hand_report[side] = entry
    return hand_report


def measure_hand_trajectory_diff(before_products, after_products, *, pos_tol_m=1e-5, rot_tol_rad=1e-4, q_tol_rad=1e-4):
    """Compare compiled before vs after hand wrist/joint trajectories and report exact modified scope per hand."""
    from scipy.spatial.transform import Rotation

    frames = np.asarray(after_products.get('frames', before_products.get('frames', ())), dtype=int)
    before_hands = (before_products or {}).get('hands') or {}
    after_hands = (after_products or {}).get('hands') or {}
    report = {}
    for side in sorted(set(before_hands) & set(after_hands)):
        bh = before_hands[side]
        ah = after_hands[side]
        bw = bh.get('wrist')
        aw = ah.get('wrist')
        bq = bh.get('q')
        aq = ah.get('q')
        if bw is None or aw is None or bw.shape != aw.shape or not len(frames):
            continue
        pos_diff = np.linalg.norm(aw[:, :3, 3] - bw[:, :3, 3], axis=1)
        rot_diff = Rotation.from_matrix(aw[:, :3, :3] @ bw[:, :3, :3].transpose(0, 2, 1)).magnitude()
        wrist_mask = (pos_diff > pos_tol_m) | (rot_diff > rot_tol_rad)
        if bq is not None and aq is not None and np.asarray(bq).shape == np.asarray(aq).shape and np.asarray(bq).size > 0:
            q_abs = np.abs(np.asarray(aq, dtype=float) - np.asarray(bq, dtype=float))
            q_max = np.max(q_abs, axis=1)
            q_mask = q_max > q_tol_rad
            jnames = list(ah.get('joint_names') or bh.get('joint_names') or ())
            mod_regions = sorted({
                _hand_joint_region(jnames[c] if c < len(jnames) else '')
                for c in range(q_abs.shape[1])
                if float(q_abs[:, c].max()) > q_tol_rad
            })
        else:
            q_max = np.zeros(len(frames), dtype=float)
            q_mask = np.zeros(len(frames), dtype=bool)
            mod_regions = []
        any_mask = wrist_mask | q_mask
        mod_idx = np.flatnonzero(any_mask).tolist()
        spans = [[int(frames[r[0]]), int(frames[r[-1]])] for r in _split_contiguous_runs(mod_idx)]
        report[side] = dict(
            modified=bool(mod_idx),
            modified_frames=[int(frames[mod_idx[0]]), int(frames[mod_idx[-1]])] if mod_idx else None,
            modified_spans=spans,
            modified_frame_count=int(len(mod_idx)),
            wrist_modified=bool(np.any(wrist_mask)),
            fingers_modified=bool(np.any(q_mask)),
            modified_regions=mod_regions,
            max_wrist_pos_diff_mm=round(float(pos_diff.max()) * 1000.0, 3),
            max_wrist_rot_diff_deg=round(float(np.degrees(rot_diff.max())), 3),
            max_joint_diff_deg=round(float(np.degrees(q_max.max())), 3),
            _modified_source_frames=[int(frames[i]) for i in mod_idx],
        )
    return report


def measure_video_deviation(document, products, mapping, *, meshes=None):
    """Read-only diagnostic reporting how far authored free objects and wrists deviate from raw video tracks."""
    from scipy.spatial.transform import Rotation
    from .trajectory_edits import frame_index

    frames = np.asarray(products.get('frames', ()), dtype=int)
    times = np.asarray(products.get('time_s', ()), dtype=float)
    dt_median = float(np.median(np.diff(times))) if len(times) >= 2 else (1.0 / 30.0)
    fit = products.get('fit') or {}
    ids = list(map(str, fit.get('object_ids', ())))
    cur_objs = fit.get('T_world_object')
    raw_objs = fit.get('T_world_object_raw')
    semantic_entities = (
        document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    free_tracks = {}
    if cur_objs is not None and raw_objs is not None and len(frames):
        for entity, spec in sorted(document.get('entities', {}).items()):
            if mapping.get(entity, {}).get('kind') != 'free':
                continue
            aid = str(spec.get('asset_id'))
            if aid not in ids:
                continue
            oi = ids.index(aid)
            cur = cur_objs[oi]
            raw = raw_objs[oi]
            if cur.shape == raw.shape and len(cur):
                free_tracks[entity] = (cur, raw)

    obj_report = {}
    for entity, (cur, raw) in free_tracks.items():
        pos_err = np.linalg.norm(cur[:, :3, 3] - raw[:, :3, 3], axis=1)
        rot_err = Rotation.from_matrix(cur[:, :3, :3] @ raw[:, :3, :3].transpose(0, 2, 1)).magnitude()
        worst_i = int(np.argmax(pos_err))
        entry = dict(
            max_position_deviation_m=float(pos_err[worst_i]),
            median_position_deviation_m=float(np.median(pos_err)),
            worst_source_frame=int(frames[worst_i]),
            max_rotation_deviation_rad=float(rot_err.max()),
        )
        active_indices = []
        sem_body = semantic_entities.get(entity) if isinstance(semantic_entities, dict) else None
        for phase in (sem_body.get('phases', ()) if isinstance(sem_body, dict) else ()):
            if not isinstance(phase, dict) or phase.get('stationary'):
                continue
            bounds = phase.get('source_frames')
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                try:
                    s_i = frame_index(frames, int(bounds[0]))
                    e_i = frame_index(frames, int(bounds[1]))
                    if e_i >= s_i:
                        active_indices.extend(range(s_i, e_i + 1))
                except Exception:
                    continue
        active_indices = sorted(set(active_indices)) if active_indices else list(range(len(frames)))
        neighbors = {k: v for k, v in free_tracks.items() if k != entity}
        fidelity = _compute_track_motion_fidelity(
            cur,
            raw,
            active_indices,
            dt_median,
            mesh_info=(meshes or {}).get(entity) if isinstance(meshes, dict) else None,
            neighbor_tracks=neighbors,
        )
        if fidelity is not None:
            fidelity['active_source_frames'] = [int(frames[active_indices[0]]), int(frames[active_indices[-1]])]
            entry['motion_fidelity'] = fidelity
        obj_report[entity] = entry
    hand_report = measure_hand_video_fidelity(document, products)
    return dict(objects=obj_report, hands=hand_report)


def _hysteresis_stroke_and_reversals(series_1d, hysteresis_m):
    """Count hysteresis-filtered turning points and cumulative effective stroke along a 1D trajectory."""
    arr = np.asarray(series_1d, dtype=float)
    if len(arr) < 2:
        return 0.0, 0
    hyst = max(float(hysteresis_m), 1e-4)
    extrema = [float(arr[0])]
    direction = 0
    for val in arr[1:]:
        v = float(val)
        if direction == 0:
            if v - extrema[-1] >= hyst:
                direction = 1
                extrema.append(v)
            elif extrema[-1] - v >= hyst:
                direction = -1
                extrema.append(v)
        elif direction == 1:
            if v > extrema[-1]:
                extrema[-1] = v
            elif extrema[-1] - v >= hyst:
                direction = -1
                extrema.append(v)
        else:
            if v < extrema[-1]:
                extrema[-1] = v
            elif v - extrema[-1] >= hyst:
                direction = 1
                extrema.append(v)
    reversals = max(0, len(extrema) - 2)
    stroke = float(sum(abs(extrema[i + 1] - extrema[i]) for i in range(len(extrema) - 1)))
    return stroke, int(reversals)


def _smooth_1d_series(series_1d):
    """Apply symmetric [0.25, 0.5, 0.25] edge-padded smoothing to a 1D trajectory signal."""
    arr = np.asarray(series_1d, dtype=np.float64).reshape(-1)
    if len(arr) <= 1:
        return arr.copy()
    return np.convolve(np.pad(arr, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')


def _evaluate_contact_window_series(pair_dists, wp_dists, s_1d, contact_gap_m, wp_dist_m, hyst_m):
    """Unified same-ruler contact window evaluator shared identically by reference and candidate.

    Working-point contact requires BOTH pair proximity (`pair_dists <= contact_gap_m`) AND
    working-point surface proximity (`wp_dists <= wp_dist_m`). Penetration is reported
    separately (`penetration_depth_m = max(0, -min(pair_dists))`) and never conflated with
    working-point contact.
    """
    p_dists = np.asarray(pair_dists, dtype=np.float64).reshape(-1)
    w_dists = np.asarray(wp_dists, dtype=np.float64).reshape(-1)
    s_arr = np.asarray(s_1d, dtype=np.float64).reshape(-1)
    n = len(p_dists)
    if n == 0 or len(w_dists) != n or len(s_arr) != n:
        return dict(
            active_mask=np.zeros(n, dtype=bool),
            coverage=0.0,
            stroke_m=0.0,
            contig_span_m=0.0,
            reversals=0,
            unmasked_stroke_m=0.0,
            unmasked_reversals=0,
            pair_gap_m=float('inf'),
            median_pair_gap_m=float('inf'),
            wp_dist_m=float('inf'),
            min_wp_dist_m=float('inf'),
            penetration_depth_m=0.0,
        )

    active = (p_dists <= float(contact_gap_m)) & (w_dists <= float(wp_dist_m))
    coverage = float(active.mean())
    s_filt = _smooth_1d_series(s_arr)

    tot_stroke, tot_rev, max_span = 0.0, 0, 0.0
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        seg = s_filt[i:j]
        if len(seg) >= 2:
            max_span = max(max_span, float(seg.max() - seg.min()))
            st, rv = _hysteresis_stroke_and_reversals(seg, hyst_m)
            tot_stroke += st
            tot_rev += rv
        i = j

    unmasked_stroke_m, unmasked_rev = _hysteresis_stroke_and_reversals(s_filt, hyst_m)

    finite_p = p_dists[np.isfinite(p_dists)]
    min_pair_gap = float(np.min(finite_p)) if len(finite_p) else float('inf')
    med_pair_gap = float(np.median(p_dists))
    pen_depth = float(max(0.0, -min_pair_gap)) if math.isfinite(min_pair_gap) else 0.0

    finite_w = w_dists[np.isfinite(w_dists)]
    min_wp_dist = float(np.min(finite_w)) if len(finite_w) else float('inf')
    med_wp_dist = float(np.median(w_dists))

    return dict(
        active_mask=active,
        coverage=coverage,
        stroke_m=float(tot_stroke),
        contig_span_m=float(max_span),
        reversals=int(tot_rev),
        unmasked_stroke_m=float(unmasked_stroke_m),
        unmasked_reversals=int(unmasked_rev),
        pair_gap_m=min_pair_gap,
        median_pair_gap_m=med_pair_gap,
        wp_dist_m=med_wp_dist,
        min_wp_dist_m=min_wp_dist,
        penetration_depth_m=pen_depth,
    )


def _exact_points_to_triangles_distance(pts, tris):
    """Certified exact minimum Euclidean distance from `pts (M, 3)` to `tris (F, 3, 3)`.

    Uses vectorized Voronoi-region exact projection (`p1_helpers._point_to_triangles_exact_batch`)
    directly for small/medium workloads, and certified AABB lower-bound branch-and-bound
    pruning for dense meshes (zero approximation; never skips any triangle that can improve
    on the current upper bound).
    """
    from scipy.spatial import cKDTree
    from .p1_helpers import _point_to_triangles_exact_batch, _point_to_triangles_exact_paired

    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    m = len(pts)
    f = len(tris)
    if m == 0:
        return np.empty((0,), dtype=np.float64)
    if f == 0:
        return np.full((m,), np.inf, dtype=np.float64)

    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]

    # Direct chunked exact batching for small/medium workloads.
    if f <= 512 or m * f <= 600_000:
        out = np.empty((m,), dtype=np.float64)
        chunk = max(1, min(256, 300_000 // max(1, f)))
        for lo in range(0, m, chunk):
            hi = min(m, lo + chunk)
            out[lo:hi] = _point_to_triangles_exact_batch(pts[lo:hi], a, b, c).min(axis=1)
        return out

    # Step 1: Valid tight upper bound per point from KDTree on triangle centroids.
    centroids = (a + b + c) / 3.0
    tree = cKDTree(centroids)
    k_nn = min(16, f)
    _, nn_ids = tree.query(pts, k=k_nn)
    if nn_ids.ndim == 1:
        nn_ids = nn_ids[:, None]
    ub = np.empty((m,), dtype=np.float64)
    seed_chunk = 512
    for lo in range(0, m, seed_chunk):
        hi = min(m, lo + seed_chunk)
        ctris = tris[nn_ids[lo:hi]]
        ub[lo:hi] = _point_to_triangles_exact_paired(
            pts[lo:hi], ctris[:, :, 0, :], ctris[:, :, 1, :], ctris[:, :, 2, :]
        )

    # Step 2: Certified AABB lower-bound pruning (mathematically guaranteed exact).
    tri_min = np.minimum(np.minimum(a, b), c)
    tri_max = np.maximum(np.maximum(a, b), c)

    p_lo = pts.min(axis=0)
    p_hi = pts.max(axis=0)
    r_max = float(ub.max()) + 1e-12
    batch_mask = (
        (tri_min[:, 0] <= p_hi[0] + r_max) & (tri_max[:, 0] >= p_lo[0] - r_max)
        & (tri_min[:, 1] <= p_hi[1] + r_max) & (tri_max[:, 1] >= p_lo[1] - r_max)
        & (tri_min[:, 2] <= p_hi[2] + r_max) & (tri_max[:, 2] >= p_lo[2] - r_max)
    )
    if not np.any(batch_mask):
        return ub

    a_b = a[batch_mask]
    b_b = b[batch_mask]
    c_b = c[batch_mask]
    tmin_b = tri_min[batch_mask]
    tmax_b = tri_max[batch_mask]

    out = ub.copy()
    tri_chunk = 4096
    for i in range(m):
        p = pts[i]
        r = out[i] + 1e-12
        cand_mask = (
            (tmin_b[:, 0] <= p[0] + r) & (tmax_b[:, 0] >= p[0] - r)
            & (tmin_b[:, 1] <= p[1] + r) & (tmax_b[:, 1] >= p[1] - r)
            & (tmin_b[:, 2] <= p[2] + r) & (tmax_b[:, 2] >= p[2] - r)
        )
        cand_idx = np.flatnonzero(cand_mask)
        if not len(cand_idx):
            continue
        if len(cand_idx) > 64:
            dx = np.maximum(np.maximum(tmin_b[cand_idx, 0] - p[0], p[0] - tmax_b[cand_idx, 0]), 0.0)
            dy = np.maximum(np.maximum(tmin_b[cand_idx, 1] - p[1], p[1] - tmax_b[cand_idx, 1]), 0.0)
            dz = np.maximum(np.maximum(tmin_b[cand_idx, 2] - p[2], p[2] - tmax_b[cand_idx, 2]), 0.0)
            cand_idx = cand_idx[(dx * dx + dy * dy + dz * dz) <= (r * r)]
        if not len(cand_idx):
            continue
        p1 = p[None, :]
        best_i = out[i]
        for t_lo in range(0, len(cand_idx), tri_chunk):
            sl = cand_idx[t_lo:t_lo + tri_chunk]
            d_val = float(_point_to_triangles_exact_batch(p1, a_b[sl], b_b[sl], c_b[sl]).min())
            if d_val < best_i:
                best_i = d_val
        out[i] = best_i
    return out


def _target_surface_distance_local(model, geom_ids, pts_local):
    """Exact unsigned distance from local 3D points (M, 3) in target body frame to target collision geoms."""
    from scipy.spatial.transform import Rotation

    pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
    if not len(pts) or not geom_ids:
        return np.full(len(pts), np.inf, dtype=np.float64)
    best = np.full(len(pts), np.inf, dtype=np.float64)
    mesh_tris = []
    mesh_verts_no_faces = []
    has_faces = (
        hasattr(model, 'mesh_faceadr')
        and hasattr(model, 'mesh_facenum')
        and hasattr(model, 'mesh_face')
    )
    for gid in geom_ids:
        gtype = int(model.geom_type[gid])
        gp = np.asarray(model.geom_pos[gid], dtype=np.float64)
        gq = np.asarray(model.geom_quat[gid], dtype=np.float64)
        gR = Rotation.from_quat([gq[1], gq[2], gq[3], gq[0]]).as_matrix()
        mid = int(model.geom_dataid[gid])
        is_mesh_geom = (
            gtype in (7, 8)
            and mid >= 0
            and mid < len(model.mesh_vertnum)
            and int(model.mesh_vertnum[mid]) > 0
        )
        if is_mesh_geom:
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            v = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=np.float64)
            v_loc = v @ gR.T + gp
            fnum = int(model.mesh_facenum[mid]) if has_faces and mid < len(model.mesh_facenum) else 0
            if fnum > 0:
                fadr = int(model.mesh_faceadr[mid])
                faces = np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=np.int64)
                mesh_tris.append(v_loc[faces])
            else:
                mesh_verts_no_faces.append(v_loc)
        else:
            p_g = (pts - gp[None, :]) @ gR
            gsize = np.asarray(model.geom_size[gid], dtype=np.float64)
            if gtype == 0:  # mjGEOM_PLANE (z == 0)
                d = np.abs(p_g[:, 2])
            elif gtype == 6:  # mjGEOM_BOX
                excess = np.maximum(np.abs(p_g) - gsize[None, :3], 0.0)
                d = np.linalg.norm(excess, axis=1)
            elif gtype == 2:  # mjGEOM_SPHERE
                d = np.maximum(np.linalg.norm(p_g, axis=1) - float(gsize[0]), 0.0)
            elif gtype == 3:  # mjGEOM_CAPSULE (along local Z: radius=gsize[0], half-length=gsize[1])
                r = float(gsize[0])
                h = float(gsize[1])
                z_clamped = np.clip(p_g[:, 2], -h, h)
                d_seg = np.sqrt(p_g[:, 0] ** 2 + p_g[:, 1] ** 2 + (p_g[:, 2] - z_clamped) ** 2)
                d = np.maximum(d_seg - r, 0.0)
            elif gtype == 5:  # mjGEOM_CYLINDER (along local Z: radius=gsize[0], half-height=gsize[1])
                r = float(gsize[0])
                h = float(gsize[1])
                rho = np.hypot(p_g[:, 0], p_g[:, 1])
                dr = np.maximum(rho - r, 0.0)
                dz = np.maximum(np.abs(p_g[:, 2]) - h, 0.0)
                d = np.hypot(dr, dz)
            else:
                d = np.linalg.norm(p_g, axis=1)
            best = np.minimum(best, d)
    if mesh_tris:
        all_tris = np.concatenate(mesh_tris, axis=0)
        d_tris = _exact_points_to_triangles_distance(pts, all_tris)
        best = np.minimum(best, d_tris)
    if mesh_verts_no_faces:
        verts = np.vstack(mesh_verts_no_faces)
        for idx_p, pt in enumerate(pts):
            d_mesh = float(np.linalg.norm(verts - pt[None, :], axis=1).min())
            if d_mesh < best[idx_p]:
                best[idx_p] = d_mesh
    return best


def _collect_body_tree(model, root_id):
    """Return body IDs in the kinematic subtree rooted at `root_id`."""
    tree = {int(root_id)}
    for body_id in range(int(root_id) + 1, int(model.nbody)):
        if int(model.body_parentid[body_id]) in tree:
            tree.add(body_id)
    return tree


def _is_valid_free_joint(model, jid):
    import mujoco

    return (
        jid is not None
        and 0 <= int(jid) < int(model.njnt)
        and int(model.jnt_type[int(jid)]) == int(mujoco.mjtJoint.mjJNT_FREE)
    )


def _prepare_pure_object_rollout_model(native):
    """Clone `native.model` with robot hand collisions/welds/actuators disabled and return static support geoms."""
    import mujoco

    rollout_model = copy(native.model)
    hand_roots = set()
    mapping = getattr(native, 'mapping', None)
    if isinstance(mapping, dict):
        for row in mapping.values():
            if isinstance(row, dict) and row.get('kind') == 'robot' and row.get('body_name'):
                try:
                    hand_roots.add(int(rollout_model.body(row['body_name']).id))
                except KeyError:
                    pass
    native_hand_roots = getattr(native, 'hand_roots', None)
    if isinstance(native_hand_roots, dict):
        for bid in native_hand_roots.values():
            if bid is not None and int(bid) > 0:
                hand_roots.add(int(bid))
    native_hands = getattr(native, 'hands', None)
    if isinstance(native_hands, dict):
        for entry in native_hands.values():
            if isinstance(entry, (list, tuple)) and entry:
                jid = int(entry[0])
                if 0 <= jid < int(rollout_model.njnt):
                    hand_roots.add(int(rollout_model.jnt_bodyid[jid]))
    doc_entities = (native.document or {}).get('entities') or {}
    by_entity = getattr(native, 'by_entity', None) or {}
    for name, spec in doc_entities.items():
        if isinstance(spec, dict) and spec.get('kind') == 'robot':
            for gid in by_entity.get(name, ()):
                if 0 <= int(gid) < int(rollout_model.ngeom):
                    hand_roots.add(int(rollout_model.geom_bodyid[int(gid)]))

    hand_bodies = set()
    for root in hand_roots:
        if root > 0:
            hand_bodies |= _collect_body_tree(rollout_model, root)

    hand_geoms = {
        g for g in range(int(rollout_model.ngeom))
        if int(rollout_model.geom_bodyid[g]) in hand_bodies
    }
    for g in hand_geoms:
        rollout_model.geom_contype[g] = 0
        rollout_model.geom_conaffinity[g] = 0
    for pidx in range(int(rollout_model.npair)):
        if int(rollout_model.pair_geom1[pidx]) in hand_geoms or int(rollout_model.pair_geom2[pidx]) in hand_geoms:
            rollout_model.pair_margin[pidx] = -100.0
    for eq_i in range(int(rollout_model.neq)):
        if int(rollout_model.eq_type[eq_i]) in (int(mujoco.mjtEq.mjEQ_WELD), int(mujoco.mjtEq.mjEQ_CONNECT)):
            b1 = int(rollout_model.eq_obj1id[eq_i])
            b2 = int(rollout_model.eq_obj2id[eq_i])
            if b1 in hand_bodies or b2 in hand_bodies:
                rollout_model.eq_active0[eq_i] = 0
    for act_i in range(int(rollout_model.nu)):
        trntype = int(rollout_model.actuator_trntype[act_i])
        if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
            j_id = int(rollout_model.actuator_trnid[act_i, 0])
            if 0 <= j_id < int(rollout_model.njnt) and int(rollout_model.jnt_bodyid[j_id]) in hand_bodies:
                rollout_model.actuator_gainprm[act_i, :] = 0.0
                rollout_model.actuator_biasprm[act_i, :] = 0.0
        elif trntype == int(mujoco.mjtTrn.mjTRN_SITE):
            s_id = int(rollout_model.actuator_trnid[act_i, 0])
            if 0 <= s_id < int(rollout_model.nsite) and int(rollout_model.site_bodyid[s_id]) in hand_bodies:
                rollout_model.actuator_gainprm[act_i, :] = 0.0
                rollout_model.actuator_biasprm[act_i, :] = 0.0

    static_names = set(getattr(native, 'static', ()) or ())
    if isinstance(mapping, dict):
        static_names.update(
            name for name, row in mapping.items()
            if isinstance(row, dict) and row.get('kind') == 'static'
        )
    static_names.update(
        name for name, spec in doc_entities.items()
        if isinstance(spec, dict) and spec.get('kind') == 'static'
    )
    if 'environment' in by_entity:
        static_names.add('environment')

    static_geom_ids = set()
    for sname in static_names:
        for gid in by_entity.get(sname, ()):
            g = int(gid)
            if 0 <= g < int(rollout_model.ngeom) and g not in hand_geoms:
                static_geom_ids.add(g)
    for g in range(int(rollout_model.ngeom)):
        if g in hand_geoms:
            continue
        if not (rollout_model.geom_contype[g] or rollout_model.geom_conaffinity[g]):
            continue
        bid = int(rollout_model.geom_bodyid[g])
        if int(rollout_model.body_weldid[bid]) == 0 and int(rollout_model.body_mocapid[bid]) < 0:
            static_geom_ids.add(g)

    return rollout_model, hand_bodies, hand_geoms, static_geom_ids


def _resolve_transition_clock(native, frames):
    """Return per-frame timestamps in seconds, or None if explicitly malformed."""
    raw_clock = getattr(native, 'clock', None)
    if raw_clock is None:
        raw_clock = (native.products or {}).get('time_s')
    if raw_clock is not None:
        times = np.asarray(raw_clock, dtype=float)
        if times.ndim != 1 or len(times) != len(frames):
            return None
        return times
    if len(frames) == 0:
        return None
    return (frames - frames[0]).astype(float) / 30.0


def _run_dynamic_landing_rollout(
    rollout_model,
    hand_geoms,
    static_geom_ids,
    native,
    entity,
    free_ents,
    tracks,
    k_pre,
    k_end,
    times,
    check_supports,
    *,
    extra_settle_s=LANDING_EXTRA_SETTLE_S,
):
    """Pure-object (hand-excluded) MuJoCo landing rollout from pre_frame across boundary + settling window."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from library.model import body_pose, set_free

    try:
        if times is None:
            return dict(status='unavailable', reason='missing_or_invalid_clock')
        pre_time_s = float(times[k_pre])
        boundary_time_s = float(times[k_end])
        dt_span = boundary_time_s - pre_time_s
        if not (math.isfinite(pre_time_s) and math.isfinite(boundary_time_s) and math.isfinite(dt_span)) or dt_span <= 0.0:
            return dict(status='unavailable', reason='non_positive_transition_dt')

        model_dt = float(rollout_model.opt.timestep)
        if not math.isfinite(model_dt) or model_dt <= 0.0:
            return dict(status='unavailable', reason='non_positive_model_timestep')

        free_jid = (getattr(native, 'object_joints', None) or {}).get(entity)
        if free_jid is None or not (0 <= int(free_jid) < int(rollout_model.njnt)):
            return dict(status='unavailable', reason='missing_free_joint')
        free_jid = int(free_jid)
        if int(rollout_model.jnt_type[free_jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
            return dict(status='unavailable', reason='non_free_joint')
        body_id = int(rollout_model.jnt_bodyid[free_jid])
        if body_id <= 0:
            return dict(status='unavailable', reason='invalid_entity_body')

        t_pre = tracks[entity][k_pre]
        t_end = tracks[entity][k_end]
        if not (np.isfinite(t_pre).all() and np.isfinite(t_end).all()):
            return dict(status='unavailable', reason='non_finite_authored_pose')

        entity_bodies = _collect_body_tree(rollout_model, body_id)
        by_entity = getattr(native, 'by_entity', None) or {}
        entity_geom_ids = {int(g) for g in by_entity.get(entity, ()) if 0 <= int(g) < int(rollout_model.ngeom)}
        entity_geom_ids.update(
            g for g in range(int(rollout_model.ngeom))
            if int(rollout_model.geom_bodyid[g]) in entity_bodies
        )

        support_geom_ids = set(static_geom_ids)
        for sup in check_supports:
            if sup == entity:
                continue
            for gid in by_entity.get(sup, ()):
                g = int(gid)
                if 0 <= g < int(rollout_model.ngeom) and g not in hand_geoms:
                    support_geom_ids.add(g)
        support_geom_ids -= entity_geom_ids

        entity_mass_kg = float(sum(float(rollout_model.body_mass[b]) for b in entity_bodies))
        gravity = np.asarray(rollout_model.opt.gravity, dtype=float)
        entity_weight_n = entity_mass_kg * float(np.linalg.norm(gravity))

        joint_widths = {
            int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
            int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
            int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
            int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1),
        }
        active_qpos = np.zeros(int(rollout_model.nq), dtype=bool)
        active_dofs = np.zeros(int(rollout_model.nv), dtype=bool)
        for j in range(int(rollout_model.njnt)):
            if int(rollout_model.jnt_bodyid[j]) in entity_bodies:
                nq_j, nv_j = joint_widths[int(rollout_model.jnt_type[j])]
                qa = int(rollout_model.jnt_qposadr[j])
                va = int(rollout_model.jnt_dofadr[j])
                active_qpos[qa:qa + nq_j] = True
                active_dofs[va:va + nv_j] = True

        frozen_bodies = set()
        for fe in free_ents:
            if fe == entity:
                continue
            fe_jid = (getattr(native, 'object_joints', None) or {}).get(fe)
            if not _is_valid_free_joint(rollout_model, fe_jid):
                continue
            fe_bid = int(rollout_model.jnt_bodyid[int(fe_jid)])
            if fe_bid > 0 and fe_bid not in entity_bodies:
                frozen_bodies |= (_collect_body_tree(rollout_model, fe_bid) - entity_bodies)

        saved_mass = rollout_model.body_mass.copy() if frozen_bodies else None
        saved_inertia = rollout_model.body_inertia.copy() if frozen_bodies else None
        try:
            if frozen_bodies:
                for bid in frozen_bodies:
                    rollout_model.body_mass[bid] = 1e6
                    rollout_model.body_inertia[bid] = 1e6
                mujoco.mj_setConst(rollout_model, mujoco.MjData(rollout_model))

            rollout_data = mujoco.MjData(rollout_model)
            mujoco.mj_resetData(rollout_model, rollout_data)

            # Place other free entities at their boundary poses (frozen/static-like during rollout).
            for fe in free_ents:
                if fe == entity:
                    continue
                fe_jid = (getattr(native, 'object_joints', None) or {}).get(fe)
                if _is_valid_free_joint(rollout_model, fe_jid) and np.isfinite(tracks[fe][k_end]).all():
                    set_free(rollout_model, rollout_data, int(fe_jid), tracks[fe][k_end], native=True)

            # Compute authored finite-difference free-body velocity from pre_frame -> boundary_frame.
            set_free(rollout_model, rollout_data, free_jid, t_pre, native=True)
            qpos_pre = rollout_data.qpos.copy()
            set_free(rollout_model, rollout_data, free_jid, t_end, native=True)
            qpos_end = rollout_data.qpos.copy()

            qvel_fd = np.zeros(int(rollout_model.nv), dtype=float)
            mujoco.mj_differentiatePos(rollout_model, qvel_fd, dt_span, qpos_pre, qpos_end)
            vadr = int(rollout_model.jnt_dofadr[free_jid])
            init_lin_v = np.asarray(qvel_fd[vadr:vadr + 3], dtype=float)
            init_ang_v = np.asarray(qvel_fd[vadr + 3:vadr + 6], dtype=float)
            if not (np.isfinite(init_lin_v).all() and np.isfinite(init_ang_v).all()):
                return dict(status='unavailable', reason='non_finite_initial_velocity')

            lin_speed = float(np.linalg.norm(init_lin_v))
            if lin_speed > 50.0:
                init_lin_v = init_lin_v * (50.0 / lin_speed)
                lin_speed = 50.0
            ang_speed = float(np.linalg.norm(init_ang_v))
            if ang_speed > 100.0:
                init_ang_v = init_ang_v * (100.0 / ang_speed)
                ang_speed = 100.0

            rollout_data.qpos[:] = qpos_pre
            rollout_data.qvel[:] = 0.0
            rollout_data.qvel[vadr:vadr + 3] = init_lin_v
            rollout_data.qvel[vadr + 3:vadr + 6] = init_ang_v
            locked_qpos = rollout_data.qpos.copy()
            rollout_data.ctrl[:] = 0.0
            rollout_data.qfrc_applied[:] = 0.0
            rollout_data.xfrc_applied[:] = 0.0
            rollout_data.qacc_warmstart[:] = 0.0

            rollout_duration_s = min(dt_span + float(extra_settle_s), 2.0)
            n_steps = min(max(1, int(math.ceil(rollout_duration_s / model_dt))), 4000)

            max_pen_mm = 0.0
            peak_normal_force_n = 0.0
            cf_buf = np.zeros(6, dtype=float)

            def _sample_support_contacts():
                nonlocal max_pen_mm, peak_normal_force_n
                step_fn = 0.0
                for ci in range(int(rollout_data.ncon)):
                    c = rollout_data.contact[ci]
                    g1, g2 = int(c.geom[0]), int(c.geom[1])
                    if not ((g1 in entity_geom_ids and g2 in support_geom_ids)
                            or (g2 in entity_geom_ids and g1 in support_geom_ids)):
                        continue
                    pen_mm = max(0.0, -float(c.dist)) * 1000.0
                    if pen_mm > max_pen_mm:
                        max_pen_mm = pen_mm
                    if int(c.efc_address) >= 0:
                        mujoco.mj_contactForce(rollout_model, rollout_data, ci, cf_buf)
                        step_fn += max(0.0, float(cf_buf[0]))
                if step_fn > peak_normal_force_n:
                    peak_normal_force_n = step_fn

            for _ in range(n_steps):
                rollout_data.qpos[~active_qpos] = locked_qpos[~active_qpos]
                rollout_data.qvel[~active_dofs] = 0.0
                rollout_data.qacc_warmstart[~active_dofs] = 0.0
                if frozen_bodies:
                    for bid in frozen_bodies:
                        rollout_data.xfrc_applied[bid, :3] = -rollout_model.body_mass[bid] * gravity
                        rollout_data.xfrc_applied[bid, 3:] = 0.0
                mujoco.mj_step(rollout_model, rollout_data)
                _sample_support_contacts()
                if not (np.isfinite(rollout_data.qpos).all() and np.isfinite(rollout_data.qvel).all()):
                    return dict(status='unavailable', reason='non_finite_rollout_state')
                rollout_data.qpos[~active_qpos] = locked_qpos[~active_qpos]
                rollout_data.qvel[~active_dofs] = 0.0

            mujoco.mj_forward(rollout_model, rollout_data)
            if not (np.isfinite(rollout_data.qpos).all() and np.isfinite(rollout_data.qvel).all()):
                return dict(status='unavailable', reason='non_finite_rollout_state')
            _sample_support_contacts()

            settled_pose = body_pose(rollout_data, body_id)
            settle_drift_mm = float(np.linalg.norm(settled_pose[:3, 3] - t_end[:3, 3])) * 1000.0
            settle_tilt_rad = float(np.linalg.norm(
                Rotation.from_matrix(settled_pose[:3, :3] @ t_end[:3, :3].T).as_rotvec()
            ))
            if not (math.isfinite(settle_drift_mm) and math.isfinite(settle_tilt_rad)):
                return dict(status='unavailable', reason='non_finite_landing_metrics')

            pen_mm_r = round(float(max_pen_mm), 3) + 0.0
            peak_fn_r = round(float(peak_normal_force_n), 3) + 0.0
            weight_ratio_r = round(float(peak_normal_force_n / max(entity_weight_n, 1e-6)), 3) + 0.0
            drift_mm_r = round(float(settle_drift_mm), 3) + 0.0
            tilt_rad_r = round(float(settle_tilt_rad), 4) + 0.0
            return dict(
                status='ok',
                pre_time_s=round(pre_time_s, 4) + 0.0,
                boundary_time_s=round(boundary_time_s, 4) + 0.0,
                rollout_duration_s=round(float(n_steps) * model_dt, 4) + 0.0,
                physics_steps=int(n_steps),
                initial_linear_speed_m_s=round(lin_speed, 4) + 0.0,
                initial_angular_speed_rad_s=round(ang_speed, 4) + 0.0,
                entity_weight_n=round(entity_weight_n, 4) + 0.0,
                landing_max_static_penetration_mm=pen_mm_r,
                landing_peak_normal_force_n=peak_fn_r,
                landing_peak_weight_ratio=weight_ratio_r,
                landing_settle_drift_mm=drift_mm_r,
                landing_settle_tilt_rad=tilt_rad_r,
            )
        finally:
            if frozen_bodies:
                rollout_model.body_mass[:] = saved_mass
                rollout_model.body_inertia[:] = saved_inertia
                mujoco.mj_setConst(rollout_model, mujoco.MjData(rollout_model))
    except Exception as exc:
        return dict(status='unavailable', reason=f'rollout_failed: {exc}')


LIFTOFF_CLAMPED_GAP_M = 0.001
LIFTOFF_POST_CLEAR_GAP_M = 0.002
LIFTOFF_CLAMPED_DRAG_LIMIT_M = 0.020
LIFTOFF_POST_DIP_WARN_M = 0.004


def measure_phase_transition_continuity(native, *, lookback_frames=3, lookahead_frames=3):
    """White-box Stage 2 diagnostic: measure landing continuity (support_acquired/stationary_onset) and lift-off consistency (support_released)."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from library.model import set_free
    from .trajectory_edits import frame_index

    semantic_entities = (
        native.document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    fit = (native.products or {}).get('fit') or {}
    cur_objs = fit.get('T_world_object')
    ids = list(map(str, fit.get('object_ids', ())))
    frames = np.asarray(native.products.get('frames', ()), dtype=int)
    if not isinstance(semantic_entities, dict) or not semantic_entities or cur_objs is None or len(frames) < 2:
        return dict(
            transitions=[],
            warning_count=0,
            support_releases=[],
            support_release_contradiction_count=0,
            support_release_warning_count=0,
        )

    doc_entities = (native.document or {}).get('entities') or {}
    object_joints = getattr(native, 'object_joints', None) or {}
    free_ents = [
        e for e in sorted(set(object_joints) | {
            name for name, spec in doc_entities.items()
            if isinstance(spec, dict) and spec.get('kind') == 'free'
        })
        if e in doc_entities and e in native.by_entity and native.by_entity[e]
        and str(doc_entities[e].get('asset_id')) in ids
    ]
    tracks = {
        e: np.asarray(cur_objs[ids.index(str(doc_entities[e]['asset_id']))], dtype=float)
        for e in free_ents
    }
    times = _resolve_transition_clock(native, frames)
    rollout_ctx = None
    rollout_setup_error = None

    transitions = []
    support_releases = []
    saved_qpos = native.data.qpos.copy()

    def _measure_pair_gap_at(ki, ent_a, ent_b):
        for fe in free_ents:
            fe_jid = object_joints.get(fe)
            if _is_valid_free_joint(native.model, fe_jid):
                set_free(native.model, native.data, int(fe_jid), tracks[fe][ki])
        mujoco.mj_kinematics(native.model, native.data)
        mujoco.mj_collision(native.model, native.data)
        contacts, queries = native.collision_witnesses(), {}
        w = native.pair_gap(native.by_entity[ent_a], native.by_entity[ent_b], contacts, queries)
        if w is None:
            return None, None
        n_world = None
        if 'normal_a_to_b_world' in w:
            n_vec = np.asarray(w['normal_a_to_b_world'], dtype=float)
            n_norm = float(np.linalg.norm(n_vec))
            if n_norm > 1e-6:
                n_world = n_vec / n_norm
        return float(w['min_signed_distance_m']), n_world

    try:
        for entity, body in sorted(semantic_entities.items()):
            if entity not in tracks or not isinstance(body, dict):
                continue
            phases = [p for p in (body.get('phases') or ()) if isinstance(p, dict)]
            if len(phases) < 2:
                continue
            for prev_p, next_p in zip(phases[:-1], phases[1:]):
                prev_sup = set(prev_p.get('support_entities') or ())
                next_sup = set(next_p.get('support_entities') or ())
                added_sup = sorted(next_sup - prev_sup)
                removed_sup = sorted(prev_sup - next_sup) if next_p.get('ballistic') is not True else []
                stat_onset = (prev_p.get('stationary') is not True) and (next_p.get('stationary') is True)
                if not added_sup and not stat_onset and not removed_sup:
                    continue
                bounds = next_p.get('source_frames')
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    continue
                boundary_frame = int(bounds[0])
                try:
                    k_end = frame_index(frames, boundary_frame)
                except Exception:
                    continue
                if k_end <= 0:
                    continue
                prev_bounds = prev_p.get('source_frames')
                k_prev_start = 0
                if isinstance(prev_bounds, (list, tuple)) and len(prev_bounds) == 2:
                    try:
                        k_prev_start = frame_index(frames, int(prev_bounds[0]))
                    except Exception:
                        k_prev_start = 0

                if removed_sup:
                    try:
                        k_next_end = frame_index(frames, int(bounds[1]))
                    except Exception:
                        k_next_end = len(frames) - 1
                    k_lookahead = min(k_next_end, len(frames) - 1, k_end + int(max(1, lookahead_frames)))
                    k_dip_end = min(k_next_end, len(frames) - 1, k_end + 6)
                    release_gaps = {}
                    hard_reasons = []
                    warn_reasons = []
                    for sup in removed_sup:
                        if sup not in native.by_entity or not native.by_entity[sup]:
                            continue
                        b_gap, b_normal = _measure_pair_gap_at(k_end, entity, sup)
                        if b_gap is None:
                            continue
                        if b_normal is None:
                            b_normal = np.array([0.0, 0.0, 1.0], dtype=float)
                        post_seq = [b_gap]
                        for ki in range(k_end + 1, k_dip_end + 1):
                            g_i, _ = _measure_pair_gap_at(ki, entity, sup)
                            if g_i is not None:
                                post_seq.append(g_i)
                        lookahead_count = max(1, min(len(post_seq), (k_lookahead - k_end) + 1))
                        post_1f_gap = post_seq[1] if len(post_seq) > 1 else b_gap
                        post_max_lookahead = max(post_seq[:lookahead_count])
                        running_max = post_seq[0]
                        post_lift_dip = 0.0
                        for g_val in post_seq[1:]:
                            if g_val > running_max:
                                running_max = g_val
                            else:
                                post_lift_dip = max(post_lift_dip, running_max - g_val)

                        # Walk backward through contiguous clamped frames (<= LIFTOFF_CLAMPED_GAP_M) into k_end.
                        k_clamp_start = k_end
                        if b_gap <= LIFTOFF_CLAMPED_GAP_M:
                            for ki in range(k_end - 1, k_prev_start - 1, -1):
                                g_prev, _ = _measure_pair_gap_at(ki, entity, sup)
                                if g_prev is not None and g_prev <= LIFTOFF_CLAMPED_GAP_M:
                                    k_clamp_start = ki
                                else:
                                    break
                        dp_clamp = tracks[entity][k_end][:3, 3] - tracks[entity][k_clamp_start][:3, 3]
                        dp_clamp_lat = dp_clamp - float(np.dot(dp_clamp, b_normal)) * b_normal
                        pre_touch_lat_slide = float(np.linalg.norm(dp_clamp_lat))

                        release_gaps[sup] = dict(
                            boundary_signed_gap_m=b_gap,
                            post_1f_signed_gap_m=post_1f_gap,
                            post_max_gap_within_lookahead_m=post_max_lookahead,
                            post_lift_dip_m=post_lift_dip,
                            pre_clamped_start_frame=int(frames[k_clamp_start]),
                            pre_touch_lateral_slide_m=pre_touch_lat_slide,
                        )
                        sup_hard = False
                        if b_gap < LIFTOFF_CLAMPED_GAP_M and post_max_lookahead < LIFTOFF_POST_CLEAR_GAP_M:
                            sup_hard = True
                            hard_reasons.append(
                                f'support_released({sup}) at frame {boundary_frame}: object remains clamped at '
                                f'{b_gap*1000:.2f} mm (max {post_max_lookahead*1000:.2f} mm over frames '
                                f'{boundary_frame}->{int(frames[k_lookahead])} < {LIFTOFF_POST_CLEAR_GAP_M*1000:.1f} mm); '
                                f'move the support_entities release split to where the object actually separates from {sup}'
                            )
                        if b_gap < LIFTOFF_CLAMPED_GAP_M and pre_touch_lat_slide >= LIFTOFF_CLAMPED_DRAG_LIMIT_M:
                            sup_hard = True
                            hard_reasons.append(
                                f'support_released({sup}) at frame {boundary_frame}: object slides '
                                f'{pre_touch_lat_slide*1000:.1f} mm laterally while clamped <= {LIFTOFF_CLAMPED_GAP_M*1000:.1f} mm '
                                f'to {sup} (frames {int(frames[k_clamp_start])}->{boundary_frame}) before banning support at '
                                f'{b_gap*1000:.2f} mm; lift smoothly off {sup} before large lateral translation'
                            )
                        if (not sup_hard) and b_gap < LIFTOFF_CLAMPED_GAP_M:
                            warn_reasons.append(
                                f'support_released({sup}) at frame {boundary_frame} has {b_gap*1000:.2f} mm boundary gap (clears to {post_max_lookahead*1000:.2f} mm within lookahead)'
                            )
                        if post_lift_dip >= LIFTOFF_POST_DIP_WARN_M:
                            warn_reasons.append(
                                f'support_released({sup}) dips back down {post_lift_dip*1000:.1f} mm within 6 frames after frame {boundary_frame}'
                            )
                    if release_gaps:
                        support_releases.append(dict(
                            entity=entity,
                            boundary_frame=boundary_frame,
                            lookahead_frame=int(frames[k_lookahead]),
                            removed_supports=removed_sup,
                            support_gaps=release_gaps,
                            hard_contradiction=bool(hard_reasons),
                            hard_contradiction_reasons=hard_reasons,
                            warning=bool(warn_reasons or hard_reasons),
                            warning_reasons=warn_reasons,
                        ))

                if not added_sup and not stat_onset:
                    continue
                k_pre = max(k_prev_start, k_end - int(max(1, lookback_frames)))
                if k_pre >= k_end:
                    k_pre = max(0, k_end - 1)
                t_pre = tracks[entity][k_pre]
                t_end = tracks[entity][k_end]
                dp = t_end[:3, 3] - t_pre[:3, 3]
                rot_delta = float(np.linalg.norm(
                    Rotation.from_matrix(t_end[:3, :3] @ t_pre[:3, :3].T).as_rotvec()
                ))
                check_supports = added_sup or sorted(next_sup)
                support_gaps = {}
                for sup in check_supports:
                    if sup not in native.by_entity or not native.by_entity[sup]:
                        continue
                    gaps_at = {}
                    normal_world = None
                    for label, ki in (('pre', k_pre), ('boundary', k_end)):
                        for fe in free_ents:
                            fe_jid = object_joints.get(fe)
                            if _is_valid_free_joint(native.model, fe_jid):
                                set_free(native.model, native.data, int(fe_jid), tracks[fe][ki])
                        mujoco.mj_kinematics(native.model, native.data)
                        mujoco.mj_collision(native.model, native.data)
                        contacts, queries = native.collision_witnesses(), {}
                        w = native.pair_gap(native.by_entity[entity], native.by_entity[sup], contacts, queries)
                        if w is not None:
                            gaps_at[label] = float(w['min_signed_distance_m'])
                            if label == 'boundary' and 'normal_a_to_b_world' in w:
                                n_vec = np.asarray(w['normal_a_to_b_world'], dtype=float)
                                n_norm = float(np.linalg.norm(n_vec))
                                if n_norm > 1e-6:
                                    normal_world = n_vec / n_norm
                    if gaps_at:
                        if normal_world is None:
                            normal_world = np.array([0.0, 0.0, 1.0], dtype=float)
                        dp_lat = dp - float(np.dot(dp, normal_world)) * normal_world
                        support_gaps[sup] = dict(
                            pre_signed_gap_m=gaps_at.get('pre'),
                            boundary_signed_gap_m=gaps_at.get('boundary'),
                            lateral_displacement_m=float(np.linalg.norm(dp_lat)),
                        )
                lat_disp = (
                    max(v['lateral_displacement_m'] for v in support_gaps.values())
                    if support_gaps else float(np.linalg.norm(dp[:2]))
                )
                min_pre_gap = min((v['pre_signed_gap_m'] for v in support_gaps.values() if v.get('pre_signed_gap_m') is not None), default=None)
                min_end_gap = min((v['boundary_signed_gap_m'] for v in support_gaps.values() if v.get('boundary_signed_gap_m') is not None), default=None)

                if rollout_ctx is None and rollout_setup_error is None:
                    try:
                        rollout_ctx = _prepare_pure_object_rollout_model(native)
                    except Exception as exc:
                        rollout_setup_error = str(exc)
                if rollout_ctx is not None:
                    rollout_model, _hand_bodies, hand_geoms, static_geom_ids = rollout_ctx
                    dynamic_landing = _run_dynamic_landing_rollout(
                        rollout_model,
                        hand_geoms,
                        static_geom_ids,
                        native,
                        entity,
                        free_ents,
                        tracks,
                        k_pre,
                        k_end,
                        times,
                        check_supports,
                    )
                else:
                    dynamic_landing = dict(
                        status='unavailable',
                        reason=f'rollout_setup_failed: {rollout_setup_error}',
                    )

                abrupt_reasons = []
                if stat_onset and not prev_sup:
                    near_gap = min(g for g in (min_pre_gap, min_end_gap) if g is not None) if (min_pre_gap is not None or min_end_gap is not None) else None
                    if near_gap is not None and near_gap <= 0.015 and lat_disp >= 0.012:
                        abrupt_reasons.append(
                            f'unsupported->stationary transition at frame {boundary_frame} moves {lat_disp*1000:.1f} mm laterally over frames {int(frames[k_pre])}->{boundary_frame} while within {near_gap*1000:.1f} mm of support'
                        )
                    if min_end_gap is not None and min_end_gap > 0.005:
                        abrupt_reasons.append(
                            f'unsupported->stationary transition at frame {boundary_frame} still has {min_end_gap*1000:.1f} mm gap above declared support'
                        )
                if dynamic_landing.get('status') == 'ok':
                    if dynamic_landing['landing_max_static_penetration_mm'] > LANDING_STATIC_PENETRATION_WARN_MM:
                        abrupt_reasons.append('landing_static_penetration')
                    if dynamic_landing['landing_settle_tilt_rad'] > LANDING_SETTLE_TILT_WARN_RAD:
                        abrupt_reasons.append('landing_settle_tilt')
                    if dynamic_landing['landing_settle_drift_mm'] > LANDING_SETTLE_DRIFT_WARN_MM:
                        abrupt_reasons.append('landing_settle_drift')

                transitions.append(dict(
                    entity=entity,
                    boundary_frame=boundary_frame,
                    pre_frame=int(frames[k_pre]),
                    transition=('support_acquired+stationary_onset' if (added_sup and stat_onset) else ('stationary_onset' if stat_onset else 'support_acquired')),
                    added_supports=added_sup,
                    support_gaps=support_gaps,
                    total_displacement_m=float(np.linalg.norm(dp)),
                    lateral_displacement_m=lat_disp,
                    rotation_delta_rad=rot_delta,
                    dynamic_landing=dynamic_landing,
                    abrupt_warning=bool(abrupt_reasons),
                    warning_reasons=abrupt_reasons,
                ))
    finally:
        native.data.qpos[:] = saved_qpos
        mujoco.mj_kinematics(native.model, native.data)
    return dict(
        transitions=transitions,
        warning_count=sum(1 for t in transitions if t['abrupt_warning']),
        support_releases=support_releases,
        support_release_contradiction_count=sum(1 for r in support_releases if r['hard_contradiction']),
        support_release_warning_count=sum(1 for r in support_releases if r['warning']),
    )


_INCREMENTAL_MAX_DIRTY_FRACTION = 0.60
_INCREMENTAL_TRACK_DIFF_TOL = 1e-12


def _compute_model_identity(native):
    """Deterministic SHA-256 fingerprint of a compiled MuJoCo model and entity-geom binding."""
    h = hashlib.sha256()
    products = getattr(native, 'products', None)
    if isinstance(products, dict):
        cached_model = products.get('cached_native_model')
        if isinstance(cached_model, dict) and cached_model.get('sha256'):
            h.update(b'cached_model:')
            h.update(str(cached_model['sha256']).encode('utf-8'))
    model = native.model
    h.update(
        f'dims:{int(model.nbody)}:{int(model.njnt)}:{int(model.ngeom)}:{int(model.nmesh)}:'
        f'{int(model.nv)}:{int(model.nq)}:{float(model.opt.timestep):.17g}'.encode('utf-8')
    )
    for attr in (
        'geom_type', 'geom_bodyid', 'geom_dataid', 'geom_contype', 'geom_conaffinity',
        'geom_size', 'geom_pos', 'geom_quat', 'geom_rbound',
        'body_parentid', 'body_pos', 'body_quat',
        'qpos0', 'mesh_vert', 'mesh_face', 'mesh_vertadr', 'mesh_vertnum',
        'mesh_faceadr', 'mesh_facenum',
    ):
        arr = getattr(model, attr, None)
        if arr is not None:
            a = np.ascontiguousarray(arr)
            h.update(attr.encode('utf-8'))
            h.update(str(a.shape).encode('utf-8'))
            h.update(a.tobytes())
    by_entity = getattr(native, 'by_entity', {}) or {}
    for ent in sorted(by_entity):
        h.update(f'ent:{ent}:'.encode('utf-8'))
        h.update(np.asarray(sorted(map(int, by_entity[ent])), dtype=np.int64).tobytes())
    for ent in sorted(getattr(native, 'static', ()) or ()):
        h.update(f'static:{ent}'.encode('utf-8'))
    obj_joints = getattr(native, 'object_joints', {}) or {}
    for ent in sorted(obj_joints):
        h.update(f'ojnt:{ent}:{int(obj_joints[ent])}'.encode('utf-8'))
    hands = getattr(native, 'hands', {}) or {}
    for side in sorted(hands):
        jid, addrs = hands[side]
        h.update(f'hand:{side}:{int(jid)}:'.encode('utf-8'))
        h.update(np.ascontiguousarray(addrs, dtype=np.int64).tobytes())
    return h.hexdigest()


def _hash_tracks_dict(tracks_dict):
    """Exact SHA-256 over a mapping of entity name -> float64 numpy track array."""
    h = hashlib.sha256()
    for key in sorted(tracks_dict):
        arr = np.ascontiguousarray(tracks_dict[key], dtype=np.float64)
        h.update(str(key).encode('utf-8'))
        h.update(str(arr.shape).encode('utf-8'))
        h.update(arr.tobytes())
    return h.hexdigest()


def _hash_static_poses(static_poses):
    """Exact SHA-256 over static entity world 4x4 pose matrices."""
    return _hash_tracks_dict(static_poses)


def _compute_dirty_frame_mask(cur_tracks, base_tracks, *, tol=_INCREMENTAL_TRACK_DIFF_TOL):
    """Compare compiled tracks frame-by-frame (`max(|cur - base|) > tol`).

    Returns `(dirty_mask, dirty_fraction)` or `(None, None)` if keys/shapes mismatch.
    """
    if not isinstance(cur_tracks, dict) or not isinstance(base_tracks, dict):
        return None, None
    if set(cur_tracks.keys()) != set(base_tracks.keys()):
        return None, None
    if not cur_tracks:
        return np.zeros(0, dtype=bool), 0.0
    n_frames = None
    dirty = None
    for key in sorted(cur_tracks):
        cur = np.asarray(cur_tracks[key], dtype=np.float64)
        base = np.asarray(base_tracks[key], dtype=np.float64)
        if cur.shape != base.shape or cur.ndim < 1:
            return None, None
        if n_frames is None:
            n_frames = int(cur.shape[0])
            dirty = np.zeros(n_frames, dtype=bool)
        elif int(cur.shape[0]) != n_frames:
            return None, None
        if n_frames == 0:
            continue
        finite_both = np.isfinite(cur) & np.isfinite(base)
        elem_dirty = np.where(finite_both, np.abs(cur - base) > float(tol), cur != base)
        if elem_dirty.ndim == 1:
            dirty |= elem_dirty
        else:
            dirty |= np.any(elem_dirty, axis=tuple(range(1, elem_dirty.ndim)))
    if dirty is None:
        return None, None
    frac = float(dirty.mean()) if len(dirty) else 0.0
    return dirty, frac


def _select_best_cache_entry(entries, *, context_key, cur_tracks,
                             max_dirty_frac=_INCREMENTAL_MAX_DIRTY_FRACTION,
                             tol=_INCREMENTAL_TRACK_DIFF_TOL):
    """Select the cached entry matching `context_key` with smallest dirty fraction <= `max_dirty_frac`."""
    best_entry = None
    best_mask = None
    best_frac = None
    for entry in entries or ():
        if not isinstance(entry, dict) or entry.get('context_key') != context_key:
            continue
        mask, frac = _compute_dirty_frame_mask(cur_tracks, entry.get('tracks') or {}, tol=tol)
        if mask is None:
            continue
        if best_frac is None or frac < best_frac:
            best_entry, best_mask, best_frac = entry, mask, frac
    if best_entry is not None and best_frac is not None and best_frac <= float(max_dirty_frac):
        return best_entry, best_mask, float(best_frac)
    return None, best_mask, best_frac


def _update_cache_entries(entries, new_entry, *, context_key):
    """Maintain at most 2 entries per `context_key`: frozen initial anchor + latest evaluated state."""
    same = [e for e in (entries or ()) if isinstance(e, dict) and e.get('context_key') == context_key]
    if not same:
        return [new_entry]
    anchor = same[0]
    mask, frac = _compute_dirty_frame_mask(new_entry['tracks'], anchor['tracks'])
    if mask is not None and frac == 0.0:
        return [new_entry]
    return [anchor, new_entry]


def _extract_compiled_native_tracks(native, *, include_hands=True):
    """Extract compiled source-clock tracks for all free objects (and optionally hands)."""
    tracks = {}
    for name in sorted(getattr(native, 'object_joints', {}) or ()):
        tracks[f'obj:{name}'] = np.asarray(native.object_tracks[name], dtype=np.float64)
    if include_hands:
        hands_prod = (getattr(native, 'products', {}) or {}).get('hands') or {}
        for side in sorted(getattr(native, 'hands', {}) or ()):
            hrow = hands_prod.get(side)
            if isinstance(hrow, dict):
                tracks[f'hand_wrist:{side}'] = np.asarray(hrow['wrist'], dtype=np.float64)
                tracks[f'hand_q:{side}'] = np.asarray(hrow['q'], dtype=np.float64)
    return tracks


def _collect_static_poses_native(native):
    """Compute world 4x4 poses of all static entities via mj_kinematics without mutating qpos."""
    import mujoco

    saved_qpos = native.data.qpos.copy()
    try:
        mujoco.mj_kinematics(native.model, native.data)
        static_poses = {}
        for name in sorted(getattr(native, 'static', ()) or ()):
            if name == 'environment' or name not in native.bodies:
                continue
            bid = native.bodies[name]
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = np.asarray(native.data.xmat[bid], dtype=np.float64).reshape(3, 3)
            T[:3, 3] = np.asarray(native.data.xpos[bid], dtype=np.float64)
            static_poses[name] = T
        return static_poses
    finally:
        native.data.qpos[:] = saved_qpos
        mujoco.mj_kinematics(native.model, native.data)


def _probe_incremental(native, frames, *, base_state_cache=None, include_hand_pairs=True):
    """Bit-exact incremental counterpart to `native.probe(frames)` using `base_state_cache`."""
    if not isinstance(base_state_cache, dict) or len(native.clock) < 2:
        return native.probe(frames, include_hand_pairs=include_hand_pairs)

    vertices = native.products['semantic_vertices']
    axes = {}
    v_hash = hashlib.sha256()
    for name in sorted(vertices):
        points = vertices[name]
        v_hash.update(str(name).encode('utf-8'))
        v_hash.update(np.ascontiguousarray(points, dtype=np.float64).tobytes())
    for name, points in vertices.items():
        axis = axes_of(points)[:, 0]
        coordinates = points @ axis
        axes[name] = axis, coordinates.min(), coordinates.max()

    requested = set(map(int, frames))
    pairs = native.probe_pairs(include_hand_pairs=include_hand_pairs)

    model_id = _compute_model_identity(native)
    static_hash = _hash_static_poses(_collect_static_poses_native(native))
    src_frames = np.asarray(native.products['frames'], dtype=np.int64)
    clk_hash = hashlib.sha256(
        np.ascontiguousarray(native.clock, dtype=np.float64).tobytes()
        + np.ascontiguousarray(src_frames, dtype=np.int64).tobytes()
    ).hexdigest()
    pairs_sig = tuple(
        (tuple(sorted(identity.items())), tuple(map(int, first)), tuple(map(int, second)), labels)
        for identity, first, second, labels in pairs
    )
    context_key = (model_id, static_hash, clk_hash, v_hash.hexdigest(), pairs_sig)
    src_tracks = _extract_compiled_native_tracks(native, include_hands=True)
    n_src = len(native.clock)

    prev_entry, dirty_mask, dirty_frac = _select_best_cache_entry(
        base_state_cache.get('probe'),
        context_key=context_key,
        cur_tracks=src_tracks,
    )
    if prev_entry is not None and dirty_mask is not None:
        frame_samples = list(prev_entry['frame_samples'])
        dirty_indices = np.flatnonzero(dirty_mask)
        cache_hit = True
        fallback_full = False
    else:
        frame_samples = [None] * n_src
        dirty_indices = np.arange(n_src, dtype=np.int64)
        cache_hit = False
        fallback_full = dirty_frac is not None and dirty_frac > _INCREMENTAL_MAX_DIRTY_FRACTION

    if len(dirty_indices):
        tracks_dirty = native.sample(native.clock[dirty_indices])
        for pos_i, frame_idx in enumerate(dirty_indices):
            native.pose(pos_i, tracks_dirty)
            contacts, queries = native.collision_witnesses(), {}
            lw_list = []
            for _identity, first, second, labels in pairs:
                witness = native.pair_gap(first, second, contacts, queries)
                lw_list.append(native.local_witness(witness, labels, axes) if witness is not None else None)
            frame_samples[int(frame_idx)] = lw_list

    extrema, measured, rows = {}, set(), []
    for i, time_s in enumerate(native.clock):
        frame = int(src_frames[i])
        lw_list = frame_samples[i]
        sample = [] if i in requested else None
        for index, (identity, _first, _second, _labels) in enumerate(pairs):
            lw = lw_list[index]
            if lw is not None:
                measured.add(index)
                best = extrema.get(index)
                if best is None or lw['min_signed_distance_m'] < best['min_signed_distance_m']:
                    extrema[index] = dict(identity, source_frame=frame, reference_time_s=float(time_s), **lw)
            if sample is not None:
                sample.append(dict(identity, **(lw if lw is not None else dict(status='unmeasured'))))
        if sample is not None:
            rows.append(dict(source_frame=frame, reference_time_s=float(time_s), pairs=sample))

    new_entry = dict(
        context_key=context_key,
        tracks={k: v.copy() for k, v in src_tracks.items()},
        frame_samples=frame_samples,
    )
    base_state_cache['probe'] = _update_cache_entries(
        base_state_cache.get('probe'), new_entry, context_key=context_key
    )
    base_state_cache.setdefault('last_stats', {})['probe'] = dict(
        cache_hit=bool(cache_hit),
        fallback_full=bool(fallback_full),
        total_frames=int(n_src),
        dirty_frames=int(len(dirty_indices)),
        skipped_frames=int(n_src - len(dirty_indices)),
        dirty_fraction=float(dirty_frac) if dirty_frac is not None else 1.0,
    )
    return dict(
        source_samples=len(native.clock),
        pair_extrema=[extrema.get(i, dict(row[0], status='unmeasured')) for i, row in enumerate(pairs)],
        rows=rows,
        unmeasured_pairs=[row[0] for i, row in enumerate(pairs) if i not in measured],
    )


def _penetration_sweep_incremental(native, *, base_state_cache=None):
    """Bit-exact incremental counterpart to `native.penetration_sweep()` using `base_state_cache`."""
    from .native_scene import native_clock

    if not isinstance(base_state_cache, dict) or len(native.clock) < 2:
        return native.penetration_sweep()

    clock = native_clock(native.clock, float(native.model.opt.timestep))
    source_frames = np.asarray(native.products['frames'], dtype=int)
    n_src = len(native.clock)
    n_dense = len(clock)

    model_id = _compute_model_identity(native)
    static_hash = _hash_static_poses(_collect_static_poses_native(native))
    clk_hash = hashlib.sha256(
        np.ascontiguousarray(native.clock, dtype=np.float64).tobytes()
        + np.ascontiguousarray(source_frames, dtype=np.int64).tobytes()
        + np.ascontiguousarray(clock, dtype=np.float64).tobytes()
    ).hexdigest()
    context_key = (model_id, static_hash, clk_hash, int(n_src), int(n_dense))
    src_tracks = _extract_compiled_native_tracks(native, include_hands=True)

    prev_entry, dirty_src, dirty_src_frac = _select_best_cache_entry(
        base_state_cache.get('penetration_sweep'),
        context_key=context_key,
        cur_tracks=src_tracks,
    )

    use_incremental = False
    dirty_dense_frac = 1.0
    if prev_entry is not None and dirty_src is not None:
        # Piecewise linear/SLERP interpolation at clock[i] depends ONLY on its two bracketing source frames.
        hi_idx = np.clip(np.searchsorted(native.clock, clock, side='left'), 0, n_src - 1)
        lo_idx = np.maximum(hi_idx - 1, 0)
        dirty_dense = dirty_src[lo_idx] | dirty_src[hi_idx]
        dirty_dense_frac = float(dirty_dense.mean()) if n_dense else 0.0
        if dirty_dense_frac <= _INCREMENTAL_MAX_DIRTY_FRACTION:
            use_incremental = True

    if use_incremental:
        step_contacts = list(prev_entry['step_contacts'])
        dirty_indices = np.flatnonzero(dirty_dense)
        cache_hit = True
        fallback_full = False
    else:
        step_contacts = [()] * n_dense
        dirty_indices = np.arange(n_dense, dtype=np.int64)
        cache_hit = False
        fallback_full = (
            (dirty_src_frac is not None and dirty_src_frac > _INCREMENTAL_MAX_DIRTY_FRACTION)
            or (dirty_src is not None and dirty_dense_frac > _INCREMENTAL_MAX_DIRTY_FRACTION)
        )

    if len(dirty_indices):
        tracks_dirty = native.sample(clock[dirty_indices])
        owners = native.owners
        for pos_i, step_i in enumerate(dirty_indices):
            native.pose(pos_i, tracks_dirty)
            ncon = int(native.data.ncon)
            if ncon == 0:
                step_contacts[int(step_i)] = ()
                continue
            rows_c = []
            for contact in native.data.contact[:ncon]:
                dist = float(contact.dist)
                if dist >= 0.0:
                    continue
                g1, g2 = map(int, contact.geom)
                a, b = (g1, g2) if g1 <= g2 else (g2, g1)
                if a not in owners or b not in owners:
                    continue
                rows_c.append((
                    g1,
                    g2,
                    dist,
                    (float(contact.frame[0]), float(contact.frame[1]), float(contact.frame[2])),
                    (float(contact.pos[0]), float(contact.pos[1]), float(contact.pos[2])),
                ))
            step_contacts[int(step_i)] = tuple(rows_c) if rows_c else ()

    closest = {}
    part_agg = {}
    for i, contacts_i in enumerate(step_contacts):
        if not contacts_i:
            continue
        time_s = float(clock[i])
        src_frame = None
        for g1, g2, dist, frame_dir, cpos in contacts_i:
            a, b = (g1, g2) if g1 <= g2 else (g2, g1)
            limit = native.penetration_limit(a, b)
            if limit is None:
                continue
            if (a, b) not in closest or dist < closest[a, b]['signed_gap_m']:
                closest[a, b] = dict(
                    reference_time_s=time_s,
                    signed_gap_m=dist,
                    limit_m=float(limit),
                    geoms=[native.model.geom(g).name for g in (a, b)],
                    entities=[native.owners[a], native.owners[b]],
                )
            excess = -dist - float(limit)
            if excess <= 0.0:
                continue
            if src_frame is None:
                src_frame = int(source_frames[int(np.argmin(np.abs(native.clock - time_s)))])
            if native._actor_sort_key(g1) <= native._actor_sort_key(g2):
                first_g, second_g = g1, g2
                escape = -np.asarray(frame_dir, dtype=float)
            else:
                first_g, second_g = g2, g1
                escape = np.asarray(frame_dir, dtype=float)
            norm = float(np.linalg.norm(escape))
            if norm > 1e-12:
                escape = escape / norm
            part_key = (native.actor_label(first_g), native.actor_label(second_g))
            entry = part_agg.get(part_key)
            if entry is None:
                part_agg[part_key] = dict(
                    actors=[part_key[0], part_key[1]],
                    first_frame=src_frame,
                    last_frame=src_frame,
                    worst_step_index=i,
                    worst_frame=src_frame,
                    reference_time_s=time_s,
                    signed_gap_m=dist,
                    limit_m=float(limit),
                    excess_m=float(excess),
                    escape_world_dir=escape,
                    contact_pos=np.asarray(cpos, dtype=float).copy(),
                    geom_pair=(first_g, second_g),
                    geoms=[native.model.geom(first_g).name, native.model.geom(second_g).name],
                )
            else:
                if src_frame < entry['first_frame']:
                    entry['first_frame'] = src_frame
                if src_frame > entry['last_frame']:
                    entry['last_frame'] = src_frame
                if excess > entry['excess_m']:
                    entry.update(
                        worst_step_index=i,
                        worst_frame=src_frame,
                        reference_time_s=time_s,
                        signed_gap_m=dist,
                        limit_m=float(limit),
                        excess_m=float(excess),
                        escape_world_dir=escape,
                        contact_pos=np.asarray(cpos, dtype=float).copy(),
                        geom_pair=(first_g, second_g),
                        geoms=[native.model.geom(first_g).name, native.model.geom(second_g).name],
                    )

    rows = list(closest.values())
    for row in rows:
        row['excess_m'] = max(0.0, -row['signed_gap_m'] - row['limit_m'])
    excess = max((row['excess_m'] for row in rows), default=0.0)
    part_failures = []
    ranked_parts = sorted(part_agg.values(), key=lambda row: (-row['excess_m'], tuple(row['actors'])))
    for entry in ranked_parts:
        worst_idx = int(entry['worst_step_index'])
        hint_tracks = native.sample(clock[worst_idx:worst_idx + 1])
        native.pose(0, hint_tracks)
        first_g, second_g = entry['geom_pair']
        hint = native._whitebox_hint(
            first_g, second_g, entry['contact_pos'], entry['escape_world_dir'], entry['excess_m']
        )
        part_failures.append(dict(
            actors=entry['actors'],
            affected_frames=[int(entry['first_frame']), int(entry['last_frame'])],
            worst_frame=int(entry['worst_frame']),
            reference_time_s=entry['reference_time_s'],
            signed_gap_m=entry['signed_gap_m'],
            limit_m=entry['limit_m'],
            excess_m=entry['excess_m'],
            escape_world_dir=entry['escape_world_dir'].tolist(),
            geoms=entry['geoms'],
            whitebox_hint=hint,
        ))

    new_entry = dict(
        context_key=context_key,
        tracks={k: v.copy() for k, v in src_tracks.items()},
        step_contacts=step_contacts,
    )
    base_state_cache['penetration_sweep'] = _update_cache_entries(
        base_state_cache.get('penetration_sweep'), new_entry, context_key=context_key
    )
    base_state_cache.setdefault('last_stats', {})['penetration_sweep'] = dict(
        cache_hit=bool(cache_hit),
        fallback_full=bool(fallback_full),
        total_native_steps=int(n_dense),
        dirty_native_steps=int(len(dirty_indices)),
        skipped_native_steps=int(n_dense - len(dirty_indices)),
        dirty_source_fraction=float(dirty_src_frac) if dirty_src_frac is not None else 1.0,
        dirty_dense_fraction=float(dirty_dense_frac),
    )
    return dict(
        passed=excess <= 0.0,
        native_samples=n_dense,
        max_penetration_m=max((-row['signed_gap_m'] for row in rows), default=0.0),
        max_excess_m=excess,
        pairs=rows,
        failures=[row for row in rows if row['excess_m'] > 0.0],
        part_failures=part_failures,
    )


def measure_near_field_interactions(native, *, near_field_m=0.012, contact_gap_m=0.008,
                                    wp_dist_m=0.010, min_frames=5, min_span_m=0.015, max_pairs=6,
                                    base_state_cache=None):
    """Label-free multi-pair near-field surface-point fidelity diagnostic (free-free and non-stationary free-static)."""
    import mujoco
    from library.model import set_free
    from .trajectory_edits import frame_index

    fit = (native.products or {}).get('fit') or {}
    raw_objs = fit.get('T_world_object_raw')
    cur_objs = fit.get('T_world_object')
    ids = list(map(str, fit.get('object_ids', ())))
    frames = np.asarray(native.products.get('frames', ()), dtype=int)
    times = np.asarray(native.clock, dtype=float)
    n = len(frames)
    if raw_objs is None or cur_objs is None or n < min_frames:
        return dict(pairs=[], warning_count=0)

    free_ents = sorted(
        e for e in native.object_joints
        if e in native.by_entity and native.by_entity[e]
        and str(native.document['entities'][e]['asset_id']) in ids
    )
    static_ents = sorted(
        e for e in native.static
        if e != 'environment' and e in native.by_entity and native.by_entity[e] and e in native.bodies
    )
    if not free_ents:
        return dict(pairs=[], warning_count=0)

    raw_tracks = {}
    cur_tracks = {}
    for e in free_ents:
        oi = ids.index(str(native.document['entities'][e]['asset_id']))
        raw_tracks[e] = np.asarray(raw_objs[oi], dtype=np.float64)
        cur_tracks[e] = np.asarray(cur_objs[oi], dtype=np.float64)

    # Read static entity body poses once.
    saved_qpos = native.data.qpos.copy()
    try:
        mujoco.mj_kinematics(native.model, native.data)
        static_poses = {}
        for s in static_ents:
            bid = native.bodies[s]
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = np.asarray(native.data.xmat[bid], dtype=np.float64).reshape(3, 3)
            T[:3, 3] = np.asarray(native.data.xpos[bid], dtype=np.float64)
            static_poses[s] = T

        semantic_entities = (
            native.document.get('authoring_state', {})
            .get('spec', {})
            .get('semantic_spec', {})
            .get('entities', {})
        )

        def _resting_mask(actor, target):
            mask = np.zeros(n, dtype=bool)
            body = semantic_entities.get(actor) if isinstance(semantic_entities, dict) else None
            if not isinstance(body, dict):
                return mask
            for phase in (body.get('phases') or ()):
                if not isinstance(phase, dict) or not phase.get('stationary'):
                    continue
                sups = set(phase.get('support_entities') or ())
                if target not in sups:
                    continue
                b = phase.get('source_frames')
                if isinstance(b, (list, tuple)) and len(b) == 2:
                    try:
                        s_i = frame_index(frames, int(b[0]))
                        e_i = frame_index(frames, int(b[1]))
                        if e_i >= s_i:
                            mask[s_i:e_i + 1] = True
                    except Exception:
                        continue
            return mask

        # Build candidate (actor, target) pairs: free-free (faster mover = actor) + free-static.
        pair_list = []
        for i_a in range(len(free_ents)):
            for i_b in range(i_a + 1, len(free_ents)):
                ea, eb = free_ents[i_a], free_ents[i_b]
                pa = float(np.linalg.norm(np.diff(raw_tracks[ea][:, :3, 3], axis=0), axis=1).sum())
                pb = float(np.linalg.norm(np.diff(raw_tracks[eb][:, :3, 3], axis=0), axis=1).sum())
                pair_list.append((ea, eb) if pa >= pb else (eb, ea))
        for ea in free_ents:
            for st in static_ents:
                pair_list.append((ea, st))

        if not pair_list:
            return dict(pairs=[], warning_count=0)

        use_cache = isinstance(base_state_cache, dict)
        model_id = _compute_model_identity(native) if use_cache else None
        static_poses_hash = _hash_static_poses(static_poses) if use_cache else None
        frames_hash = (
            hashlib.sha256(np.ascontiguousarray(frames, dtype=np.int64).tobytes()).hexdigest()
            if use_cache else None
        )

        # Pass 1 over timeline: frozen reference RGB fit distances and closest actor-surface points.
        raw_cache_hit = False
        raw_collision_frames = 0
        if use_cache:
            raw_cache = base_state_cache.setdefault('near_field_raw', {})
            raw_cache_key = (
                model_id,
                _hash_tracks_dict(raw_tracks),
                tuple(free_ents),
                tuple(static_ents),
                static_poses_hash,
                frames_hash,
                float(contact_gap_m),
            )
            cached_raw = raw_cache.get(raw_cache_key)
            if isinstance(cached_raw, dict):
                raw_dists = cached_raw['raw_dists']
                raw_p_actor = cached_raw['raw_p_actor']
                raw_normals = cached_raw['raw_normals']
                raw_cache_hit = True
        if not raw_cache_hit:
            raw_dists = {p: np.full(n, np.inf, dtype=np.float64) for p in pair_list}
            raw_p_actor = {p: np.zeros((n, 3), dtype=np.float64) for p in pair_list}
            raw_normals = {p: np.zeros((n, 3), dtype=np.float64) for p in pair_list}
            for k in range(n):
                for e in free_ents:
                    set_free(native.model, native.data, native.object_joints[e], raw_tracks[e][k])
                mujoco.mj_kinematics(native.model, native.data)
                mujoco.mj_collision(native.model, native.data)
                contacts, queries = native.collision_witnesses(), {}
                for pair in pair_list:
                    ea, eb = pair
                    w = native.pair_gap(native.by_entity[ea], native.by_entity[eb], contacts, queries)
                    if w is not None:
                        raw_dists[pair][k] = float(w['min_signed_distance_m'])
                        raw_p_actor[pair][k] = np.asarray(w['points_world_m'][0], dtype=np.float64)
                        if 'normal_a_to_b_world' in w:
                            raw_normals[pair][k] = np.asarray(w['normal_a_to_b_world'], dtype=np.float64)
            raw_collision_frames = n
            if use_cache:
                if len(raw_cache) >= 4:
                    raw_cache.clear()
                raw_cache[raw_cache_key] = dict(
                    raw_dists=raw_dists,
                    raw_p_actor=raw_p_actor,
                    raw_normals=raw_normals,
                )

        def _target_track(ent, use_raw):
            if ent in static_poses:
                return np.broadcast_to(static_poses[ent], (n, 4, 4))
            return raw_tracks[ent] if use_raw else cur_tracks[ent]

        def _world_to_local(T_arr, pts_w):
            rel = pts_w - T_arr[:, :3, 3]
            return np.einsum('nji,nj->ni', T_arr[:, :3, :3], rel)

        def _local_to_world(T_arr, pt_local):
            return np.einsum('nij,j->ni', T_arr[:, :3, :3], pt_local) + T_arr[:, :3, 3]

        # Semantic windowing runs fresh every call over cached/computed raw geometry.
        pending_windows = []
        for pair in pair_list:
            ea, eb = pair
            rest = _resting_mask(ea, eb)
            near = (~rest) & (raw_dists[pair] <= float(near_field_m))
            # Bridge single-frame drop inside near-field.
            bridged = near.copy()
            for k in range(1, n - 1):
                if (not bridged[k]) and (not rest[k]) and bridged[k - 1] and bridged[k + 1]:
                    bridged[k] = True

            # Extract contiguous windows >= min_frames.
            segments = []
            k = 0
            while k < n:
                if not bridged[k]:
                    k += 1
                    continue
                j = k
                while j < n and bridged[j]:
                    j += 1
                if j - k >= int(min_frames):
                    segments.append((k, j - 1))
                k = j

            if not segments:
                continue

            T_a_raw = raw_tracks[ea]
            T_b_raw = _target_track(eb, use_raw=True)
            T_a_cur = cur_tracks[ea]
            T_b_cur = _target_track(eb, use_raw=False)

            for s_i, e_i in segments:
                sl = slice(s_i, e_i + 1)
                valid_w = np.isfinite(raw_dists[pair][sl])
                if not np.any(valid_w):
                    continue
                pts_a_loc = _world_to_local(T_a_raw[sl][valid_w], raw_p_actor[pair][sl][valid_w])
                wp_local = np.median(pts_a_loc, axis=0)

                wp_raw_b = _world_to_local(T_b_raw[sl], _local_to_world(T_a_raw[sl], wp_local))
                centered = wp_raw_b - wp_raw_b.mean(axis=0, keepdims=True)
                n_w = raw_normals[pair][sl][valid_w]
                n_loc = np.einsum('nji,nj->ni', T_b_raw[sl][valid_w, :3, :3], n_w)
                mean_n = n_loc.mean(axis=0)
                if float(np.linalg.norm(mean_n)) > 1e-4:
                    mean_n = mean_n / float(np.linalg.norm(mean_n))
                    tan_centered = centered - np.outer(centered @ mean_n, mean_n)
                    if float(np.linalg.norm(tan_centered)) > 1e-4:
                        centered = tan_centered
                if float(np.linalg.norm(centered)) < 1e-6:
                    continue
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                slide_axis = vt[0]
                s_raw_1d = wp_raw_b @ slide_axis
                s_raw_filt = _smooth_1d_series(s_raw_1d)
                raw_span_m = float(s_raw_filt.max() - s_raw_filt.min())
                if raw_span_m < float(min_span_m):
                    continue

                if eb in static_poses and np.all(rest[sl]):
                    continue

                hyst_m = max(0.005, 0.15 * raw_span_m)
                pending_windows.append(dict(
                    pair=pair,
                    s_i=s_i,
                    e_i=e_i,
                    wp_local=wp_local,
                    slide_axis=slide_axis,
                    hyst_m=hyst_m,
                    wp_raw_b=wp_raw_b,
                    s_raw_1d=s_raw_1d,
                    T_a_cur=T_a_cur,
                    T_b_cur=T_b_cur,
                ))

        # Pass 2: Candidate pairwise distance evaluation with compiled-track dirty-frame reuse.
        cand_cache_hit = False
        cand_fallback_full = False
        cand_dirty_frac = None
        cand_context_key = None
        if use_cache:
            cand_context_key = (
                model_id,
                tuple(free_ents),
                tuple(static_ents),
                static_poses_hash,
                int(n),
                frames_hash,
            )
            prev_cand, dirty_mask, cand_dirty_frac = _select_best_cache_entry(
                base_state_cache.get('near_field_cand'),
                context_key=cand_context_key,
                cur_tracks=cur_tracks,
            )
            if prev_cand is not None and dirty_mask is not None:
                cur_dists_full = {
                    p: prev_cand['cur_dists'][p].copy()
                    if p in prev_cand['cur_dists'] else np.full(n, np.inf, dtype=np.float64)
                    for p in pair_list
                }
                cur_valid_full = {
                    p: prev_cand['cur_valid'][p].copy()
                    if p in prev_cand['cur_valid'] else np.zeros(n, dtype=bool)
                    for p in pair_list
                }
                for p in pair_list:
                    cur_valid_full[p][dirty_mask] = False
                cand_cache_hit = True
            else:
                cur_dists_full = {p: np.full(n, np.inf, dtype=np.float64) for p in pair_list}
                cur_valid_full = {p: np.zeros(n, dtype=bool) for p in pair_list}
                cand_fallback_full = (
                    cand_dirty_frac is not None and cand_dirty_frac > _INCREMENTAL_MAX_DIRTY_FRACTION
                )
        else:
            cur_dists_full = {p: np.full(n, np.inf, dtype=np.float64) for p in pair_list}
            cur_valid_full = {p: np.zeros(n, dtype=bool) for p in pair_list}

        needed_by_frame = {}
        total_window_pair_frames = 0
        skipped_pair_frames = 0
        for win in pending_windows:
            pair = win['pair']
            valid_arr = cur_valid_full[pair]
            for fk in range(win['s_i'], win['e_i'] + 1):
                total_window_pair_frames += 1
                if valid_arr[fk]:
                    skipped_pair_frames += 1
                else:
                    needed_by_frame.setdefault(fk, set()).add(pair)

        for fk in sorted(needed_by_frame):
            for e in free_ents:
                set_free(native.model, native.data, native.object_joints[e], cur_tracks[e][fk])
            mujoco.mj_kinematics(native.model, native.data)
            mujoco.mj_collision(native.model, native.data)
            contacts, queries = native.collision_witnesses(), {}
            for pair in needed_by_frame[fk]:
                ea, eb = pair
                w = native.pair_gap(native.by_entity[ea], native.by_entity[eb], contacts, queries)
                cur_dists_full[pair][fk] = float(w['min_signed_distance_m']) if w is not None else np.inf
                cur_valid_full[pair][fk] = True

        if use_cache:
            new_cand_entry = dict(
                context_key=cand_context_key,
                tracks={e: cur_tracks[e].copy() for e in free_ents},
                cur_dists=cur_dists_full,
                cur_valid=cur_valid_full,
            )
            base_state_cache['near_field_cand'] = _update_cache_entries(
                base_state_cache.get('near_field_cand'), new_cand_entry, context_key=cand_context_key
            )
            base_state_cache.setdefault('last_stats', {})['near_field'] = dict(
                raw_cache_hit=bool(raw_cache_hit),
                raw_collision_frames=int(raw_collision_frames),
                cand_cache_hit=bool(cand_cache_hit),
                cand_fallback_full=bool(cand_fallback_full),
                cand_dirty_fraction=float(cand_dirty_frac) if cand_dirty_frac is not None else 1.0,
                cand_collision_frames=int(len(needed_by_frame)),
                cand_window_pair_frames=int(total_window_pair_frames),
                cand_skipped_pair_frames=int(skipped_pair_frames),
            )

        detected = []
        for win in pending_windows:
            pair = win['pair']
            ea, eb = pair
            s_i, e_i = win['s_i'], win['e_i']
            sl = slice(s_i, e_i + 1)
            wp_local = win['wp_local']
            slide_axis = win['slide_axis']
            hyst_m = win['hyst_m']
            wp_raw_b = win['wp_raw_b']
            s_raw_1d = win['s_raw_1d']
            T_a_cur = win['T_a_cur']
            T_b_cur = win['T_b_cur']

            raw_wp_dist = _target_surface_distance_local(native.model, native.by_entity[eb], wp_raw_b)
            raw_eval = _evaluate_contact_window_series(
                raw_dists[pair][sl], raw_wp_dist, s_raw_1d, contact_gap_m, wp_dist_m, hyst_m
            )

            cur_dists = cur_dists_full[pair][sl]
            wp_cur_b = _world_to_local(T_b_cur[sl], _local_to_world(T_a_cur[sl], wp_local))
            cur_wp_dist = _target_surface_distance_local(native.model, native.by_entity[eb], wp_cur_b)
            s_cur_1d = wp_cur_b @ slide_axis
            cur_eval = _evaluate_contact_window_series(
                cur_dists, cur_wp_dist, s_cur_1d, contact_gap_m, wp_dist_m, hyst_m
            )

            raw_cov = raw_eval['coverage']
            raw_stroke_m = raw_eval['stroke_m']
            raw_rev = raw_eval['reversals']
            raw_unmasked_stroke_m = raw_eval['unmasked_stroke_m']
            raw_unmasked_rev = raw_eval['unmasked_reversals']

            cur_cov = cur_eval['coverage']
            cur_stroke_m = cur_eval['stroke_m']
            cur_contig_span_m = cur_eval['contig_span_m']
            cur_rev = cur_eval['reversals']
            cur_unmasked_stroke_m = cur_eval['unmasked_stroke_m']
            cur_unmasked_rev = cur_eval['unmasked_reversals']

            stroke_ratio = (cur_stroke_m / raw_stroke_m) if raw_stroke_m > 0.005 else (
                (cur_unmasked_stroke_m / raw_unmasked_stroke_m) if raw_unmasked_stroke_m > 0.005 else 1.0
            )
            unmasked_ratio = (cur_unmasked_stroke_m / raw_unmasked_stroke_m) if raw_unmasked_stroke_m > 0.005 else 1.0

            status = 'preserved'
            if raw_cov >= 0.40 and cur_cov < max(0.30, 0.55 * raw_cov):
                status = 'detached_from_surface'
            elif unmasked_ratio < 0.55 or (raw_unmasked_rev >= 1 and cur_unmasked_rev == 0):
                status = 'flattened_motion'
            elif stroke_ratio < 0.55 or (raw_rev >= 1 and cur_rev == 0) or (raw_rev >= 2 and cur_rev < raw_rev):
                status = 'degraded'

            detected.append(dict(
                actor=ea,
                target=eb,
                target_kind='static' if eb in static_poses else 'free',
                source_frames=[int(frames[s_i]), int(frames[e_i])],
                window_s=[float(times[s_i]), float(times[e_i])],
                working_point_actor_local_m=[float(x) for x in wp_local],
                slide_axis_target_local=[float(x) for x in slide_axis],
                raw_contact_coverage=raw_cov,
                edited_contact_coverage=cur_cov,
                edited_median_gap_mm=float(cur_eval['median_pair_gap_m']) * 1000.0,
                edited_min_gap_mm=float(cur_eval['pair_gap_m']) * 1000.0,
                edited_wp_median_dist_mm=float(cur_eval['wp_dist_m']) * 1000.0,
                pair_gap_m=float(cur_eval['pair_gap_m']),
                wp_dist_m=float(cur_eval['wp_dist_m']),
                penetration_depth_m=float(cur_eval['penetration_depth_m']),
                raw_pair_gap_m=float(raw_eval['pair_gap_m']),
                raw_wp_dist_m=float(raw_eval['wp_dist_m']),
                raw_penetration_depth_m=float(raw_eval['penetration_depth_m']),
                raw_effective_stroke_mm=raw_stroke_m * 1000.0,
                edited_effective_stroke_mm=cur_stroke_m * 1000.0,
                stroke_retention_ratio=float(stroke_ratio),
                raw_unmasked_stroke_mm=raw_unmasked_stroke_m * 1000.0,
                edited_unmasked_stroke_mm=cur_unmasked_stroke_m * 1000.0,
                edited_max_contiguous_span_mm=cur_contig_span_m * 1000.0,
                raw_reversals=int(raw_rev),
                edited_reversals=int(cur_rev),
                raw_unmasked_reversals=int(raw_unmasked_rev),
                edited_unmasked_reversals=int(cur_unmasked_rev),
                status=status,
            ))

        detected.sort(key=lambda r: (-float(r['raw_unmasked_stroke_mm']), r['actor'], r['target']))
        detected = detected[:int(max_pairs)]
        warnings = sum(1 for r in detected if r['status'] != 'preserved')
        return round_floats(dict(pairs=detected, warning_count=int(warnings)), digits=4)
    finally:
        native.data.qpos[:] = saved_qpos
        mujoco.mj_kinematics(native.model, native.data)


def _evenly_spaced_subset(indices, count):
    arr = list(indices)
    if not arr or count is None or len(arr) <= int(count):
        return arr
    k = max(1, int(count))
    if k == 1:
        return [arr[len(arr) // 2]]
    return sorted({arr[round(i * (len(arr) - 1) / (k - 1))] for i in range(k)})


def collect_hand_contact_phase_tasks(native, *, grace_s=None, sample_count=None):
    """Build active-interaction and stationary-clearance frame sets directly from phase_interactions.py."""
    from library.phase_interactions import active_phases, compile_phases, interaction_spans, span_core
    from .trajectory_edits import frame_index

    semantic_entities = (
        native.document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    if not isinstance(semantic_entities, dict) or not semantic_entities or not native.hands:
        return [], []

    frames = np.asarray(native.products['frames'], dtype=int)
    clock = np.asarray(native.clock, dtype=float)
    if not len(frames) or len(clock) != len(frames):
        return [], []

    if grace_s is None:
        grace_s = float(
            native.document.get('reference_config', {})
            .get('coupling_policy', {})
            .get('evaluation', {})
            .get('contact_transition_grace_s', 0.15)
        )
    else:
        grace_s = float(grace_s)

    # Normalize valid phases so phase_interactions.compile_phases is the single source of truth.
    normalized_entities = {}
    raw_phases_by_entity = {}
    for entity, body in sorted(semantic_entities.items()):
        if entity not in native.by_entity or not isinstance(body, dict):
            continue
        valid_rows = []
        raw_bounds = []
        for phase in (body.get('phases') or ()):
            if not isinstance(phase, dict):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            try:
                s_idx = frame_index(frames, int(bounds[0]))
                e_idx = frame_index(frames, int(bounds[1]))
            except Exception:
                continue
            if s_idx > e_idx:
                continue
            valid_rows.append(dict(
                source_frames=[int(frames[s_idx]), int(frames[e_idx])],
                support_entities=list(phase.get('support_entities') or ()),
                stationary=bool(phase.get('stationary', False)),
                ballistic=bool(phase.get('ballistic', False)),
                hand_interactions=list(phase.get('hand_interactions') or ()),
            ))
            raw_bounds.append((s_idx, e_idx))
        if valid_rows:
            normalized_entities[entity] = dict(phases=valid_rows)
            raw_phases_by_entity[entity] = raw_bounds

    if not normalized_entities:
        return [], []

    contract = compile_phases(dict(entities=normalized_entities), frames.tolist(), clock.tolist())
    idx_arr = np.arange(len(frames), dtype=int)
    active_tasks = []
    stationary_tasks = []

    for entity in sorted(contract['entities']):
        compiled_phases = contract['entities'][entity]
        raw_bounds = raw_phases_by_entity[entity]
        phase_masks = list(active_phases(contract, entity, clock))

        # 1. Active interaction spans: reuse phase_interactions.interaction_spans + span_core (half-open + grace).
        for span in interaction_spans(compiled_phases):
            inter = span['interaction']
            if not isinstance(inter, dict):
                continue
            hand = inter.get('hand')
            role = inter.get('role')
            if hand not in native.hands:
                continue
            p_indices = span['phase_indices']
            s_idx = raw_bounds[p_indices[0]][0]
            e_idx = raw_bounds[p_indices[-1]][1]
            active_union = np.zeros(len(frames), dtype=bool)
            for pi in p_indices:
                active_union |= phase_masks[pi][1]
            core_mask_arr = span_core(span, clock, grace_s) & active_union
            core_idxs = np.flatnonzero(core_mask_arr).tolist()
            if not core_idxs:
                # Fallback on very short/coarse spans: prefer strict interior frames over shared endpoints.
                strict_interior = [i for i in np.flatnonzero(active_union).tolist() if s_idx < i < e_idx]
                core_idxs = strict_interior if strict_interior else np.flatnonzero(active_union).tolist()
            if not core_idxs:
                continue
            sampled_idxs = _evenly_spaced_subset(core_idxs, sample_count)
            span_frames = [int(frames[s_idx]), int(frames[e_idx])]
            core_frames = [int(frames[core_idxs[0]]), int(frames[core_idxs[-1]])]
            for group in (inter.get('load_groups') or ()):
                if not isinstance(group, (list, tuple)) or not group:
                    continue
                geoms = []
                region_geoms = {}
                for reg in group:
                    info = native.regions.get((hand, reg))
                    if info:
                        # Use the same full-region collision geom set as coupling_modes.py / bind_reference.py.
                        r_ids = list(info.get('geom_ids') or info.get('primary_geom_ids' if reg == 'palm' else 'pad_geom_ids') or ())
                        if r_ids:
                            uniq = sorted(set(map(int, r_ids)))
                            region_geoms[reg] = uniq
                            geoms.extend(uniq)
                if geoms:
                    active_tasks.append(dict(
                        entity=entity,
                        hand=hand,
                        role=role,
                        frames=span_frames,
                        core_frames=core_frames,
                        load_group=list(group),
                        geoms=sorted(set(geoms)),
                        region_geoms=region_geoms,
                        all_indices=core_idxs,
                        indices=sampled_idxs,
                    ))

        # 2. Stationary hand-free phases: reuse half-open active_phases AND symmetrically exclude
        #    shared boundaries + grace on BOTH left and right whenever adjacent phases have hand_interactions.
        for p_idx, (phase, active_mask) in enumerate(phase_masks):
            if phase['hand_interactions'] or phase['stationary'] is not True:
                continue
            s_idx, e_idx = raw_bounds[p_idx]
            lo_t, hi_t = phase['reference_times_s']
            left_has_active = bool(p_idx > 0 and len(phase_masks[p_idx - 1][0]['hand_interactions']) > 0)
            right_has_active = bool(
                p_idx + 1 < len(phase_masks) and len(phase_masks[p_idx + 1][0]['hand_interactions']) > 0
            )
            if left_has_active and right_has_active:
                trim = (hi_t - lo_t) / 4.0 if (hi_t - lo_t) <= 2.0 * grace_s else grace_s
            else:
                trim = (hi_t - lo_t) / 2.0 if (hi_t - lo_t) <= 2.0 * grace_s else grace_s
            mask = active_mask.copy()
            if left_has_active:
                mask &= (idx_arr >= s_idx + 1) & (clock >= lo_t + trim - 1e-12)
            if right_has_active:
                mask &= (idx_arr <= e_idx - 1) & (clock <= hi_t - trim + 1e-12)
            stat_idxs = np.flatnonzero(mask).tolist()
            if not stat_idxs:
                # Fallback for very short stationary phase: still strictly exclude adjacent active shared boundaries.
                fallback_mask = active_mask.copy()
                if left_has_active:
                    fallback_mask &= (idx_arr >= s_idx + 1)
                if right_has_active:
                    fallback_mask &= (idx_arr <= e_idx - 1)
                stat_idxs = np.flatnonzero(fallback_mask).tolist()
            if not stat_idxs:
                continue
            sampled_idxs = _evenly_spaced_subset(stat_idxs, sample_count)
            stationary_tasks.append(dict(
                entity=entity,
                frames=[int(frames[s_idx]), int(frames[e_idx])],
                checked_frames=[int(frames[stat_idxs[0]]), int(frames[stat_idxs[-1]])],
                all_indices=stat_idxs,
                indices=sampled_idxs,
            ))

    return active_tasks, stationary_tasks


def _region_gap_and_object_normal(model, data, hand_geoms, obj_geoms):
    """Exact signed min gap and unit surface normal (object -> hand), matching coupling_modes.NearGeometry."""
    from library.coupling_modes import ordered_geom_distance, surface_normal_from_fd

    first = np.asarray(hand_geoms, dtype=int)
    second = np.asarray(obj_geoms, dtype=int)
    if not len(first) or not len(second):
        return None
    r_first = model.geom_rbound[first]
    r_second = model.geom_rbound[second]
    radius = r_first[:, None] + r_second[None, :]
    centers = data.geom_xpos[first, None] - data.geom_xpos[None, second]
    center_dist = np.linalg.norm(centers, axis=-1)
    low = center_dist - radius
    low[(r_first[:, None] <= 0.0) | (r_second[None, :] <= 0.0)] = -np.inf

    flat_order = np.argsort(low.ravel(), kind='stable')
    n_second = len(second)
    best_dist = np.inf
    best_pair = None
    best_normal_obj_to_hand = np.zeros(3, dtype=float)
    witness = np.empty(6, dtype=float)

    for flat_idx in flat_order:
        i = int(flat_idx // n_second)
        j = int(flat_idx % n_second)
        if best_pair is not None and low[i, j] > max(0.0, best_dist):
            break
        a, b = int(first[i]), int(second[j])
        if best_pair is not None:
            distmax = float(np.nextafter(max(0.001, best_dist), np.inf))
        else:
            distmax = float(center_dist[i, j] + max(0.0, float(radius[i, j])) + 1.0)
        witness.fill(np.nan)
        dist = ordered_geom_distance(model, data, a, b, distmax, witness)
        if not np.isfinite(dist) or dist >= distmax:
            continue
        if best_pair is not None and dist >= best_dist:
            continue
        direction = witness[3:] - witness[:3]
        if dist < 0.0:
            direction = -direction
        mag = float(np.linalg.norm(direction))
        if np.isfinite(witness).all() and abs(dist) > 1e-9 and mag > 1e-12:
            normal_a_to_b = direction / mag
        else:
            normal_a_to_b = None
            for contact in data.contact[:data.ncon]:
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 == a and g2 == b:
                    c = np.asarray(contact.frame[:3], dtype=float)
                    cm = float(np.linalg.norm(c))
                    if cm > 1e-12:
                        normal_a_to_b = c / cm
                        break
                elif g1 == b and g2 == a:
                    c = -np.asarray(contact.frame[:3], dtype=float)
                    cm = float(np.linalg.norm(c))
                    if cm > 1e-12:
                        normal_a_to_b = c / cm
                        break
            if normal_a_to_b is None:
                b_to_a = surface_normal_from_fd(model, data, a, b, eps=5e-4)
                normal_a_to_b = -b_to_a if float(np.linalg.norm(b_to_a)) > 1e-6 else np.zeros(3, dtype=float)
        best_dist = float(dist)
        best_pair = (a, b)
        best_normal_obj_to_hand = -normal_a_to_b

    if best_pair is None:
        return None
    n_mag = float(np.linalg.norm(best_normal_obj_to_hand))
    normal_valid = bool(n_mag > 1e-6)
    unit_normal = (best_normal_obj_to_hand / n_mag) if normal_valid else np.zeros(3, dtype=float)
    return best_dist, unit_normal, normal_valid


def measure_hand_contact_dashboard(native, *, sample_count=7, early_contact_threshold_m=None):
    """Pure-geometry read-only dashboard aligned with phase_interactions.py touch, region, and opposition gates."""
    from library.phase_interactions import (
        REHEARSAL_CONTACT_MEDIAN_GAP_MAX_M,
        REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE,
        REHEARSAL_GEOM_REGION_COVERAGE,
        REHEARSAL_GEOM_REGRASP_UNION_COVERAGE,
        REHEARSAL_GRASP_MEDIAN_GAP_MAX_M,
        REHEARSAL_OPPOSITION_COS_MAX,
        REHEARSAL_SUPPORT_COVERAGE,
        REHEARSAL_SUPPORT_UPWARD_Z_MIN,
        REHEARSAL_TOUCH_GAP_M,
        _group_unit_normal,
        _ordered_median_signed_gap_m,
        coverage,
    )

    if early_contact_threshold_m is None:
        early_contact_threshold_m = REHEARSAL_TOUCH_GAP_M
    active_tasks, stationary_tasks = collect_hand_contact_phase_tasks(native, sample_count=sample_count)
    if not active_tasks and not stationary_tasks:
        return dict(active_interactions=[], phase_checks=[], stationary_clearances=[])

    frames = np.asarray(native.products['frames'], dtype=int)
    needed_indices = set()
    for task in active_tasks:
        needed_indices.update(task['indices'])
    for task in stationary_tasks:
        needed_indices.update(task['indices'])
    if not needed_indices:
        return dict(active_interactions=[], phase_checks=[], stationary_clearances=[])

    # Group active load_group tasks into per-phase interactions preserving original declaration order.
    phase_specs = []
    phase_index_by_key = {}
    for task_i, task in enumerate(active_tasks):
        p_key = (task['entity'], task['hand'], task['role'], tuple(task['frames']), tuple(task['core_frames']))
        p_idx = phase_index_by_key.get(p_key)
        if p_idx is None:
            p_idx = len(phase_specs)
            phase_index_by_key[p_key] = p_idx
            phase_specs.append(dict(
                entity=task['entity'],
                hand=task['hand'],
                role=task['role'],
                frames=task['frames'],
                core_frames=task['core_frames'],
                indices=list(task['indices']),
                indices_set=set(task['indices']),
                groups=[],
                declared_regions=[],
                region_geoms={},
            ))
        spec = phase_specs[p_idx]
        spec['groups'].append(list(task['load_group']))
        t_rgeoms = task.get('region_geoms') or {}
        for reg in task['load_group']:
            if reg not in spec['declared_regions']:
                spec['declared_regions'].append(reg)
            if reg in t_rgeoms:
                spec['region_geoms'][reg] = t_rgeoms[reg]
            elif reg not in spec['region_geoms']:
                info = native.regions.get((task['hand'], reg))
                if info:
                    r_ids = list(info.get('geom_ids') or info.get('primary_geom_ids' if reg == 'palm' else 'pad_geom_ids') or ())
                    if r_ids:
                        spec['region_geoms'][reg] = sorted(set(map(int, r_ids)))

    ordered_indices = sorted(needed_indices)
    tracks = native.sample(native.clock[ordered_indices])
    phase_samples = [{} for _ in phase_specs]
    posed_gaps_stationary = {}

    for loc, idx in enumerate(ordered_indices):
        native.pose(loc, tracks)
        reg_cache = {}
        for p_idx, spec in enumerate(phase_specs):
            if idx not in spec['indices_set']:
                continue
            obj_geoms = native.by_entity.get(spec['entity'], ())
            frame_map = {}
            for reg in spec['declared_regions']:
                r_geoms = spec['region_geoms'].get(reg)
                if not r_geoms or not obj_geoms:
                    continue
                ckey = (spec['hand'], reg, spec['entity'])
                if ckey not in reg_cache:
                    reg_cache[ckey] = _region_gap_and_object_normal(
                        native.model, native.data, r_geoms, obj_geoms)
                if reg_cache[ckey] is not None:
                    frame_map[reg] = reg_cache[ckey]
            if frame_map:
                phase_samples[p_idx][idx] = frame_map
        need_stationary = any(idx in task['indices'] for task in stationary_tasks)
        if need_stationary:
            contacts, queries = native.collision_witnesses(), {}
            for task_i, task in enumerate(stationary_tasks):
                if idx not in task['indices']:
                    continue
                for hand in sorted(native.hands):
                    h_geoms = native.by_entity.get('hand_' + hand, ())
                    if not h_geoms:
                        continue
                    witness = native.pair_gap(h_geoms, native.by_entity[task['entity']], contacts, queries)
                    if witness is not None:
                        posed_gaps_stationary.setdefault(task_i, []).append(
                            (int(frames[idx]), hand, float(witness['min_signed_distance_m']))
                        )

    pen_tol = float(
        native.document.get('reference_refinement', {}).get('contact_penetration_tolerance_m', 0.008)
    )
    active_rows = []
    phase_checks = []
    bimanual_records = []
    for p_idx, spec in enumerate(phase_specs):
        sampled_idxs = [idx for idx in spec['indices'] if idx in phase_samples[p_idx]]
        if not sampled_idxs:
            continue
        role = spec['role']
        declared = spec['declared_regions']
        reg_to_col = {reg: ci for ci, reg in enumerate(declared)}
        n_s = len(sampled_idxs)
        n_r = len(declared)
        gaps_mat = np.full((n_s, n_r), np.inf, dtype=float)
        normals_mat = np.zeros((n_s, n_r, 3), dtype=float)
        nvalid_mat = np.zeros((n_s, n_r), dtype=bool)
        for s_i, idx in enumerate(sampled_idxs):
            fmap = phase_samples[p_idx][idx]
            for reg, col in reg_to_col.items():
                sample = fmap.get(reg)
                if sample is not None:
                    dist, unit_n, valid_n = sample
                    gaps_mat[s_i, col] = dist
                    normals_mat[s_i, col] = unit_n
                    nvalid_mat[s_i, col] = valid_n

        region_touched = gaps_mat <= REHEARSAL_TOUCH_GAP_M
        region_medians = {
            reg: _ordered_median_signed_gap_m(gaps_mat[:, reg_to_col[reg]])
            for reg in declared
        }
        if role == 'regrasp':
            uncontacted_regions = []
        else:
            uncontacted_regions = [
                reg for reg in declared
                if (coverage(region_touched[:, reg_to_col[reg]]) or 0.0) < REHEARSAL_GEOM_REGION_COVERAGE
            ]

        groups = spec['groups']
        group_indices_list = [[reg_to_col[r] for r in grp] for grp in groups]
        active_mask = np.stack(
            [region_touched[:, g_idx].any(axis=-1) for g_idx in group_indices_list],
            axis=-1,
        )

        # Mirror phase_interactions.rehearsal_report opposition normal test verbatim for grasp/contact.
        opp_cos_median = None
        opp_valid_cov = None
        opposition_passed = True
        opposition_reason = None
        if role in ('grasp', 'contact') and len(groups) >= 2:
            min_opp_cov = REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE if role == 'grasp' else 0.25
            step_cos = []
            both_steps = np.flatnonzero(active_mask.all(axis=-1))
            for s in both_steps:
                g_normals = []
                ok = True
                for g_idx in group_indices_list:
                    gn = _group_unit_normal(g_idx, region_touched[s], nvalid_mat[s], normals_mat[s], gaps_mat[s])
                    if gn is None:
                        ok = False
                        break
                    g_normals.append(gn)
                if not ok:
                    continue
                pair_dots = [
                    float(np.dot(g_normals[a], g_normals[b]))
                    for a in range(len(g_normals)) for b in range(a + 1, len(g_normals))
                ]
                if pair_dots:
                    step_cos.append(min(pair_dots))
            opp_valid_cov = float(len(step_cos)) / max(1, n_s)
            if not step_cos or opp_valid_cov < min_opp_cov:
                opposition_passed = False
                opposition_reason = 'insufficient_simultaneous_opposition'
            else:
                opp_cos_median = float(np.median(step_cos))
                if opp_cos_median > REHEARSAL_OPPOSITION_COS_MAX:
                    opposition_passed = False
                    opposition_reason = 'same_side_non_opposing_contact'

        support_normal_passed = True
        support_upward_z_median = None
        support_upward_valid_cov = None
        if role == 'support':
            any_steps = np.flatnonzero(active_mask.any(axis=-1))
            step_upward_z = []
            for s in any_steps:
                g_up = []
                for g_idx in group_indices_list:
                    gn = _group_unit_normal(g_idx, region_touched[s], nvalid_mat[s], normals_mat[s], gaps_mat[s])
                    if gn is not None:
                        g_up.append(-float(gn[2]))
                if g_up:
                    step_upward_z.append(max(g_up))
            support_upward_z_median = float(np.median(step_upward_z)) if step_upward_z else None
            support_upward_valid_cov = float(
                sum(z >= REHEARSAL_SUPPORT_UPWARD_Z_MIN for z in step_upward_z)
            ) / max(1, n_s)
            if (not step_upward_z
                    or support_upward_z_median < REHEARSAL_SUPPORT_UPWARD_Z_MIN
                    or support_upward_valid_cov < REHEARSAL_SUPPORT_COVERAGE):
                support_normal_passed = False

        if role == 'regrasp':
            med_limit = REHEARSAL_TOUCH_GAP_M
        elif role in ('grasp', 'support', 'bimanual_grasp'):
            med_limit = REHEARSAL_GRASP_MEDIAN_GAP_MAX_M
        else:
            med_limit = REHEARSAL_CONTACT_MEDIAN_GAP_MAX_M
        phase_group_rows = []
        for grp, g_idx in zip(groups, group_indices_list, strict=True):
            g_gaps_all = gaps_mat[:, g_idx].min(axis=-1)
            finite_slots = [s_i for s_i in range(n_s) if np.isfinite(g_gaps_all[s_i])]
            if not finite_slots:
                continue
            gaps = g_gaps_all[finite_slots]
            med_gap = float(np.median(gaps))
            max_gap = float(np.max(gaps))
            min_gap = float(np.min(gaps))
            in_touch = bool(min_gap >= -pen_tol and max_gap <= REHEARSAL_TOUCH_GAP_M and med_gap <= med_limit)
            if max_gap > REHEARSAL_TOUCH_GAP_M or med_gap > med_limit:
                worst_slot = finite_slots[int(np.argmax(gaps))]
            elif min_gap < -pen_tol:
                worst_slot = finite_slots[int(np.argmin(gaps))]
            else:
                worst_slot = finite_slots[int(np.argmax(gaps))]
            worst_frame = int(frames[sampled_idxs[worst_slot]])
            row = dict(
                entity=spec['entity'],
                hand=spec['hand'],
                role=role,
                frames=spec['frames'],
                core_frames=spec['core_frames'],
                load_group=grp,
                group_median_signed_gap_m=med_gap,
                group_max_signed_gap_m=max_gap,
                worst_frame=worst_frame,
                in_touch_band=in_touch,
                region_median_signed_gap_mm={
                    r: ((round(float(region_medians[r]) * 1000.0, 1) + 0.0) if region_medians[r] is not None else None)
                    for r in grp
                },
            )
            group_uncontacted = [r for r in grp if r in uncontacted_regions]
            if group_uncontacted:
                row['uncontacted_regions'] = group_uncontacted
            if not opposition_passed:
                row['opposition_passed'] = False
                row['opposition_normal_cos_median'] = (
                    (round(float(opp_cos_median), 4) + 0.0) if opp_cos_median is not None else None
                )
            phase_group_rows.append(row)
            active_rows.append(row)

        if role == 'regrasp':
            union_cov = coverage(active_mask.any(axis=-1))
            union_gaps_all = gaps_mat.min(axis=-1)
            union_med_gap = _ordered_median_signed_gap_m(union_gaps_all)
            finite_u = union_gaps_all[np.isfinite(union_gaps_all)]
            min_u_gap = float(finite_u.min()) if len(finite_u) else np.inf
            phase_in_touch = bool(
                union_cov is not None and union_cov >= REHEARSAL_GEOM_REGRASP_UNION_COVERAGE
                and union_med_gap is not None and union_med_gap <= REHEARSAL_TOUCH_GAP_M
                and min_u_gap >= -pen_tol
            )
        else:
            phase_in_touch = bool(phase_group_rows and len(phase_group_rows) == len(groups)
                                  and all(r['in_touch_band'] for r in phase_group_rows))
        phase_passed = bool(phase_in_touch and not uncontacted_regions and opposition_passed and support_normal_passed)
        pc_entry = dict(
            entity=spec['entity'],
            hand=spec['hand'],
            role=role,
            frames=spec['frames'],
            core_frames=spec['core_frames'],
            in_touch_band=phase_in_touch,
            region_median_signed_gap_m={
                r: ((round(float(region_medians[r]), 4) + 0.0) if region_medians[r] is not None else None)
                for r in declared
            },
            uncontacted_regions=uncontacted_regions,
            opposition_normal_cos_median=(
                (round(float(opp_cos_median), 4) + 0.0) if opp_cos_median is not None else None
            ),
            opposition_cos_max=float(REHEARSAL_OPPOSITION_COS_MAX),
            opposition_valid_coverage=(
                round(float(opp_valid_cov), 4) if opp_valid_cov is not None else None
            ),
            opposition_passed=bool(opposition_passed),
            opposition_reason=opposition_reason,
            phase_passed=phase_passed,
        )
        if role == 'support':
            pc_entry['support_upward_normal_z_median'] = (
                (round(float(support_upward_z_median), 4) + 0.0) if support_upward_z_median is not None else None
            )
            pc_entry['support_upward_valid_coverage'] = (
                round(float(support_upward_valid_cov), 4) if support_upward_valid_cov is not None else None
            )
            pc_entry['support_upward_z_min'] = float(REHEARSAL_SUPPORT_UPWARD_Z_MIN)
            pc_entry['support_normal_passed'] = bool(support_normal_passed)
        phase_checks.append(pc_entry)
        if role == 'bimanual_grasp':
            bimanual_records.append(dict(
                pc_entry=pc_entry,
                spec=spec,
                sampled_idxs=sampled_idxs,
                slot_by_idx={idx: s_i for s_i, idx in enumerate(sampled_idxs)},
                gaps_mat=gaps_mat,
                normals_mat=normals_mat,
                nvalid_mat=nvalid_mat,
                region_touched=region_touched,
                all_cols=list(range(n_r)),
            ))

    # Cross-hand pairing check for overlapping bimanual_grasp dashboard specs on the same entity.
    for i, rec_a in enumerate(bimanual_records):
        ent = rec_a['spec']['entity']
        partners = [
            rec_b for j, rec_b in enumerate(bimanual_records)
            if j != i and rec_b['spec']['entity'] == ent and rec_b['spec']['hand'] != rec_a['spec']['hand']
            and max(rec_a['spec']['frames'][0], rec_b['spec']['frames'][0])
            < min(rec_a['spec']['frames'][1], rec_b['spec']['frames'][1])
        ]
        if not partners:
            rec_a['pc_entry']['opposition_passed'] = False
            rec_a['pc_entry']['opposition_reason'] = 'insufficient_bimanual_simultaneous_opposition'
            rec_a['pc_entry']['opposition_valid_coverage'] = 0.0
            rec_a['pc_entry']['phase_passed'] = False
            continue
        group_recs = [rec_a, *partners]
        common_idxs = sorted(set(rec_a['sampled_idxs']).intersection(*(set(r['sampled_idxs']) for r in partners)))
        step_cos = []
        sim_steps = 0
        for idx in common_idxs:
            step_normals = []
            active_h = 0
            for rec in group_recs:
                s_i = rec['slot_by_idx'][idx]
                if rec['region_touched'][s_i].any():
                    active_h += 1
                    hn = _group_unit_normal(
                        rec['all_cols'], rec['region_touched'][s_i], rec['nvalid_mat'][s_i],
                        rec['normals_mat'][s_i], rec['gaps_mat'][s_i],
                    )
                    if hn is not None:
                        step_normals.append(hn)
            if active_h >= 2:
                sim_steps += 1
                if len(step_normals) >= 2:
                    pair_dots = [
                        float(np.dot(step_normals[a], step_normals[b]))
                        for a in range(len(step_normals)) for b in range(a + 1, len(step_normals))
                    ]
                    step_cos.append(min(pair_dots))
        denom = max(1, len(common_idxs))
        bm_sim_cov = float(sim_steps) / denom
        bm_opp_cov = float(len(step_cos)) / denom
        if bm_sim_cov < REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE or not step_cos or bm_opp_cov < REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE:
            rec_a['pc_entry']['opposition_passed'] = False
            rec_a['pc_entry']['opposition_reason'] = 'insufficient_bimanual_simultaneous_opposition'
            rec_a['pc_entry']['opposition_valid_coverage'] = round(bm_opp_cov, 4)
            rec_a['pc_entry']['phase_passed'] = False
        else:
            bm_cos = float(np.median(step_cos))
            rec_a['pc_entry']['opposition_normal_cos_median'] = round(bm_cos, 4) + 0.0
            rec_a['pc_entry']['opposition_valid_coverage'] = round(bm_opp_cov, 4)
            if bm_cos > REHEARSAL_OPPOSITION_COS_MAX:
                rec_a['pc_entry']['opposition_passed'] = False
                rec_a['pc_entry']['opposition_reason'] = 'same_side_non_opposing_bimanual_contact'
                rec_a['pc_entry']['phase_passed'] = False

    stationary_rows = []
    for task_i, task in enumerate(stationary_tasks):
        samples = posed_gaps_stationary.get(task_i, [])
        if not samples:
            continue
        worst_frame, worst_hand, min_gap = min(samples, key=lambda row: row[2])
        stationary_rows.append(dict(
            entity=task['entity'],
            frames=task['frames'],
            checked_frames=task['checked_frames'],
            min_hand_gap_m=float(min_gap),
            worst_hand=worst_hand,
            worst_frame=int(worst_frame),
            early_contact_warning=bool(min_gap < float(early_contact_threshold_m)),
        ))

    return dict(
        active_interactions=active_rows,
        phase_checks=phase_checks,
        stationary_clearances=stationary_rows,
    )


def compute_stage3_delta(base_snap, new_snap, *, include_initial_calibration=True):
    """Compute compact 3-column Stage 3 scorecard diff (fixed / kept_passing / regressions)."""
    fixed = []
    kept_passing = []
    regressions = []

    # 1. Penetrations (keyed by sorted actor pair)
    def _pen_map(snap):
        out = {}
        for row in (snap.get('penetrations') or ()):
            if not isinstance(row, dict):
                continue
            excess = float(row.get('excess_m') or 0.0)
            if excess <= 0.0:
                continue
            actors = tuple(row.get('actors') or row.get('entities') or ())
            if not actors:
                continue
            prev = out.get(actors)
            if prev is None or excess > float(prev.get('excess_m') or 0.0):
                out[actors] = row
        return out

    base_pen = _pen_map(base_snap)
    new_pen = _pen_map(new_snap)
    if not base_pen and not new_pen:
        kept_passing.append('penetrations:0_excess')
    else:
        for actors in sorted(set(base_pen) | set(new_pen)):
            b = base_pen.get(actors)
            n = new_pen.get(actors)
            label = ' vs '.join(str(a) for a in actors)
            if b is not None and n is None:
                fixed.append(dict(
                    category='penetration',
                    target=label,
                    worst_frame=b.get('worst_frame', b.get('source_frame')),
                    base=f"{float(b.get('signed_gap_m') or 0.0) * 1000:.1f}mm",
                    new='cleared',
                    limit=f"-{float(b.get('limit_m') or 0.0) * 1000:.1f}mm",
                ))
            elif b is None and n is not None:
                regressions.append(dict(
                    category='penetration',
                    target=label,
                    worst_frame=n.get('worst_frame', n.get('source_frame')),
                    base='cleared',
                    new=f"{float(n.get('signed_gap_m') or 0.0) * 1000:.1f}mm",
                    limit=f"-{float(n.get('limit_m') or 0.0) * 1000:.1f}mm",
                ))
            elif b is not None and n is not None:
                b_ex = float(b.get('excess_m') or 0.0)
                n_ex = float(n.get('excess_m') or 0.0)
                if n_ex > b_ex + 5e-4:
                    regressions.append(dict(
                        category='penetration',
                        target=label,
                        worst_frame=n.get('worst_frame', n.get('source_frame')),
                        base=f"{float(b.get('signed_gap_m') or 0.0) * 1000:.1f}mm",
                        new=f"{float(n.get('signed_gap_m') or 0.0) * 1000:.1f}mm",
                        limit=f"-{float(n.get('limit_m') or 0.0) * 1000:.1f}mm",
                    ))

    # 2. Joint position limits
    base_jpos = {
        (r.get('hand'), r.get('joint')): r
        for r in ((base_snap.get('kinematics') or {}).get('joint_position_failures') or ())
        if isinstance(r, dict)
    }
    new_jpos = {
        (r.get('hand'), r.get('joint')): r
        for r in ((new_snap.get('kinematics') or {}).get('joint_position_failures') or ())
        if isinstance(r, dict)
    }
    if not base_jpos and not new_jpos:
        kept_passing.append('joint_limits:0_violations')
    else:
        for key in sorted(set(base_jpos) | set(new_jpos)):
            b = base_jpos.get(key)
            n = new_jpos.get(key)
            label = f'{key[0]}:{key[1]}'
            if b is not None and n is None:
                fixed.append(dict(
                    category='joint_limit',
                    target=label,
                    worst_frame=b.get('source_frame'),
                    base=f"{float(b.get('measured_rad', 0.0)):.4f}rad",
                    new='in_limits',
                    limit=b.get('allowed_rad'),
                ))
            elif b is None and n is not None:
                regressions.append(dict(
                    category='joint_limit',
                    target=label,
                    worst_frame=n.get('source_frame'),
                    base='in_limits',
                    new=f"{float(n.get('measured_rad', 0.0)):.4f}rad",
                    limit=n.get('allowed_rad'),
                ))

    # 3. Hand velocity & acceleration kinematics
    base_hands = (base_snap.get('kinematics') or {}).get('hands') or {}
    new_hands = (new_snap.get('kinematics') or {}).get('hands') or {}
    for side in sorted(set(base_hands) | set(new_hands)):
        b_fails = {
            f.get('metric'): f for f in ((base_hands.get(side) or {}).get('failures') or ())
            if isinstance(f, dict) and f.get('metric')
        }
        n_fails = {
            f.get('metric'): f for f in ((new_hands.get(side) or {}).get('failures') or ())
            if isinstance(f, dict) and f.get('metric')
        }
        if not b_fails and not n_fails:
            kept_passing.append(f'kinematics:{side}')
            continue
        for metric in sorted(set(b_fails) | set(n_fails)):
            b = b_fails.get(metric)
            n = n_fails.get(metric)
            joint_suffix = ''
            wj = (n or b or {}).get('worst_joint')
            if wj:
                joint_suffix = f'({wj})'
            target = f'{side}:{metric}{joint_suffix}'
            if b is not None and n is None:
                wf = (b.get('worst_source_frames') or [None])[0]
                fixed.append(dict(
                    category='kinematics',
                    target=target,
                    worst_frame=wf,
                    base=round(float(b.get('measured', 0.0)), 3),
                    new='within_limit',
                    limit=round(float(b.get('limit', 1.0)), 3),
                ))
            elif b is None and n is not None:
                wf = (n.get('worst_source_frames') or [None])[0]
                regressions.append(dict(
                    category='kinematics',
                    target=target,
                    worst_frame=wf,
                    base='within_limit',
                    new=round(float(n.get('measured', 0.0)), 3),
                    limit=round(float(n.get('limit', 1.0)), 3),
                ))
            elif b is not None and n is not None:
                lim = max(float(n.get('limit', 1.0)), 1e-6)
                if float(n.get('measured', 0.0)) > float(b.get('measured', 0.0)) + 0.05 * lim:
                    wf = (n.get('worst_source_frames') or [None])[0]
                    regressions.append(dict(
                        category='kinematics',
                        target=target,
                        worst_frame=wf,
                        base=round(float(b.get('measured', 0.0)), 3),
                        new=round(float(n.get('measured', 0.0)), 3),
                        limit=round(lim, 3),
                    ))

    # 4. Hand contact dashboard: active interactions & stationary clearances
    base_dash = base_snap.get('hand_contact_dashboard') or {}
    new_dash = new_snap.get('hand_contact_dashboard') or {}

    def _active_key(row):
        return (row.get('entity'), row.get('hand'), row.get('role'),
                tuple(row.get('frames') or ()), tuple(row.get('load_group') or ()))

    base_act = {_active_key(r): r for r in (base_dash.get('active_interactions') or ()) if isinstance(r, dict)}
    new_act = {_active_key(r): r for r in (new_dash.get('active_interactions') or ()) if isinstance(r, dict)}
    for key in sorted(set(base_act) | set(new_act)):
        b = base_act.get(key)
        n = new_act.get(key)
        if b is None or n is None:
            continue
        ent, hand, role, _fr, grp = key
        label = f"{hand}->{ent}[{'+'.join(grp)}]"
        b_ok = bool(b.get('in_touch_band'))
        n_ok = bool(n.get('in_touch_band'))
        b_str = f"med={float(b.get('group_median_signed_gap_m', 0.0)) * 1000:+.1f}mm/max={float(b.get('group_max_signed_gap_m', 0.0)) * 1000:+.1f}mm"
        n_str = f"med={float(n.get('group_median_signed_gap_m', 0.0)) * 1000:+.1f}mm/max={float(n.get('group_max_signed_gap_m', 0.0)) * 1000:+.1f}mm"
        lim_str = (
            'med<=2.0mm,max<=2.0mm' if role == 'regrasp'
            else ('med<=1.5mm,max<=2.0mm' if role in ('grasp', 'support', 'bimanual_grasp') else 'med<=1.0mm,max<=2.0mm')
        )
        if not b_ok and n_ok:
            fixed.append(dict(
                category='active_contact', target=label, worst_frame=n.get('worst_frame'),
                base=b_str, new=n_str, limit=lim_str,
            ))
        elif b_ok and not n_ok:
            regressions.append(dict(
                category='active_contact', target=label, worst_frame=n.get('worst_frame'),
                base=b_str, new=n_str, limit=lim_str,
            ))
        elif b_ok and n_ok:
            kept_passing.append(f'active:{label}')
        elif not b_ok and not n_ok:
            med_lim = (
                0.0020 if role == 'regrasp'
                else (0.0015 if role in ('grasp', 'support', 'bimanual_grasp') else 0.0010)
            )
            max_lim = 0.0020
            b_med = float(b.get('group_median_signed_gap_m', 0.0))
            n_med = float(n.get('group_median_signed_gap_m', 0.0))
            b_max = float(b.get('group_max_signed_gap_m', 0.0))
            n_max = float(n.get('group_max_signed_gap_m', 0.0))
            if (n_med > med_lim and n_med > b_med + 0.0020) or (n_max > max_lim and n_max > b_max + 0.0025):
                regressions.append(dict(
                    category='active_contact', target=label, worst_frame=n.get('worst_frame'),
                    base=b_str, new=n_str, limit=lim_str,
                ))

    def _phase_key(row):
        return (row.get('entity'), row.get('hand'), row.get('role'), tuple(row.get('frames') or ()))

    def _fmt_uncontacted(regs, gaps_map):
        parts = []
        for reg in regs:
            val = gaps_map.get(reg) if isinstance(gaps_map, dict) else None
            if val is not None:
                parts.append(f'{reg}({float(val) * 1000:+.1f}mm)')
            else:
                parts.append(str(reg))
        return ','.join(parts)

    def _fmt_opposition(row):
        cos_val = row.get('opposition_normal_cos_median')
        reason = row.get('opposition_reason')
        if cos_val is not None:
            return f'cos={float(cos_val):+.3f}({reason})' if reason else f'cos={float(cos_val):+.3f}'
        return str(reason or ('passed' if row.get('opposition_passed', True) else 'insufficient_simultaneous_opposition'))

    base_pc = {_phase_key(r): r for r in (base_dash.get('phase_checks') or ()) if isinstance(r, dict)}
    new_pc = {_phase_key(r): r for r in (new_dash.get('phase_checks') or ()) if isinstance(r, dict)}
    for key in sorted(set(base_pc) | set(new_pc)):
        b = base_pc.get(key)
        n = new_pc.get(key)
        if b is None or n is None:
            continue
        ent, hand, _role, fr = key
        phase_target = f'{hand}->{ent}'
        fr_list = list(fr)

        # 4a. Per-region participation (uncontacted_regions)
        b_unc = list(b.get('uncontacted_regions') or ())
        n_unc = list(n.get('uncontacted_regions') or ())
        b_gaps = b.get('region_median_signed_gap_m') or {}
        n_gaps = n.get('region_median_signed_gap_m') or {}
        if b_unc and not n_unc:
            fixed.append(dict(
                category='region_contact', target=phase_target, frames=fr_list,
                base=_fmt_uncontacted(b_unc, b_gaps), new='all_regions_contacted',
                limit='touch_coverage>=0.25',
            ))
        elif (not b_unc and n_unc) or (b_unc and n_unc and bool(set(n_unc) - set(b_unc))):
            regressions.append(dict(
                category='region_contact', target=phase_target, frames=fr_list,
                base='all_regions_contacted' if not b_unc else _fmt_uncontacted(b_unc, b_gaps),
                new=_fmt_uncontacted(n_unc, n_gaps),
                limit='touch_coverage>=0.25',
            ))

        # 4b. Multi-group opposition normal angle check
        has_opp = (
            b.get('opposition_valid_coverage') is not None
            or n.get('opposition_valid_coverage') is not None
            or b.get('opposition_normal_cos_median') is not None
            or n.get('opposition_normal_cos_median') is not None
            or b.get('opposition_passed') is False
            or n.get('opposition_passed') is False
        )
        if has_opp:
            b_opp = bool(b.get('opposition_passed', True))
            n_opp = bool(n.get('opposition_passed', True))
            cos_lim = float(n.get('opposition_cos_max', b.get('opposition_cos_max', 0.35)))
            lim_str = f'cos<={cos_lim:.2f}'
            if not b_opp and n_opp:
                fixed.append(dict(
                    category='opposition', target=phase_target, frames=fr_list,
                    base=_fmt_opposition(b), new=_fmt_opposition(n), limit=lim_str,
                ))
            elif b_opp and not n_opp:
                regressions.append(dict(
                    category='opposition', target=phase_target, frames=fr_list,
                    base=_fmt_opposition(b), new=_fmt_opposition(n), limit=lim_str,
                ))
            elif b_opp and n_opp:
                kept_passing.append(f'opposition:{phase_target}')
            else:
                b_cos = b.get('opposition_normal_cos_median')
                n_cos = n.get('opposition_normal_cos_median')
                if b_cos is not None and n_cos is not None and float(n_cos) > float(b_cos) + 0.10:
                    regressions.append(dict(
                        category='opposition', target=phase_target, frames=fr_list,
                        base=_fmt_opposition(b), new=_fmt_opposition(n), limit=lim_str,
                    ))

    def _stat_key(row):
        return (row.get('entity'), tuple(row.get('frames') or ()))

    base_st = {_stat_key(r): r for r in (base_dash.get('stationary_clearances') or ()) if isinstance(r, dict)}
    new_st = {_stat_key(r): r for r in (new_dash.get('stationary_clearances') or ()) if isinstance(r, dict)}
    for key in sorted(set(base_st) | set(new_st)):
        b = base_st.get(key)
        n = new_st.get(key)
        if b is None or n is None:
            continue
        ent, fr = key
        label = f'stationary:{ent}[{fr[0]},{fr[1]}]' if len(fr) == 2 else f'stationary:{ent}'
        b_warn = bool(b.get('early_contact_warning'))
        n_warn = bool(n.get('early_contact_warning'))
        b_str = f"{float(b.get('min_hand_gap_m', 0.0)) * 1000:+.1f}mm({b.get('worst_hand')})"
        n_str = f"{float(n.get('min_hand_gap_m', 0.0)) * 1000:+.1f}mm({n.get('worst_hand')})"
        if b_warn and not n_warn:
            fixed.append(dict(
                category='stationary_clearance', target=label, worst_frame=n.get('worst_frame'),
                base=b_str, new=n_str, limit='>=2.0mm',
            ))
        elif not b_warn and n_warn:
            regressions.append(dict(
                category='stationary_clearance', target=label, worst_frame=n.get('worst_frame'),
                base=b_str, new=n_str, limit='>=2.0mm',
            ))
        elif not b_warn and not n_warn:
            kept_passing.append(label)

    # 5. Initial calibration (T=0)
    if include_initial_calibration:
        b_cal = base_snap.get('initial_calibration')
        n_cal = new_snap.get('initial_calibration')
        if isinstance(b_cal, dict) and isinstance(n_cal, dict) and 'passed' in b_cal and 'passed' in n_cal:
            b_ok = bool(b_cal.get('passed'))
            n_ok = bool(n_cal.get('passed'))
            if not b_ok and n_ok:
                fixed.append(dict(
                    category='initial_calibration', target='opening_t0', worst_frame=0,
                    base=b_cal.get('reason') or b_cal.get('error') or 'failed',
                    new='passed', limit='calibrated',
                ))
            elif b_ok and not n_ok:
                regressions.append(dict(
                    category='initial_calibration', target='opening_t0', worst_frame=0,
                    base='passed',
                    new=n_cal.get('reason') or n_cal.get('error') or 'failed',
                    limit='calibrated',
                ))
            elif b_ok and n_ok:
                kept_passing.append('initial_calibration')

    # 6. Post-merge hand video-fidelity & smoothness diff (catches whole-clip copies, flattened withdrawal, drift, jitter).
    base_vf = base_snap.get('hand_video_fidelity')
    active_violations = []
    unmeasured = []

    new_vf = new_snap.get('hand_video_fidelity')
    if isinstance(base_vf, dict) and isinstance(new_vf, dict):
        for side in sorted(set(base_vf) & set(new_vf)):
            b_h = base_vf.get(side)
            n_h = new_vf.get(side)
            if not isinstance(b_h, dict) or not isinstance(n_h, dict):
                continue
            b_segs = b_h.get('segments') or {}
            n_segs = n_h.get('segments') or {}
            side_reg_before = len(regressions)
            side_any_bad = False
            side_measured_checks = 0
            for seg_name in sorted(set(b_segs) & set(n_segs)):
                bs = b_segs.get(seg_name) or {}
                ns = n_segs.get(seg_name) or {}
                target = f'{side}:{seg_name}'
                fr_list = ns.get('frames') or bs.get('frames')
                seg_unmeasured = bool(
                    ns.get('unmeasured')
                    or (ns.get('valid_frame_count') == 0)
                    or (
                        ns.get('valid_frame_count') is None
                        and ns.get('median_confidence') is not None
                        and float(ns['median_confidence']) < VIDEO_CONFIDENCE_MIN
                    )
                )
                if seg_unmeasured:
                    unmeasured.append(dict(
                        category='video_fidelity', target=target, frames=fr_list,
                        reason='low_video_confidence',
                    ))
                    continue
                side_measured_checks += 1
                is_active = (seg_name == 'active' or seg_name.startswith('active_'))

                # 6a. Wrist pose drift relative to frozen video (defeats boiling-frog via threshold-crossing + active_violations)
                med_lim = 70.0 if is_active else 35.0
                med_delta = 20.0 if is_active else 12.0
                max_lim = 110.0 if is_active else 60.0
                max_delta = 30.0 if is_active else 20.0
                rot_lim = 45.0 if is_active else 30.0
                rot_delta = 15.0 if is_active else 12.0
                b_med = float(bs.get('median_pos_dev_mm') or 0.0)
                n_med = float(ns.get('median_pos_dev_mm') or 0.0)
                b_max = float(bs.get('max_pos_dev_mm') or 0.0)
                n_max = float(ns.get('max_pos_dev_mm') or 0.0)
                b_rot = float(bs.get('max_rot_dev_deg') or 0.0)
                n_rot = float(ns.get('max_rot_dev_deg') or 0.0)
                b_drift_bad = (not bs.get('unmeasured')) and (b_med > med_lim or b_max > max_lim or b_rot > rot_lim)
                n_drift_bad = (n_med > med_lim or n_max > max_lim or n_rot > rot_lim)
                drift_row = dict(
                    category='video_wrist_drift', target=target, frames=fr_list,
                    worst_frame=ns.get('worst_source_frame'),
                    base=f'med={b_med:.1f}mm/max={b_max:.1f}mm/rot={b_rot:.1f}deg',
                    new=f'med={n_med:.1f}mm/max={n_max:.1f}mm/rot={n_rot:.1f}deg',
                    limit=f'med<={med_lim:.0f}mm,max<={max_lim:.0f}mm,rot<={rot_lim:.0f}deg',
                )
                if n_drift_bad:
                    side_any_bad = True
                    active_violations.append(drift_row)
                drift_crossed = (not b_drift_bad) and n_drift_bad
                drift_worsened = drift_crossed or (
                    (n_med > med_lim and n_med > b_med + med_delta)
                    or (n_max > max_lim and n_max > b_max + max_delta)
                    or (n_rot > rot_lim and n_rot > b_rot + rot_delta)
                )
                if drift_worsened:
                    regressions.append(drift_row)
                elif b_drift_bad and not n_drift_bad:
                    fixed.append(dict(drift_row, worst_frame=bs.get('worst_source_frame')))

                # 6b. Motion flattening / excursion erasure (e.g. frozen hold wiping approach or withdrawal)
                vid_disp = float(ns.get('video_displacement_mm') or 0.0)
                vid_path = float(ns.get('video_path_mm') or 0.0)
                if vid_disp >= 40.0 or vid_path >= 50.0:
                    b_dr = bs.get('displacement_ratio')
                    n_dr = ns.get('displacement_ratio')
                    b_pr = bs.get('path_ratio')
                    n_pr = ns.get('path_ratio')
                    b_cos = bs.get('direction_cosine')
                    n_cos = ns.get('direction_cosine')
                    b_flat_bad = (not bs.get('unmeasured')) and (
                        (b_dr is not None and float(b_dr) < 0.45)
                        or (b_pr is not None and float(b_pr) < 0.45)
                        or (b_cos is not None and float(b_cos) < 0.35)
                    )
                    n_flat_bad = (
                        (n_dr is not None and float(n_dr) < 0.45)
                        or (n_pr is not None and float(n_pr) < 0.45)
                        or (n_cos is not None and float(n_cos) < 0.35)
                    )
                    flat_row = dict(
                        category='video_motion_flattened', target=target, frames=fr_list,
                        base=f'disp_ratio={b_dr}/path_ratio={b_pr}/cos={b_cos}',
                        new=f'disp_ratio={n_dr}/path_ratio={n_pr}/cos={n_cos}',
                        limit='disp_ratio>=0.45,path_ratio>=0.45,cos>=0.35',
                    )
                    if n_flat_bad:
                        side_any_bad = True
                        active_violations.append(flat_row)
                    flat_crossed = (not b_flat_bad) and n_flat_bad
                    flat_worsened = flat_crossed or (
                        (n_dr is not None and float(n_dr) < 0.45 and (b_dr is None or float(n_dr) < float(b_dr) - 0.20))
                        or (n_pr is not None and float(n_pr) < 0.45 and (b_pr is None or float(n_pr) < float(b_pr) - 0.20))
                        or (n_cos is not None and float(n_cos) < 0.35 and (b_cos is None or float(n_cos) < float(b_cos) - 0.25))
                    )
                    if flat_worsened:
                        regressions.append(flat_row)
                    elif b_flat_bad and not n_flat_bad:
                        fixed.append(flat_row)

                # 6c. Posture variation collapse, idle/withdrawal hand-shape overwrite, or single-region distortion
                vid_qspan = float(ns.get('video_q_span_p90_deg') or 0.0)
                b_qr = bs.get('q_variation_ratio')
                n_qr = ns.get('q_variation_ratio')
                b_jrms = float(bs.get('median_joint_rms_dev_deg') or 0.0)
                n_jrms = float(ns.get('median_joint_rms_dev_deg') or 0.0)
                b_wr = bs.get('worst_region') or {}
                n_wr = ns.get('worst_region') or {}
                b_wmax = float(b_wr.get('max_joint_dev_deg') or 0.0)
                n_wmax = float(n_wr.get('max_joint_dev_deg') or 0.0)
                b_wdur = float(b_wr.get('exceed_30deg_duration_s') or 0.0)
                n_wdur = float(n_wr.get('exceed_30deg_duration_s') or 0.0)
                b_wmed = float(b_wr.get('median_rms_dev_deg') or 0.0)
                n_wmed = float(n_wr.get('median_rms_dev_deg') or 0.0)
                b_reg_distort = (not is_active) and (b_wmed > 25.0 or (b_wmax > 45.0 and b_wdur >= 0.15))
                n_reg_distort = (not is_active) and (n_wmed > 25.0 or (n_wmax > 45.0 and n_wdur >= 0.15))
                b_posture_bad = (not bs.get('unmeasured')) and (
                    (vid_qspan >= 10.0 and b_qr is not None and float(b_qr) < 0.35)
                    or ((not is_active) and b_jrms > 15.0)
                    or b_reg_distort
                )
                n_posture_bad = (
                    (vid_qspan >= 10.0 and n_qr is not None and float(n_qr) < 0.35)
                    or ((not is_active) and n_jrms > 15.0)
                    or n_reg_distort
                )
                wr_note = (
                    f"/worst={n_wr.get('region')}({n_wr.get('peak_joint')}:{n_wmax:.1f}deg,{n_wdur:.2f}s)"
                    if n_wr and n_wmax >= 20.0 else ''
                )
                b_wr_note = (
                    f"/worst={b_wr.get('region')}({b_wr.get('peak_joint')}:{b_wmax:.1f}deg,{b_wdur:.2f}s)"
                    if b_wr and b_wmax >= 20.0 else ''
                )
                posture_row = dict(
                    category='video_posture_collapsed', target=target, frames=fr_list,
                    worst_frame=n_wr.get('peak_source_frame') if n_reg_distort else ns.get('worst_source_frame'),
                    base=f'q_var_ratio={b_qr}/q_rms={b_jrms:.1f}deg{b_wr_note}',
                    new=f'q_var_ratio={n_qr}/q_rms={n_jrms:.1f}deg{wr_note}',
                    limit='q_var_ratio>=0.35,non_active_q_rms<=15deg,worst_region<=45deg',
                )
                if n_posture_bad:
                    side_any_bad = True
                    active_violations.append(posture_row)
                posture_crossed = (not b_posture_bad) and n_posture_bad
                q_collapsed_worsened = (
                    vid_qspan >= 10.0 and n_qr is not None and float(n_qr) < 0.35
                    and (b_qr is None or float(n_qr) < float(b_qr) - 0.25)
                )
                idle_q_overwrite = (not is_active) and n_jrms > 15.0 and n_jrms > b_jrms + 6.0
                reg_distort_worsened = n_reg_distort and (n_wmax > b_wmax + 15.0 or n_wmed > b_wmed + 8.0)
                if posture_crossed or q_collapsed_worsened or idle_q_overwrite or reg_distort_worsened:
                    regressions.append(posture_row)
                elif b_posture_bad and not n_posture_bad:
                    fixed.append(posture_row)

                # 6d. Wrist smoothness / jitter (d2 and jerk)
                if 'wrist_d2_p95_m_s2' in ns and 'wrist_d2_p95_m_s2' in bs:
                    b_d2 = float(bs.get('wrist_d2_p95_m_s2') or 0.0)
                    n_d2 = float(ns.get('wrist_d2_p95_m_s2') or 0.0)
                    v_d2 = float(ns.get('video_wrist_d2_p95_m_s2') or 0.0)
                    d2_lim = max(3.5, 1.8 * v_d2)
                    b_jk = float(bs.get('wrist_jerk_p95_m_s3') or 0.0)
                    n_jk = float(ns.get('wrist_jerk_p95_m_s3') or 0.0)
                    v_jk = float(ns.get('video_wrist_jerk_p95_m_s3') or 0.0)
                    jk_lim = max(80.0, 2.0 * v_jk)
                    b_jit_bad = (not bs.get('unmeasured')) and (b_d2 > d2_lim or b_jk > jk_lim)
                    n_jit_bad = (n_d2 > d2_lim or n_jk > jk_lim)
                    jit_row = dict(
                        category='wrist_jitter', target=target, frames=fr_list,
                        base=f'd2_p95={b_d2:.2f}/jerk_p95={b_jk:.1f}',
                        new=f'd2_p95={n_d2:.2f}/jerk_p95={n_jk:.1f}',
                        limit=f'd2_p95<={d2_lim:.2f},jerk_p95<={jk_lim:.1f}',
                    )
                    if n_jit_bad:
                        side_any_bad = True
                        active_violations.append(jit_row)
                    jit_crossed = (not b_jit_bad) and n_jit_bad
                    jit_worsened = jit_crossed or (
                        (n_d2 > d2_lim and n_d2 > b_d2 + 1.5)
                        or (n_jk > jk_lim and n_jk > b_jk + 40.0)
                    )
                    if jit_worsened:
                        regressions.append(jit_row)
                    elif b_jit_bad and not n_jit_bad:
                        fixed.append(jit_row)

            # 6e. Non-active end-of-clip hand pose drift (includes worst-region single-joint distortion + confidence check)
            b_end = b_h.get('end_pose') or {}
            n_end = n_h.get('end_pose') or {}
            if isinstance(b_end, dict) and isinstance(n_end, dict) and not n_end.get('in_active_phase'):
                end_unmeasured = bool(
                    n_end.get('unmeasured')
                    or (n_end.get('confidence') is not None and float(n_end['confidence']) < VIDEO_CONFIDENCE_MIN)
                )
                if end_unmeasured:
                    unmeasured.append(dict(
                        category='video_end_pose', target=f'{side}:end_pose',
                        frame=n_end.get('frame'), reason='low_video_confidence',
                    ))
                else:
                    side_measured_checks += 1
                    b_ej = float(b_end.get('joint_rms_dev_deg') or 0.0)
                    n_ej = float(n_end.get('joint_rms_dev_deg') or 0.0)
                    b_emax = float(b_end.get('joint_max_dev_deg') or 0.0)
                    n_emax = float(n_end.get('joint_max_dev_deg') or 0.0)
                    b_ew = float(b_end.get('wrist_pos_dev_mm') or 0.0)
                    n_ew = float(n_end.get('wrist_pos_dev_mm') or 0.0)
                    b_ewr = b_end.get('worst_region') or {}
                    n_ewr = n_end.get('worst_region') or {}
                    b_end_bad = (not b_end.get('unmeasured')) and (b_ej > 15.0 or b_emax > 40.0 or b_ew > 55.0)
                    n_end_bad = (n_ej > 15.0 or n_emax > 40.0 or n_ew > 55.0)
                    n_ew_note = (
                        f"/worst={n_ewr.get('region')}({n_ewr.get('peak_joint')}:{n_emax:.1f}deg)"
                        if n_ewr and n_emax >= 20.0 else f"/q_max={n_emax:.1f}deg"
                    )
                    b_ew_note = (
                        f"/worst={b_ewr.get('region')}({b_ewr.get('peak_joint')}:{b_emax:.1f}deg)"
                        if b_ewr and b_emax >= 20.0 else f"/q_max={b_emax:.1f}deg"
                    )
                    end_row = dict(
                        category='video_end_pose_drift', target=f'{side}:end_pose',
                        worst_frame=n_end.get('frame'),
                        base=f'wrist={b_ew:.1f}mm/q_rms={b_ej:.1f}deg{b_ew_note}',
                        new=f'wrist={n_ew:.1f}mm/q_rms={n_ej:.1f}deg{n_ew_note}',
                        limit='wrist<=55mm,q_rms<=15deg,q_max<=40deg',
                    )
                    if n_end_bad:
                        side_any_bad = True
                        active_violations.append(end_row)
                    end_crossed = (not b_end_bad) and n_end_bad
                    end_worsened = end_crossed or (
                        (n_ej > 15.0 and n_ej > b_ej + 6.0)
                        or (n_emax > 40.0 and n_emax > b_emax + 15.0)
                        or (n_ew > 55.0 and n_ew > b_ew + 20.0)
                    )
                    if end_worsened:
                        regressions.append(end_row)
                    elif b_end_bad and not n_end_bad:
                        fixed.append(dict(end_row, worst_frame=b_end.get('frame')))

            if side_measured_checks == 0:
                unmeasured.append(dict(
                    category='video_fidelity', target=side, reason='no_confident_frames',
                ))
            elif len(regressions) == side_reg_before and not side_any_bad:
                kept_passing.append(f'video_fidelity:{side}')

    return round_floats(dict(
        fixed=fixed,
        kept_passing=kept_passing,
        regressions=regressions,
        active_violations=active_violations,
        unmeasured=unmeasured,
    ), digits=4)


def _probe_cache_key(document, products, *, sync_settled_objects=True, retarget_mode=None):
    """Compute content-addressed probe cache key bound to authoring state, settling, and hand retargeting."""
    from scene_adapter.contact_retarget_pass1 import resolve_pass1_retarget_mode
    from .state import digest

    rt_info = products.get('contact_retarget_28dof') if isinstance(products, dict) else None
    effective_mode = (
        rt_info.get('mode')
        if isinstance(rt_info, dict) and rt_info.get('mode') is not None
        else resolve_pass1_retarget_mode(document, explicit_mode=retarget_mode)
    )
    retarget_binding = dict(
        mode=str(effective_mode),
        applied=bool(rt_info.get('applied', False)) if isinstance(rt_info, dict) else False,
        reason=(rt_info.get('reason') if isinstance(rt_info, dict) else None),
        cache_key=(rt_info.get('cache_key') if isinstance(rt_info, dict) else None),
        result_digest=(rt_info.get('result_digest') if isinstance(rt_info, dict) else None),
        solver_version=(rt_info.get('solver_version') if isinstance(rt_info, dict) else None),
    )
    return digest(dict(
        authoring_state=document['authoring_state'],
        sync_settled_objects=bool(sync_settled_objects),
        hand_retarget=retarget_binding,
    ))


def inspect_state(document, output, frames, *, views=(), focus_entity=None, report=False,
                  model_cache=None, include_hands=True, sync_settled_objects=True,
                  base_state_cache=None, retarget_mode=None, probe_scope=None):
    import fcntl
    import time
    from measurement_adapter.export_original_reset import InitialCalibrationError, calibrate_initial_state
    from scene_adapter.adapter import assemble, authored_reset_inputs, dump
    from .state import digest

    if probe_scope is not None and (include_hands or probe_scope not in ('mesh', 'object_semantic')):
        raise ValueError('Only hand-free Stage 1/2 reports may use a scoped probe')
    output = Path(output)
    started = time.monotonic()
    effective_retarget_mode = retarget_mode if retarget_mode is not None else ('legacy_video' if not include_hands else None)
    assemble_kwargs = dict(model_cache=model_cache, sync_settled_objects=sync_settled_objects)
    if effective_retarget_mode is not None:
        import inspect as _inspect
        try:
            _asm_target = getattr(assemble, 'side_effect', None)
            if not callable(_asm_target):
                _asm_target = assemble
            _asm_params = _inspect.signature(_asm_target).parameters
            _asm_accepts_retarget = (
                'retarget_mode' in _asm_params
                or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _asm_params.values())
            )
        except (TypeError, ValueError):
            _asm_accepts_retarget = True
        if _asm_accepts_retarget:
            assemble_kwargs['retarget_mode'] = effective_retarget_mode
    assembly = assemble(document, output/'scene', **assemble_kwargs)
    _, products, model, _, records, mapping, *extra = assembly
    dynamics = extra[0] if len(extra) > 0 and isinstance(extra[0], dict) else {}
    collisions = extra[1] if len(extra) > 1 and isinstance(extra[1], dict) else {}
    document = assembly[0].document
    synced_preview = products.get('opening_settled_preview')
    settled_sync_report = products.get('opening_settled_sync')
    already_synced = bool(products.get('opening_settled_synced'))
    compiled = time.monotonic()
    images = (render_reconstruction(assembly, output/'images', frames, views, focus_entity, include_hands=include_hands)
              if views else [])
    measured = authored_kinematics(model, document, products, records)
    mesh_stage1_sources = {}
    sg_map = products.get('semantic_grounding') if isinstance(products, dict) else None
    for ename in (document.get('entities') or {}):
        sg_ent = sg_map.get(ename) if isinstance(sg_map, dict) else None
        col_ent = collisions.get(ename) if isinstance(collisions, dict) else None
        edited_path = None
        if isinstance(sg_ent, dict) and sg_ent.get('path'):
            edited_path = str(sg_ent['path'])
        elif isinstance(col_ent, dict) and isinstance(col_ent.get('source_visual'), dict) and col_ent['source_visual'].get('path'):
            edited_path = str(col_ent['source_visual']['path'])
        proxy_paths = [
            str(p['path'])
            for p in ((col_ent.get('parts') if isinstance(col_ent, dict) else None) or ())
            if isinstance(p, dict) and p.get('path')
        ]
        if edited_path or proxy_paths:
            mesh_stage1_sources[ename] = dict(edited_path=edited_path, proxy_paths=proxy_paths)
    result = dict(images=images, kinematics=measured,
                  clamped_joint_count=int(products.get('clamped_joint_count', 0)),
                  hand_joint_clamp_audit=products.get('hand_joint_clamp_audit') or {},
                  compiled_model=products.get('cached_native_model'),
                  mesh_stage1_sources=mesh_stage1_sources)
    if products.get('contact_retarget_28dof') is not None:
        result['contact_retarget_28dof'] = products['contact_retarget_28dof']
    if report:
        def measure_geometry():
            if probe_scope == 'mesh':
                meshes = geometry_probe(assembly, base_state_cache=base_state_cache)
                preview = synced_preview
                if preview is None:
                    preview, _ = _object_settling_preview(
                        model, document, products, mapping, records, meshes, return_settled=True)
                return dict(probe_scope=probe_scope, source_samples=len(products['frames']),
                            meshes=meshes, object_settling_preview=preview, rows=[], kinematics=measured)
            native = NativeScene(model, document, products, mapping, records)
            measurement = _probe_incremental(
                native, range(len(products['frames'])), base_state_cache=base_state_cache,
                include_hand_pairs=probe_scope is None,
            )
            # Always preserve the full dense sweep. The existing gate selects the relevant pairs.
            measurement['penetration_sweep'] = _penetration_sweep_incremental(
                native, base_state_cache=base_state_cache
            )
            if probe_scope is None:
                measurement['hand_contact_dashboard'] = measure_hand_contact_dashboard(native)
            else:
                measurement['probe_scope'] = probe_scope
            measurement['meshes'] = geometry_probe(assembly, base_state_cache=base_state_cache)
            opening_model = copy(model)
            opening_data, config = authored_reset_inputs(opening_model, document, products, mapping, records)
            try:
                calibration = dict(passed=True, **calibrate_initial_state(opening_model, opening_data, config))
            except InitialCalibrationError as error:
                calibration = error.report()
            measurement['initial_calibration'] = calibration
            if synced_preview is not None:
                obj_preview, settled_state = synced_preview, None
            else:
                obj_preview, settled_state = None, None
            obj_rep_cached = None
            obj_rep_key = None
            obj_rep_hit = False
            if isinstance(base_state_cache, dict):
                obj_model_id = _compute_model_identity(native)
                obj_static_hash = _hash_static_poses(_collect_static_poses_native(native))
                obj_tracks_hash = _hash_tracks_dict(_extract_compiled_native_tracks(native, include_hands=False))
                sem_spec = ((document.get('authoring_state') or {}).get('spec') or {}).get('semantic_spec')
                sem_hash = hashlib.sha256(
                    json.dumps(sem_spec, sort_keys=True, separators=(',', ':')).encode('utf-8')
                ).hexdigest()
                ref_cfg_hash = hashlib.sha256(
                    json.dumps(document.get('reference_config'), sort_keys=True, separators=(',', ':')).encode('utf-8')
                ).hexdigest()
                synced_prev_hash = (
                    hashlib.sha256(
                        json.dumps(synced_preview, sort_keys=True, separators=(',', ':')).encode('utf-8')
                    ).hexdigest()
                    if synced_preview is not None else None
                )
                obj_rep_key = (
                    obj_model_id,
                    obj_static_hash,
                    obj_tracks_hash,
                    sem_hash,
                    ref_cfg_hash,
                    bool(already_synced),
                    synced_prev_hash,
                )
                obj_rep_store = base_state_cache.setdefault('object_only_reports', {})
                if obj_rep_key in obj_rep_store:
                    obj_rep_cached = obj_rep_store[obj_rep_key]
                    obj_rep_hit = True

            if obj_rep_cached is not None:
                measurement['object_settling_preview'] = deepcopy(
                    synced_preview if synced_preview is not None else obj_rep_cached['object_settling_preview']
                )
                if settled_sync_report is not None:
                    measurement['settled_object_sync'] = settled_sync_report
                measurement['stationary_phase_drift'] = deepcopy(obj_rep_cached['stationary_phase_drift'])
                measurement['grasped_object_kinematics'] = deepcopy(obj_rep_cached['grasped_object_kinematics'])
                measurement['passive_support_settling'] = deepcopy(obj_rep_cached['passive_support_settling'])
                measurement['phase_transition_continuity'] = deepcopy(obj_rep_cached['phase_transition_continuity'])
            else:
                if synced_preview is None:
                    obj_preview, settled_state = _object_settling_preview(
                        model, document, products, mapping, records, measurement['meshes'], return_settled=True)
                measurement['object_settling_preview'] = obj_preview
                if settled_sync_report is not None:
                    measurement['settled_object_sync'] = settled_sync_report
                measurement['stationary_phase_drift'] = measure_stationary_phase_drift(
                    model, document, products, mapping, records,
                    settled_state=None if already_synced else settled_state)
                measurement['grasped_object_kinematics'] = measure_grasped_object_kinematics(
                    document, products, mapping,
                    settled_state=None if already_synced else settled_state)
                measurement['passive_support_settling'] = measure_passive_support_settling(
                    model, document, products, mapping, records)
                measurement['phase_transition_continuity'] = measure_phase_transition_continuity(native)
                if isinstance(base_state_cache, dict) and obj_rep_key is not None:
                    obj_rep_store = base_state_cache.setdefault('object_only_reports', {})
                    if len(obj_rep_store) >= 4:
                        obj_rep_store.clear()
                    obj_rep_store[obj_rep_key] = dict(
                        object_settling_preview=deepcopy(measurement['object_settling_preview']),
                        stationary_phase_drift=deepcopy(measurement['stationary_phase_drift']),
                        grasped_object_kinematics=deepcopy(measurement['grasped_object_kinematics']),
                        passive_support_settling=deepcopy(measurement['passive_support_settling']),
                        phase_transition_continuity=deepcopy(measurement['phase_transition_continuity']),
                    )
            if isinstance(base_state_cache, dict):
                base_state_cache.setdefault('last_stats', {})['object_only_reports'] = dict(
                    cache_hit=bool(obj_rep_hit),
                )
            measurement['video_deviation'] = measure_video_deviation(
                document, products, mapping, meshes=measurement.get('meshes'))
            measurement['near_field_interactions'] = measure_near_field_interactions(
                native, base_state_cache=base_state_cache
            )
            measurement['kinematics'] = measured
            return measurement

        if model_cache is None:
            measurement = measure_geometry()
            path = output/'GEOMETRY_PROBE.json'
            dump(path, measurement)
        else:
            cache_key = _probe_cache_key(
                document,
                products,
                sync_settled_objects=sync_settled_objects,
                retarget_mode=effective_retarget_mode,
            )
            if probe_scope is not None:
                cache_key = digest(dict(probe=cache_key, probe_scope=probe_scope))
            directory = Path(model_cache) / 'probes' / cache_key
            directory.mkdir(parents=True, exist_ok=True)
            path = directory/'SOURCE_GEOMETRY_PROBE.json'
            with (directory/'probe.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.exists():
                    measurement = read(path)
                else:
                    measurement = measure_geometry()
                    measurement['compiled_model_sha256'] = result['compiled_model']['sha256']
                    from .state import atomic_bytes, canonical
                    atomic_bytes(path, canonical(measurement))
        if include_hands and (
            not isinstance(measurement.get('hand_contact_dashboard'), dict)
            or 'phase_checks' not in measurement['hand_contact_dashboard']
        ):
            native = NativeScene(model, document, products, mapping, records)
            measurement['hand_contact_dashboard'] = measure_hand_contact_dashboard(native)
        gok = measurement.get('grasped_object_kinematics')
        if isinstance(gok, dict) and any('channel_status' not in p for p in gok.get('phases', ()) if isinstance(p, dict)):
            measurement['grasped_object_kinematics'] = measure_grasped_object_kinematics(
                document, products, mapping, settled_state=None)
        vd = measurement.get('video_deviation')
        if isinstance(vd, dict) and (
            any('motion_fidelity' not in v for v in (vd.get('objects') or {}).values() if isinstance(v, dict))
            or any('segments' not in v for v in (vd.get('hands') or {}).values() if isinstance(v, dict))
        ):
            measurement['video_deviation'] = measure_video_deviation(
                document, products, mapping, meshes=measurement.get('meshes'))
        ptc = measurement.get('phase_transition_continuity')
        if probe_scope != 'mesh' and (
            not isinstance(ptc, dict)
            or 'support_releases' not in ptc
            or any('dynamic_landing' not in t for t in (ptc.get('transitions') or ()) if isinstance(t, dict))
        ):
            native = NativeScene(model, document, products, mapping, records)
            measurement['phase_transition_continuity'] = measure_phase_transition_continuity(native)
        nfi = measurement.get('near_field_interactions')
        if probe_scope != 'mesh' and (
            not isinstance(nfi, dict)
            or any(
                isinstance(p, dict) and ('wp_dist_m' not in p or 'penetration_depth_m' not in p)
                for p in (nfi.get('pairs') or ())
            )
        ):
            native = NativeScene(model, document, products, mapping, records)
            measurement['near_field_interactions'] = measure_near_field_interactions(
                native, base_state_cache=base_state_cache
            )
        obj_prev_cached = measurement.get('object_settling_preview')
        if isinstance(obj_prev_cached, dict) and 'resting_support_diagnostics' not in obj_prev_cached:
            try:
                backfill_data, backfill_cfg = authored_reset_inputs(model, document, products, mapping, records)
                obj_prev_cached['resting_support_diagnostics'] = compute_t0_resting_support_diagnostics(
                    model, backfill_data, document, products, mapping,
                    config=backfill_cfg, dynamic_passed=obj_prev_cached.get('passed'),
                )
            except Exception:
                pass
        meshes_map = measurement.get('meshes')
        if isinstance(meshes_map, dict):
            support_entity_name = _resolve_support_entity(assembly[0], products, document)
            support_plane_world = products.get('support_plane_world')
            opening_data = None
            raw_fit_ids = (products.get('fit') or {}).get('object_ids')
            fit_ids = [] if raw_fit_ids is None else list(map(str, raw_fit_ids))
            assets_by_id = {asset['id']: asset for asset in (products.get('assets') or {}).get('objects', ())}
            for name, info in meshes_map.items():
                if not isinstance(info, dict):
                    continue
                is_free = (
                    (document.get('entities', {}).get(name) or {}).get('kind') == 'free'
                    or (mapping.get(name) or {}).get('kind') == 'free'
                )
                if is_free and ('physical_parameters' not in info or 'collision_parts_detail' not in info):
                    phys, detailed = _entity_collision_parts_info(model, name, mapping, dynamics, collisions)
                    info['physical_parameters'] = phys
                    info['collision_parts_detail'] = [
                        dict(
                            part=row['part'],
                            volume_fraction=row['volume_fraction'],
                            mass_fraction=row['mass_fraction'],
                            centroid_local_m=row['centroid_local_m'],
                            bounds_m=row['bounds_m'],
                        )
                        for row in sorted(detailed, key=lambda r: str(r['part']))
                    ]
                if any(k not in info for k in (
                    'support_entity', 'thin_axis_support_angle_deg',
                    'visual_min_signed_clearance_m', 'collision_min_signed_clearance_m',
                )):
                    if opening_data is None and support_plane_world is not None:
                        opening_data = _pose_model_at_opening_frame(model, document, products, mapping)
                    spec = (document.get('entities') or {}).get(name) or {}
                    asset_id = spec.get('asset_id')
                    if asset_id in fit_ids and asset_id in assets_by_id:
                        asset = assets_by_id[asset_id]
                        obj = load_obj(assembly[0].artifact({'path': asset['path'], 'sha256': asset['sha256']}))
                        verts = obj['vertices']
                        faces = np.asarray([[corner[0] for corner in row['corners']] for row in obj['faces']])
                        pose0 = products['fit']['T_world_object'][fit_ids.index(asset_id), 0]
                        info.update(_entity_support_metrics(
                            verts, faces, pose0, model, opening_data,
                            mapping.get(name, {}).get('collision_geoms', ()),
                            support_plane_world, support_entity_name,
                        ))
                    else:
                        info.setdefault('support_entity', support_entity_name)
                        info.setdefault('thin_axis_support_angle_deg', None)
                        info.setdefault('visual_min_signed_clearance_m', None)
                        info.setdefault('collision_min_signed_clearance_m', None)
        frames_set = set(frames)
        result.update(geometry={**measurement, 'rows': [row for row in measurement['rows']
                       if row['source_frame'] in frames_set], 'kinematics': measured},
                      geometry_receipt=artifact(path))
        if include_hands and 'hand_contact_dashboard' in measurement:
            result['hand_contact_dashboard'] = measurement['hand_contact_dashboard']
    finished = time.monotonic()
    result['timing_s'] = dict(state_and_model=compiled-started, review_and_probe=finished-compiled,
                              total=finished-started)
    return result
