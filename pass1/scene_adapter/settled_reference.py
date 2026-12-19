"""Bind the settled native opening to the observed object track respecting opening rest phases."""

import numpy as np
from scipy.spatial.transform import Rotation


def _phase_is_passive_stationary(phase):
    """Return True when a phase represents passive rest rather than unsupported hand-held pause."""
    if not isinstance(phase, dict) or phase.get('stationary') is not True:
        return False
    supports = phase.get('support_entities')
    hand_interactions = phase.get('hand_interactions')
    if isinstance(supports, (list, tuple)) and len(supports) == 0 and hand_interactions:
        return False
    return True


def _phase_support_key(phase):
    """Canonical comparable support-entity set for a phase (or None if undeclared)."""
    supports = phase.get('support_entities') if isinstance(phase, dict) else None
    if isinstance(supports, (list, tuple)):
        return tuple(sorted(str(s) for s in supports))
    return None


def _robust_tail_anchor(tail_poses):
    """Compute an outlier-resistant SE(3) anchor over the stationary tail window.

    Uses coordinate-wise median translation and the SO(3) L1 geodesic medoid rotation
    (exact observed rotation minimizing total geodesic angle to tail samples when >= 3
    frames, or the final boundary frame for <= 2 frames), eliminating single-frame
    boundary mocap spikes while tracking slow stationary drift and staying strictly on SO(3).
    """
    n = len(tail_poses)
    if n == 1:
        return tail_poses[0].copy()
    anchor = np.eye(4, dtype=float)
    anchor[:3, 3] = np.median(tail_poses[:, :3, 3], axis=0)
    if n == 2:
        anchor[:3, :3] = tail_poses[-1, :3, :3]
        return anchor
    rots = tail_poses[:, :3, :3]
    # Pairwise geodesic angles via trace(R_i^T R_j) = 1 + 2 cos(theta).
    traces = np.einsum('nij,mij->nm', rots, rots)
    cos_angles = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
    angles = np.arccos(cos_angles)
    # Break ties toward the latest (boundary) frame via reverse tie-breaker.
    totals = angles.sum(axis=1)
    best_idx = int(min(range(n), key=lambda idx: (round(float(totals[idx]), 12), -idx)))
    anchor[:3, :3] = rots[best_idx]
    return anchor


def _opening_stationary_end_s(entity, document, products):
    """Return relative end time (seconds from clip start) of continuous opening stationary phases."""
    time_s = np.asarray(products['time_s'], dtype=float)
    t0 = float(time_s[0])

    spec = document.get('entities', {}).get(entity, {})
    init_sup = spec.get('initial_support') if isinstance(spec, dict) else None
    if isinstance(init_sup, dict):
        mode = init_sup.get('mode')
        if mode is not None and mode != 'environment':
            return 0.0

    contract = products.get('phase_interaction_contract')
    if isinstance(contract, dict) and entity in contract.get('entities', {}):
        rest_end = t0
        opening_supports = None
        for idx, phase in enumerate(contract['entities'][entity]):
            if not _phase_is_passive_stationary(phase):
                break
            sup_key = _phase_support_key(phase)
            if idx == 0:
                opening_supports = sup_key
            elif sup_key != opening_supports:
                break
            rest_end = max(rest_end, float(phase['reference_times_s'][1]))
        return max(0.0, rest_end - t0)

    spec_entities = (
        document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    if entity in spec_entities and 'frames' in products:
        clock = dict(zip(map(int, products['frames']), map(float, time_s), strict=True))
        rest_end = t0
        opening_supports = None
        for idx, phase in enumerate(spec_entities[entity].get('phases', [])):
            if not _phase_is_passive_stationary(phase):
                break
            sup_key = _phase_support_key(phase)
            if idx == 0:
                opening_supports = sup_key
            elif sup_key != opening_supports:
                break
            end_frame = int(phase['source_frames'][1])
            if end_frame in clock:
                rest_end = max(rest_end, clock[end_frame])
        return max(0.0, rest_end - t0)

    return 0.0


def synchronize_formal_reset(model, data, document, products, mapping, calibration):
    """Lock opening stationary frames to the settled native pose, then blend smoothly to observed motion.

    Unlike naive offset addition (which amplifies raw mocap noise downward through the support
    plane during stationary phases), frames within the continuous opening stationary prefix are
    held strictly at the settled physical pose `settled`. After the stationary boundary index,
    the boundary SE(3) settlement delta (`settled` minus raw boundary pose) decays smoothly over
    `settle_damping_time_s` with a C1 half-cosine window, guaranteeing C0/C1 continuity while
    preserving observed lift-off velocity.
    """
    from library.model import body_pose

    fit = products['fit']
    ids = list(map(str, fit['object_ids']))
    clock = np.asarray(products['time_s'], dtype=float) - float(products['time_s'][0])
    total_s = float(clock[-1])
    duration = float(calibration.get('settle_damping_time_s', calibration['settle_duration_s']))
    report = {}
    for entity, spec in document['entities'].items():
        if mapping[entity]['kind'] != 'free':
            continue
        track = fit['T_world_object'][ids.index(spec['asset_id'])]
        settled = body_pose(data, model.body(mapping[entity]['body_name']).id)
        raw_t0 = track[0].copy()
        opening_translation = settled[:3, 3] - raw_t0[:3, 3]
        opening_rotation = Rotation.from_matrix(settled[:3, :3] @ raw_t0[:3, :3].T).as_rotvec()

        rest_end_s = _opening_stationary_end_s(entity, document, products)
        full_clip = rest_end_s >= total_s - 1e-12
        if full_clip:
            track[:] = settled
            boundary_idx = len(clock) - 1
            locked_count = len(clock)
        else:
            hold_mask = clock <= rest_end_s + 1e-12
            hold_mask[0] = True
            boundary_idx = int(np.flatnonzero(hold_mask)[-1])
            locked_count = boundary_idx + 1
            blend_start_s = float(clock[boundary_idx])
            if duration > 0.0 and locked_count > 1:
                tail_mask = clock[:locked_count] >= (blend_start_s - duration - 1e-12)
                tail_mask[-1] = True
                anchor = _robust_tail_anchor(track[:locked_count][tail_mask])
            else:
                anchor = track[boundary_idx].copy()
            track[:locked_count] = settled
            if duration > 0.0 and locked_count < len(clock):
                tail_clock = clock[locked_count:]
                phase = np.clip((tail_clock - blend_start_s) / duration, 0.0, 1.0)
                w_hold = 0.5 * (1.0 + np.cos(np.pi * phase))
                active = w_hold > 0.0
                if np.any(active):
                    t_delta = settled[:3, 3] - anchor[:3, 3]
                    r_delta = Rotation.from_matrix(settled[:3, :3] @ anchor[:3, :3].T).as_rotvec()
                    active_idx = np.flatnonzero(active) + locked_count
                    w_act = w_hold[active]
                    track[active_idx, :3, 3] += w_act[:, None] * t_delta
                    track[active_idx, :3, :3] = (
                        Rotation.from_rotvec(w_act[:, None] * r_delta).as_matrix()
                        @ track[active_idx, :3, :3]
                    )
            track[0] = settled

        report[entity] = dict(
            settle_damping_time_s=duration,
            opening_stationary_end_s=float(rest_end_s),
            full_clip_stationary=bool(full_clip),
            stationary_frames_locked=int(locked_count),
            boundary_anchor_index=int(boundary_idx),
            translation_correction_m=float(np.linalg.norm(opening_translation)),
            rotation_correction_rad=float(np.linalg.norm(opening_rotation)),
        )
    return report
