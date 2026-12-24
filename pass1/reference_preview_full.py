"""Full source-clock authoring preview; no replay or physics execution.

MuJoCo model loading, setting saved poses and EGL scene rendering retain the
existing native boundary. New envelope and frame-clock arithmetic uses CUDA.
"""
import math
import os
from pathlib import Path
import tempfile

from frontend.components import checked, sha


def render_reference_full(output, *, binding, meta, source, ref, receipt,
                          inputs, rgb_record, bundle_record):
    import mujoco
    import numpy as np
    import torch
    from library.common import write_json
    from library.coupling_modes import load_contract, matrices
    from library.model import set_free
    from core.sim.passive_joints import (
        apply_reference_passive_joints,
        resolve_reference_passive_joints,
        resolve_rehearsal_passive_joints,
    )
    from final_video import FinalVideo, camera_track
    from bimanual_preview import check_movie

    if not torch.cuda.is_available():
        raise RuntimeError('Full source-frame reference preview requires CUDA; no CPU fallback')
    device = torch.device('cuda')
    dtype = torch.float64
    tensor = lambda value: torch.as_tensor(value, dtype=dtype, device=device)
    fps = float(meta['source']['fps'])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Source video needs a finite positive fps')
    frames = torch.as_tensor(source['source_frame'], dtype=torch.int64, device=device)
    pts = tensor(source['source_pts_s'])
    times = tensor(ref['timestamps'])
    if (len(frames) < 2 or not bool(torch.all(frames[1:] - frames[:-1] == 1)) or
            not bool(torch.isfinite(pts).all()) or not bool(torch.all(pts[1:] > pts[:-1]))):
        raise ValueError('Full source-frame reference preview needs contiguous, ordered source frames')
    relative = (times - times[0]).cpu().tolist()
    source_clock = pts - pts[0]
    nominal_clock = torch.arange(len(frames), dtype=dtype, device=device) / fps
    constant_rate = bool(torch.allclose(source_clock, nominal_clock, rtol=0, atol=max(1e-3, 0.05/fps)))
    presentation = (nominal_clock if constant_rate else source_clock).cpu().tolist()
    track = camera_track(receipt, rgb_record)
    m, d = binding.model, binding.data
    valid = source.get('object_valid')
    alpha = m.geom_rgba[:, 3].copy()
    members = {o['id']: set(o['body_ids']) for o in binding.objects}
    object_geoms = {name: [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in bodies]
                    for name, bodies in members.items()}
    tracked_bodies = {bid for body in [*binding.hands, *binding.objects] for bid in body['body_ids']}
    geom_ids = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in tracked_bodies
                and m.geom_group[i] != 3 and alpha[i] > 0 and m.geom_rbound[i] > 0]
    if not geom_ids:
        raise ValueError('Reference has no visible tracked geometry for camera bounds')
    _, ref_pj_pos, ref_pj_qadrs = resolve_reference_passive_joints(
        m,
        source,
        expected_names=getattr(binding, 'monitored', None),
        controlled_joint_ids={int(j) for j in binding.jids},
        expected_frames=len(frames),
        strict=True,
    )

    def pose(index, rehearsal=None, *, bounds_only=False):
        if rehearsal is None:
            hand_poses, joints, object_poses = ref['root_pose'], ref['q_command'], source['object_pose']
            pj_qadrs, pj_pos = ref_pj_qadrs, ref_pj_pos
        else:
            hand_poses, joints, object_poses = rehearsal[:3]
            pj_qadrs, pj_pos = rehearsal[3] if len(rehearsal) > 3 and rehearsal[3] is not None else ([], None)
        for hi, hand in enumerate(binding.hands):
            set_free(m, d, hand['free_id'], hand_poses[index, hi])
        d.qpos[binding.qadr] = joints[index]
        missing = []
        for obj in binding.objects:
            ids = object_geoms[obj['id']]
            if valid is not None and not valid[index, obj['source_index']]:
                m.geom_rgba[ids, 3] = 0
                missing.append(obj['id'])
            else:
                m.geom_rgba[ids, 3] = alpha[ids]
                if obj['free_id'] is not None:
                    set_free(m, d, obj['free_id'], object_poses[index, obj['source_index']])
        if pj_qadrs:
            apply_reference_passive_joints(m, d, pj_qadrs, pj_pos[index])
        # Visual bounds and rendering depend strictly on kinematics/camera/light/tendon poses,
        # never on collision or dynamics constraints; avoiding mj_forward skips thousands of
        # redundant CoACD collision solves with bit-identical EGL pixel output.
        mujoco.mj_kinematics(m, d)
        if not bounds_only:
            mujoco.mj_comPos(m, d)
            mujoco.mj_camlight(m, d)
            mujoco.mj_tendon(m, d)
        if d.time != 0:
            raise RuntimeError('Reference preview advanced physics')
        return missing

    centers, visible = [], []
    for index in range(len(frames)):
        pose(index, bounds_only=True)
        # These are transfers of native posed arrays, not a CPU envelope solve.
        centers.append(tensor(d.geom_xpos[geom_ids].copy()))
        visible.append(torch.as_tensor(m.geom_rgba[geom_ids, 3].copy(), device=device) > 0)
    centers = torch.stack(centers)
    visible = torch.stack(visible)[..., None]
    radii = tensor(m.geom_rbound[geom_ids])[None, :, None]
    lower = torch.where(visible, centers - radii, torch.inf).amin(dim=(0, 1))
    upper = torch.where(visible, centers + radii, -torch.inf).amax(dim=(0, 1))
    extrema = torch.stack((lower, upper))
    if not bool(torch.isfinite(extrema).all()):
        raise ValueError('Reference has no finite visible bounds')
    points = extrema.cpu().numpy()
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'preview'
        stage.mkdir()
        video = stage / 'reference.mp4'
        with FinalVideo(m, opt, track, points, video, fps,
                        presentation_times=None if constant_rate else presentation) as views:
            for index in range(len(frames)):
                missing = pose(index)
                row = dict(reference_time_s=float(relative[index]))
                if missing:
                    row['unobserved_objects'] = missing
                views.draw(d, index, row)
        check_movie(video, presentation)
        privileged = None
        coupling_record = receipt['artifacts'].get('coupling_contract')
        if coupling_record:
            coupling, samples = load_contract(coupling_record, model_hash=binding.model_hash)
            if 'actual_wrist_root_pose' in samples:
                native_clock = samples['reference_time_s']
                after = np.searchsorted(native_clock, relative).clip(1, len(native_clock) - 1)
                before = after - 1
                native_frames = np.where(np.abs(native_clock[before] - relative) <
                                         np.abs(native_clock[after] - relative), before, after)
                capture = list(coupling['capture_entities'])
                object_indices = [capture.index(name) for name in meta['objects']]
                reh_passive = resolve_rehearsal_passive_joints(
                    m,
                    getattr(binding, 'monitored', None),
                    coupling,
                    samples,
                    native_frames,
                )
                replay = (matrices(samples['actual_wrist_root_pose'][native_frames]),
                          samples['q_actual'][native_frames],
                          matrices(samples['actual_body_pose'][native_frames][:, object_indices]),
                          reh_passive)
                movie = stage / 'privileged_rehearsal.mp4'
                with FinalVideo(m, opt, track, points, movie, fps,
                                presentation_times=None if constant_rate else presentation) as rehearsal_views:
                    rehearsal_views.info['columns'][1] = 'Privileged rehearsal (PD assistance)'
                    for index, native_frame in enumerate(native_frames):
                        pose(index, replay)
                        rehearsal_views.draw(d, index, dict(reference_time_s=float(relative[index]),
                            native_reference_time_s=float(native_clock[native_frame])))
                check_movie(movie, presentation)
                privileged = dict(video=dict(path=str(output / movie.name), sha256=sha(movie)),
                                  coupling_contract=coupling_record, assistance='privileged_pd',
                                  independent_unaided_replay=False, display_frames=len(frames),
                                  native_reference_times_s=native_clock[native_frames].tolist())
        for record in [*inputs.values(), rgb_record]:
            checked(record)
        result = dict(schema='rgb_bimanual_preview_v1', status='reference_preview',
            bundle=bundle_record, original=rgb_record,
            video=dict(path=str(output / video.name), sha256=sha(video)),
            model_identity=binding.identity, hands=[h['side'] for h in binding.hands],
            objects=meta['objects'], timeline=views.timeline, fps=fps,
            display_frames=len(frames), cameras=views.info, source_camera_estimated=True,
            reference_only=True, physics_steps=0, training_accepted=False,
            full_source_frames=True, presentation_clock='source_fps' if constant_rate else 'source_pts',
            physical_feasibility='not_evaluated', bounds_backend='torch_cuda_float64',
            native_boundary=['model_load', 'pose_assignment', 'mujoco_kinematics', 'egl_render'])
        if privileged:
            result['privileged_rehearsal'] = privileged
        write_json(stage / 'PREVIEW_RECEIPT.json', result)
        write_json(stage / 'AUTHORING_RECEIPT.json', dict(status='authoring_complete',
            evidence_kind='authoring_only',
            frontend_manifest_sha256=receipt['sources']['frontend_manifest']['sha256'],
            source_video_sha256=receipt['source_video_sha256'], hand_order=result['hands'],
            inputs=inputs, physics_steps=0,
            artifacts=[dict(path=str(output / p.name), sha256=sha(p))
                       for p in (video, stage / 'PREVIEW_RECEIPT.json')]))
        os.rename(stage, output)
    return result
