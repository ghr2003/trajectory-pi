"""Render synchronized original RGB and both authored W01 references, with zero physics steps."""
import os
import sys

os.environ.setdefault('MUJOCO_GL', 'cgl' if sys.platform == 'darwin' else 'egl')
if os.environ['MUJOCO_GL'] in ('egl', 'osmesa'):
    os.environ.setdefault('PYOPENGL_PLATFORM', os.environ['MUJOCO_GL'])

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from frontend.components import artifact, checked, read, sha



def check_movie(path, times):
    timestamp_fields = ('best_effort_timestamp_time', 'pts_time', 'pkt_dts_time')
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'frame=' + ','.join(timestamp_fields), '-of', 'json', str(path)])
    frames = json.loads(probe)['frames']
    tolerance = max(1e-3, 0.05 * (times[1] - times[0]) if len(times) > 1 else 1e-3)

    def timestamp(frame):
        for key in timestamp_fields:
            value = frame.get(key)
            if value not in (None, '', 'N/A') and math.isfinite(float(value)):
                return float(value)
        raise ValueError('Encoded frame has no finite timestamp')

    actual = [timestamp(frame) for frame in frames]
    if (len(actual) != len(times) or any(a >= b for a,b in zip(actual, actual[1:])) or
            any(not math.isfinite(float(t)) or abs(value - t) > tolerance for value,t in zip(actual, times))):
        raise ValueError('Reference video omits frames or differs from the authored timeline')


def checked_sources(bundle, config, meta, source):
    """Validate direct source artifacts and the exported shared reference clock."""
    import numpy as np
    from final_video import camera_track
    for record in bundle['sources'].values():
        checked(record)
    if config['formal_reset'] != bundle['artifacts']['formal_reset']:
        raise ValueError('Preview reset differs from the ReferenceBundle reset')
    if meta['source']['video_sha256'] != bundle['source_video_sha256']:
        raise ValueError('Preview clip uses a different source video')
    track = camera_track(bundle, bundle['sources']['video'])
    if (len(track['frames']) != bundle['frames'] or
            not np.array_equal(source['source_frame'], track['frames']) or
            not np.array_equal(source['source_pts_s'], track['pts']) or
            not np.array_equal(source['timestamps'], track['times'])):
        raise ValueError('Preview clip differs from the exported source clock')


def replay_reference_clock(actual, duration):
    """Read the explicit reference time of every saved native state."""
    import numpy as np
    native = actual['time_s']
    if (native.ndim != 1 or not len(native) or native.dtype.kind not in 'fiu' or
            not np.isfinite(native).all() or abs(native[0]) > 1e-8 or np.any(native[1:] <= native[:-1])):
        raise ValueError('Invalid saved paired replay native clock')
    if 'reference_time_s' not in actual:
        raise ValueError('Missing saved replay reference clock')
    progress = actual['reference_time_s']
    if (progress.shape != native.shape or progress.dtype.kind not in 'fiu' or
            not np.isfinite(progress).all() or abs(progress[0]) > 1e-8 or
            np.any(progress[1:] < progress[:-1]) or progress[-1] > duration+1e-8):
        raise ValueError('Invalid saved replay reference clock')
    return progress


def _load_prepared_reference(bundle_path, operation_library=None):
    """Validate and load a prepared ReferenceBundle, scene binding, formal reset, and preview lighting."""
    if operation_library is not None:
        lib_str = str(Path(operation_library).resolve())
        if lib_str not in sys.path:
            sys.path.insert(0, lib_str)
    import numpy as np
    from library.bimanual import load_formal_reset
    from library.common import arrays, load_clip
    from library.model import Binding

    bundle_record = artifact(bundle_path)
    receipt = read(checked(bundle_record))
    if receipt.get('schema') != 'reference_bundle.v1' or receipt.get('status') != 'prepared':
        raise ValueError('Expected a prepared paired RGB reference')
    artifacts = receipt['artifacts']
    clip_file = checked(artifacts['clip'])
    if clip_file.name != 'clip.json':
        raise ValueError('Paired preview must bind the clip metadata read by the model')
    clip_path = clip_file.parent
    config_path = checked(artifacts['config'])
    config = read(config_path)
    ref = arrays(checked(artifacts['reference']))
    meta, source = load_clip(clip_path)
    checked_sources(receipt, config, meta, source)
    rgb_record = dict(path=meta['source']['video'], sha256=receipt['source_video_sha256'])
    rgb = checked(rgb_record)
    binding = Binding(config['model'], config_path.parent, meta)
    hand_order = [h['side'] for h in binding.hands]
    if (not 1 <= len(hand_order) <= 2 or hand_order != meta['hands'] or hand_order != receipt['hands'] or
            receipt['objects'] != meta['objects'] or receipt['model_identity'] != binding.identity or
            receipt['reference_sha256'] != artifacts['reference']['sha256'] or str(ref['binding_identity']) != binding.identity or
            not np.array_equal(ref['timestamps'], source['timestamps']) or
            ref['joint_names'].tolist() != [binding.model.joint(int(i)).name for i in binding.jids]):
        raise ValueError('Reference, clock, controls or paired scene mismatch')
    load_formal_reset(binding, config['formal_reset'], config_path.parent)
    m, d = binding.model, binding.data
    inputs = dict(
        bundle=bundle_record, camera=artifacts['camera'], formal_reset=artifacts['formal_reset'],
        clip=artifacts['clip'],
        trajectory=dict(path=str(clip_path / 'trajectory.npz'), sha256=meta['trajectory_sha256']),
        scene_config=artifacts['config'], reference=artifacts['reference'], scene_model=artifact(binding.path),
    )
    # Preview lighting only. The executable scene on disk is unchanged.
    m.vis.headlight.ambient[:] = [.5, .5, .5]
    m.vis.headlight.diffuse[:] = [.8, .8, .8]
    object_valid = source.get('object_valid', np.ones(source['object_pose'].shape[:2], dtype=bool))
    object_geoms = {o['id']: np.isin(m.geom_bodyid, list(o['body_ids'])) for o in binding.objects}
    original_alpha = m.geom_rgba[:, 3].copy()
    return dict(
        bundle_record=bundle_record,
        receipt=receipt,
        artifacts=artifacts,
        clip_path=clip_path,
        config=config,
        ref=ref,
        meta=meta,
        source=source,
        rgb_record=rgb_record,
        rgb=rgb,
        binding=binding,
        hand_order=hand_order,
        inputs=inputs,
        object_valid=object_valid,
        object_geoms=object_geoms,
        original_alpha=original_alpha,
    )


def _pose_reference_state(binding, ref, source, object_valid, object_geoms, original_alpha, index, *,
                          rehearsal_state=None, run_forward=True, passive_tracks=None):
    """Pose hands and objects at source index (or saved rehearsal state) with zero physics steps."""
    import mujoco
    from library.model import set_free
    from core.sim.passive_joints import (
        apply_reference_passive_joints,
        resolve_reference_passive_joints,
    )

    m, d = binding.model, binding.data
    if rehearsal_state is None:
        hand_poses = ref['root_pose'][index]
        joints = ref['q_command'][index]
        object_poses = source['object_pose'][index]
        if passive_tracks is None:
            _, pj_pos, pj_qadrs = resolve_reference_passive_joints(
                m,
                source,
                expected_names=getattr(binding, 'monitored', None),
                controlled_joint_ids={int(j) for j in binding.jids},
                expected_frames=len(ref['timestamps']),
                strict=True,
            )
        else:
            pj_qadrs, pj_pos = passive_tracks
        pj_row = pj_pos[index] if pj_qadrs else None
    else:
        hand_poses, joints, object_poses = rehearsal_state[:3]
        if len(rehearsal_state) > 3 and rehearsal_state[3] is not None:
            pj_qadrs, pj_row = rehearsal_state[3]
        else:
            pj_qadrs, pj_row = [], None
    for hi, h in enumerate(binding.hands):
        set_free(m, d, h['free_id'], hand_poses[hi])
    d.qpos[binding.qadr] = joints
    missing = []
    for o in binding.objects:
        if not object_valid[index, o['source_index']]:
            missing.append(o['id'])
            m.geom_rgba[object_geoms[o['id']], 3] = 0
            continue
        m.geom_rgba[object_geoms[o['id']], 3] = original_alpha[object_geoms[o['id']]]
        if o['free_id'] is not None:
            set_free(m, d, o['free_id'], object_poses[o['source_index']])
    if pj_qadrs:
        apply_reference_passive_joints(m, d, pj_qadrs, pj_row)
    if run_forward:
        mujoco.mj_forward(m, d)
    else:
        mujoco.mj_kinematics(m, d)
    if d.time != 0:
        raise RuntimeError('Reference preview advanced physics')
    return missing


def _compute_reference_bounds(binding, ref, source, object_valid, object_geoms, original_alpha):
    """Compute world visible-geometry extrema across the authored reference timeline (zero physics steps)."""
    import numpy as np

    m, d = binding.model, binding.data
    tracked_bodies = {bid for body in [*binding.hands, *binding.objects] for bid in body['body_ids']}
    geom_ids = [
        i for i in range(m.ngeom)
        if int(m.geom_bodyid[i]) in tracked_bodies
        and m.geom_group[i] != 3 and original_alpha[i] > 0 and m.geom_rbound[i] > 0
    ]
    if not geom_ids:
        raise ValueError('Reference has no visible tracked geometry for camera bounds')
    radii = m.geom_rbound[geom_ids, None]
    lower = np.full(3, np.inf, dtype=np.float64)
    upper = np.full(3, -np.inf, dtype=np.float64)
    from core.sim.passive_joints import resolve_reference_passive_joints

    _, pj_pos, pj_qadrs = resolve_reference_passive_joints(
        m,
        source,
        expected_names=getattr(binding, 'monitored', None),
        controlled_joint_ids={int(j) for j in binding.jids},
        expected_frames=len(ref['timestamps']),
        strict=True,
    )
    passive_tracks = (pj_qadrs, pj_pos)
    n_frames = len(source['source_frame'])
    for idx in range(n_frames):
        _pose_reference_state(
            binding, ref, source, object_valid, object_geoms, original_alpha, idx,
            run_forward=False, passive_tracks=passive_tracks,
        )
        vis = m.geom_rgba[geom_ids, 3] > 0
        if np.any(vis):
            centers = d.geom_xpos[geom_ids][vis]
            rad = radii[vis]
            lower = np.minimum(lower, (centers - rad).min(axis=0))
            upper = np.maximum(upper, (centers + rad).max(axis=0))
    extrema = np.stack((lower, upper), axis=0)
    if not np.isfinite(extrema).all():
        raise ValueError('Reference has no finite visible bounds')
    return extrema


def _build_custom_cameras(cameras, points):
    """Validate and construct MuJoCo cameras for custom-view reference previews."""
    import mujoco
    import numpy as np

    center = (points.min(axis=0) + points.max(axis=0)) / 2
    distance = max(.4, 1.6 * float(np.linalg.norm(np.ptp(points, axis=0))))
    if cameras is None:
        cameras = {
            name: dict(azimuth=az, elevation=el)
            for name, az, el in [('Front', 135, -25), ('Side', 45, -15), ('Top', 90, -89), ('Opposite', -45, -25)]
        }
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError('Cameras must be a nonempty mapping of names to view parameters')
    views, camera_settings = [], {}
    for name, settings in cameras.items():
        if (not isinstance(name, str) or not name or not isinstance(settings, dict) or
                set(settings) - {'azimuth', 'elevation', 'distance', 'lookat'}):
            raise ValueError('Camera fields: azimuth, elevation, distance, lookat')
        spec = dict(azimuth=135, elevation=-25, distance=distance, lookat=center.tolist())
        spec.update(settings)
        values = [spec[k] for k in ('azimuth', 'elevation', 'distance')]
        lookat = np.asarray(spec['lookat'])
        if (any(type(v) not in (float, int) for v in values) or not np.isfinite(values).all() or
                spec['distance'] <= 0 or lookat.shape != (3,) or lookat.dtype.kind not in 'fi' or
                not np.isfinite(lookat).all()):
            raise ValueError('Camera requires finite angles, positive distance, and three lookat coordinates')
        camera = mujoco.MjvCamera()
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = spec['distance'], spec['azimuth'], spec['elevation']
        views.append((name, camera))
        camera_settings[name] = spec
    return views, camera_settings


def _render_custom_camera_sheet(renderer, data, opt, views, panel, fid, missing, *,
                                width=480, height=360, title_h=32, role_label='reference poses'):
    """Compose a multi-tile sheet with Original RGB + custom MuJoCo camera panels."""
    import numpy as np
    from PIL import Image, ImageDraw

    columns = min(3, len(views) + 1)
    rows = (len(views) + columns) // columns
    sheet_width, sheet_height = columns * width, rows * (height + title_h)
    sheet = np.zeros((sheet_height, sheet_width, 3), dtype=np.uint8)

    def tile(index, pixels, title):
        x, y = (index % columns) * width, (index // columns) * (height + title_h)
        sheet[y + title_h:y + title_h + height, x:x + width] = pixels
        heading = Image.new('RGB', (width, title_h))
        ImageDraw.Draw(heading).text((8, 8), title, fill='white')
        sheet[y:y + title_h, x:x + width] = np.asarray(heading)

    tile(0, panel, f'Original RGB | frame {fid}')
    label = role_label
    if missing:
        label += ' | unobserved: ' + ', '.join(missing)
    for v, (name, camera) in enumerate(views, 1):
        renderer.update_scene(data, camera=camera, scene_option=opt)
        tile(v, renderer.render(), f'{name} | {label}')
    return sheet


def _decode_selected_rgb_frames(rgb, unique_fids, target_wh, *, pad_to_target=False):
    """Decode only the requested source frame indices from the RGB video in exact frame-index order."""
    import numpy as np
    from PIL import Image

    tw, th = int(target_wh[0]), int(target_wh[1])
    sorted_fids = sorted(set(int(f) for f in unique_fids))
    if not sorted_fids:
        return {}
    if shutil.which('ffmpeg'):
        comma_esc = r'\,'
        select_expr = '+'.join(f'eq(n{comma_esc}{fid})' for fid in sorted_fids)
        if pad_to_target:
            scale_vf = (
                f'scale={tw}:{th}:force_original_aspect_ratio=decrease,'
                f'pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2'
            )
        else:
            scale_vf = f'scale={tw}:{th}'
        vf = f"select='{select_expr}',{scale_vf}"
        cmd = [
            'ffmpeg', '-nostdin', '-v', 'error', '-noautorotate', '-threads', '1',
            '-i', str(rgb), '-map', '0:v:0', '-vf', vf,
            '-vsync', '0', '-frames:v', str(len(sorted_fids)),
            '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1',
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        decoded = {}
        frame_bytes = tw * th * 3
        try:
            for fid in sorted_fids:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    raise ValueError(f'Original RGB ended before frame {fid}')
                decoded[fid] = Image.frombytes('RGB', (tw, th), raw)
        finally:
            proc.stdout.close()
            proc.terminate()
            proc.wait()
        return decoded

    # Fallback when ffmpeg CLI is unavailable (e.g. local macOS test environments without Homebrew ffmpeg).
    import cv2

    cap = cv2.VideoCapture(str(rgb))
    if not cap.isOpened():
        raise ValueError(f'Unable to open original RGB video: {rgb}')
    decoded = {}
    need = set(sorted_fids)
    max_fid = sorted_fids[-1]
    cur = 0
    try:
        while cur <= max_fid:
            ok, bgr = cap.read()
            if not ok:
                missing_fid = min(f for f in sorted_fids if f not in decoded)
                raise ValueError(f'Original RGB ended before frame {missing_fid}')
            if cur in need:
                rgb_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_arr)
                if pad_to_target:
                    scale = min(tw / img.width, th / img.height)
                    sw = max(1, round(img.width * scale))
                    sh = max(1, round(img.height * scale))
                    resized = img.resize((sw, sh), Image.Resampling.BILINEAR)
                    canvas = Image.new('RGB', (tw, th))
                    canvas.paste(resized, ((tw - sw) // 2, (th - sh) // 2))
                    decoded[cur] = canvas
                else:
                    decoded[cur] = img.resize((tw, th), Image.Resampling.BILINEAR)
            cur += 1
    finally:
        cap.release()
    return decoded


def _render_four_panel_sheet(renderer, data, opt, layout, original_img, index, fid, columns, font):
    """Render the exact 4-panel FinalVideo frame (Original RGB + Source/Rehearsal + 2 Aux ortho views)."""
    from PIL import Image, ImageDraw

    w, h, title = layout.width, layout.height, layout.title
    ox, oy = layout.offset
    sheet = Image.new('RGB', (4 * w, h + title))
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(columns):
        draw.text((column * w + 10, 8), label + (f'   f{fid}' if column == 0 else ''), font=font, fill='white')
    sheet.paste(original_img, (ox, title + oy))
    renderer.update_scene(data, scene_option=opt)
    pose = layout.track['poses'][index]
    for gl in renderer.scene.camera:
        gl.pos[:] = pose[:3, 3]
        gl.forward[:] = pose[:3, 2]
        gl.up[:] = -pose[:3, 1]
        gl.orthographic = 0
        gl.frustum_center = 0
        near = gl.frustum_near
        gl.frustum_top = near * h / (2 * layout.focal)
        gl.frustum_bottom = -gl.frustum_top
    sim = Image.fromarray(renderer.render()).transform(
        layout.inner, Image.Transform.AFFINE, layout.affine, Image.Resampling.BILINEAR,
    )
    sheet.paste(sim, (w + ox, title + oy))
    for column, cam in enumerate(layout.aux, 2):
        for gl in renderer.scene.camera:
            gl.pos[:] = cam['pos']
            gl.forward[:] = cam['forward']
            gl.up[:] = cam['up']
            gl.orthographic = 1
            gl.frustum_near, gl.frustum_far = .001, cam['far']
            gl.frustum_top, gl.frustum_bottom = cam['half_height'], -cam['half_height']
            gl.frustum_center = 0
        pixels = renderer.render().copy()
        # Preserve dark surfaces against the background even in a level side view.
        renderer.enable_segmentation_rendering()
        try:
            background = renderer.render()[:, :, 0] == -1
        finally:
            renderer.disable_segmentation_rendering()
        pixels[background] = [94, 99, 103]
        sheet.paste(Image.fromarray(pixels), (column * w, title))
    return sheet


def _load_privileged_rehearsal_frames(receipt, binding, meta, relative, sel_indices):
    """Load saved MuJoCo privileged rehearsal states from COUPLING.npz for only the selected source indices."""
    import numpy as np
    from library.coupling_modes import load_contract, matrices

    coupling_record = receipt['artifacts'].get('coupling_contract')
    if not coupling_record:
        return None
    coupling, samples = load_contract(coupling_record, model_hash=binding.model_hash)
    if 'actual_wrist_root_pose' not in samples:
        return None
    native_clock = samples['reference_time_s']
    sel_rel = np.asarray(relative, dtype=np.float64)[sel_indices]
    if len(native_clock) == 1:
        native_frames = np.zeros(len(sel_rel), dtype=int)
    else:
        after = np.searchsorted(native_clock, sel_rel).clip(1, len(native_clock) - 1)
        before = after - 1
        native_frames = np.where(
            np.abs(native_clock[before] - sel_rel) < np.abs(native_clock[after] - sel_rel),
            before, after,
        )
    capture = list(coupling['capture_entities'])
    object_indices = [capture.index(name) for name in meta['objects']]
    from core.sim.passive_joints import resolve_rehearsal_passive_joints

    hand_poses = matrices(samples['actual_wrist_root_pose'][native_frames])
    q_actual = samples['q_actual'][native_frames]
    obj_poses = matrices(samples['actual_body_pose'][native_frames][:, object_indices])
    passive_joints = resolve_rehearsal_passive_joints(
        binding.model,
        getattr(binding, 'monitored', None),
        coupling,
        samples,
        native_frames,
    )
    return dict(
        hand_poses=hand_poses,
        q_actual=q_actual,
        object_poses=obj_poses,
        passive_joints=passive_joints,
        native_frames=native_frames,
        native_times_s=native_clock[native_frames].tolist(),
        coupling_contract=coupling_record,
    )


def render_preview_frames(bundle_path, frames, output, operation_library=None, *, cameras=None):
    """Render ONLY requested source frames for reference and privileged_rehearsal as PNGs (zero physics steps).

    Reuses the exact camera setup, lighting, formal reset, 4-panel composition, and COUPLING.npz
    state loading of render_reference / render_reference_full, returning structured image records
    matching media_frames() plus the bundle timeline mapping.
    """
    import mujoco
    import numpy as np
    from PIL import Image, ImageFont
    from final_video import FinalVideo, camera_track

    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError('Select at least one source frame to render')
    req_frames = []
    for f in frames:
        if isinstance(f, bool) or not isinstance(f, (int, np.integer)):
            raise ValueError(f'Requested frame must be an integer, got {f!r}')
        req_frames.append(int(f))

    ctx = _load_prepared_reference(bundle_path, operation_library=operation_library)
    binding = ctx['binding']
    ref = ctx['ref']
    meta = ctx['meta']
    source = ctx['source']
    receipt = ctx['receipt']
    rgb = ctx['rgb']
    rgb_record = ctx['rgb_record']
    object_valid = ctx['object_valid']
    object_geoms = ctx['object_geoms']
    original_alpha = ctx['original_alpha']
    m, d = binding.model, binding.data

    src_frames = source['source_frame']
    relative = ref['timestamps'] - ref['timestamps'][0]
    frame_to_idx = {int(f): idx for idx, f in enumerate(src_frames)}
    positions = {int(f): float(t) for f, t in zip(src_frames, relative)}
    sel_indices = []
    for fid in req_frames:
        if fid not in frame_to_idx:
            raise ValueError(f'Requested frame {fid} is not in the ReferenceBundle source clock')
        sel_indices.append(frame_to_idx[fid])

    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ref_dir = output / 'reference'
    ref_dir.mkdir(parents=True, exist_ok=True)

    saved_off = (int(m.vis.global_.offwidth), int(m.vis.global_.offheight))
    try:
        if cameras is None:
            points = _compute_reference_bounds(binding, ref, source, object_valid, object_geoms, original_alpha)
            track = camera_track(receipt, rgb_record)
            fps = max(1, min(60, round(float(meta['source']['fps']))))
            layout = FinalVideo(m, opt, track, points, output / '_frame_layout.mp4', fps)
            render_w, render_h = layout.width, layout.height
            rgb_images = _decode_selected_rgb_frames(rgb, req_frames, layout.inner, pad_to_target=False)
            font = ImageFont.load_default()
            ref_columns = list(layout.info['columns'])
            reh_columns = list(layout.info['columns'])
            reh_columns[1] = 'Privileged rehearsal (PD assistance)'
            camera_info = layout.info
            custom_views = None
        else:
            points = np.concatenate([source['keypoints'].reshape(-1, 3), source['object_pose'][..., :3, 3][object_valid]])
            custom_views, camera_info = _build_custom_cameras(cameras, points)
            render_w, render_h = 480, 360
            rgb_images = _decode_selected_rgb_frames(rgb, req_frames, (render_w, render_h), pad_to_target=True)
            layout = None
            font = None
            ref_columns = None
            reh_columns = None

        m.vis.global_.offwidth = max(saved_off[0], render_w)
        m.vis.global_.offheight = max(saved_off[1], render_h)

        privileged = _load_privileged_rehearsal_frames(receipt, binding, meta, relative, sel_indices)
        records = []
        timeline = []
        rendered_views = ['reference']

        with mujoco.Renderer(m, height=render_h, width=render_w) as renderer:
            for slot_idx, (fid, src_idx) in enumerate(zip(req_frames, sel_indices)):
                missing = _pose_reference_state(
                    binding, ref, source, object_valid, object_geoms, original_alpha, src_idx,
                )
                if cameras is None:
                    sheet_img = _render_four_panel_sheet(
                        renderer, d, opt, layout, rgb_images[fid], src_idx, fid, ref_columns, font,
                    )
                else:
                    sheet_arr = _render_custom_camera_sheet(
                        renderer, d, opt, custom_views, np.asarray(rgb_images[fid]), fid, missing,
                        width=render_w, height=render_h, role_label='reference poses',
                    )
                    sheet_img = Image.fromarray(sheet_arr)
                out_path = ref_dir / f'frame_{slot_idx}.png'
                sheet_img.save(out_path)
                records.append(dict(artifact(out_path), time_s=float(relative[src_idx]), view='reference', frame=fid))
                t_row = dict(
                    output_frame=slot_idx,
                    source_frame=fid,
                    source_pts_s=float(source['source_pts_s'][src_idx]),
                    reference_time_s=float(relative[src_idx]),
                )
                if missing:
                    t_row['unobserved_objects'] = missing
                timeline.append(t_row)

            if privileged is not None:
                reh_dir = output / 'privileged_rehearsal'
                reh_dir.mkdir(parents=True, exist_ok=True)
                rendered_views.append('privileged_rehearsal')
                for slot_idx, (fid, src_idx) in enumerate(zip(req_frames, sel_indices)):
                    reh_pj = privileged.get('passive_joints')
                    reh_pj_slot = (reh_pj[0], reh_pj[1][slot_idx]) if reh_pj is not None else None
                    reh_state = (
                        privileged['hand_poses'][slot_idx],
                        privileged['q_actual'][slot_idx],
                        privileged['object_poses'][slot_idx],
                        reh_pj_slot,
                    )
                    missing = _pose_reference_state(
                        binding, ref, source, object_valid, object_geoms, original_alpha, src_idx,
                        rehearsal_state=reh_state,
                    )
                    if cameras is None:
                        sheet_img = _render_four_panel_sheet(
                            renderer, d, opt, layout, rgb_images[fid], src_idx, fid, reh_columns, font,
                        )
                    else:
                        sheet_arr = _render_custom_camera_sheet(
                            renderer, d, opt, custom_views, np.asarray(rgb_images[fid]), fid, missing,
                            width=render_w, height=render_h, role_label='privileged rehearsal',
                        )
                        sheet_img = Image.fromarray(sheet_arr)
                    out_path = reh_dir / f'frame_{slot_idx}.png'
                    sheet_img.save(out_path)
                    records.append(dict(
                        artifact(out_path),
                        time_s=float(relative[src_idx]),
                        view='privileged_rehearsal',
                        frame=fid,
                    ))
    finally:
        m.geom_rgba[:, 3] = original_alpha
        m.vis.global_.offwidth, m.vis.global_.offheight = saved_off

    for record in [*ctx['inputs'].values(), rgb_record]:
        checked(record)
    result = dict(
        images=records,
        timeline=timeline,
        positions=positions,
        cameras=camera_info,
        views=rendered_views,
        physics_steps=0,
        bundle=ctx['bundle_record'],
    )
    if privileged is not None:
        result['native_reference_times_s'] = privileged['native_times_s']
        result['coupling_contract'] = privileged['coupling_contract']
    return result


def render_reference(bundle_path, output, operation_library=None, fps=15, *, replay=None, cameras=None):
    if not (replay and fps is None) and (type(fps) is not int or not 1 <= fps <= 60):
        raise ValueError('Preview fps must be an integer in [1,60]')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    import mujoco
    import numpy as np

    ctx = _load_prepared_reference(bundle_path, operation_library=operation_library)
    from library.common import arrays, write_json
    bundle_record = ctx['bundle_record']
    receipt = ctx['receipt']
    ref = ctx['ref']
    meta = ctx['meta']
    source = ctx['source']
    rgb_record = ctx['rgb_record']
    rgb = ctx['rgb']
    binding = ctx['binding']
    hand_order = ctx['hand_order']
    inputs = ctx['inputs']
    object_valid = ctx['object_valid']
    object_geoms = ctx['object_geoms']
    original_alpha = ctx['original_alpha']
    m, d = binding.model, binding.data

    if not replay and cameras is None:
        from reference_preview_full import render_reference_full
        return render_reference_full(output, binding=binding, meta=meta, source=source, ref=ref,
            receipt=receipt, inputs=inputs, rgb_record=rgb_record,
            bundle_record=bundle_record)
    points = np.concatenate([source['keypoints'].reshape(-1, 3), source['object_pose'][..., :3, 3][object_valid]])
    if replay:
        if fps is None:
            fps = min(60, max(1, round(meta['source']['fps'])))
        from final_video import FinalVideo, camera_track
        from trajectory_review import assessment_template
        if cameras is not None:
            raise ValueError('Custom cameras apply to reference previews only')
        actual = arrays(checked(replay['files']['transitions']))
        times = actual['time_s']
        track = camera_track(receipt, rgb_record)
        knots = track['times'] - track['times'][0]
        progress = replay_reference_clock(actual, knots[-1])
        if actual['qpos'].shape != (len(times), m.nq):
            raise ValueError('Replay states do not match the scene or native clock')
        source_indices = np.searchsorted((knots[:-1] + knots[1:]) / 2, progress, side='right')
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        output.parent.mkdir(parents=True, exist_ok=True)
        geom_ids = np.flatnonzero(np.isin(m.geom_bodyid, [bid for body in [*binding.hands, *binding.objects]
                                                       for bid in body['body_ids']]) & (m.geom_rgba[:, 3] > 0) &
                                 (m.geom_group != 3) & (m.geom_rbound > 0))
        extrema = []
        for qpos in actual['qpos'][::max(1, round(1 / (float(m.opt.timestep) * fps)))]:
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            if len(geom_ids):
                centers, radii = d.geom_xpos[geom_ids], m.geom_rbound[geom_ids, None]
                extrema.extend([(centers - radii).min(axis=0), (centers + radii).max(axis=0)])
        if extrema:
            points = np.asarray(extrema)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / 'render'
            stage.mkdir()
            movie = stage / 'actual_replay.mp4'
            samples = np.minimum(np.arange(int(np.ceil(times[-1] * fps - 1e-10)) + 1) / fps, times[-1])
            with FinalVideo(m, opt, track, points, movie, fps) as views:
                for t in samples:
                    native = int(np.argmin(abs(times - t)))
                    idx = int(source_indices[native])
                    d.qpos[:] = actual['qpos'][native]
                    mujoco.mj_forward(m, d)
                    views.draw(d, idx, dict(native_step=native, actual_time_s=float(times[native]),
                                          reference_time_s=float(progress[native])))
            check_movie(movie, [j / fps for j in range(len(samples))])
            for record in [*inputs.values(), *replay['files'].values(), rgb_record]:
                checked(record)
            result = dict(schema='rgb_bimanual_actual_video_v1', status='rendered', bundle=bundle_record,
                          original=rgb_record, video=dict(path=str(output / movie.name), sha256=sha(movie)),
                          model_identity=binding.identity, hands=hand_order, objects=meta['objects'],
                          timeline=views.timeline, fps=fps, display_frames=len(samples), cameras=views.info,
                          reference_only=False, physics_steps=0, training_accepted=False,
                          request=replay['request'], evidence=replay['files'], saved_native_states_only=True,
                          contact_geometry=dict(status='not_run',
                              reason='Rendering does not run a geometry audit; request inspect-replay explicitly.'))
            result['disposition'] = 'awaiting_review'
            write_json(stage / 'RENDER_RECEIPT.json', result)
            write_json(stage / 'ASSESSMENT_TEMPLATE.json', assessment_template(replay['media'], result['video'], replay['files']))
            os.rename(stage, output)
        return result
    views, camera_settings = _build_custom_cameras(cameras, points)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0  # collision meshes can overlap the visible W01 models
    relative = ref['timestamps'] - ref['timestamps'][0]
    end = relative[-1]
    sample = np.minimum(np.arange(int(np.ceil(end * fps)) + 1) / fps, end)
    # Display the closest source estimate to each presentation time, including the final source frame.
    midpoints = (relative[:-1] + relative[1:]) / 2
    which = np.searchsorted(midpoints, sample, side='right')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'preview'
        stage.mkdir()
        video = stage / 'reference.mp4'
        timeline = []
        # Decode in presentation order. This also retains source frame identity for variable-rate RGB.
        width, height, title_h = 480, 360, 32
        columns = min(3, len(views) + 1)
        rows = (len(views) + columns) // columns
        sheet_width, sheet_height = columns * width, rows * (height + title_h)
        decoder = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-noautorotate', '-threads', '1', '-i', str(rgb),
                   '-map', '0:v:0', '-vf', f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
                   f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2', '-vsync', '0', '-threads', '1',
                   '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
        capture = subprocess.Popen(decoder, stdout=subprocess.PIPE)
        command = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                   f'{sheet_width}x{sheet_height}', '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                   '-preset', 'fast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)]
        previous = -1
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        try:
            with mujoco.Renderer(m, height=height, width=width) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
                try:
                    for j, i in enumerate(which):
                        fid = int(source['source_frame'][i])
                        if fid != previous:
                            for _ in range(previous + 1, fid + 1):
                                pixels = capture.stdout.read(width * height * 3)
                                if len(pixels) != width * height * 3:
                                    raise ValueError(f'Original RGB ended before frame {fid}')
                            panel = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
                            previous = fid
                        missing = _pose_reference_state(
                            binding, ref, source, object_valid, object_geoms, original_alpha, i,
                        )
                        sheet = _render_custom_camera_sheet(
                            renderer, d, opt, views, panel, fid, missing,
                            width=width, height=height, title_h=title_h, role_label='reference poses',
                        )
                        proc.stdin.write(sheet.tobytes())
                        timeline.append(dict(output_frame=j, source_frame=fid, source_pts_s=float(source['source_pts_s'][i]),
                                             reference_time_s=float(relative[i])))
                        if missing:
                            timeline[-1]['unobserved_objects'] = missing
                finally:
                    proc.stdin.close()
                if proc.wait():
                    raise RuntimeError('Video encoding failed')
        finally:
            m.geom_rgba[:, 3] = original_alpha
            capture.stdout.close()
            capture.terminate()
            capture.wait()
        info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                 '-show_entries', 'stream=nb_read_frames,avg_frame_rate', '-of', 'json', str(video)]))['streams'][0]
        if int(info['nb_read_frames']) != len(timeline) or Fraction(info['avg_frame_rate']) != fps:
            raise ValueError('Encoded video timing mismatch')
        for record in [*inputs.values(), rgb_record]:
            checked(record)
        result = dict(schema='rgb_bimanual_preview_v1', status='reference_preview', bundle=bundle_record,
                      original=dict(path=str(rgb.resolve()), sha256=rgb_record['sha256']), video=dict(path=str(output / video.name), sha256=sha(video)),
                      model_identity=binding.identity, hands=[h['side'] for h in binding.hands],
                      objects=meta['objects'], timeline=timeline, fps=fps, display_frames=len(timeline),
                      cameras=camera_settings,
                      reference_only=True, physics_steps=0, training_accepted=False)
        write_json(stage / 'PREVIEW_RECEIPT.json', result)
        # A full posed preview is valid authoring evidence; reference making
        # does not require an unaided rollout or an assistance-release experiment.
        write_json(stage / 'AUTHORING_RECEIPT.json', dict(status='authoring_complete', evidence_kind='authoring_only',
            frontend_manifest_sha256=receipt['sources']['frontend_manifest']['sha256'],
            source_video_sha256=receipt['source_video_sha256'], hand_order=result['hands'],
            inputs=inputs, physics_steps=0,
            artifacts=[dict(path=str(output / p.name), sha256=sha(p)) for p in (video, stage / 'PREVIEW_RECEIPT.json')]))
        os.rename(stage, output)
    return result



def render_public_replay(request_path,episode,output):
    """Render saved states and procedural authored prior; add no physics steps."""
    from bimanual import installed_library,inputs
    sys.path.insert(0,str(installed_library(None)))
    import numpy as np
    import mujoco
    from library.bimanual import Scene
    from library.common import arrays,load_clip,write_json
    from library.model import set_free
    from core.sim.passive_joints import (
        apply_reference_passive_joints,
        resolve_staged_passive_joint_tracks,
    )
    request=read(request_path);bundle_path=checked(request['bundle']);bundle=read(bundle_path)
    clip,config,reference=inputs(bundle_path,None,None,None);scene=Scene(clip,config,reference)
    episode=Path(episode);result=read(episode/'RESULT.json')
    if result.get('schema')!='bimanual.replay.v1' or result.get('all_states_identical') is not True or result['identity']!=scene.identity:
        raise ValueError('Public rendering requires bound independent native replay')
    for key in ('clip','config','reference'):
        if result['inputs'][key]!=bundle['artifacts'][key]['sha256']:raise ValueError('Public replay inputs changed')
    transitions=episode/'TRANSITIONS.npz';trace=episode/'states.jsonl.gz'
    if sha(transitions)!=result['transitions_sha256'] or sha(trace)!=result['trace_sha256']:raise ValueError('Public replay evidence changed')
    settings=read(checked(request['render_config']))
    width,height,fps=(settings[k] for k in ('width','height','fps'))
    if any(type(v) is not int or v<=0 for v in (width,height,fps)) or width%2 or height%2:raise ValueError('Explicit positive display settings and even frame dimensions required')
    camera=mujoco.MjvCamera();view=settings['camera']
    camera.lookat[:]=view['lookat'];camera.distance=view['distance'];camera.azimuth=view['azimuth'];camera.elevation=view['elevation']
    if not np.isfinite([*view['lookat'],view['distance'],view['azimuth'],view['elevation']]).all() or view['distance']<=0:raise ValueError('Invalid public display camera')
    ref=arrays(reference);meta,source=load_clip(clip);actual=arrays(transitions)
    times=actual['time_s'];clock=actual['reference_time_s'];reference_times=ref['timestamps']-ref['timestamps'][0]
    _, prior_pj_pos, prior_pj_qadrs = resolve_staged_passive_joint_tracks(
        scene.m,
        source,
        expected_names=getattr(scene.b, 'monitored', None),
        controlled_joint_ids={int(j) for j in getattr(scene.b, 'jids', ())},
        scene_t=reference_times,
        coupling_contract=getattr(scene, 'coupling_contract', None),
        coupling_arrays=getattr(scene, 'coupling_arrays', None),
    )
    if len(times)!=result['replayed_steps']+1 or actual['qpos'].shape!=(len(times),scene.m.nq):raise ValueError('Incomplete saved replay states')
    sample_times=np.minimum(np.arange(int(np.ceil(times[-1]*fps))+1)/fps,times[-1])
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    movie=output/'reference_actual.mp4';timeline=[];native=mujoco.MjData(scene.m);prior=mujoco.MjData(scene.m)
    command=['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',str(2*width)+'x'+str(height),'-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p',str(movie)]
    with mujoco.Renderer(scene.m,height=height,width=width) as renderer,subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        try:
            for display_time in sample_times:
                step=int(np.argmin(np.abs(times-display_time)));frame=int(np.argmin(np.abs(reference_times-clock[step])))
                native.qpos[:]=actual['qpos'][step];mujoco.mj_kinematics(scene.m,native)
                for hand_index,hand in enumerate(scene.b.hands):set_free(scene.m,prior,hand['free_id'],ref['root_pose'][frame,hand_index])
                prior.qpos[scene.b.qadr]=ref['q_command'][frame]
                for obj in scene.b.objects:
                    if obj['free_id'] is not None:set_free(scene.m,prior,obj['free_id'],source['object_pose'][frame,obj['source_index']])
                if prior_pj_qadrs:
                    apply_reference_passive_joints(scene.m, prior, prior_pj_qadrs, prior_pj_pos[frame])
                mujoco.mj_kinematics(scene.m,prior)
                renderer.update_scene(prior,camera=camera);left=renderer.render().copy()
                renderer.update_scene(native,camera=camera);right=renderer.render().copy()
                encoder.stdin.write(np.concatenate((left,right),axis=1).tobytes())
                timeline.append(dict(native_step=step,actual_time_s=float(times[step]),reference_time_s=float(clock[step]),prior_frame=frame))
        finally:encoder.stdin.close()
        if encoder.wait():raise RuntimeError('Public replay video encoding failed')
    receipt=dict(schema='trajectory.public_render.v1',request=artifact(request_path),video=artifact(movie),replay=artifact(episode/'RESULT.json'),render_config=request['render_config'],panels=['procedural_authored_reference','saved_native_replay'],human_video_available=False,physics_steps_added=0,timeline=timeline,task_success=None)
    write_json(output/'RENDER_RECEIPT.json',receipt);return receipt

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bundle', type=Path)
    source.add_argument('--preparation', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--operation-library',type=Path)
    parser.add_argument('--fps',type=int,default=15)
    parser.add_argument('--cameras',type=Path,help='JSON mapping of view names to azimuth/elevation/distance/lookat')
    args = parser.parse_args()
    bundle = checked(read(args.preparation)['reference_bundle']) if args.preparation else args.bundle
    result = render_reference(bundle,args.output,args.operation_library,args.fps,
                              cameras=read(args.cameras) if args.cameras else None)
    print(json.dumps({k:result[k] for k in ('status','video','display_frames','physics_steps')}))


def render_autopsy(scene,states,indices,reference_state,output,policy,focus_body,*,controls=None,renderer=None):
    """Two views of before/onset/failure/reference; PNG only, no movie encoder."""
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw
    saved=scene.snapshot()
    saved_ctrl=scene.d.ctrl.copy();saved_mpos=scene.d.mocap_pos.copy();saved_mquat=scene.d.mocap_quat.copy()
    frames=[]
    width,height=policy['image_size_wh']
    owns_renderer=renderer is None
    if owns_renderer:
        renderer=mujoco.Renderer(scene.m,height=height,width=width)
    option=mujoco.MjvOption();option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=True
    def _descends(b,root):
        while b and b!=root:b=int(scene.m.body_parentid[b])
        return b==root
    focus_geoms=[g for g in range(scene.m.ngeom) if _descends(int(scene.m.geom_bodyid[g]),focus_body)]
    radius=max((float(scene.m.geom_rbound[g]) for g in focus_geoms),default=0.05)
    rollout_frames=[('before',states[indices[0]],indices[0]),('onset',states[indices[1]],indices[1]),('failure',states[indices[2]],indices[2]),('reference',reference_state,None)]
    try:
        for azimuth in policy['azimuths_deg']:
            views=[]
            for label,state,step_idx in rollout_frames:
                scene.restore(state)
                if step_idx is not None and controls is not None:
                    if 'ctrl' in controls and step_idx<len(controls['ctrl']):scene.d.ctrl[:]=controls['ctrl'][step_idx]
                    if 'mocap_pos' in controls and step_idx<len(controls['mocap_pos']):scene.d.mocap_pos[:]=controls['mocap_pos'][step_idx]
                    if 'mocap_quat' in controls and step_idx<len(controls['mocap_quat']):scene.d.mocap_quat[:]=controls['mocap_quat'][step_idx]
                else:
                    for hand in scene.b.hands:
                        qadr=int(scene.m.jnt_qposadr[hand['free_id']])
                        scene.d.mocap_pos[hand['mocap_id']]=scene.d.qpos[qadr:qadr+3]
                        scene.d.mocap_quat[hand['mocap_id']]=scene.d.qpos[qadr+3:qadr+7]
                    scene.d.ctrl[scene.b.aids]=scene.d.qpos[scene.b.qadr]
                mujoco.mj_forward(scene.m,scene.d)
                camera=mujoco.MjvCamera();camera.lookat[:]=scene.d.xpos[focus_body]
                camera.distance=max(policy['minimum_distance_m'],radius*policy['radius_distance_scale'])
                camera.azimuth=azimuth;camera.elevation=policy['elevation_deg']
                renderer.update_scene(scene.d,camera=camera,scene_option=option)
                panel=Image.fromarray(renderer.render().copy());ImageDraw.Draw(panel).text((8,8),label,fill=(255,255,255));views.append(panel)
            row=Image.new('RGB',(width*4,height))
            for index,panel in enumerate(views):row.paste(panel,(index*width,0))
            frames.append(row)
        canvas=Image.new('RGB',(width*4,height*len(frames)))
        for index,row in enumerate(frames):canvas.paste(row,(0,index*height))
        Path(output).parent.mkdir(parents=True,exist_ok=True);canvas.save(output)
    finally:
        if owns_renderer:
            renderer.close()
        scene.restore(saved)
        scene.d.ctrl[:]=saved_ctrl;scene.d.mocap_pos[:]=saved_mpos;scene.d.mocap_quat[:]=saved_mquat
        mujoco.mj_forward(scene.m,scene.d)
    return artifact(output)


def render_state_comparison(scene, baseline, candidate, output):
    """Compare two measured native states at the same reference stamp."""
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw

    policy=scene.b.config['repair_dynamics']['autopsy_render']
    width,height=policy['image_size_wh']
    image=Image.new('RGB',(2*width,height))
    saved=scene.snapshot()
    option=mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=True
    try:
        with mujoco.Renderer(scene.m,height=height,width=width) as renderer:
            camera=mujoco.MjvCamera()
            camera.distance=policy['minimum_distance_m']
            camera.azimuth=policy['azimuths_deg'][0];camera.elevation=policy['elevation_deg']
            scene.restore(baseline)
            entities=[obj['body_id'] for obj in scene.b.objects]
            camera.lookat[:]=np.mean(scene.d.xpos[entities],axis=0) if entities else scene.d.mocap_pos.mean(0)
            for i,(label,state) in enumerate((('Unmodified native baseline',baseline),('Native spline candidate',candidate))):
                scene.restore(state)
                mujoco.mj_forward(scene.m,scene.d)
                renderer.update_scene(scene.d,camera=camera,scene_option=option)
                panel=Image.fromarray(renderer.render().copy())
                ImageDraw.Draw(panel).text((8,8),label,fill=(255,255,255))
                image.paste(panel,(i*width,0))
            output=Path(output)
            output.parent.mkdir(parents=True,exist_ok=True)
            image.save(output)
    finally:
        scene.restore(saved)
    return artifact(output)
