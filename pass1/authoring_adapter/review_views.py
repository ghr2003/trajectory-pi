"""Source-clock kinematic review views. Native replay and the executable model stay separate."""
import math
from pathlib import Path

import numpy as np

PANEL_SIZE = (640, 400)
PANELS = ('Source RGB', 'Source Camera Overlay', 'Interaction Close-up', 'Front', 'Side', 'Oblique')
WORKING_ROLES = frozenset(('working_surface', 'working_and_load_bearing'))


def review_indices(clock, frames, hints, times):
    """Use explicit review requests, or sample the full source clock and its RGB phases."""
    if times:
        if (not isinstance(times, list) or len(times) > 8 or not all(
                type(time) in (int, float) and math.isfinite(time) and time >= 0 for time in times)):
            raise ValueError('Select one to eight finite nonnegative inspection times')
        return sorted(set(int(np.abs(clock - time).argmin()) for time in times))
    from pass1.frontend.contracts import phases_by_hand

    fractions = (.16, .33, .5, .67, .84)
    span = float(clock[-1] - clock[0])
    picks = [0, len(clock) - 1]
    phases = [phase for rows in phases_by_hand(hints).values() for phase in rows]
    for mode, fraction in (('acquire', .33), ('maintain', .5), ('release', .67)):
        candidates = [sum(row['source_frames']) / 2 for row in phases if row.get('mode') == mode]
        if candidates:
            expected = frames[0] + fraction * (frames[-1] - frames[0])
            anchor = min(candidates, key=lambda frame: abs(frame - expected))
            picks.append(int(np.abs(frames - anchor).argmin()))
    for fraction in fractions:
        if len(set(picks)) == 8:
            break
        picks.append(int(np.abs(clock - (clock[0] + fraction * span)).argmin()))
    return sorted(set(picks))


def geom_points(model, data, geoms):
    """World coordinates of native displayed mesh vertices or primitive bounds."""
    import mujoco
    from itertools import product

    corners = np.array(list(product((-1., 1.), repeat=3)))
    points = []
    for geom in geoms:
        rotation = data.geom_xmat[geom].reshape(3, 3)
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start:start + count]
        else:
            local = corners * model.geom_rbound[geom]
        points.append(local @ rotation.T + data.geom_xpos[geom])
    return np.concatenate(points) if points else np.empty((0, 3))


def interaction_focus(model, data, entities, object_geoms, primary, gaps, asset_regions):
    """Frame the reviewed working region and the closest geometric hand witness."""
    has_geometry = {name for name, geoms in object_geoms.items() if geoms}
    candidates = [(side, digit, entity, gap)
                  for side, digits in gaps.items() for digit, relations in digits.items()
                  for entity, gap in relations.items() if entity in has_geometry and gap is not None]
    if candidates:
        side, digit, entity, closest = min(
            candidates, key=lambda row: (row[2] != primary, abs(row[3]['signed_gap_m'])))
        focus = np.asarray(closest['witness_world_m'])
        evidence = dict(entity=entity, hand=side, region=digit, geometric_gap_m=closest['signed_gap_m'])
    elif has_geometry:
        entity = primary if primary in has_geometry else sorted(has_geometry)[0]
        focus = geom_points(model, data, object_geoms[entity])
        evidence = dict(entity=entity, hand=None, region=None, geometric_gap_m=None)
    else:
        return np.empty((0, 3)), dict(entity=None, basis='visible_hand_context')

    work = []
    for key, part in entities[entity].get('parts', {}).items():
        if part['role'] not in WORKING_ROLES:
            continue
        if part.get('contact_geoms'):
            points = geom_points(model, data, [model.geom(name).id for name in part['contact_geoms']])
        elif (entity, key) in asset_regions:
            body = model.body(part['body_name']).id
            points = asset_regions[entity, key] @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
        else:
            continue
        work.append(points)
    if work:
        evidence['basis'] = 'bound_working_region_and_nearest_geometric_hand_witness'
        return np.concatenate((focus, *work)), evidence

    vertices = geom_points(model, data, object_geoms[entity])
    if candidates and len(vertices) >= 3:
        center = vertices.mean(0)
        # Without bound part geometry, show the end opposite the measured grasp.
        # This framing heuristic assigns neither a working-surface label nor contact.
        _, spread, axes = np.linalg.svd(vertices - center, full_matrices=False)
        if spread[0] > 2 * spread[1]:
            axis = axes[0]
            length = (vertices - center) @ axis
            far = (length <= np.quantile(length, .15) if (focus[1] - center) @ axis >= 0
                   else length >= np.quantile(length, .85))
            evidence['basis'] = 'opposite_geometric_end_and_nearest_hand_witness'
            return np.concatenate((focus, vertices[far])), evidence
    evidence['basis'] = 'visible_object_and_nearest_geometric_hand_witness'
    return np.concatenate((focus, vertices)), evidence


def set_orthographic(renderer, points, forward, scale, panel_size=PANEL_SIZE):
    """Set a fixed aspect-aware camera without using global model extent to zoom."""
    forward = np.asarray(forward, float)
    forward /= np.linalg.norm(forward)
    upward = [0., 1., 0.] if abs(forward[2]) > .95 else [0., 0., 1.]
    right = np.cross(forward, upward)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    center = (points.min(0) + points.max(0)) / 2
    relative = points - center
    width, height = panel_size
    half = max(.02, np.max(np.abs(relative @ up)), np.max(np.abs(relative @ right)) * height / width) * scale
    reach = max(1., np.max(np.abs(relative @ forward)) + 1.)
    for camera in renderer.scene.camera:
        camera.pos[:] = center - forward * reach
        camera.forward[:] = forward
        camera.up[:] = up
        camera.orthographic = 1
        camera.frustum_near, camera.frustum_far = .001, 2 * reach + 1
        camera.frustum_center = 0.
        camera.frustum_top, camera.frustum_bottom = half, -half


def visible_mask(renderer, geom_ids=None):
    import mujoco

    renderer.enable_segmentation_rendering()
    try:
        labels = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    geometry = labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return geometry if geom_ids is None else geometry & np.isin(labels[:, :, 0], geom_ids)


def orthographic_panel(renderer, points, direction, framing, panel_size=PANEL_SIZE):
    from PIL import Image

    set_orthographic(renderer, points, direction, framing, panel_size)
    pixels = renderer.render().copy()
    pixels[~visible_mask(renderer)] = [105, 113, 119]
    return Image.fromarray(pixels)


def camera_overlay(renderer, source, pose, inner, focal, affine, focus_geoms, *,
                   panel_size=PANEL_SIZE, return_mask=False):
    from PIL import Image

    _, height = panel_size
    for camera in renderer.scene.camera:
        camera.pos[:] = pose[:3, 3]
        camera.forward[:] = pose[:3, 2]
        camera.up[:] = -pose[:3, 1]
        camera.orthographic = 0
        camera.frustum_near = .001
        camera.frustum_far = max(10., float(camera.frustum_far))
        camera.frustum_center = 0.
        camera.frustum_top = camera.frustum_near * height / (2 * focal)
        camera.frustum_bottom = -camera.frustum_top
    simulated = Image.fromarray(renderer.render().copy())
    mask = Image.fromarray(np.where(visible_mask(renderer, focus_geoms), 150, 0).astype(np.uint8))
    transform = Image.Transform.AFFINE
    filter = Image.Resampling.BILINEAR
    mask = mask.transform(inner, transform, affine, filter)
    result = Image.composite(simulated.transform(inner, transform, affine, filter), source, mask)
    return (result, mask) if return_mask else result


def render_sheets(model, data, track, indices, output, *, pose, visible, focus):
    """Render same-frame high-resolution sheets on the indexed camera/reference clock."""
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from final_video import source_projection
    from frontend.components import artifact, checked
    from pass1.geometry.video_frames import inspect

    width, height = PANEL_SIZE
    inner, focal, affine = source_projection(track['K'], track['size'], PANEL_SIZE)
    offset = tuple((a - b) // 2 for a, b in zip(PANEL_SIZE, inner))
    source = inspect(checked(track['source']), output / 'source_rgb',
                     frames=[int(track['frames'][index]) for index in indices])
    if source['source']['image_size_wh'] != list(track['size']):
        raise ValueError('Review image dimensions differ from bound source camera')
    source_by_frame = {item['frame']: item for item in source['frames']}
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    global_points = []
    for index in indices:
        pose(index)
        geoms = visible(index)
        if len(geoms):
            global_points.append(geom_points(model, data, geoms))
    if not global_points:
        raise ValueError('The selected review frames contain no visible tracked geometry')
    global_points = np.concatenate(global_points)

    # Lighting is scoped to presentation, after the identity of the compiled model is recorded.
    lighting = [model.vis.headlight.ambient.copy(), model.vis.headlight.diffuse.copy()]
    model.vis.headlight.ambient[:] = .52
    model.vis.headlight.diffuse[:] = .76
    captures = []
    title_height = 30
    font = ImageFont.load_default(size=17)
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for index in indices:
                pose(index)
                fid, pts = int(track['frames'][index]), float(track['pts'][index])
                raw = source_by_frame[fid]
                if not math.isclose(raw['pts_s'], pts, rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f'Review source timestamp differs for frame {fid}')
                with Image.open(checked(raw)) as image:
                    original = image.convert('RGB').resize(inner, Image.Resampling.LANCZOS)
                renderer.update_scene(data, scene_option=opt)
                overlay = camera_overlay(renderer, original, track['poses'][index], inner, focal,
                                         affine, visible(index))
                focus_points, detail = focus(index)
                if not len(focus_points):
                    focus_points = geom_points(model, data, visible(index))
                if not len(focus_points):
                    focus_points = global_points
                close = orthographic_panel(renderer, focus_points, (-.56, .64, -.51), 1.36)
                globals_ = [orthographic_panel(renderer, global_points, direction, 1.16)
                            for direction in ((0., 1., -.15), (-1., 0., -.15), (-.6, .65, -.44))]

                sheet = Image.new('RGB', (3 * width, 2 * (height + title_height)), (19, 24, 29))
                draw = ImageDraw.Draw(sheet)
                for slot, (label, image) in enumerate(zip(PANELS, (original, overlay, close, *globals_))):
                    x, y = slot % 3 * width, slot // 3 * (height + title_height)
                    if slot == 0:
                        label += f'   f{fid}  |  {track["times"][index]:.3f}s'
                    if slot == 2 and detail['entity'] is not None:
                        label += f'   {detail["entity"]}'
                        if detail['hand'] is not None:
                            label += f'  |  {detail["hand"]} {detail["region"]}'
                    draw.text((x + 9, y + 6), label, fill='white', font=font)
                    dx, dy = offset if slot in (0, 1) else (0, 0)
                    sheet.paste(image, (x + dx, y + title_height + dy))
                image_path = output / f'frame_{fid:06}.jpg'
                sheet.save(image_path, quality=91, subsampling=0)
                captures.append(dict(artifact(image_path), time_s=float(track['times'][index]),
                                     source_pts_s=pts, frame=fid, interaction_closeup=detail))
    finally:
        model.vis.headlight.ambient[:] = lighting[0]
        model.vis.headlight.diffuse[:] = lighting[1]
    return captures
