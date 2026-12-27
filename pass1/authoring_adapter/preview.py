"""Preview a compiled authoring request with the existing single/paired renderers."""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    import core  # noqa: F401
    import pass1  # noqa: F401

from frontend.components import checked,read,artifact


CONTACT_PHASE_TRIM = .15
GAP_SEMANTICS = ('minimum native signed convex collision distance from the primary pad or palm to '
                 'the object collision geometry; negative means penetration; null is unmeasured')


def asset_probe(asset):
    """Describe authored asset geometry and observed mesh appearance in local axes."""
    import numpy as np
    from PIL import Image
    from pass1.geometry.appearance import load_obj, texture_uv_options

    path = checked(asset)
    dependencies = {item['path']: item for item in asset.get('appearance', [])}

    def bind_resource(source):
        source = str(Path(source).resolve())
        if source not in dependencies:
            raise ValueError('Unbound appearance resource in compiled geometry evidence')
        return checked(dependencies[source])

    mesh = load_obj(path, bind_resource=bind_resource)
    vertices = mesh['vertices']
    shape_vertices = np.unique(vertices, axis=0)
    center = shape_vertices.mean(0)
    _,_,axes=np.linalg.svd(shape_vertices-center,full_matrices=False)
    axes*=np.sign(axes[np.arange(len(axes)),abs(axes).argmax(1)])[:,None]
    samples=[];position=[];sources=set();textures={}
    for index,color in enumerate(mesh['colors']):
        if color is not None:
            c=np.asarray(color,float)
            if np.isfinite(c).all() and ((0<=c)&(c<=255)).all():
                samples.append(c/(255 if c.max()>1 else 1));position.append(vertices[index]);sources.add('vertex_rgb')
    if not samples:
        allowed=set(dependencies)
        for face in mesh['faces']:
            material=mesh['materials'].get(face['material'])
            if material is None:continue
            ids=[row[0] for row in face['corners']]
            uvs=[row[1] for row in face['corners']]
            path=material.get('texture')
            if path and path in allowed and all(value is not None for value in uvs):
                if path not in textures:
                    with Image.open(bind_resource(path)) as image:textures[path]=np.asarray(image.convert('RGB'))
                colors=textures[path];h,w=colors.shape[:2]
                scale,offset=texture_uv_options(material.get('texture_options',[]))
                uv=(np.asarray(mesh['uv'])[uvs,:2].mean(0)*scale+offset)%1
                col,row=min(w-1,int(uv[0]*w)),min(h-1,int((1-uv[1])*h))
                c=colors[row,col]/255.;kind='texture_rgb'
            elif not path:
                c=np.asarray(material['rgba'][:3],float);kind='material_diffuse_rgb'
            else:continue
            if np.isfinite(c).all():
                samples.append(c);position.append(vertices[ids].mean(0));sources.add(kind)
    lows,highs=vertices.min(0),vertices.max(0)
    coords=(shape_vertices-center)@axes.T
    sample_positions=np.asarray(position).reshape(-1,3)
    colors=np.asarray(samples).reshape(-1,3)
    halves={}
    for dim,axis in enumerate('xyz'):
        cut=(lows[dim]+highs[dim])/2
        values=sample_positions[:,dim]
        halves[axis]={}
        for name,mask in [('negative',values<cut),('positive',values>=cut)]:
            halves[axis][name]=dict(samples=int(mask.sum()),mean_rgb=colors[mask].mean(0).tolist() if mask.any() else None)
    return dict(asset=artifact(checked(asset)),local_bounds_m=[lows.tolist(),highs.tolist()],
                local_xyz_extents_m=(highs-lows).tolist(),principal_axes_local=axes.tolist(),
                principal_extents_m=np.ptp(coords,axis=0).tolist(),surface_color_sources=sorted(sources),
                local_half_color=halves,principal_sections=principal_sections(coords,(sample_positions-center)@axes.T,colors),
                color_claim='authored mesh appearance, not measured material properties')



def principal_sections(coords, sample_coords, colors):
    import numpy as np

    edges = np.linspace(coords[:, 0].min(), coords[:, 0].max(), 4)
    sections = {}
    for index, label in enumerate(('negative_end', 'middle', 'positive_end')):
        lower, upper = edges[index:index+2]
        def in_section(values):
            return ((values >= lower) & (values <= upper if index == 2 else values < upper))

        vertices = coords[in_section(coords[:, 0])]
        section_colors = in_section(sample_coords[:, 0])
        transverse = {}
        for axis in (1, 2):
            halves = {}
            for sign, name in ((-1., 'negative'), (1., 'positive')):
                # Distances are measured against the same global PCA-center plane in every section.
                distance = sign * vertices[:, axis]
                protrusion = distance[distance > 0 if sign < 0 else distance >= 0]
                sample_side = sign * sample_coords[:, axis]
                mask = section_colors & (sample_side > 0 if sign < 0 else sample_side >= 0)
                rgb = colors[mask]
                halves[name] = dict(vertices=len(protrusion),
                    maximum_protrusion_m=float(protrusion.max()) if len(protrusion) else None,
                    p90_protrusion_m=float(np.quantile(protrusion, .9)) if len(protrusion) else None,
                    color_samples=len(rgb),
                    mean_rgb=rgb.mean(0).tolist() if len(rgb) else None,
                    rgb_p10_p50_p90=np.quantile(rgb, [.1, .5, .9], axis=0).tolist() if len(rgb) else None)
            transverse[str(axis)] = dict(thickness_m=float(np.ptp(vertices[:, axis])) if len(vertices) else None, **halves)
        sections[label] = dict(principal_axis_0_range_m=[float(lower), float(upper)], transverse_axes=transverse)
    return dict(longitudinal_axis=0, transverse_half_plane='global principal-frame centroid',
                sections=sections)

def gap_probe(model, data, hands, objects, *, relations=None):
    """Measure selected native primary-pad gaps without advancing the state."""
    import mujoco
    import numpy as np

    if relations is None:
        answer = {side: {digit: {} for digit in digits} for side, digits in hands.items()}
        relations = ((side, digit, entity) for side, digits in hands.items() for digit in digits for entity in objects)
    else:
        answer = {}
    for side, digit, entity in relations:
        best = None
        for a in hands.get(side, {}).get(digit, ()):
            for b in objects.get(entity, ()):
                # A plane has zero enclosing radius, but this bound still
                # includes the other shape and its distance from the plane.
                bound = float(np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b]) +
                              model.geom_rbound[a] + model.geom_rbound[b]) + 1.
                witness = np.zeros(6)
                distance = float(mujoco.mj_geomDistance(model, data, a, b, bound, witness))
                if (np.isfinite(distance) and distance < bound and np.isfinite(witness).all()
                        and (best is None or distance < best['signed_gap_m'])):
                    points = witness.reshape(2, 3)
                    best = dict(signed_gap_m=distance, hand_geom=model.geom(a).name,
                                object_geom=model.geom(b).name, witness_world_m=points.tolist(),
                                witness_delta_world_m=(points[1] - points[0]).tolist())
        answer.setdefault(side, {}).setdefault(digit, {})[entity] = best
    return answer


def add_gap_components(gaps, wrists, object_poses, optical_center):
    """Resolve the observed hand-to-object witness in common edit coordinates."""
    import numpy as np

    for side, digits in gaps.items():
        ray = np.asarray(wrists[side])[:3, 3] - optical_center
        ray_length = np.linalg.norm(ray)
        for entities in digits.values():
            for name, witness in entities.items():
                if witness is None:
                    continue
                delta = np.asarray(witness['witness_delta_world_m'])
                wrist_rotation = np.asarray(wrists[side])[:3, :3]
                object_rotation = np.asarray(object_poses[name])[:3, :3]
                witness['witness_delta_object_local_m'] = (object_rotation.T @ delta).tolist()
                witness['witness_delta_hand_local_m'] = (wrist_rotation.T @ delta).tolist()
                if ray_length > 0.:
                    direction = ray / ray_length
                    depth = float(delta @ direction)
                    witness['witness_delta_camera_ray_m'] = depth
                    witness['witness_delta_camera_lateral_world_m'] = (delta - depth * direction).tolist()
                else:
                    witness['witness_delta_camera_ray_m'] = None
                    witness['witness_delta_camera_lateral_world_m'] = None


def phase_gap_probe(model, data, hands, objects, frames, pose, intervals, required_intervals, rendered_gaps):
    """Summarize each declared core on the full source clock, not the review samples."""
    import numpy as np

    frames = np.asarray(frames)
    groups = {}
    for required, rows in ((False, intervals), (True, required_intervals)):
        for row in rows:
            digit = row['digit']
            if digit is None:
                continue
            key = (row['hand'], row['entity'], *row['source_frames'])
            digits = groups.setdefault(key, {})
            digits[digit] = digits.get(digit, False) or required

    samples_by_phase = {}
    requests_by_frame = {}
    for (side, entity, first, last), digits in sorted(groups.items()):
        selected = np.flatnonzero((frames >= first) & (frames <= last))
        trim = int(len(selected) * CONTACT_PHASE_TRIM)
        core = selected[trim:len(selected) - trim]
        samples_by_phase[(side, entity, first, last)] = core
        for index in core:
            if index not in rendered_gaps:
                requests_by_frame.setdefault(index, set()).update((side, digit, entity) for digit in digits)

    measured_by_frame = dict(rendered_gaps)
    for index, relations in sorted(requests_by_frame.items()):
        pose(index)
        measured_by_frame[index] = gap_probe(model, data, hands, objects, relations=sorted(relations))

    phases = []
    for key, indices in samples_by_phase.items():
        side, entity, first, last = key
        by_digit = {}
        for digit, required in sorted(groups[key].items()):
            observed, unavailable = [], []
            for index in indices:
                row = measured_by_frame[index].get(side, {}).get(digit, {}).get(entity)
                if row is None:
                    unavailable.append(int(frames[index]))
                else:
                    observed.append(row['signed_gap_m'])
            summary = None
            if observed:
                summary = dict(zip(('min', 'median', 'p80', 'max'),
                                   np.percentile(observed, [0, 50, 80, 100]).tolist()))
            by_digit[digit] = dict(required=required, signed_gap_m=summary, measured_frames=len(observed),
                                   unavailable_source_frames=unavailable)
        phases.append(dict(hand=side, entity=entity, source_frames=[first, last],
                           core_source_frames=frames[indices].tolist(), digits=by_digit))
    return phases


def declared_interaction_gaps(model, data, document, mapping, track, pose, regions, colliders, review_gaps):
    from authoring_adapter.interaction_intervals import interaction_intervals

    frames = track['frames']
    declared = interaction_intervals(document, frames, mapping)
    required = interaction_intervals(document, frames, mapping, required_only=True)
    return phase_gap_probe(model, data, regions, colliders, frames, pose, declared, required, review_gaps)



def scene_geometry(model, mapping, object_names, hand_names, embodiment):
    """Resolve visible and collision regions from the same native scene."""
    import mujoco
    from scene_adapter.adapter import _body_descends
    from scene_adapter.embodiment import RobotEmbodimentSpec

    def geoms(name):
        root = model.body(name).id
        return [g for g in range(model.ngeom)
                if _body_descends(model, int(model.geom_bodyid[g]), root)]

    def visible(ids):
        return [g for g in ids if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                and model.geom_group[g] != 3 and model.geom_rgba[g, 3] > 0 and model.geom_rbound[g] > 0]

    objects = {name: geoms(mapping[name]['body_name']) for name in object_names}
    object_visual = {name: visible(ids) for name, ids in objects.items()}
    object_colliders = {name: [g for g in ids if model.geom_contype[g] or model.geom_conaffinity[g]]
                        for name, ids in objects.items()}
    hands = [g for body in hand_names.values() for g in visible(geoms(body))]
    regions = {side: {} for side in hand_names}
    surfaces = RobotEmbodimentSpec.from_dict(embodiment).resolve_surfaces(model)
    for (side, region), surface in surfaces.items():
        regions[side][region] = surface['primary_geom_ids']
    return hands, object_visual, object_colliders, regions


def add_static_colliders(model, mapping, colliders):
    from scene_adapter.adapter import _body_descends

    for name, row in mapping.items():
        if row['kind'] != 'static':
            continue
        root = model.body(row['body_name']).id
        colliders[name] = [g for g in range(model.ngeom)
            if (model.geom_contype[g] or model.geom_conaffinity[g])
            and _body_descends(model, int(model.geom_bodyid[g]), root)]


def declared_work_regions(mapping, assets):
    """Resolve rigid part markers only from the mesh bytes used in compilation."""
    from authoring_adapter.review_views import WORKING_ROLES
    from scene_adapter.parts import measure_surface
    import numpy as np

    regions = {}
    for entity, entry in mapping.items():
        asset = assets.get(entry.get('asset_id'))
        if asset is None or asset['sha256'] != entry.get('visual_mesh_sha256'):
            continue
        for key, part in entry.get('parts', {}).items():
            if part['role'] in WORKING_ROLES and not part.get('contact_geoms') and part.get('geometry'):
                points = measure_surface(checked(asset), part)['points_world_m']
                regions[entity, key] = np.asarray(points)
    return regions


def render_compiled(model, data, document, products, mapping, records, model_path, output, times):
    """Render the assembled RGB fit directly from native kinematics for review."""
    import mujoco
    import numpy as np
    from authoring_adapter.review_views import PANELS, PANEL_SIZE, interaction_focus, render_sheets, review_indices
    from library.model import set_free, body_pose
    from scene_adapter.adapter import dump

    output = Path(output)
    clock = np.asarray(products['time_s'])
    frames = np.asarray(products['frames'])
    hints = read(checked(document['hints']))
    indices = review_indices(clock, frames, hints, times)
    front = read(checked(document['frontend_manifest']))
    intrinsics_record = front['artifacts']['intrinsics']
    intrinsics = read(checked(intrinsics_record))
    if np.any(intrinsics.get('distortion_coefficients', [])):
        raise ValueError('Review overlay requires rectified source RGB or a distortion-aware camera')
    size = list(document['source']['image_size_wh'])
    if size != [intrinsics['image_width'], intrinsics['image_height']]:
        raise ValueError('Compiled review intrinsics differ from the source image dimensions')
    track = dict(frames=frames, times=clock,
                 pts=np.asarray(products['source_time_s']) + products['source_pts_origin'],
                 poses=products['fit']['T_world_camera'],
                 K=np.asarray(products.get('authoring_camera_intrinsics', intrinsics['camera_matrix']['matrix_3x3'])),
                 size=size, source=document['source']['video'], intrinsics_input=intrinsics_record)
    object_ids = list(map(str, products['fit']['object_ids']))
    objects = {name: model.body(mapping[name]['body_name']).id for name in document['entities']}
    dynamics = [name for name in objects if document['entities'][name]['kind'] == 'free']
    hand_names = {side: row['root_body'] for side, row in records.items()}
    hand_vis, object_vis, object_colliders, regions = scene_geometry(
        model, mapping, dynamics, hand_names, document['robot_embodiment'])
    add_static_colliders(model, mapping, object_colliders)
    assets = {row['id']: row for row in products['assets']['objects']}
    appearances = {name: asset_probe(assets[entry['asset_id']]) for name, entry in document['entities'].items()
                   if entry['asset_id'] in assets}
    work_points = declared_work_regions(mapping, assets)
    primary = hints.get('interaction', {}).get('primary_object')
    measurements = []
    review_gaps = {}

    def pose(index):
        mujoco.mj_resetData(model, data)
        for side, record in records.items():
            hand = products['hands'][side]
            set_free(model, data, model.joint(record['free_joint']).id, hand['wrist'][index], native=True)
            for joint, value in zip(record['joint_names'], hand['q'][index]):
                data.qpos[model.joint(joint).qposadr[0]] = value
        for name, body in objects.items():
            jid = int(model.body_jntadr[body])
            if model.body_jntnum[body] and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                asset = document['entities'][name]['asset_id']
                set_free(model, data, jid, products['fit']['T_world_object'][object_ids.index(asset), index], native=True)
        mujoco.mj_forward(model, data)

    def visible(_index):
        return [*hand_vis, *(g for ids in object_vis.values() for g in ids)]

    def focus(index):
        gaps = gap_probe(model, data, regions, object_colliders)
        review_gaps[index] = gaps
        wrists = {side: products['hands'][side]['wrist'][index] for side in records}
        object_poses = {name: body_pose(data, model.body(mapping[name]['body_name']).id) for name in object_colliders}
        add_gap_components(gaps, wrists, object_poses, track['poses'][index,:3,3])
        points, detail = interaction_focus(model, data, mapping, object_vis, primary, gaps, work_points)
        measurements.append(dict(frame=int(frames[index]), reference_time_s=float(clock[index]),
            source_pts_s=float(track['pts'][index]), interaction_closeup=detail,
            wrist_T_world={side: pose.tolist() for side, pose in wrists.items()},
            object_T_world={name: pose.tolist() for name, pose in object_poses.items()},
            digit_object_gap=gaps))
        return points, detail

    images = render_sheets(model, data, track, indices, output, pose=pose, visible=visible, focus=focus)
    phases = declared_interaction_gaps(model, data, document, mapping, track, pose, regions, object_colliders, review_gaps)
    probe = output / 'GEOMETRY_PROBE.json'
    dump(probe, dict(schema='video_only.geometry_probe.v1', stage='compiled', uses_egodex_labels=False, physics_steps=0,
                    source_video=document['source']['video'], frontend=document['frontend_manifest'],
                    model=artifact(model_path), rows=measurements, object_assets=appearances,
                    interaction_phases=phases, phase_trim_fraction=CONTACT_PHASE_TRIM, gap_semantics=GAP_SEMANTICS))
    receipt=dict(schema='video_only.compiled_inspection.v1',status='preview_ready',
                 source_video=document['source']['video'],frontend=document['frontend_manifest'],
                 compiled_model=artifact(model_path),images=images,physics_steps=0,
                 eligible_for_formal_training=False,uses_egodex_labels=False,geometry_probe=artifact(probe),
                 panels=list(PANELS), panel_size_wh=list(PANEL_SIZE),
                 source_camera=dict(K=track['K'].tolist(), intrinsics_input=intrinsics_record,
                                    pose_input=document['joint_result'], fitted_not_ground_truth=True))
    if 'authoring_plan' in document:
        receipt['draft'] = document['authoring_plan']
    dump(output/'PREVIEW_RECEIPT.json',receipt)
    return receipt


def render_refined_sheets(bundle_path, output, preview_receipt, times):
    """Review the same frozen refined controls and cameras as the four-view movie."""
    import mujoco
    import numpy as np
    from authoring_adapter.review_views import PANELS, PANEL_SIZE, interaction_focus, render_sheets, review_indices
    from bimanual_preview import checked_sources
    from final_video import camera_track
    from library.bimanual import load_formal_reset
    from library.common import arrays, load_clip, write_json
    from library.model import Binding, body_pose, set_free

    bundle = read(bundle_path)
    artifacts = bundle['artifacts']
    config_path = checked(artifacts['config'])
    config = read(config_path)
    reference = arrays(checked(artifacts['reference']))
    meta, source = load_clip(checked(artifacts['clip']).parent)
    checked_sources(bundle, config, meta, source)
    track = camera_track(bundle, bundle['sources']['video'])
    track['times'] = track['times'] - track['times'][0]
    hints = read(checked(bundle['sources']['hints']))
    indices = review_indices(track['times'], track['frames'], hints, times)
    binding = Binding(config['model'], config_path.parent, meta)
    if binding.identity != bundle['model_identity'] or binding.identity != str(reference['binding_identity']):
        raise ValueError('Refined review model and frozen control identities differ')
    model, data = binding.model, binding.data
    load_formal_reset(binding, config['formal_reset'], config_path.parent)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    reset = np.empty(mujoco.mj_stateSize(model, state_spec))
    mujoco.mj_getState(model, data, reset, state_spec)
    hand_names = {h['side']: h['root_body'] for h in binding.hands}
    mapping = bundle['entities']
    native_contract = read(checked(artifacts['whole_hand_contract']))
    hand_vis, object_vis, object_colliders, regions = scene_geometry(
        model, mapping, meta['objects'], hand_names, native_contract['robot_embodiment'])
    add_static_colliders(model, mapping, object_colliders)
    alpha = model.geom_rgba[:, 3].copy()
    valid = source['object_valid']
    observed_ids = {obj['id']: obj['source_index'] for obj in binding.objects}
    assets = {row['id']: row for row in read(checked(bundle['sources']['assets']))['objects']}
    work_points = declared_work_regions(mapping, assets)
    primary = hints.get('interaction', {}).get('primary_object')
    measurements = []
    review_gaps = {}

    def pose(index):
        mujoco.mj_setState(model, data, reset, state_spec)
        for hi, hand in enumerate(binding.hands):
            set_free(model, data, hand['free_id'], reference['root_pose'][index, hi])
        data.qpos[binding.qadr] = reference['q_command'][index]
        for obj in binding.objects:
            number = obj['source_index']
            visible = valid[index, number]
            geoms = object_vis[obj['id']]
            model.geom_rgba[geoms, 3] = alpha[geoms] if visible else 0
            # Geometry follows the frozen pose even when RGB did not observe
            # that frame. Occlusion affects only visualization and provenance.
            if obj['free_id'] is not None:
                set_free(model, data, obj['free_id'], source['object_pose'][index, number])
        mujoco.mj_forward(model, data)
        if data.time != 0:
            raise RuntimeError('Refined review advanced physics')

    def visible(index):
        return [*hand_vis, *(g for name, ids in object_vis.items() if valid[index, observed_ids[name]] for g in ids)]

    def focus(index):
        visible_objects = {name: ids for name, ids in object_vis.items() if valid[index, observed_ids[name]]}
        gaps = gap_probe(model, data, regions, object_colliders)
        review_gaps[index] = gaps
        wrists = {hand['side']: reference['root_pose'][index, hi] for hi, hand in enumerate(binding.hands)}
        object_poses = {name: body_pose(data, model.body(mapping[name]['body_name']).id) for name in object_colliders}
        add_gap_components(gaps, wrists, object_poses, track['poses'][index,:3,3])
        points, detail = interaction_focus(model, data, mapping, visible_objects, primary, gaps, work_points)
        measurements.append(dict(frame=int(track['frames'][index]), reference_time_s=float(track['times'][index]),
            source_pts_s=float(track['pts'][index]), interaction_closeup=detail,
            wrist_T_world={side: pose.tolist() for side, pose in wrists.items()},
            object_T_world={name: pose.tolist() for name, pose in object_poses.items()},
            object_rgb_observed={name: bool(valid[index, i]) for name, i in observed_ids.items()},
            digit_object_gap=gaps))
        return points, detail

    sources = bundle['sources']
    contact_document = dict(hands=meta['hands'], hints=sources['hints'])
    if 'authoring_plan' in sources:
        contact_document['authoring_plan'] = sources['authoring_plan']
    try:
        images = render_sheets(model, data, track, indices, output, pose=pose, visible=visible, focus=focus)
        phases = declared_interaction_gaps(model, data, contact_document, mapping, track, pose, regions,
                                           object_colliders, review_gaps)
    finally:
        model.geom_rgba[:, 3] = alpha
    probe = output/'REFINED_GEOMETRY_PROBE.json'
    preview_evidence = artifact(preview_receipt)
    bundle_evidence = artifact(bundle_path)
    write_json(probe, dict(schema='video_only.geometry_probe.v1', stage='refined',
        source_video=track['source'], frontend=sources['frontend_manifest'], preview=preview_evidence, bundle=bundle_evidence,
        model=dict(compiled_model_sha256=binding.model_hash, binding_identity=binding.identity),
        reference=artifacts['reference'], rows=measurements, interaction_phases=phases,
        phase_trim_fraction=CONTACT_PHASE_TRIM, gap_semantics=GAP_SEMANTICS, physics_steps=0, uses_egodex_labels=False))
    write_json(output/'REVIEW_SHEETS.json', dict(schema='video_only.review_sheets.v1',
        stage='refined', images=images, preview=preview_evidence, bundle=bundle_evidence,
        source_video=track['source'], camera=artifacts['camera'], geometry_probe=artifact(probe),
        panels=list(PANELS), panel_size_wh=list(PANEL_SIZE), physics_steps=0, uses_egodex_labels=False))


def preview(request_path, output, *, detailed_review=False, times=None):
    from bimanual import installed_library
    from bimanual_preview import render_reference
    request = read(request_path)
    bundle = checked(request['bundle'])
    output = Path(output).resolve()
    receipt = render_reference(bundle, output, installed_library(None))
    if detailed_review:
        render_refined_sheets(bundle, output, output/'PREVIEW_RECEIPT.json', times)
    return receipt


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--times', nargs='+', type=float)
    parser.add_argument('--detailed-review', action='store_true')
    args = parser.parse_args()
    if args.times and not args.detailed_review:
        parser.error('Timed review requires --detailed-review')
    print(json.dumps(preview(args.request, args.out, detailed_review=args.detailed_review, times=args.times)))
