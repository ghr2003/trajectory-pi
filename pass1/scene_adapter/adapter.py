"""Convert hash-bound fresh RGB products without importing a simulator."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import errno
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET

import numpy as np


WORK_SURFACE_MIN_WIDTH_M = 1.5
WORK_SURFACE_MARGIN_M = .35
WORK_SURFACE_HALF_THICKNESS_M = .25
WORK_SURFACE_PLANE_SPACING_M = .05
WORK_SURFACE_RGBA = (.84, .88, .79, 1.)
STAGE3_WRIST_EDIT_CAP_M = .060
HAND_SUPPORT_OK_PENETRATION_M = .045
HAND_SUPPORT_OUTSIDE_PLANE_PENETRATION_M = .005


class ConversionError(ValueError):
    pass


class ReferenceGateError(ConversionError):
    pass


class ConversionQualityError(ConversionError):
    def __init__(self, quality_check):
        self.quality_check = quality_check
        super().__init__('CONVERSION_QUALITY_FAILED: declared initially table-supported mesh lies entirely below support')


def require(condition, message):
    if not condition:
        raise ConversionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def npz(path, fields=None):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in (arrays.files if fields is None else fields)}


def pose_array(value, name):
    a = np.asarray(value, dtype=float)
    require(a.shape[-2:] == (4, 4) and np.isfinite(a).all(), name + ': finite SE3 required')
    require(np.allclose(a[..., 3, :], [0, 0, 0, 1], atol=1e-8, rtol=0), name + ': homogeneous row')
    r = a[..., :3, :3]
    require(np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-6, rtol=0)
            and np.allclose(np.linalg.det(r), 1., atol=1e-6, rtol=0), name + ': SO3 required')
    return a


class Inputs:
    def __init__(self, document, base):
        self.document = document
        self.base = Path(base).resolve()
        self.run_root = self.resolve(document['run_root'])
        self.authoring_root = None
        self.fingerprints = {}
        self._lock = threading.Lock()

    def resolve(self, path):
        p = Path(path)
        return (p if p.is_absolute() else self.base / p).resolve()

    def artifact(self, value, generated=True):
        p = self.resolve(value['path'])
        require(p.suffix.lower() not in ('.hdf5', '.hdf', '.h5'), 'HDF input forbidden: ' + str(p))
        if generated:
            require(p.is_relative_to(self.run_root) or
                    (self.authoring_root is not None and p.is_relative_to(self.authoring_root)) or
                    (self.document.get('reused_observations_root') is not None and
                     p.is_relative_to(self.resolve(self.document['reused_observations_root']))),
                    'Derived input outside fresh run: ' + str(p))
        require(p.is_file() and sha(p) == value['sha256'], 'Artifact hash mismatch: ' + str(p))
        with self._lock:
            self.fingerprints[str(p)] = value['sha256']
        return p

    def child(self, parent, name, digest):
        return self.artifact({'path': str(Path(parent).parent / name), 'sha256': digest})


def load_products(inputs):
    m = inputs.document
    require(m['schema'] == 'video_only.scene_adapter_input.v1', 'Adapter manifest schema')
    sides = m['hands']
    require(1 <= len(sides) <= 2 and len(set(sides)) == len(sides)
            and set(sides) <= {'left', 'right'}, 'One or two ordered participating hands required')
    video = inputs.artifact(m['source']['video'], generated=False)
    timeline = npz(inputs.artifact(m['source']['timeline']))
    prepared_path = inputs.artifact(m['prepared']); prepared = read_json(prepared_path)
    result_path = inputs.artifact(m['joint_result']); result = read_json(result_path)
    binding_path = inputs.artifact(m['retarget_binding']); binding = read_json(binding_path)
    assets_path = inputs.artifact(m['assets']); assets = read_json(assets_path)
    require(prepared['uses_egodex_labels'] is False and result['uses_egodex_labels'] is False,
            'Explicit RGB-only producer declarations required')
    require(prepared['source']['video_sha256'] == assets['source_video_sha256'] ==
            binding['source_video_sha256'] == sha(video), 'Cross-video producer binding')
    require(result['prepared_manifest_sha256'] == sha(prepared_path) and
            assets['joint_result_sha256'] == binding['joint_result_sha256'] == sha(result_path),
            'Fit/assets/retarget binding')
    for asset in assets['objects']:
        inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']})
        for attachment in asset.get('appearance', []):
            inputs.artifact(attachment)
        for part in asset.get('parts', []):
            if isinstance(part, dict) and isinstance(part.get('mesh'), dict):
                inputs.artifact(part['mesh'])
    for path, digest in prepared['fingerprints'].items():
        inputs.artifact({'path': path, 'sha256': digest}, generated=inputs.resolve(path) != video)
    raw_path = inputs.child(prepared_path, 'INPUT.npz', prepared['arrays_sha256'])
    with np.load(raw_path, allow_pickle=False) as archive:
        raw = {key: archive[key] for key in ('frame_id', 'gravity_world')}
        if 'plane' in archive.files:
            raw['plane'] = archive['plane']
        for opt_key in ('K', 'support_plane_polygon_xy', 'support_plane_basis'):
            if opt_key in archive.files:
                raw[opt_key] = archive[opt_key]
    joint_scene_path = inputs.child(result_path, 'JOINT_SCENE.npz', result['arrays_sha256'])
    fit = npz(joint_scene_path, (
        'T_world_camera', 'T_world_object', 'camera_scale', 'common_gauge', 'hand_sides',
        'hands_joints_world', 'hands_valid', 'object_confidence', 'object_ids',
        'object_observed_mask', 'pts_s', 'raw_q_accepted_mask', 'source_frame_id'))
    passive_joint_names = []
    passive_joint_positions = None
    with np.load(joint_scene_path, allow_pickle=False) as fit_archive:
        has_pnames = 'passive_joint_names' in fit_archive.files
        has_ppos = 'passive_joint_positions' in fit_archive.files
        require(has_pnames == has_ppos, 'JOINT_SCENE.npz must provide passive_joint_names and passive_joint_positions together')
        if has_pnames:
            passive_joint_names = [str(x) for x in fit_archive['passive_joint_names'].tolist()]
            passive_joint_positions = np.asarray(fit_archive['passive_joint_positions'], dtype=np.float64)
            require(
                len(passive_joint_names) == len(set(passive_joint_names))
                and all(bool(n.strip()) for n in passive_joint_names),
                'JOINT_SCENE.npz passive_joint_names must be unique non-empty strings',
            )
            require(
                passive_joint_positions.shape == (len(fit['source_frame_id']), len(passive_joint_names))
                and np.isfinite(passive_joint_positions).all(),
                'JOINT_SCENE.npz passive_joint_positions shape or finiteness invalid',
            )
    require(binding['hand_sides'] == sides and list(map(str, fit['hand_sides'])) == sides,
            'Fit and retarget hand order differs from the scene')
    frames = fit['source_frame_id']; times = np.asarray(fit['pts_s'], float)
    require(np.array_equal(frames, raw['frame_id']) and len(frames) >= 3 and
            np.issubdtype(frames.dtype, np.integer) and np.all(np.diff(frames) > 0),
            'At least three increasing source frames required')
    total = m['source']['frame_count']
    require(type(total) is int and total > 1 and np.array_equal(timeline['source_frame_id'], np.arange(total))
            and frames[0] == 0 and frames[-1] == total-1, 'Complete source timeline and endpoints required')
    require(np.array_equal(times, timeline['pts_s'][frames]) and np.isfinite(times).all()
            and np.all(np.diff(times) > 0), 'Source PTS changed or invalid')
    require(not np.any(fit['raw_q_accepted_mask']), 'RGB estimates are not true joint labels')
    camera = pose_array(fit['T_world_camera'], 'fit camera')
    hands = {}
    for hi, side in enumerate(sides):
        item = binding['hands'][side]; filename = item['reference']
        ret = npz(inputs.child(binding_path, filename, binding['files'][filename]))
        require(np.array_equal(ret['source_frame_id'], frames) and np.array_equal(ret['pts_s'], times),
                side + ': hand clock differs')
        require(not np.any(ret['raw_q_accepted_mask']), 'Retarget cannot promote raw joint labels')
        names = list(map(str, ret['joint_names'])); q = np.asarray(ret['q'], float)
        q_video = np.asarray(ret['q_video'])
        require(q.shape == (len(frames), len(names)) and np.isfinite(q).all(), 'Dense finite retarget required')
        require(q_video.shape == q.shape and q_video.dtype.kind == 'f' and np.isfinite(q_video).all(),
                'Dense finite video joint observations required')
        root_camera = pose_array(ret['root_camera'], side + ' root camera')
        anatomical = camera @ root_camera
        require(np.allclose(anatomical, ret['root_world'], atol=1e-8, rtol=0), 'Retarget camera binding differs')
        spec = m['robots_by_hand'][side]
        indices = np.asarray(spec['canonical_keypoint_indices'], int)
        require(indices.shape == (21,) and len(set(indices)) == 21, 'Canonical keypoint indices required')
        points = np.asarray(fit['hands_joints_world'][hi][:, indices], float)
        require(points.shape == (len(frames),21,3) and np.isfinite(points).all(), 'Dense finite hand keypoints required')
        fixed = pose_array(spec['T_retarget_robot'], 'robot root mapping')
        hands[side] = dict(joint_names=names, q=q, q_video=q_video,
            confidence=np.asarray(ret['confidence'],float),root_camera=root_camera,
            anatomical_wrist_world=anatomical, wrist=anatomical @ fixed,
            keypoints_camera=(points-camera[:,None,:3,3]) @ camera[:,:3,:3],
            keypoints_world=points, valid=fit['hands_valid'][hi] & ret['solved'])
        if 'native_limit_model' in item:
            require(item['native_limit_model'] == spec['model'], 'Retarget limits came from another fixed robot')
            hands[side]['retarget_joint_limits'] = np.asarray(ret['joint_limits'], float)
    gauge=pose_array(fit['common_gauge'],'common gauge')
    gravity=gauge[:3,:3] @ np.asarray(raw['gravity_world'],float)
    require(np.allclose(gravity,[0,0,-1],atol=1e-6,rtol=0),'Fitted gravity must point down in world coordinates')
    try:
        from pass1._internal.world_up_frame import verify_bound_camera_world_up
    except ImportError:
        from _internal.world_up_frame import verify_bound_camera_world_up
    try:
        verify_bound_camera_world_up(camera, context_label='scene_adapter.load_products')
    except ValueError as exc:
        raise ConversionError(str(exc)) from exc
    plane_world=None
    support_polygon_world_xy=None
    if 'plane' in raw:
        plane=np.asarray(raw['plane'],float);normal=gauge[:3,:3] @ plane[:3]
        offset=float(plane[3]*fit['camera_scale']-normal @ gauge[:3,3])
        require(np.allclose(normal,[0,0,1],atol=1e-6,rtol=0) and abs(offset)<1e-6,
                'Estimated support must match fitted world coordinates')
        plane_world=np.r_[normal,offset]
        if 'support_plane_polygon_xy' in raw:
            poly_u=np.asarray(raw['support_plane_polygon_xy'],float)
            pnorm=float(np.linalg.norm(plane[:3]))
            if poly_u.ndim==2 and poly_u.shape[1]==2 and len(poly_u)>=3 and np.isfinite(poly_u).all() and pnorm>1e-12:
                n_u=plane[:3]/pnorm;d_u=float(plane[3]/pnorm)
                if 'support_plane_basis' in raw:
                    basis_u=np.asarray(raw['support_plane_basis'],float)
                else:
                    _,basis_u,_=_plane_orthonormal_frame(np.r_[n_u,d_u])
                pts_u=poly_u @ basis_u - d_u * n_u[None,:]
                pts_w=(pts_u * float(fit['camera_scale'])) @ gauge[:3,:3].T + gauge[:3,3]
                origin_w,basis_w,_=_plane_orthonormal_frame(plane_world)
                support_polygon_world_xy=(pts_w - origin_w[None,:]) @ basis_w.T
    require(bool(m['entities']), 'Explicit physical entities required')
    ids = list(map(str,fit['object_ids']))
    require(len(set(ids)) == len(ids), 'Duplicate fitted objects')
    for entity,spec in m['entities'].items():
        require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',entity) and not entity.startswith('hand_'),
                'Stable non-hand entity name required')
        require(spec['asset_id'] in ids and spec['kind'] in ('free','static'), 'Invalid physical entity')
        pose_array(fit['T_world_object'][ids.index(spec['asset_id'])], entity+' poses')
    out_products = dict(video=video,timeline=timeline,prepared=prepared,result=result,fit=fit,raw_fit=copy.deepcopy(fit),hands=hands,
        assets=assets,assets_path=assets_path,frames=frames,time_s=times-times[0],
        source_time_s=times-times[0],support_plane_world=plane_world,
        support_plane_polygon_world_xy=support_polygon_world_xy,
        intrinsics_K=np.asarray(raw['K'],float) if 'K' in raw else None,
        source_pts_origin=float(times[0]))
    if passive_joint_names:
        out_products['passive_joint_names'] = passive_joint_names
        out_products['passive_joint_positions'] = passive_joint_positions
    return out_products


def support_plane(products):
    if products['support_plane_world'] is None:return None
    plane = np.asarray(products['support_plane_world'],float)
    require(plane.shape == (4,) and np.isfinite(plane).all() and
            np.isclose(np.linalg.norm(plane[:3]), 1., atol=1e-8, rtol=0),
            'Support plane requires a finite unit normal and offset')
    return plane


def plane_pose(plane):
    normal, offset = plane[:3], plane[3]
    quat = np.array([1. + normal[2], -normal[1], normal[0], 0.])
    norm = np.linalg.norm(quat)
    quat = np.array([0., 1., 0., 0.]) if norm < 1e-12 else quat / norm
    return -offset * normal, quat


def _plane_orthonormal_frame(plane):
    """Return (origin, basis_2d, unit_normal) for a support plane [nx, ny, nz, d].

    For the canonical world plane [0, 0, 1, 0], basis_2d is [[1, 0, 0], [0, 1, 0]]
    and origin is [0, 0, 0], so plane 2D coordinates coincide with world (x, y).
    """
    plane_arr = np.asarray(plane, dtype=float)
    require(plane_arr.shape == (4,) and np.isfinite(plane_arr).all(), 'Support plane requires 4 finite values')
    pnorm = float(np.linalg.norm(plane_arr[:3]))
    require(pnorm > 1e-12, 'Support plane requires a nonzero normal')
    normal = plane_arr[:3] / pnorm
    offset = float(plane_arr[3] / pnorm)
    origin = -offset * normal
    x_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    x_axis = x_axis - normal * float(np.dot(x_axis, normal))
    if float(np.linalg.norm(x_axis)) < 1e-6:
        x_axis = np.array([0.0, 0.0, 1.0], dtype=float)
        x_axis = x_axis - normal * float(np.dot(x_axis, normal))
    x_axis = x_axis / float(np.linalg.norm(x_axis))
    y_axis = np.cross(normal, x_axis)
    return origin, np.stack([x_axis, y_axis]), normal


def _polygon_signed_distance_2d(points_xy, polygon_xy):
    """Signed Euclidean distance to a simple 2D polygon boundary (<=0 inside, >0 outside)."""
    pts = np.asarray(points_xy, dtype=float)
    poly = np.asarray(polygon_xy, dtype=float)
    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    px = flat[:, 0]
    py = flat[:, 1]
    n_verts = len(poly)
    inside = np.zeros(len(flat), dtype=bool)
    min_dist_sq = np.full(len(flat), np.inf, dtype=float)
    for idx in range(n_verts):
        a = poly[idx]
        b = poly[(idx + 1) % n_verts]
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        crosses = (ay > py) != (by > py)
        if np.any(crosses):
            x_int = ax + (py[crosses] - ay) * (bx - ax) / (by - ay)
            inside[crosses] ^= px[crosses] < x_int
        abx = bx - ax
        aby = by - ay
        ab_sq = abx * abx + aby * aby
        if ab_sq <= 1e-30:
            dx = px - ax
            dy = py - ay
        else:
            t = np.clip(((px - ax) * abx + (py - ay) * aby) / ab_sq, 0.0, 1.0)
            dx = px - (ax + t * abx)
            dy = py - (ay + t * aby)
        min_dist_sq = np.minimum(min_dist_sq, dx * dx + dy * dy)
    dist = np.sqrt(np.maximum(min_dist_sq, 0.0))
    signed = np.where(inside, -dist, dist)
    return signed.reshape(orig_shape) if orig_shape else float(signed[0])


def _rect_footprint_polygon(half_xy, center_xy=(0.0, 0.0)):
    hx, hy = float(half_xy[0]), float(half_xy[1])
    cx, cy = float(center_xy[0]), float(center_xy[1])
    require(math.isfinite(hx) and math.isfinite(hy) and hx > 0.0 and hy > 0.0,
            'Finite table footprint half_xy must be positive')
    return np.array([
        [cx - hx, cy - hy],
        [cx + hx, cy - hy],
        [cx + hx, cy + hy],
        [cx - hx, cy + hy],
    ], dtype=float)


def _unproject_polygon_uv_to_world_plane(polygon_uv, plane_world, camera_pose_world, K):
    """Project a 2D image polygon onto `plane_world` in the plane's 2D orthonormal frame."""
    poly_uv = np.asarray(polygon_uv, dtype=float)
    pose_arr = np.asarray(camera_pose_world, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    if (poly_uv.ndim != 2 or poly_uv.shape[1] != 2 or len(poly_uv) < 3
            or not np.isfinite(poly_uv).all() or pose_arr.shape != (4, 4)
            or not np.isfinite(pose_arr).all() or K_arr.shape != (3, 3)
            or not np.isfinite(K_arr).all()):
        return None
    origin_p, basis_2d, normal = _plane_orthonormal_frame(plane_world)
    offset = -float(normal @ origin_p)
    hom = np.column_stack((poly_uv, np.ones(len(poly_uv), dtype=float)))
    try:
        rays_cam = np.linalg.solve(K_arr, hom.T).T
    except np.linalg.LinAlgError:
        return None
    rays_world = rays_cam @ pose_arr[:3, :3].T
    denom = rays_world @ normal
    if np.any(np.abs(denom) <= 1e-8):
        return None
    cam_origin = pose_arr[:3, 3]
    t = -(float(cam_origin @ normal) + offset) / denom
    if not np.isfinite(t).all() or np.any(t <= 0.0):
        return None
    pts_w = cam_origin[None, :] + t[:, None] * rays_world
    poly_xy = (pts_w - origin_p[None, :]) @ basis_2d.T
    x_v, y_v = poly_xy[:, 0], poly_xy[:, 1]
    area = 0.5 * abs(float(np.dot(x_v, np.roll(y_v, -1)) - np.dot(y_v, np.roll(x_v, -1))))
    if not np.isfinite(area) or area <= 1e-12:
        return None
    return poly_xy


def analyze_hand_support_preflight(
    hands,
    support_plane_world,
    *,
    frames=None,
    support_entity=None,
    support_geom_type='plane',
    footprint_polygon_xy=None,
    footprint_half_xy=None,
    footprint_center_xy=(0.0, 0.0),
    footprint_source=None,
    footprint_margin_m=0.0,
    stage3_wrist_cap_m=STAGE3_WRIST_EDIT_CAP_M,
    ok_penetration_limit_m=HAND_SUPPORT_OK_PENETRATION_M,
    outside_penetration_threshold_m=HAND_SUPPORT_OUTSIDE_PLANE_PENETRATION_M,
):
    """White-box pre-Pass-1 diagnostic of hand wrist/palm/fingertip heights vs support plane & footprint.

    Classifies registrations cleanly into:
    - `ok`: clear or within normal Stage 3 editability (<= 45 mm; never exceeding 60 mm cap);
    - `in_table_footprint_depth_sink`: hand XY inside finite table footprint and penetration exceeds
      Stage 3's 60 mm wrist edit cap (upstream monocular depth / registration error);
    - `outside_table_footprint_infinite_plane`: hand XY outside real visible table footprint yet
      penetrating an infinite `type="plane"` support surface;
    - `mixed`: both conditions occur across frames/hands;
    - `no_support_plane`: no registered primary support plane is present.
    """
    stage3_cap = float(stage3_wrist_cap_m)
    ok_limit = float(ok_penetration_limit_m)
    outside_thresh = float(outside_penetration_threshold_m)
    margin = float(footprint_margin_m)
    require(math.isfinite(stage3_cap) and stage3_cap > 0.0, 'stage3_wrist_cap_m must be positive')
    require(math.isfinite(ok_limit) and ok_limit >= 0.0, 'ok_penetration_limit_m must be nonnegative')
    require(math.isfinite(outside_thresh) and outside_thresh >= 0.0, 'outside_penetration_threshold_m must be nonnegative')
    require(math.isfinite(margin) and margin >= 0.0, 'footprint_margin_m must be nonnegative')

    if support_plane_world is None:
        return dict(
            schema='scene_adapter.hand_support_preflight.v1',
            classification='no_support_plane',
            support_plane_present=False,
            support_entity=support_entity,
            support_geom_type=support_geom_type,
            support_plane_world=None,
            footprint_source='none_unbounded',
            footprint_available=False,
            footprint_polygon_xy_m=None,
            stage3_wrist_edit_cap_m=stage3_cap,
            stage3_wrist_edit_cap_mm=stage3_cap * 1000.0,
            ok_penetration_limit_m=ok_limit,
            exceeds_stage3_wrist_budget=False,
            marginal_stage3_penetration=False,
            worst_hand=None,
            worst_frame=None,
            worst_part=None,
            worst_signed_height_m=None,
            max_penetration_m=0.0,
            max_penetration_mm=0.0,
            worst_xy_m=None,
            worst_xy_distance_to_footprint_m=None,
            worst_xy_outside_distance_m=None,
            worst_xy_distance_to_footprint_mm=None,
            in_footprint_sink_frames=0,
            outside_footprint_plane_frames=0,
            hands={},
            diagnostic_message='No primary support plane present; hand-support preflight skipped.',
        )

    plane = np.asarray(support_plane_world, dtype=float)
    origin_p, basis_2d, normal = _plane_orthonormal_frame(plane)
    offset = -float(normal @ origin_p)

    polygon_xy = None
    resolved_source = footprint_source
    if footprint_polygon_xy is not None:
        poly = np.asarray(footprint_polygon_xy, dtype=float)
        if poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 3 and np.isfinite(poly).all():
            polygon_xy = poly
            resolved_source = resolved_source or 'polygon_xy'
    elif footprint_half_xy is not None:
        polygon_xy = _rect_footprint_polygon(footprint_half_xy, footprint_center_xy)
        resolved_source = resolved_source or 'half_xy'
    if polygon_xy is None:
        resolved_source = resolved_source or 'none_unbounded'

    has_in_sink_global = False
    has_outside_plane_global = False
    in_sink_frames_total = 0
    outside_plane_frames_total = 0
    global_worst_height = np.inf
    global_worst_pen = 0.0
    global_worst_hand = None
    global_worst_frame = None
    global_worst_part = None
    global_worst_xy = None
    global_worst_xy_signed = None
    global_worst_xy_outside = None
    global_colliding_max_pen = 0.0
    per_hand_report = {}

    for side, hand in (hands or {}).items():
        kp = hand.get('keypoints_world')
        wrist_raw = hand.get('wrist')
        if wrist_raw is None:
            wrist_raw = hand.get('wrist_raw_video')
        wrist_pts = None
        if wrist_raw is not None:
            w_arr = np.asarray(wrist_raw, dtype=float)
            if w_arr.ndim == 3 and w_arr.shape[1:] == (4, 4):
                wrist_pts = w_arr[:, :3, 3]
            elif w_arr.ndim == 2 and w_arr.shape[1] == 3:
                wrist_pts = w_arr
            else:
                raise ConversionError(f'{side}: invalid wrist array shape {w_arr.shape}')
        kp_arr = None if kp is None else np.asarray(kp, dtype=float)
        if kp_arr is not None:
            require(kp_arr.ndim == 3 and kp_arr.shape[2] == 3 and np.isfinite(kp_arr).all(),
                    f'{side}: keypoints_world must have finite shape (N, J, 3)')
            n_frames = kp_arr.shape[0]
            n_joints = kp_arr.shape[1]
            if wrist_pts is not None:
                require(len(wrist_pts) == n_frames and np.isfinite(wrist_pts).all(),
                        f'{side}: wrist length differs from keypoints_world')
        elif wrist_pts is not None:
            require(np.isfinite(wrist_pts).all(), f'{side}: non-finite wrist coordinates')
            n_frames = len(wrist_pts)
            n_joints = 0
        else:
            continue

        frame_ids = np.arange(n_frames, dtype=int) if frames is None else np.asarray(frames, dtype=int)
        require(len(frame_ids) == n_frames, f'{side}: frame id count differs from hand length')
        valid_mask = (np.ones(n_frames, dtype=bool) if hand.get('valid') is None
                      else np.asarray(hand['valid'], dtype=bool))
        require(valid_mask.shape == (n_frames,), f'{side}: hand valid mask shape mismatch')
        valid_indices = np.flatnonzero(valid_mask)
        if not len(valid_indices):
            per_hand_report[str(side)] = dict(
                classification='ok',
                frame_count=0,
                min_joint_height_m=None,
                min_wrist_height_m=None,
                min_palm_height_m=None,
                min_fingertip_height_m=None,
                max_penetration_m=0.0,
                max_penetration_mm=0.0,
                exceeds_stage3_wrist_budget=False,
                worst_frame=None,
                worst_part=None,
                worst_xy_m=None,
                worst_xy_distance_to_footprint_m=None,
                worst_xy_outside_distance_m=None,
                frames_below_plane=0,
                in_footprint_sink_frames=0,
                outside_footprint_plane_frames=0,
            )
            continue

        if n_joints == 21:
            palm_idx = (0, 5, 9, 13, 17)
            tip_idx = (4, 8, 12, 16, 20)
        elif n_joints == 25:
            palm_idx = (0, 5, 10, 15, 20)
            tip_idx = (4, 9, 14, 19, 24)
        else:
            palm_idx = (0,) if n_joints > 0 else ()
            tip_idx = ()

        min_joint_h = np.inf
        min_wrist_h = np.inf
        min_palm_h = np.inf if palm_idx else None
        min_tip_h = np.inf if tip_idx else None
        hand_worst_height = np.inf
        hand_worst_pen = 0.0
        hand_worst_frame = None
        hand_worst_part = None
        hand_worst_xy = None
        hand_worst_xy_signed = None
        hand_worst_xy_outside = None
        hand_colliding_max_pen = 0.0
        frames_below = 0
        hand_in_sink_frames = 0
        hand_outside_plane_frames = 0

        for idx in valid_indices:
            frame_id = int(frame_ids[idx])
            pts_list = []
            parts_list = []
            if kp_arr is not None:
                kp_f = kp_arr[idx]
                h_kp = kp_f @ normal + offset
                if wrist_pts is not None:
                    h_w_pose = float(wrist_pts[idx] @ normal + offset)
                    h_w = min(float(h_kp[0]), h_w_pose)
                else:
                    h_w = float(h_kp[0])
                min_wrist_h = min(min_wrist_h, h_w)
                if palm_idx:
                    min_palm_h = min(min_palm_h, float(h_kp[list(palm_idx)].min()))
                if tip_idx:
                    min_tip_h = min(min_tip_h, float(h_kp[list(tip_idx)].min()))
                pts_list.append(kp_f)
                for j in range(n_joints):
                    if j == 0:
                        parts_list.append('wrist')
                    elif j in tip_idx:
                        parts_list.append('fingertip')
                    elif j in palm_idx:
                        parts_list.append('palm')
                    else:
                        parts_list.append('joint')
            if wrist_pts is not None:
                w_pt = wrist_pts[idx]
                if kp_arr is None:
                    min_wrist_h = min(min_wrist_h, float(w_pt @ normal + offset))
                pts_list.append(w_pt[None, :])
                parts_list.append('wrist')

            all_pts = np.vstack(pts_list)
            all_h = all_pts @ normal + offset
            all_xy = (all_pts - origin_p[None, :]) @ basis_2d.T
            j_min = int(np.argmin(all_h))
            frame_min_h = float(all_h[j_min])
            frame_pen = float(max(0.0, -frame_min_h))
            min_joint_h = min(min_joint_h, frame_min_h)
            if frame_min_h < 0.0:
                frames_below += 1

            if polygon_xy is not None:
                all_xy_signed = np.asarray(_polygon_signed_distance_2d(all_xy, polygon_xy), dtype=float).reshape(-1)
                all_xy_outside = np.maximum(0.0, all_xy_signed)
                pt_xy_signed = float(all_xy_signed[j_min])
                pt_xy_outside = float(all_xy_outside[j_min])
                inside_pts = all_xy_outside <= margin
                outside_pts = all_xy_outside > margin
                in_pen_max = float(max(0.0, -float(all_h[inside_pts].min()))) if np.any(inside_pts) else 0.0
                out_pen_max = float(max(0.0, -float(all_h[outside_pts].min()))) if np.any(outside_pts) else 0.0
                frame_in_sink = in_pen_max > stage3_cap
                frame_outside_plane = (support_geom_type == 'plane') and (out_pen_max > outside_thresh)
                frame_colliding_pen = frame_pen if support_geom_type == 'plane' else in_pen_max
            else:
                pt_xy_signed = None
                pt_xy_outside = None
                frame_in_sink = frame_pen > stage3_cap
                frame_outside_plane = False
                frame_colliding_pen = frame_pen

            if frame_in_sink:
                hand_in_sink_frames += 1
            if frame_outside_plane:
                hand_outside_plane_frames += 1
            hand_colliding_max_pen = max(hand_colliding_max_pen, frame_colliding_pen)
            global_colliding_max_pen = max(global_colliding_max_pen, frame_colliding_pen)

            if frame_min_h < hand_worst_height:
                hand_worst_height = frame_min_h
                hand_worst_pen = frame_pen
                hand_worst_frame = frame_id
                hand_worst_part = parts_list[j_min]
                hand_worst_xy = all_xy[j_min].tolist()
                hand_worst_xy_signed = pt_xy_signed
                hand_worst_xy_outside = pt_xy_outside
            if frame_min_h < global_worst_height:
                global_worst_height = frame_min_h
                global_worst_pen = frame_pen
                global_worst_hand = str(side)
                global_worst_frame = frame_id
                global_worst_part = parts_list[j_min]
                global_worst_xy = all_xy[j_min].tolist()
                global_worst_xy_signed = pt_xy_signed
                global_worst_xy_outside = pt_xy_outside

        if hand_in_sink_frames > 0 and hand_outside_plane_frames > 0:
            hand_class = 'mixed'
        elif hand_in_sink_frames > 0:
            hand_class = 'in_table_footprint_depth_sink'
        elif hand_outside_plane_frames > 0:
            hand_class = 'outside_table_footprint_infinite_plane'
        else:
            hand_class = 'ok'

        if hand_in_sink_frames > 0:
            has_in_sink_global = True
            in_sink_frames_total += hand_in_sink_frames
        if hand_outside_plane_frames > 0:
            has_outside_plane_global = True
            outside_plane_frames_total += hand_outside_plane_frames

        hand_max_pen = float(max(0.0, hand_worst_pen))
        per_hand_report[str(side)] = dict(
            classification=hand_class,
            frame_count=int(len(valid_indices)),
            min_joint_height_m=float(min_joint_h),
            min_wrist_height_m=float(min_wrist_h),
            min_palm_height_m=None if min_palm_h is None else float(min_palm_h),
            min_fingertip_height_m=None if min_tip_h is None else float(min_tip_h),
            max_penetration_m=hand_max_pen,
            max_penetration_mm=hand_max_pen * 1000.0,
            exceeds_stage3_wrist_budget=bool(hand_colliding_max_pen > stage3_cap),
            worst_frame=hand_worst_frame,
            worst_part=hand_worst_part,
            worst_xy_m=hand_worst_xy,
            worst_xy_distance_to_footprint_m=hand_worst_xy_signed,
            worst_xy_outside_distance_m=hand_worst_xy_outside,
            frames_below_plane=int(frames_below),
            in_footprint_sink_frames=int(hand_in_sink_frames),
            outside_footprint_plane_frames=int(hand_outside_plane_frames),
        )

    if has_in_sink_global and has_outside_plane_global:
        classification = 'mixed'
    elif has_in_sink_global:
        classification = 'in_table_footprint_depth_sink'
    elif has_outside_plane_global:
        classification = 'outside_table_footprint_infinite_plane'
    else:
        classification = 'ok'

    max_pen_m = float(max(0.0, global_worst_pen))
    worst_height_out = None if not math.isfinite(global_worst_height) else float(global_worst_height)
    exceeds_budget = bool(global_colliding_max_pen > stage3_cap)
    marginal = bool(ok_limit < global_colliding_max_pen <= stage3_cap)

    if classification == 'in_table_footprint_depth_sink':
        msg = (f'Upstream depth/registration sink: hand[{global_worst_hand}] at frame {global_worst_frame} '
               f'({global_worst_part}) penetrates support plane by {max_pen_m * 1000.0:.1f} mm inside table footprint '
               f'(exceeds Stage 3 ±{stage3_cap * 1000.0:.0f} mm wrist cap).')
    elif classification == 'outside_table_footprint_infinite_plane':
        dist_mm = 0.0 if global_worst_xy_outside is None else global_worst_xy_outside * 1000.0
        msg = (f'Infinite plane overhang: hand[{global_worst_hand}] at frame {global_worst_frame} '
               f'({global_worst_part}) lies {dist_mm:.1f} mm outside visible table footprint yet penetrates '
               f'infinite type="plane" by {max_pen_m * 1000.0:.1f} mm.')
    elif classification == 'mixed':
        msg = (f'Mixed hand-support failure: {in_sink_frames_total} in-footprint depth-sink frame(s) (> '
               f'{stage3_cap * 1000.0:.0f} mm) and {outside_plane_frames_total} outside-footprint infinite-plane '
               f'overhang frame(s); worst hand[{global_worst_hand}] frame {global_worst_frame} '
               f'({max_pen_m * 1000.0:.1f} mm).')
    else:
        msg = (f'Hand-support preflight ok (max penetration {max_pen_m * 1000.0:.1f} mm <= '
               f'Stage 3 ±{stage3_cap * 1000.0:.0f} mm wrist budget).')

    return dict(
        schema='scene_adapter.hand_support_preflight.v1',
        classification=classification,
        support_plane_present=True,
        support_entity=support_entity,
        support_geom_type=support_geom_type,
        support_plane_world=plane.tolist(),
        footprint_source=resolved_source,
        footprint_available=bool(polygon_xy is not None),
        footprint_polygon_xy_m=None if polygon_xy is None else polygon_xy.tolist(),
        stage3_wrist_edit_cap_m=stage3_cap,
        stage3_wrist_edit_cap_mm=stage3_cap * 1000.0,
        ok_penetration_limit_m=ok_limit,
        exceeds_stage3_wrist_budget=exceeds_budget,
        marginal_stage3_penetration=marginal,
        worst_hand=global_worst_hand,
        worst_frame=global_worst_frame,
        worst_part=global_worst_part,
        worst_signed_height_m=worst_height_out,
        max_penetration_m=max_pen_m,
        max_penetration_mm=max_pen_m * 1000.0,
        worst_xy_m=global_worst_xy,
        worst_xy_distance_to_footprint_m=global_worst_xy_signed,
        worst_xy_outside_distance_m=global_worst_xy_outside,
        worst_xy_distance_to_footprint_mm=(None if global_worst_xy_signed is None
                                           else global_worst_xy_signed * 1000.0),
        in_footprint_sink_frames=int(in_sink_frames_total),
        outside_footprint_plane_frames=int(outside_plane_frames_total),
        hands=per_hand_report,
        diagnostic_message=msg,
    )


def evaluate_scene_hand_support_preflight(inputs, products, collisions):
    """Resolve the scene's primary support plane and finite visible footprint, then run preflight."""
    plane_world = products.get('support_plane_world')
    support_entity = products.get('semantic_plane_entity')
    support_geom_type = 'plane' if plane_world is not None else None
    footprint_polygon_xy = products.get('support_plane_polygon_world_xy')
    footprint_half_xy = None
    footprint_center_xy = (0.0, 0.0)
    footprint_source = 'prepared_support_polygon_xy' if footprint_polygon_xy is not None else None

    primary_col = None
    if collisions:
        if support_entity and support_entity in collisions and collisions[support_entity].get('method') == 'registered_support_plane':
            primary_col = (support_entity, collisions[support_entity])
        else:
            for name, entry in collisions.items():
                if entry.get('method') == 'registered_support_plane':
                    primary_col = (name, entry)
                    if support_entity is None:
                        support_entity = name
                    break
    if primary_col is not None:
        support_geom_type = primary_col[1].get('geom_type', support_geom_type)

    if footprint_polygon_xy is None and plane_world is not None and inputs.document.get('hints'):
        hints_doc = read_json(inputs.artifact(inputs.document['hints']))
        sp_hint = (hints_doc.get('registration') or {}).get('support_plane') or {}
        if isinstance(sp_hint, dict) and 'frame' in sp_hint and 'polygon_uv' in sp_hint:
            K = products.get('intrinsics_K')
            frames_arr = np.asarray(products['frames'], dtype=int)
            matches = np.flatnonzero(frames_arr == int(sp_hint['frame']))
            if K is not None and len(matches):
                cam_pose = products['fit']['T_world_camera'][int(matches[0])]
                poly = _unproject_polygon_uv_to_world_plane(sp_hint['polygon_uv'], plane_world, cam_pose, K)
                if poly is not None:
                    footprint_polygon_xy = poly
                    footprint_source = 'hints_polygon_uv'

    if primary_col is not None:
        entry = primary_col[1]
        if 'work_surface_mesh_half_xy_m' in entry and 'work_surface_mesh_center_xy_m' in entry:
            mesh_half = np.asarray(entry['work_surface_mesh_half_xy_m'], dtype=float)
            mesh_center = np.asarray(entry['work_surface_mesh_center_xy_m'], dtype=float)
            if footprint_polygon_xy is None:
                footprint_half_xy = mesh_half.tolist()
                footprint_center_xy = mesh_center.tolist()
                footprint_source = 'work_surface_mesh_bbox'
            else:
                # Calibration polygon_uv intentionally excludes objects/arms; expand with the
                # registered work-surface mesh XY footprint via 2D convex hull so in-tabletop
                # hands outside the unobstructed calibration patch are accurately classified.
                mesh_corners = np.asarray([
                    [mesh_center[0] - mesh_half[0], mesh_center[1] - mesh_half[1]],
                    [mesh_center[0] + mesh_half[0], mesh_center[1] - mesh_half[1]],
                    [mesh_center[0] + mesh_half[0], mesh_center[1] + mesh_half[1]],
                    [mesh_center[0] - mesh_half[0], mesh_center[1] + mesh_half[1]],
                ], dtype=float)
                pts = np.vstack([np.asarray(footprint_polygon_xy, dtype=float).reshape(-1, 2), mesh_corners])
                order = np.lexsort((pts[:, 1], pts[:, 0]))
                pts = pts[order]
                uniq = [pts[0]]
                for pt in pts[1:]:
                    if abs(pt[0] - uniq[-1][0]) > 1e-9 or abs(pt[1] - uniq[-1][1]) > 1e-9:
                        uniq.append(pt)
                if len(uniq) >= 3:
                    def _cross2(o, a, b):
                        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
                    lower = []
                    for pt in uniq:
                        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], pt) <= 1e-12:
                            lower.pop()
                        lower.append(pt)
                    upper = []
                    for pt in reversed(uniq):
                        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], pt) <= 1e-12:
                            upper.pop()
                        upper.append(pt)
                    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
                    if len(hull) >= 3:
                        footprint_polygon_xy = hull
                        footprint_source = f'{footprint_source}+work_surface_mesh_hull'

    return analyze_hand_support_preflight(
        products.get('hands', {}),
        plane_world,
        frames=products.get('frames'),
        support_entity=support_entity,
        support_geom_type=support_geom_type,
        footprint_polygon_xy=footprint_polygon_xy,
        footprint_half_xy=footprint_half_xy,
        footprint_center_xy=footprint_center_xy,
        footprint_source=footprint_source,
    )


def box_corners(low, high):
    return np.asarray([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                       for z in (low[2], high[2])])


def workspace_points(inputs, products, assets, vertices, fit_ids):
    """Conservatively bound the scene's authored action, independent of worktop segmentation."""
    from .parts import frame
    from .passive_patches import validate_passive_patches

    def capsule_corners(spec):
        bases, axis, _ = validate_passive_patches(spec)
        endpoints = np.concatenate((bases, bases + axis * spec['length_m']))
        radius = spec['radius_m']
        return box_corners(endpoints.min(axis=0) - radius, endpoints.max(axis=0) + radius)

    bounds = []
    for entity in inputs.document['entities'].values():
        if entity['kind'] == 'static' and entity['role'] == 'work_surface':
            continue
        name = entity['asset_id']
        points = [vertices[name]]
        patch = products.get('passive_patches', {}).get(name)
        if patch is not None:
            points.append(capsule_corners(patch))
        for part in assets[name].get('parts', []):
            mechanism = part.get('mechanism', {'type': 'rigid'})
            if mechanism['type'] == 'rigid':
                continue
            if mechanism['type'] == 'passive_patch':
                touched = capsule_corners(mechanism['parameters'])
            elif mechanism['type'] == 'rigid_attached':
                touched = obj_vertices(inputs.artifact(part['mesh']))
            else:
                mesh = obj_vertices(inputs.artifact(part['mesh']))
                if mechanism['joint_type'] == 'hinge':
                    # A bounding sphere covers the entire angular travel around the joint origin.
                    radius = np.full(3, np.linalg.norm(mesh, axis=1).max())
                    touched = box_corners(-radius, radius)
                else:
                    travel = np.outer(mechanism['range'], mechanism['axis'])
                    touched = np.concatenate([mesh + endpoint for endpoint in travel])
            transform = frame(part)
            points.append(touched @ transform[:3,:3].T + transform[:3,3])
        local = np.concatenate(points)
        corners = box_corners(local.min(axis=0), local.max(axis=0))
        object_tracks = products['fit'].get('T_world_object_raw', products['fit']['T_world_object'])
        poses = object_tracks[fit_ids.index(name)]
        if entity['kind'] == 'static':
            poses = poses[:1]
        posed = corners @ poses[:,:3,:3].transpose(0,2,1) + poses[:,None,:3,3]
        bounds.append(posed.reshape(-1,3))
    unit_cube = box_corners(-np.ones(3), np.ones(3))
    for hand in products.get('hands', {}).values():
        wrist = hand.get('wrist_raw_video', hand['wrist'])[:,:3,3]
        points = hand['keypoints_world']
        # Wrist edits operate on robot commands, while visual keypoints remain observations.
        # Include the latter and their reach about the authored wrist.
        observed_wrist = hand['anatomical_wrist_world'][:,:3,3]
        reach = np.linalg.norm(points - observed_wrist[:,None,:], axis=-1).max(axis=1)
        reach_box = wrist[:,None,:] + reach[:,None,None] * unit_cube
        bounds.extend((points.reshape(-1,3), reach_box.reshape(-1,3)))
    for box in products.get('passive_boxes', {}).values():
        half = np.asarray(box['half_extents_m'], float)
        pose = np.asarray(box['T_world_body'], float)
        bounds.append(box_corners(-half, half) @ pose[:3,:3].T + pose[:3,3])
    if not bounds:
        return np.empty((0,3))
    points = np.concatenate(bounds)
    require(np.isfinite(points).all(), 'Work surface coverage requires finite scene tracks')
    return points


def add_work_surface(body, entity, vertices, pose, plane, thickness_resolution, friction, rgba, rigid_contact, *,
                     workspace=None, analytic_plane=False):
    """Place a worktop whose top lies exactly on the measured support plane.

    When `analytic_plane=True` (used for the primary `rgb_source_support`), emit a
    native MuJoCo `type="plane"` geom centered on the top surface with local +Z aligned
    to the measured upward plane normal (multi-point analytic mesh-plane contact on CPU
    and 100% mujoco_warp compatible without enabling MULTICCD). Non-primary finite
    ledges retain a finite `type="box"` slab.
    """
    from scipy.spatial.transform import Rotation

    rotation, translation = pose[:3,:3], pose[:3,3]
    normal, offset = plane[:3], plane[3]
    local_plane = np.r_[rotation.T @ normal, offset + normal @ translation]
    origin, quaternion = plane_pose(local_plane)
    frame = Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
    points = (workspace - translation) @ rotation if workspace is not None and len(workspace) else vertices
    xy = ((points - origin) @ frame)[:,:2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    half_xy = (high - low) / 2
    if workspace is not None:
        half_xy = np.maximum(half_xy + WORK_SURFACE_MARGIN_M, WORK_SURFACE_MIN_WIDTH_M / 2)
        rgba = WORK_SURFACE_RGBA
    require(np.all(half_xy > 0) and thickness_resolution > 0, 'Work surface requires a nondegenerate support footprint')
    depth = max(thickness_resolution, WORK_SURFACE_HALF_THICKNESS_M) if workspace is not None else thickness_resolution
    half_depth = min(half_xy.min(), depth)
    half_size = np.r_[half_xy, half_depth]
    color = np.asarray([.3,.3,.3,1.] if rgba is None else rgba,float)
    require(color.shape == (4,) and np.isfinite(color).all() and np.all((color >= 0) & (color <= 1)),
            'Invalid work surface color')
    if analytic_plane:
        surface_center = origin + frame @ np.r_[(low + high) / 2, 0.]
        plane_size = np.r_[half_xy, WORK_SURFACE_PLANE_SPACING_M]
        geom = ET.SubElement(body, 'geom', name='rgb_work_surface_' + entity, type='plane',
                             pos=fmt(surface_center), quat=fmt(quaternion), size=fmt(plane_size),
                             contype='1', conaffinity='1', friction=fmt(friction), rgba=fmt(color), **rigid_contact)
        return geom, half_size
    center = origin + frame @ np.r_[(low + high) / 2, -half_depth]
    geom = ET.SubElement(body, 'geom', name='rgb_work_surface_' + entity, type='box',
                         pos=fmt(center), quat=fmt(quaternion), size=fmt(half_size),
                         contype='1', conaffinity='1', friction=fmt(friction), rgba=fmt(color), **rigid_contact)
    return geom, half_size


def fmt(values):
    return ' '.join(format(float(v), '.17g') for v in values)


def copy_asset(path, folder):
    path = Path(path); name = sha(path) + path.suffix.lower()
    dest = folder / name
    if not dest.exists():
        shutil.copyfile(path, dest)
    return dest


def copy_visual_mesh(path, folder, collision_method):
    if collision_method == 'authored_convex_groups':
        # MuJoCo reads faces from the first OBJ shape only. OBJ indices are
        # file-wide, so removing shape headers preserves faces, normals and UVs.
        lines = path.read_bytes().splitlines(keepends=True)
        surface = [line for line in lines if line.split(maxsplit=1)[:1] not in ([b'o'], [b'g'])]
        if len(lines) - len(surface) > 1:
            data = b''.join(surface)
            dest = folder / (hashlib.sha256(data).hexdigest() + '.obj')
            if not dest.exists():
                dest.write_bytes(data)
            return dest
    return copy_asset(path, folder)


def _apply_robot_torque_scale(tree, root, joints, actuators, joint_names, torque_scale):
    """Scale robot joint/actuator force clamps by `torque_scale` (preserving kp/dampratio).

    Resolves MuJoCo `<default>` class inheritance, scales both `<default>`/`<joint>`
    `actuatorfrcrange` and `<default>`/`<actuator>` `forcerange` by `torque_scale`, and
    explicitly writes `forcelimited="true"` + `forcerange` onto each finger `<position>`
    actuator so both CPU MuJoCo and GPU `mujoco_warp` enforce the exact scaled torque bound.
    """
    require(not isinstance(torque_scale, bool) and isinstance(torque_scale, (int, float))
            and math.isfinite(torque_scale) and float(torque_scale) > 0,
            'Robot limits.torque_scale must be a positive finite number')
    scale = float(torque_scale)
    if scale == 1.0:
        return {}

    def parse_range(raw):
        vals = np.fromstring(raw, sep=' ')
        require(vals.shape == (2,) and np.isfinite(vals).all() and vals[0] < 0 < vals[1],
                f'Invalid force/torque range for scaling: {raw!r}')
        return vals

    # Scale every explicit actuatorfrcrange / forcerange in <default>, <joint>, and <actuator>.
    for node in tree.iter():
        if node.tag == 'joint' and 'actuatorfrcrange' in node.attrib:
            node.set('actuatorfrcrange', fmt(parse_range(node.get('actuatorfrcrange')) * scale))
        if node.tag in ('position', 'general', 'motor') and 'forcerange' in node.attrib:
            node.set('forcerange', fmt(parse_range(node.get('forcerange')) * scale))

    # Build resolved <default> inheritance tables AFTER scaling.
    joint_defaults, act_defaults = {}, {}

    def walk_defaults(node, j_inh, a_inh):
        j_cur = dict(j_inh)
        a_cur = dict(a_inh)
        j_el = node.find('joint')
        if j_el is not None:
            j_cur.update(j_el.attrib)
        for tag in ('general', 'position', 'motor'):
            a_el = node.find(tag)
            if a_el is not None:
                a_cur.update(a_el.attrib)
        cls_name = node.get('class') or ''
        joint_defaults[cls_name] = j_cur
        act_defaults[cls_name] = a_cur
        for child in node.findall('default'):
            walk_defaults(child, j_cur, a_cur)

    for top in tree.findall('default'):
        walk_defaults(top, {}, {})

    # Resolve each joint's active childclass by walking the body tree.
    joint_class = {}

    def walk_bodies(body, inherited_cls):
        active_cls = body.get('childclass') or inherited_cls
        for child in body:
            if child.tag == 'joint' and child.get('name'):
                joint_class[child.get('name')] = child.get('class') or active_cls
            elif child.tag == 'body':
                walk_bodies(child, active_cls)

    walk_bodies(root, '')

    def is_limited(flag_raw, has_range):
        if flag_raw is None or flag_raw == 'auto':
            return has_range
        return str(flag_raw).lower() == 'true'

    scaled_bounds = {}
    j_base = joint_defaults.get('', {})
    a_base = act_defaults.get('', {})
    for name in joint_names:
        j_node = joints[name]
        j_eff = dict(j_base)
        j_cls = joint_class.get(name, '')
        if j_cls and j_cls in joint_defaults:
            j_eff.update(joint_defaults[j_cls])
        j_eff.update(j_node.attrib)

        a_node = actuators[name]
        a_eff = dict(a_base)
        a_cls = a_node.get('class') or ''
        if a_cls and a_cls in act_defaults:
            a_eff.update(act_defaults[a_cls])
        a_eff.update(a_node.attrib)

        bounds = []
        if 'actuatorfrcrange' in j_eff and is_limited(j_eff.get('actuatorfrclimited'), True):
            bounds.append(parse_range(j_eff['actuatorfrcrange']))
        if 'forcerange' in a_eff and is_limited(a_eff.get('forcelimited'), True):
            bounds.append(parse_range(a_eff['forcerange']))
        require(bool(bounds), f'Scaled robot joint/actuator {name!r} has no force/torque clamp')
        lo = max(float(b[0]) for b in bounds)
        hi = min(float(b[1]) for b in bounds)
        require(lo < 0.0 < hi, f'Empty intersected torque range for {name!r}')
        a_node.set('forcelimited', 'true')
        a_node.set('forcerange', fmt([lo, hi]))
        scaled_bounds[name] = [lo, hi]
    return scaled_bounds


def robot_scene(inputs, output, hand_products):
    """Compose all configured hands as XML; native compilation happens once downstream."""
    from .area_contact_profile import (
        apply_sharpa_area_contact_to_tree,
        enforce_area_patch_condim6,
        ensure_multiccd_disabled,
        normalize_physics_contact_profile,
    )
    from .embodiment import RobotEmbodimentSpec
    from .surface_solver import apply_robot_surface_materials, validate_native_options
    embodiment=RobotEmbodimentSpec.from_dict(inputs.document['robot_embodiment'])
    folder=output/'model_source';folder.mkdir();asset_dir=folder/'assets';asset_dir.mkdir()
    assembled=ET.Element('mujoco',model='rgb_reference_scene')
    ET.SubElement(assembled,'compiler',angle='radian')
    physics=inputs.document['physics']
    contact_profile = normalize_physics_contact_profile(
        physics.get('physics_contact_profile') or embodiment.physics_contact_profile
    )
    validate_native_options(physics.get('native_options'))
    ET.SubElement(assembled,'option',**{k:str(v) for k,v in physics['native_options'].items()})
    if contact_profile == 'sharpa_area_contact_v1':
        ensure_multiccd_disabled(assembled)
        embodiment = RobotEmbodimentSpec.from_dict(dict(embodiment.to_dict(), physics_contact_profile=contact_profile))
    elif contact_profile == 'sharpa_se_pyrua_r49.v1':
        from hardware.profile_loader import apply_solver_defaults_to_tree
        apply_solver_defaults_to_tree(assembled, profile_id='sharpa_se_pyrua_r49.v1')
        embodiment = RobotEmbodimentSpec.from_dict(dict(embodiment.to_dict(), physics_contact_profile=contact_profile))
    for tag in ('default','asset','worldbody','contact','equality','actuator'):
        ET.SubElement(assembled,tag)
    sources = {}
    names_by_kind = {kind: {} for kind in ('geom', 'site')}
    for side in inputs.document['hands']:
        spec = inputs.document['robots_by_hand'][side]
        source = inputs.artifact(spec['model'], generated=False)
        text = source.read_text()
        require('<!DOCTYPE' not in text and '<!ENTITY' not in text, 'External XML declarations forbidden')
        tree = ET.fromstring(text)
        require(not tree.findall('.//include'), 'Fixed robot XML must be self-contained with explicit mesh assets')
        sources[side] = source, tree
        for kind in names_by_kind:
            names_by_kind[kind][side] = {node.get('name') for node in tree.iter(kind) if node.get('name')}
    shared = {kind: set.intersection(*by_side.values()) if len(by_side) == 2 else set()
              for kind, by_side in names_by_kind.items()}
    records={}
    for side in inputs.document['hands']:
        joint_names=hand_products[side]['joint_names']
        spec = inputs.document['robots_by_hand'][side]
        source, tree = sources[side]
        actual_side, configured_hand = embodiment.hand_for_root(spec['root_body'])
        require(actual_side == side, 'Configured hand root differs')
        renames = {kind: {name: side+'__'+name for name in names} for kind, names in shared.items()}
        for node in tree.iter():
            old_name = node.get('name')
            if old_name in renames.get(node.tag, {}):
                node.set('name', renames[node.tag][old_name])
            for key, kind in (('geom', 'geom'), ('geom1', 'geom'), ('geom2', 'geom'),
                              ('site', 'site'), ('refsite', 'site'), ('site1', 'site'), ('site2', 'site'),
                              ('cranksite', 'site'), ('slidersite', 'site'), ('sidesite', 'site'),
                              ('objname', node.get('objtype')), ('refname', node.get('reftype'))):
                value = node.get(key)
                if value in renames.get(kind, {}):
                    node.set(key, renames[kind][value])
        for surface in configured_hand['contact_surfaces'].values():
            for link in (surface,*surface.get('collision_links',{}).values()):
                link['collision_geom_names'] = [
                    renames['geom'].get(name, name) for name in link['collision_geom_names']
                ]
        if 'keypoint_sites' in spec:
            spec['keypoint_sites'] = {
                key: renames['site'].get(name, name) for key, name in spec['keypoint_sites'].items()
            }
        world = tree.find('worldbody'); compiler = tree.find('compiler')
        require(world is not None, 'Robot worldbody absent')
        bodies = world.findall('body')
        require(len(bodies) == 1 and bodies[0].get('name') == spec['root_body'],
                'Fixed robot input must contain only the configured robot, not an episode scene')
        root = bodies[0]
        require(not list(world.findall('geom')) and not list(tree.iter('plugin')), 'Episode world geometry/plugin in robot preset')
        require(tree.find('equality') is None or len(tree.find('equality')) == 0, 'Unexpected robot equality constraints')
        robot_assets = {}
        for node in tree.findall('./asset/*'):
            if 'file' not in node.attrib:
                continue
            kind = 'texturedir' if node.tag == 'texture' else 'meshdir'
            prefix = compiler.get(kind, compiler.get('assetdir', '')) if compiler is not None else ''
            path = (source.parent / prefix / node.get('file')).resolve()
            require(path.is_relative_to(source.parent), 'Robot dependency outside fixed asset directory')
            dest = copy_asset(path, asset_dir); robot_assets[str(path)] = sha(path)
            node.set('file', 'assets/' + dest.name)
        if compiler is None:
            compiler = ET.SubElement(tree, 'compiler', angle='radian')
        for name in ('meshdir', 'texturedir', 'assetdir'):
            compiler.attrib.pop(name, None)
        joints = {j.get('name'): j for j in root.iter('joint') if j.get('name')}
        actuators = {a.get('joint'): a for a in tree.findall('./actuator/*')}
        require(set(joint_names) == set(actuators) == set(configured_hand['joint_actuator_map']),
                'Robot actuator joint set differs from retarget output or embodiment')
        ranges = []; actuator_names = []; normalized = []
        degrees = compiler.get('angle', 'degree') == 'degree'
        for name in joint_names:
            require(name in joints and 'range' in joints[name].attrib, 'Explicit named robot joint range required')
            limits = np.fromstring(joints[name].get('range'), sep=' ')
            require(limits.shape == (2,) and np.isfinite(limits).all(), 'Malformed joint limits')
            if degrees:
                limits = np.deg2rad(limits)
            ranges.append(limits)
            a = actuators[name]
            if a.tag == 'general':
                gain = np.fromstring(a.get('gainprm', ''), sep=' ')
                bias = np.fromstring(a.get('biasprm', ''), sep=' ')
                require(gain.shape == (1,) and gain[0] > 0 and bias.shape == (3,) and
                        bias[0] == 0 and bias[1] == -gain[0] and bias[2] > 0,
                        'Unsupported fixed actuator format: ' + name)
                normalized.append({'joint': name, 'kp': float(gain[0]), 'dampratio': float(bias[2])})
                a.tag = 'position'; a.attrib.pop('gainprm'); a.attrib.pop('biasprm')
                a.set('kp', fmt(gain)); a.set('dampratio', fmt([bias[2]]))
            require(a.tag == 'position', 'Only explicit fixed position actuators supported')
            configured_actuator = configured_hand['joint_actuator_map'][name]
            require(a.get('name', name) == configured_actuator, 'Robot actuator name differs from embodiment')
            a.set('name', configured_actuator); actuator_names.append(configured_actuator)
        torque_scale = (spec.get('limits') or {}).get('torque_scale', 1.0)
        scaled_torques = _apply_robot_torque_scale(tree, root, joints, actuators, joint_names, torque_scale)
        require(not root.findall('joint'), 'Robot root must have no fixed root hinge/slide joints')
        if root.find('freejoint') is None:
            ET.SubElement(root, 'freejoint', name=side+'_free')
        for i, geom in enumerate(root.iter('geom')):
            if not geom.get('name'):
                geom.set('name', f'{side}_robot_geom_{i:03d}')
        driver = side+'_wrist_driver'
        driver_body = ET.SubElement(world, 'body', name=driver, mocap='true')
        drive_mode = embodiment.wrist_drive_mode()
        wrist_actuator_specs = []
        wrist_site = None
        driver_site = None
        weld = None
        if drive_mode == 'site_position_6dof':
            wrist_site = side + '_wrist_site'
            driver_site = side + '_wrist_driver_site'
            # Strict identity site quat="1 0 0 0" ensures CPU/mujoco_warp 0.0.2 SO(3) parity (<1e-15).
            ET.SubElement(driver_body, 'site', name=driver_site, pos='0 0 0', quat='1 0 0 0')
            ET.SubElement(root, 'site', name=wrist_site, pos='0 0 0', quat='1 0 0 0')
            if embodiment.wrist_drive['gravity_compensation']:
                for body_el in root.iter('body'):
                    body_el.set('gravcomp', '1')
            wrist_actuator_specs = embodiment.wrist_drive_actuator_specs(side, wrist_site, driver_site)
        else:
            weld = side + '_wrist_weld'
            equality = tree.find('equality')
            if equality is None:
                equality = ET.SubElement(tree, 'equality')
            ET.SubElement(equality, 'weld', name=weld, body1=driver, body2=spec['root_body'], **embodiment.weld_attributes())
        option = tree.find('option')
        if option is None:
            option = ET.SubElement(tree, 'option')
        option.set('timestep', fmt([spec['physics_dt_s']]))
        added_area_pads = []
        if contact_profile == 'sharpa_area_contact_v1':
            added_area_pads = apply_sharpa_area_contact_to_tree(root, side, configured_hand, fmt)
            apply_robot_surface_materials(tree, root, physics, embodiment.pad_geom_names_for_hand(side), fmt)
            if added_area_pads:
                enforce_area_patch_condim6(root, added_area_pads)
        elif contact_profile == 'sharpa_se_pyrua_r49.v1':
            from hardware.profile_loader import (
                ELASTOMER_MESH_NAMES,
                apply_hardware_profile_to_tree,
                resolve_sharpa_elastomer_stl_paths,
            )
            stl_paths = resolve_sharpa_elastomer_stl_paths(physics.get('sharpa_assets_root'))
            asset_section = tree.find('asset')
            if asset_section is None:
                asset_section = ET.SubElement(tree, 'asset')
            existing_meshes = {m.get('name'): m for m in asset_section.findall('mesh') if m.get('name')}
            for key, mesh_name in ELASTOMER_MESH_NAMES.items():
                stl_src = stl_paths[key]
                dest = copy_asset(stl_src, asset_dir)
                robot_assets[str(stl_src)] = sha(stl_src)
                if mesh_name in existing_meshes:
                    existing_meshes[mesh_name].set('file', 'assets/' + dest.name)
                else:
                    ET.SubElement(asset_section, 'mesh', {'name': mesh_name, 'file': 'assets/' + dest.name})
            apply_robot_surface_materials(tree, root, physics, embodiment.pad_geom_names_for_hand(side), fmt)
            apply_hardware_profile_to_tree(
                tree,
                profile_id='sharpa_se_pyrua_r49.v1',
                sides=(side,),
                assets_root=physics.get('sharpa_assets_root'),
                base_dir=asset_dir.parent,
                apply_solver_defaults=False,
            )
            for digit_name in ('thumb', 'index', 'middle', 'ring', 'pinky'):
                configured_hand['contact_surfaces'][digit_name].pop('pad_collision_geom_names', None)
            ranges = [np.fromstring(joints[name].get('range'), sep=' ') for name in joint_names]
            scaled_torques = {
                name: np.fromstring(actuators[name].get('forcerange'), sep=' ').tolist()
                for name in joint_names
                if actuators[name].get('forcerange')
            }
        else:
            apply_robot_surface_materials(tree, root, physics, embodiment.pad_geom_names_for_hand(side), fmt)
        for node in list(tree.findall('keyframe')):
            tree.remove(node)
        require(compiler.get('angle', 'degree') == 'radian', 'Robot XML must declare radians')
        classes = {e.get('class') for e in tree.iter('default') if e.get('class')}
        asset_nodes = set(tree.findall('./asset/*'))
        assets = {e.get('name') for e in asset_nodes if e.get('name')}
        asset_names = {name: side+'__'+name for name in assets}
        for node in tree.iter():
            for key,value in list(node.attrib.items()):
                if key in ('class','childclass') and value in classes:
                    node.set(key,side+'__'+value)
                elif key in ('mesh','texture','material') and value in assets:
                    node.set(key,asset_names[value])
            if node in asset_nodes and node.get('name') in assets:
                node.set('name',asset_names[node.get('name')])
        default = tree.find('default')
        if default is not None:
            default.set('class',side+'__base')
            if 'childclass' not in root.attrib: root.set('childclass',side+'__base')
            for actuator in tree.findall('./actuator/*'):
                if 'class' not in actuator.attrib: actuator.set('class',side+'__base')
            assembled.find('default').append(default)
        for tag in ('asset','worldbody','contact','equality','actuator','sensor','tendon'):
            section=tree.find(tag)
            if section is not None:
                destination=assembled.find(tag)
                if destination is None: destination=ET.SubElement(assembled,tag)
                destination.extend(list(section))
        # Append 6-DoF site+refsite wrist actuators directly on assembled <actuator>
        # so they never inherit finger <default class="{side}__base"> (dampratio/ctrllimited).
        if wrist_actuator_specs:
            act_dest = assembled.find('actuator')
            for attrs in wrist_actuator_specs:
                ET.SubElement(act_dest, 'position', **attrs)
        free=root.find('freejoint')
        require(free is not None, 'Floating hand root required')
        rec = dict(fixed_model=ref(source),fixed_assets=robot_assets,
            actuator_format_normalization=normalized,wrist_driver=driver,wrist_weld=weld,
            wrist_drive_mode=drive_mode,
            free_joint=free.get('name'),root_body=spec['root_body'],
            joint_names=list(joint_names),actuator_names=actuator_names,joint_ranges=np.asarray(ranges).tolist())
        if wrist_actuator_specs:
            rec['wrist_actuator_names'] = [s['name'] for s in wrist_actuator_specs]
            rec['wrist_site'] = wrist_site
            rec['wrist_driver_site'] = driver_site
        if scaled_torques:
            rec['torque_scale'] = float(torque_scale)
            rec['scaled_finger_forcerange_nm'] = scaled_torques
        records[side] = rec
    inputs.document['robot_embodiment'] = embodiment.to_dict()
    return assembled,folder,records


def position_control_limits(model, joint_names, actuator_names):
    """Read the exact executable intersection in the named control order."""
    joints = [model.joint(name).id for name in joint_names]
    actuators = [model.actuator(name).id for name in actuator_names]
    require(np.array_equal(model.actuator_trnid[actuators, 0], joints), 'Position actuator joint mapping differs')
    limits = np.column_stack((
        np.maximum(model.jnt_range[joints, 0], model.actuator_ctrlrange[actuators, 0]),
        np.minimum(model.jnt_range[joints, 1], model.actuator_ctrlrange[actuators, 1]),
    ))
    require(np.isfinite(limits).all() and np.all(limits[:, 0] < limits[:, 1]), 'Invalid native control interval')
    return limits


def compile_robot_limits(scene, hand_joint_names, output):
    """Use the formal robot composer before RGB IK, without scene entities or simulation."""
    import mujoco
    document = dict(scene, hands=list(hand_joint_names), run_root=str(output))
    document['robots_by_hand'] = {
        side: dict(scene['robots_by_hand'][side], model=(
            ref(scene['robots_by_hand'][side]['model'])
            if isinstance(scene['robots_by_hand'][side]['model'], str)
            else scene['robots_by_hand'][side]['model']))
        for side in hand_joint_names
    }
    inputs = Inputs(document, output)
    tree, folder, records = robot_scene(inputs, output, {
        side: {'joint_names': names} for side, names in hand_joint_names.items()
    })
    model_path = folder/'robot_limits.xml'
    ET.ElementTree(tree).write(model_path, encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(model_path))
    return {
        side: (position_control_limits(model, record['joint_names'], record['actuator_names']), record['fixed_model'])
        for side, record in records.items()
    }


def obj_vertices(path):
    rows = [list(map(float, line.split()[1:4])) for line in Path(path).read_text().splitlines() if line.startswith('v ')]
    v = np.asarray(rows, float)
    require(v.ndim == 2 and v.shape[1] == 3 and len(v) >= 4 and np.isfinite(v).all(), 'Invalid OBJ vertices')
    return v


def check_initial_support(inputs, products):
    """Check openings grounded to the registered plane using canonical phase support."""
    plane = products['support_plane_world']
    support = products['semantic_plane_entity']
    phases = products['phase_interaction_contract']['entities']
    report = dict(check='grounded_initial_support', support_entity=support,
                  support_plane_world=None if plane is None else plane.tolist(), entities=[])
    if support is None:
        return report
    fit = products['fit']
    ids = list(map(str, fit['object_ids']))
    for entity, track in phases.items():
        if support not in track[0]['support_entities']:
            continue
        name = inputs.document['entities'][entity]['asset_id']
        pose = fit['T_world_object'][ids.index(name), 0]
        vertices = products['semantic_vertices'][entity] @ pose[:3, :3].T + pose[:3, 3]
        signed = vertices @ plane[:3] + plane[3]
        report['entities'].append(dict(entity=entity, asset_id=name,
            signed_distance_range_estimated_m=[float(signed.min()), float(signed.max())],
            entire_mesh_below_support=bool(np.all(signed < 0.))))
    if any(item['entire_mesh_below_support'] for item in report['entities']):
        raise ConversionQualityError(report)
    return report


COLLISION_CACHE_DIR_ENV = 'SPLINE_COLLISION_CACHE_DIR'
_COACD_KEY_LOCKS_GUARD = threading.Lock()
_COACD_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_COACD_DEFAULTS_CACHE: dict[tuple[str, int, int], dict] = {}
_UNSET = object()


def _canonical_json_sha256(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _extract_official_coacd_signature(official_path):
    """Extract literal defaults and accepted keyword names of `coacd_convex_decomp` via AST.

    Mirrors `coacd_worker._filter_params_for_callable` without importing CoACD so cache keys
    and `effective_parameters` validation remain strictly identical across cold/warm/shared runs.
    """
    path = Path(official_path)
    if not path.is_file():
        return {}, None, False
    try:
        st = path.stat()
    except OSError:
        return {}, None, False
    cache_id = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _COACD_DEFAULTS_CACHE.get(cache_id)
    if cached is not None:
        return copy.deepcopy(cached)
    defaults = {}
    accepted = None
    has_var_kw = False
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'coacd_convex_decomp':
                pos_args = list(node.args.posonlyargs) + list(node.args.args)
                pos_defaults = list(node.args.defaults)
                offset = len(pos_args) - len(pos_defaults)
                for arg, default_node in zip(pos_args[offset:], pos_defaults, strict=True):
                    try:
                        defaults[arg.arg] = ast.literal_eval(default_node)
                    except (ValueError, SyntaxError):
                        continue
                for arg, default_node in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                    if default_node is not None:
                        try:
                            defaults[arg.arg] = ast.literal_eval(default_node)
                        except (ValueError, SyntaxError):
                            continue
                has_var_kw = node.args.kwarg is not None
                accepted = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
                break
    except (OSError, SyntaxError, ValueError):
        defaults = {}
        accepted = None
        has_var_kw = False
    result = (defaults, accepted, has_var_kw)
    _COACD_DEFAULTS_CACHE[cache_id] = copy.deepcopy(result)
    return result


def _extract_official_coacd_defaults(official_path):
    """Extract literal default arguments of `coacd_convex_decomp` via AST without importing CoACD."""
    defaults, _, _ = _extract_official_coacd_signature(official_path)
    return defaults


def _effective_coacd_parameters(module_root, parameters):
    official = Path(module_root) / 'retargeting/pipeline/decompose_mesh.py'
    defaults, accepted, has_var_kw = _extract_official_coacd_signature(official)
    effective = dict(defaults)
    raw_params = parameters or {}
    if accepted is not None and not has_var_kw:
        filtered = {k: v for k, v in raw_params.items() if k in accepted}
    else:
        filtered = dict(raw_params)
    effective.update(filtered)
    return effective, _canonical_json_sha256(effective)


def _read_dist_info_version(metadata_path):
    try:
        for line in Path(metadata_path).read_text(encoding='utf-8', errors='replace').splitlines():
            if not line.strip():
                break
            if line.lower().startswith('version:'):
                version = line.split(':', 1)[1].strip()
                if version:
                    return version
    except OSError:
        return None
    return None


def _resolve_coacd_version(config, base=None):
    """Resolve installed `coacd` version for the worker interpreter without spawning a subprocess."""
    configured_python = (config or {}).get('python')
    if configured_python:
        # Preserve venv symlink spelling so we inspect the venv's own site-packages.
        py_path = Path(configured_python)
        if not py_path.is_absolute() and base is not None:
            py_path = Path(base) / py_path
        venv_root = py_path.parent.parent
        candidates = []
        for lib_name in ('lib', 'lib64'):
            lib_dir = venv_root / lib_name
            if not lib_dir.is_dir():
                continue
            for pattern in (
                'python*/site-packages/coacd-*.dist-info/METADATA',
                'python*/site-packages/coacd.dist-info/METADATA',
                'python*/dist-packages/coacd-*.dist-info/METADATA',
                'python*/dist-packages/coacd.dist-info/METADATA',
            ):
                candidates.extend(sorted(lib_dir.glob(pattern)))
        for metadata_path in candidates:
            version = _read_dist_info_version(metadata_path)
            if version:
                return version
        return None
    try:
        return importlib.metadata.version('coacd')
    except importlib.metadata.PackageNotFoundError:
        return None


def resolve_collision_cache_root(inputs):
    """Resolve persistent shared collision cache directory across runs.

    Precedence:
    1. `SPLINE_COLLISION_CACHE_DIR` environment variable (if non-empty).
    2. Explicit `inputs.document['collision_cache_root']`.
    3. When `inputs.run_root` lives under a `runs/` directory, the workspace sibling
       `<runs_parent>/.coacd_cache` (if already present) or `<runs_parent>/.collision_cache`.
    4. Otherwise `None` (local `run_root/.coacd_cache` only, preserving unit-test isolation).
    """
    env_dir = os.environ.get(COLLISION_CACHE_DIR_ENV)
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip()).expanduser().resolve()
    shared_root = (inputs.document or {}).get('collision_cache_root')
    if shared_root:
        return inputs.resolve(shared_root)
    run_root = Path(inputs.run_root).resolve()
    for ancestor in (run_root, *run_root.parents):
        if ancestor.name == 'runs' and ancestor.parent != ancestor:
            existing_legacy = ancestor.parent / '.coacd_cache'
            if existing_legacy.is_dir():
                return existing_legacy.resolve()
            return (ancestor.parent / '.collision_cache').resolve()
    return None


@contextlib.contextmanager
def _coacd_shared_entry_lock(entry):
    """Coordinate concurrent threads and processes targeting the same shared cache key."""
    if entry is None:
        yield
        return
    entry = Path(entry).resolve()
    lock_key = (str(entry.parent), entry.name)
    with _COACD_KEY_LOCKS_GUARD:
        thread_lock = _COACD_KEY_LOCKS.setdefault(lock_key, threading.Lock())
    with thread_lock:
        locks_dir = entry.parent / '.locks'
        locks_dir.mkdir(parents=True, exist_ok=True)
        lock_file = locks_dir / (entry.name + '.lock')
        try:
            import fcntl
        except ImportError:
            fcntl = None
        with lock_file.open('a+') as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle, fcntl.LOCK_UN)


def _validate_coacd_receipt_and_parts(
    receipt,
    base_folder,
    asset,
    module_root,
    parameters,
    schema,
    *,
    effective_parameters=None,
    official_source_sha256=None,
    coacd_version=None,
    relative_part_names=False,
    strict_fresh=False,
):
    require(isinstance(receipt, dict), 'CoACD receipt must be a JSON object')
    require(receipt.get('schema') == schema and receipt.get('status') == 'complete',
            'CoACD receipt is incomplete')
    input_mesh = receipt.get('input_mesh')
    require(isinstance(input_mesh, dict) and input_mesh.get('sha256') == asset['sha256'],
            'CoACD receipt input/parameter binding mismatch')
    if strict_fresh:
        require(receipt.get('module_root') == str(module_root) and receipt.get('parameters') == parameters,
                'CoACD receipt input/parameter binding mismatch')
    else:
        official_rec = receipt.get('official_source')
        if official_source_sha256 is not None and isinstance(official_rec, dict) and official_rec.get('sha256') is not None:
            require(official_rec.get('sha256') == official_source_sha256,
                    'Cached CoACD receipt official_source mismatch')
        else:
            require(receipt.get('module_root') == str(module_root),
                    'Cached CoACD receipt input/parameter binding mismatch')
        rec_effective = receipt.get('effective_parameters')
        if effective_parameters is not None and isinstance(rec_effective, dict):
            require(_canonical_json_sha256(rec_effective) == _canonical_json_sha256(effective_parameters),
                    'Cached CoACD receipt effective_parameters mismatch')
        else:
            require(receipt.get('parameters') == parameters,
                    'Cached CoACD receipt input/parameter binding mismatch')
        if coacd_version is not None:
            rec_env = receipt.get('environment')
            require(isinstance(rec_env, dict) and rec_env.get('coacd_version') == coacd_version,
                    'Cached CoACD receipt coacd_version mismatch')
    raw_parts = receipt.get('parts')
    require(isinstance(raw_parts, list) and bool(raw_parts), 'Empty new CoACD decomposition')
    if 'part_count' in receipt:
        require(receipt['part_count'] == len(raw_parts), 'CoACD receipt part_count mismatch')
    base_resolved = Path(base_folder).resolve()
    parts = []
    for item in raw_parts:
        require(isinstance(item, dict) and isinstance(item.get('path'), str) and isinstance(item.get('sha256'), str),
                'Malformed CoACD receipt part entry')
        name = item['path']
        if relative_part_names:
            part = (base_resolved / name).resolve()
            require(Path(name).name == name and part.parent == base_resolved and part.suffix == '.obj'
                    and part.is_file() and part.stat().st_size > 0 and sha(part) == item['sha256']
                    and part not in parts, 'Cached CoACD part path or checksum mismatch')
        else:
            part = Path(name).resolve()
            require(part.is_relative_to(base_resolved) and part.is_file() and part.stat().st_size > 0,
                    'CoACD output part lies outside the new output or is empty')
            require(part not in parts and sha(part) == item['sha256'],
                    'CoACD output part hash mismatch or duplicate')
        parts.append(part)
    return parts


def _quarantine_corrupted_cache_entry(entry):
    entry = Path(entry).resolve()
    if not entry.exists():
        return
    try:
        with tempfile.TemporaryDirectory(prefix='.coacd-corrupt-', dir=entry.parent) as work:
            target = Path(work) / 'discard'
            entry.rename(target)
    except OSError:
        shutil.rmtree(entry, ignore_errors=True)


def restore_cached_coacd(
    entry,
    folder,
    visual,
    asset,
    module_root,
    parameters,
    schema,
    *,
    effective_parameters=None,
    official_source_sha256=None,
    coacd_version=None,
):
    entry = Path(entry).resolve()
    folder = Path(folder).resolve()
    try:
        receipt = read_json(entry / 'RECEIPT.json')
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ConversionError(f'Corrupted cached CoACD receipt at {entry}: {exc}') from exc
    parts = _validate_coacd_receipt_and_parts(
        receipt,
        entry,
        asset,
        module_root,
        parameters,
        schema,
        effective_parameters=effective_parameters,
        official_source_sha256=official_source_sha256,
        coacd_version=coacd_version,
        relative_part_names=True,
        strict_fresh=False,
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=folder.parent) as work:
        staging = Path(work) / 'entry'
        staging.mkdir()
        restored_receipt = copy.deepcopy(receipt)
        for part, item in zip(parts, restored_receipt['parts'], strict=True):
            target_stage = staging / part.name
            shutil.copyfile(part, target_stage)
            item['path'] = str(folder / part.name)
        restored_receipt['input_mesh'] = ref(visual)
        restored_receipt['module_root'] = str(module_root)
        restored_receipt['parameters'] = copy.deepcopy(parameters)
        dump(staging / 'RECEIPT.json', restored_receipt)
        staging.rename(folder)


def publish_cached_coacd(entry, receipt, paths, *, replace_corrupted=False):
    entry = Path(entry).resolve()
    entry.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.coacd-', dir=entry.parent) as work:
        staging = Path(work) / 'entry'
        staging.mkdir()
        cache_receipt = copy.deepcopy(receipt)
        for path, item in zip(paths, cache_receipt['parts'], strict=True):
            shutil.copyfile(path, staging / path.name)
            item['path'] = path.name
        dump(staging / 'RECEIPT.json', cache_receipt)
        if replace_corrupted and entry.exists():
            stale = Path(work) / 'stale'
            try:
                entry.rename(stale)
            except FileNotFoundError:
                pass
        try:
            staging.rename(entry)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not entry.is_dir():
                raise


def resolve_coacd_workers(max_workers=None):
    """Resolve bounded parallel CoACD worker count (default min(4, max(1, cpus // 2)))."""
    if max_workers is None:
        env_value = os.environ.get('TRAJECTORY_COACD_WORKERS')
        if env_value is not None and env_value.strip():
            try:
                max_workers = int(env_value.strip())
            except ValueError as exc:
                raise ConversionError(
                    f'TRAJECTORY_COACD_WORKERS must be a positive integer, got {env_value!r}'
                ) from exc
        else:
            max_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
    require(type(max_workers) is int and max_workers >= 1,
            f'CoACD worker count must be a positive integer, got {max_workers!r}')
    return max_workers


def resolve_coacd_omp_threads(active_workers=1, *, cpu_count=None, max_threads_per_worker=None):
    """Compute per-worker OpenMP thread cap (`max(1, min(cap, cpus // active_workers))`)."""
    from . import coacd_worker
    cap = coacd_worker.DEFAULT_MAX_OMP_THREADS if max_threads_per_worker is None else max_threads_per_worker
    try:
        return coacd_worker.resolve_omp_num_threads(
            active_workers,
            cpu_count=cpu_count,
            max_threads_per_worker=cap,
        )
    except ValueError as exc:
        raise ConversionError(str(exc)) from exc


def coacd_cache_key(
    input_mesh_sha256,
    official_source_sha256,
    canonical_effective_parameters_sha256,
    coacd_version,
    *,
    schema=None,
    policy_tag=None,
):
    """Content-addressed CoACD cache key bound strictly to mesh, official source, effective params, and CoACD version."""
    from . import coacd_worker
    payload = dict(
        input_mesh_sha256=input_mesh_sha256,
        official_source_sha256=official_source_sha256,
        canonical_effective_parameters_sha256=canonical_effective_parameters_sha256,
        coacd_version=coacd_version,
        part_schema=coacd_worker.SCHEMA if schema is None else schema,
    )
    if policy_tag is not None:
        payload['policy_tag'] = policy_tag
    return _canonical_json_sha256(payload)


def _coacd_cache_key(config, asset, module_root, parameters, schema, exporter_file=None, *, base=None, policy_tag=None):
    del exporter_file  # Cache key stays stable across non-geometric worker refactors.
    official = Path(module_root) / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = sha(official) if official.is_file() else None
    _, effective_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_version = _resolve_coacd_version(config, base=base)
    return coacd_cache_key(
        asset['sha256'],
        official_sha,
        effective_params_sha,
        coacd_version,
        schema=schema,
        policy_tag=policy_tag,
    )


def _obj_complexity_key(path):
    """Return (size_bytes, face_count) so larger/heavier OBJ meshes start first."""
    p = Path(path)
    raw = p.read_bytes()
    face_count = raw.count(b'\nf ') + (1 if raw.startswith(b'f ') else 0)
    return len(raw), face_count


def _try_reuse_local_coacd_cache(
    inputs,
    cache_path,
    asset,
    module_root,
    parameters,
    schema,
    *,
    effective_parameters,
    official_source_sha256,
    coacd_version,
):
    if not cache_path.is_file():
        return None
    try:
        pointer = read_json(cache_path)
        receipt_path = inputs.artifact(pointer, generated=False)
        receipt = read_json(receipt_path)
        folder = receipt_path.parent
        paths = _validate_coacd_receipt_and_parts(
            receipt,
            folder,
            asset,
            module_root,
            parameters,
            schema,
            effective_parameters=effective_parameters,
            official_source_sha256=official_source_sha256,
            coacd_version=coacd_version,
            relative_part_names=False,
            strict_fresh=False,
        )
        return folder, receipt_path, receipt, paths
    except (ConversionError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        try:
            cache_path.unlink()
        except OSError:
            pass
        return None


def _run_single_coacd_pass(
    inputs,
    config,
    visual,
    asset,
    folder,
    parameters,
    *,
    active_workers=1,
    omp_num_threads=None,
    exact_seam_weld=False,
    direct_coacd_preprocess_mode=None,
    direct_coacd_extra=None,
    policy_tag=None,
):
    from . import coacd_worker
    SCHEMA, decompose = coacd_worker.SCHEMA, coacd_worker.decompose
    module_root = inputs.resolve(config['module_root'])
    folder = Path(folder).resolve()
    require(not folder.exists(), 'Collision output must be new')
    official = module_root / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = sha(official) if official.is_file() else None
    effective_parameters, effective_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_version = _resolve_coacd_version(config, base=inputs.base)
    cache_key = coacd_cache_key(
        asset['sha256'],
        official_sha,
        effective_params_sha,
        coacd_version,
        schema=SCHEMA,
        policy_tag=policy_tag,
    )
    cache_path = inputs.run_root / '.coacd_cache' / (cache_key + '.json')
    shared_dir = resolve_collision_cache_root(inputs)
    entry = shared_dir / cache_key if shared_dir is not None else None

    local_hit = _try_reuse_local_coacd_cache(
        inputs,
        cache_path,
        asset,
        module_root,
        parameters,
        SCHEMA,
        effective_parameters=effective_parameters,
        official_source_sha256=official_sha,
        coacd_version=coacd_version,
    )
    reused = local_hit is not None
    from_shared = False
    if reused:
        folder, receipt_path, receipt, paths = local_hit
        require(sha(visual) == asset['sha256'], 'Final collision input changed during decomposition')
    else:
        with _coacd_shared_entry_lock(entry):
            corrupted_shared = False
            if entry is not None and entry.is_dir():
                try:
                    restore_cached_coacd(
                        entry,
                        folder,
                        visual,
                        asset,
                        module_root,
                        parameters,
                        SCHEMA,
                        effective_parameters=effective_parameters,
                        official_source_sha256=official_sha,
                        coacd_version=coacd_version,
                    )
                    from_shared = True
                except (ConversionError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    corrupted_shared = True
                    shutil.rmtree(folder, ignore_errors=True)
                    _quarantine_corrupted_cache_entry(entry)
            if not from_shared:
                if omp_num_threads is None:
                    resolved_omp = resolve_coacd_omp_threads(active_workers)
                else:
                    require(type(omp_num_threads) is int and omp_num_threads >= 1,
                            f'omp_num_threads must be a positive integer, got {omp_num_threads!r}')
                    resolved_omp = omp_num_threads
                if config.get('python'):
                    python = Path(config['python'])
                    if not python.is_absolute():
                        python = inputs.base/python
                    argv = [str(python), '-B', str(Path(__file__).with_name('coacd_worker.py')),
                            '--mesh', str(visual), '--mesh-sha256', asset['sha256'],
                            '--module-root', str(module_root), '--parameters-json', json.dumps(parameters), '--output', str(folder)]
                    if exact_seam_weld:
                        argv.append('--exact-seam-weld')
                    if direct_coacd_preprocess_mode is not None:
                        argv.extend(['--direct-coacd-preprocess-mode', str(direct_coacd_preprocess_mode)])
                    if direct_coacd_extra:
                        argv.extend(['--direct-coacd-extra-json', json.dumps(direct_coacd_extra, sort_keys=True)])
                    log_path = folder.with_name(folder.name + '.log')
                    child_env, _ = coacd_worker.worker_subprocess_env(
                        os.environ,
                        omp_num_threads=resolved_omp,
                    )
                    with log_path.open('x') as log:
                        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False, env=child_env)
                    require(completed.returncode == 0, 'CoACD worker failed; inspect ' + str(log_path))
                else:
                    if exact_seam_weld or direct_coacd_preprocess_mode is not None or direct_coacd_extra is not None:
                        decompose(
                            visual,
                            asset['sha256'],
                            module_root,
                            parameters,
                            folder,
                            exact_seam_weld=exact_seam_weld,
                            direct_coacd_preprocess_mode=direct_coacd_preprocess_mode,
                            direct_coacd_extra=direct_coacd_extra,
                        )
                    else:
                        decompose(visual, asset['sha256'], module_root, parameters, folder)
            require(sha(visual) == asset['sha256'], 'Final collision input changed during decomposition')
            receipt_path = folder/'RECEIPT.json'
            receipt = read_json(receipt_path)
            paths = _validate_coacd_receipt_and_parts(
                receipt,
                folder,
                asset,
                module_root,
                parameters,
                SCHEMA,
                effective_parameters=effective_parameters,
                official_source_sha256=official_sha,
                coacd_version=coacd_version,
                relative_part_names=False,
                strict_fresh=not from_shared,
            )
            if entry is not None and not from_shared:
                publish_cached_coacd(entry, receipt, paths, replace_corrupted=corrupted_shared)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.binding-', dir=cache_path.parent) as work:
            temporary = Path(work) / 'receipt.json'
            dump(temporary, ref(receipt_path))
            temporary.replace(cache_path)
    meta = {
        'method': 'coacd_convex_decomp',
        'parameters': parameters,
        'source_visual': ref(visual),
        'receipt': ref(receipt_path),
        'reused': reused or from_shared,
        'part_count': len(paths),
        'input_bbox': receipt['input_bbox'],
        'output_bbox': receipt['output_bbox'],
        'environment': receipt.get('environment'),
        'official_source': receipt.get('official_source'),
        'cache_key': cache_key,
        'omp_num_threads': receipt.get('omp_num_threads'),
    }
    return paths, meta


def collision_parts(inputs, products, asset, folder, *, active_workers=1, omp_num_threads=None):
    config = inputs.document['collision']
    visual = inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']})
    if config['method'] == 'provided':
        receipt = read_json(inputs.artifact(config['receipt'], generated=False))
        require(receipt['assets_manifest_sha256'] == sha(products['assets_path']) and
                receipt['source_video_sha256'] == sha(products['video']), 'Collision/source binding')
        entry = receipt['entities'][asset['id']]
        require(entry['visual_asset_sha256'] == asset['sha256'], 'Collision/visual asset binding')
        paths = [inputs.artifact(p, generated=False) for p in entry['parts']]
        require(paths, 'Empty collision decomposition')
        return paths, {'method': 'provided_fresh_decomposition', 'receipt': config['receipt']}
    require(config['method'] == 'coacd', 'Fresh CoACD decomposition required; no hull fallback')
    parameters = copy.deepcopy(config.get('parameters', {}))

    from .collision_fidelity import (
        load_obj_mesh,
        measure_convex_union_bloat,
        resolve_fidelity_escalation_policy,
    )
    policy = resolve_fidelity_escalation_policy(config, document=inputs.document)
    if policy is None:
        return _run_single_coacd_pass(
            inputs,
            config,
            visual,
            asset,
            folder,
            parameters,
            active_workers=active_workers,
            omp_num_threads=omp_num_threads,
        )

    # Opt-in fidelity escalation: audit default pass exterior bloat against contract-derived
    # budget; escalate ONLY high-concavity meshes exceeding budget to isolated hifi pass,
    # keeping strictly better bloat (no regression) and isolated content-addressed cache keys.
    folder = Path(folder).resolve()
    require(not folder.exists(), 'Collision output must be new')
    module_root = inputs.resolve(config['module_root'])
    official = module_root / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = sha(official) if official.is_file() else None
    _, def_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_ver = _resolve_coacd_version(config, base=inputs.base)
    decision_key = _canonical_json_sha256(dict(
        mesh_sha=asset['sha256'],
        official_sha=official_sha,
        default_params_sha=def_params_sha,
        coacd_version=coacd_ver,
        fidelity_policy_sha=policy['policy_sha256'],
    ))
    shared_dir = resolve_collision_cache_root(inputs)
    decision_cache_dir = (shared_dir / '_fidelity_decisions') if shared_dir is not None else (inputs.run_root / '.coacd_cache' / '_fidelity_decisions')
    decision_file = decision_cache_dir / f'{decision_key}.json'

    hifi_params = copy.deepcopy(policy['high_fidelity_parameters'])
    # When direct_coacd_preprocess_mode='off' is active, coacd_worker passes full threshold /
    # max_convex_hull / max_ch_vertex / preprocess_resolution directly to coacd.run_coacd regardless
    # of whether the official wrapper signature accepts all 4 args; bind them explicitly in hifi_tag
    # so changing any direct CoACD knob can never collide with a stale cache entry (P1-A1b).
    direct_params_bound = None
    if policy['use_exact_weld_off_when_strict_watertight']:
        off_defaults = _extract_official_coacd_defaults(official)
        direct_params_bound = dict(
            threshold=float(hifi_params.get('threshold', off_defaults.get('threshold', 0.05))),
            max_convex_hull=int(hifi_params.get('max_convex_hull', off_defaults.get('max_convex_hull', 48))),
            max_ch_vertex=int(hifi_params.get('max_ch_vertex', off_defaults.get('max_ch_vertex', 256))),
            preprocess_resolution=int(hifi_params.get('preprocess_resolution', off_defaults.get('preprocess_resolution', 150))),
        )
    hifi_tag = dict(
        fidelity_tier='high_fidelity',
        exact_seam_weld=bool(policy['exact_seam_weld']),
        direct_coacd_preprocess_mode='off' if policy['use_exact_weld_off_when_strict_watertight'] else None,
        direct_coacd_parameters=direct_params_bound,
        direct_coacd_extra=policy['direct_coacd_extra'] if policy['use_exact_weld_off_when_strict_watertight'] else None,
    )
    def_tag = dict(exact_seam_weld=True) if policy['exact_seam_weld'] else None

    # Warm-run fast path: if prior bloat audit already decided tier for this exact (mesh, policy), go straight there.
    prior_decision = None
    if decision_file.is_file():
        try:
            cand_dec = read_json(decision_file)
            if cand_dec.get('decision_key') == decision_key and cand_dec.get('selected_tier') in ('default', 'high_fidelity'):
                prior_decision = cand_dec
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            prior_decision = None

    if prior_decision is not None:
        if prior_decision['selected_tier'] == 'high_fidelity':
            paths, meta = _run_single_coacd_pass(
                inputs, config, visual, asset, folder, hifi_params,
                active_workers=active_workers, omp_num_threads=omp_num_threads,
                exact_seam_weld=bool(policy['exact_seam_weld']),
                direct_coacd_preprocess_mode='off' if policy['use_exact_weld_off_when_strict_watertight'] else None,
                direct_coacd_extra=policy['direct_coacd_extra'] if policy['use_exact_weld_off_when_strict_watertight'] else None,
                policy_tag=hifi_tag,
            )
        else:
            paths, meta = _run_single_coacd_pass(
                inputs, config, visual, asset, folder, parameters,
                active_workers=active_workers, omp_num_threads=omp_num_threads,
                exact_seam_weld=bool(policy['exact_seam_weld']),
                policy_tag=def_tag,
            )
        meta['fidelity_escalation'] = dict(prior_decision, decision_cache_hit=True)
        return paths, meta

    # Cold path: run default pass in isolated sibling dir (never holding both cache locks simultaneously).
    def_folder = folder.with_name(folder.name + '__default')
    def_paths, def_meta = _run_single_coacd_pass(
        inputs, config, visual, asset, def_folder, parameters,
        active_workers=active_workers, omp_num_threads=omp_num_threads,
        exact_seam_weld=bool(policy['exact_seam_weld']),
        policy_tag=def_tag,
    )
    raw_v, raw_f = load_obj_mesh(visual)
    def_bloat = measure_convex_union_bloat(raw_v, raw_f, def_paths)
    bloat_budget = float(policy['max_surface_bloat_m'])

    selected_tier = 'default'
    chosen_paths, chosen_meta, chosen_folder = def_paths, def_meta, def_folder
    hifi_bloat = None
    hifi_meta = None
    hifi_folder = None
    escalated_attempted = False

    if float(def_bloat['max_bloat_m']) > bloat_budget:
        escalated_attempted = True
        hifi_folder = folder.with_name(folder.name + '__hifi')
        hifi_paths, hifi_meta = _run_single_coacd_pass(
            inputs, config, visual, asset, hifi_folder, hifi_params,
            active_workers=active_workers, omp_num_threads=omp_num_threads,
            exact_seam_weld=bool(policy['exact_seam_weld']),
            direct_coacd_preprocess_mode='off' if policy['use_exact_weld_off_when_strict_watertight'] else None,
            direct_coacd_extra=policy['direct_coacd_extra'] if policy['use_exact_weld_off_when_strict_watertight'] else None,
            policy_tag=hifi_tag,
        )
        hifi_bloat = measure_convex_union_bloat(raw_v, raw_f, hifi_paths)
        # Never regress: accept high-fidelity tier strictly if exterior bloat decreased.
        if float(hifi_bloat['max_bloat_m']) < float(def_bloat['max_bloat_m']):
            selected_tier = 'high_fidelity'
            chosen_paths, chosen_meta, chosen_folder = hifi_paths, hifi_meta, hifi_folder

    # Clean up rejected temporary directory AND any local .coacd_cache pointer targeting it.
    for other_dir, other_meta in ((def_folder, def_meta), (hifi_folder, hifi_meta)):
        if other_dir is not None and other_dir != chosen_folder and other_dir.exists():
            shutil.rmtree(other_dir, ignore_errors=True)
            if isinstance(other_meta, dict) and other_meta.get('cache_key'):
                ptr = inputs.run_root / '.coacd_cache' / f"{other_meta['cache_key']}.json"
                if ptr.is_file():
                    try:
                        rec_ptr = read_json(ptr)
                        rec_path = Path(rec_ptr.get('path', '')).resolve() if isinstance(rec_ptr, dict) and rec_ptr.get('path') else None
                        if rec_path is None or not rec_path.exists():
                            ptr.unlink(missing_ok=True)
                    except (OSError, json.JSONDecodeError, ValueError):
                        ptr.unlink(missing_ok=True)

    # Record decision cache atomically for future warm runs.
    decision_record = {
        'schema': policy['schema'],
        'decision_key': decision_key,
        'selected_tier': selected_tier,
        'bloat_budget_m': bloat_budget,
        'bloat_budget_basis': policy['bloat_budget_basis'],
        'default_max_bloat_m': float(def_bloat['max_bloat_m']),
        'default_p99_bloat_m': float(def_bloat['p99_bloat_m']),
        'default_part_count': int(def_meta['part_count']),
        'escalated_attempted': escalated_attempted,
        'high_fidelity_max_bloat_m': None if hifi_bloat is None else float(hifi_bloat['max_bloat_m']),
        'high_fidelity_p99_bloat_m': None if hifi_bloat is None else float(hifi_bloat['p99_bloat_m']),
        'high_fidelity_part_count': None if hifi_meta is None else int(hifi_meta['part_count']),
        'selected_cache_key': chosen_meta['cache_key'],
        'decision_cache_hit': False,
    }
    try:
        decision_cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.fdec-', dir=decision_cache_dir) as work:
            tmp_f = Path(work) / 'decision.json'
            dump(tmp_f, decision_record)
            tmp_f.replace(decision_file)
    except OSError:
        pass

    chosen_meta['fidelity_escalation'] = decision_record
    return chosen_paths, chosen_meta


def prepare_collision_parts(inputs, products, jobs, *, max_workers=None):
    """Decompose multiple entities' collision meshes with bounded CoACD parallelism.

    Cold-cache CoACD jobs are scheduled largest-OBJ-first across a bounded thread pool
    (each running its isolated subprocess / worker with partitioned OpenMP threads),
    while duplicate cache keys reuse their leader's published cache without racing and
    final results are returned strictly in the original job order.
    """
    if not jobs:
        return {}
    config = (inputs.document or {}).get('collision')
    if len(jobs) == 1 or not isinstance(config, dict) or config.get('method') != 'coacd':
        return {
            key: collision_parts(inputs, products, asset, folder)
            for key, asset, folder in jobs
        }
    visuals = [inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']}) for _, asset, _ in jobs]

    workers = resolve_coacd_workers(max_workers)
    from . import coacd_worker
    from .collision_fidelity import resolve_fidelity_escalation_policy
    schema = coacd_worker.SCHEMA
    module_root = inputs.resolve(config['module_root'])
    parameters = copy.deepcopy(config.get('parameters', {}))
    shared_dir = resolve_collision_cache_root(inputs)
    fid_policy = resolve_fidelity_escalation_policy(config, document=inputs.document)
    official = module_root / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = sha(official) if official.is_file() else None
    _, def_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_ver = _resolve_coacd_version(config, base=inputs.base)
    decision_cache_dir = (
        (shared_dir / '_fidelity_decisions') if shared_dir is not None else (inputs.run_root / '.coacd_cache' / '_fidelity_decisions')
    )

    cold_leaders = []
    deferred_indices = []
    seen_cold_keys = set()
    for idx, ((_, asset, folder), visual) in enumerate(zip(jobs, visuals, strict=True)):
        if fid_policy is not None:
            cache_key = _canonical_json_sha256(dict(
                mesh_sha=asset['sha256'],
                official_sha=official_sha,
                default_params_sha=def_params_sha,
                coacd_version=coacd_ver,
                fidelity_policy_sha=fid_policy['policy_sha256'],
            ))
            is_warm = (decision_cache_dir / f'{cache_key}.json').is_file()
        else:
            cache_key = _coacd_cache_key(config, asset, module_root, parameters, schema, coacd_worker.__file__, base=inputs.base)
            cache_path = inputs.run_root / '.coacd_cache' / (cache_key + '.json')
            shared_entry = shared_dir / cache_key if shared_dir is not None else None
            is_warm = cache_path.is_file() or (shared_entry is not None and shared_entry.is_dir())
        if is_warm or cache_key in seen_cold_keys:
            deferred_indices.append(idx)
            continue
        seen_cold_keys.add(cache_key)
        size_bytes, face_count = _obj_complexity_key(visual)
        cold_leaders.append((size_bytes, face_count, idx, asset, folder))

    # Schedule largest/most complex OBJ meshes first to minimize tail latency.
    cold_leaders.sort(key=lambda item: (-item[0], -item[1], item[2]))

    results_by_idx = {}
    if workers > 1 and len(cold_leaders) > 1:
        active_workers = min(workers, len(cold_leaders))
        omp_threads = resolve_coacd_omp_threads(active_workers)
        with ThreadPoolExecutor(max_workers=active_workers) as pool:
            futures_by_idx = {
                idx: pool.submit(
                    collision_parts,
                    inputs,
                    products,
                    asset,
                    folder,
                    active_workers=active_workers,
                    omp_num_threads=omp_threads,
                )
                for _, _, idx, asset, folder in cold_leaders
            }
            first_error = None
            for idx in sorted(futures_by_idx):
                try:
                    results_by_idx[idx] = futures_by_idx[idx].result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error
    else:
        for _, _, idx, asset, folder in cold_leaders:
            results_by_idx[idx] = collision_parts(inputs, products, asset, folder, active_workers=1)

    for idx in deferred_indices:
        _, asset, folder = jobs[idx]
        results_by_idx[idx] = collision_parts(inputs, products, asset, folder, active_workers=1)

    return {key: results_by_idx[idx] for idx, (key, _, _) in enumerate(jobs)}


def _resolve_carrier_material(spec, parts, *, centers=None):
    """Resolve native carrier_material or authored carrier_material_spec against convex collision parts."""
    if 'carrier_material' in spec:
        return spec['carrier_material']
    if 'carrier_material_spec' not in spec:
        return None
    require(bool(parts), 'Carrier material resolution requires collision volume parts')
    from authoring_adapter.state import validate_carrier_material_op
    from .authored_geometry import convex_volume_moments

    raw_spec = spec['carrier_material_spec']
    require(isinstance(raw_spec, dict), 'carrier_material_spec must be a dict')
    validated = validate_carrier_material_op({'op': 'set_carrier_material', **raw_spec},
                                             context='carrier_material_spec')
    names = [Path(path).stem for path in parts]
    require(len(set(names)) == len(names), 'Collision parts must have unique stem names')
    default_weight = float(validated.get('default_density_weight', 1.0))
    default_friction = float(validated.get('default_surface_friction_scale', 1.0))
    default_compliant = validated.get('default_compliant_contact')
    weights = {name: default_weight for name in names}
    friction_scales = {name: default_friction for name in names}
    compliant_contacts = {name: copy.deepcopy(default_compliant) for name in names}
    zones = validated.get('zones') or []
    if zones:
        for idx, (name, path) in enumerate(zip(names, parts, strict=True)):
            centroid = centers[idx] if centers is not None else convex_volume_moments(path)[1]
            cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])
            for zone in zones:
                (x0, x1), (y0, y1), (z0, z1) = zone['bounds_m']
                if x0 <= cx <= x1 and y0 <= cy <= y1 and z0 <= cz <= z1:
                    if 'density_weight' in zone:
                        weights[name] = float(zone['density_weight'])
                    if 'surface_friction_scale' in zone:
                        friction_scales[name] = float(zone['surface_friction_scale'])
                    if 'compliant_contact' in zone:
                        compliant_contacts[name] = copy.deepcopy(zone['compliant_contact'])
    part_weights = validated.get('part_weights') or []
    if part_weights:
        name_set = set(names)
        missing = [item['part'] for item in part_weights if item['part'] not in name_set]
        if missing:
            raise ValueError(
                f'Unknown collision part(s) in carrier_material_spec.part_weights: {missing}; '
                f'available parts are {names}'
            )
        for item in part_weights:
            if 'density_weight' in item:
                weights[item['part']] = float(item['density_weight'])
            if 'surface_friction_scale' in item:
                friction_scales[item['part']] = float(item['surface_friction_scale'])
            if 'compliant_contact' in item:
                compliant_contacts[item['part']] = copy.deepcopy(item['compliant_contact'])
    result = {'mode': 'density_weights', 'parts': weights}
    has_reduced_friction = any(scale < 1.0 for scale in friction_scales.values())
    has_compliant_contact = any(cc is not None for cc in compliant_contacts.values())
    if has_reduced_friction or has_compliant_contact:
        basis = validated.get('source_basis', '')
        require(isinstance(basis, str) and bool(basis.strip()),
                'carrier_material_spec requires non-empty source_basis when any '
                'surface_friction_scale < 1.0 or compliant_contact is configured')
        if has_reduced_friction:
            result['surface_friction_scales'] = friction_scales
        if has_compliant_contact:
            result['compliant_contacts'] = compliant_contacts
        result['source_basis'] = basis.strip()
    return result


_MUJOCO_GEOM_DEFAULTS = {
    'contype': '1',
    'conaffinity': '1',
    'condim': '3',
    'friction': '1 0.005 0.0001',
    'priority': '0',
    'solmix': '1',
    'solref': '0.02 1',
    'solimp': '0.9 0.95 0.001 0.5 2',
    'margin': '0',
    'gap': '0',
}
_MUJOCO_FRICTION_DEFAULT = (1.0, 0.005, 0.0001)
_MUJOCO_SOLREF_DEFAULT = (0.02, 1.0)
_MUJOCO_SOLIMP_DEFAULT = (0.9, 0.95, 0.001, 0.5, 2.0)
_MIN_EFFECTIVE_FRICTION_SCALE = 0.05


def _parse_float_tuple(text, default):
    values = [float(tok) for tok in str(text).split()] if text is not None else []
    require(len(values) <= len(default), f'Unexpectedly long MuJoCo vector attribute: {text!r}')
    out = list(default)
    for idx, val in enumerate(values):
        require(math.isfinite(val), f'Non-finite MuJoCo attribute value in {text!r}')
        out[idx] = val
    return tuple(out)


def _combine_mujoco_contact_params(attr1, attr2):
    """Compute MuJoCo's exact base effective contact parameters for two geoms."""
    p1 = int(attr1['priority'])
    p2 = int(attr2['priority'])
    condim1 = int(attr1['condim'])
    condim2 = int(attr2['condim'])
    fric1 = _parse_float_tuple(attr1['friction'], _MUJOCO_FRICTION_DEFAULT)
    fric2 = _parse_float_tuple(attr2['friction'], _MUJOCO_FRICTION_DEFAULT)
    solref1 = _parse_float_tuple(attr1['solref'], _MUJOCO_SOLREF_DEFAULT)
    solref2 = _parse_float_tuple(attr2['solref'], _MUJOCO_SOLREF_DEFAULT)
    solimp1 = _parse_float_tuple(attr1['solimp'], _MUJOCO_SOLIMP_DEFAULT)
    solimp2 = _parse_float_tuple(attr2['solimp'], _MUJOCO_SOLIMP_DEFAULT)
    margin = max(float(attr1['margin']), float(attr2['margin']))
    gap = max(float(attr1['gap']), float(attr2['gap']))

    if p1 > p2:
        condim, base_friction, solref, solimp = condim1, fric1, solref1, solimp1
    elif p2 > p1:
        condim, base_friction, solref, solimp = condim2, fric2, solref2, solimp2
    else:
        condim = max(condim1, condim2)
        base_friction = tuple(max(a, b) for a, b in zip(fric1, fric2, strict=True))
        solmix1 = float(attr1['solmix'])
        solmix2 = float(attr2['solmix'])
        mix_sum = solmix1 + solmix2
        mix = (solmix1 / mix_sum) if mix_sum >= 1e-15 else 0.5
        solimp = tuple(
            a if a == b else (mix * a + (1.0 - mix) * b)
            for a, b in zip(solimp1, solimp2, strict=True)
        )
        if solref1[0] > 0.0 and solref2[0] > 0.0:
            solref = tuple(
                a if a == b else (mix * a + (1.0 - mix) * b)
                for a, b in zip(solref1, solref2, strict=True)
            )
        else:
            solref = tuple(min(a, b) for a, b in zip(solref1, solref2, strict=True))
    return condim, base_friction, solref, solimp, margin, gap


def finalize_surface_contact_pairs(tree, geom_friction_scales=None, geom_compliant_contacts=None):
    """Emit explicit symmetric <contact><pair> overrides for regional friction and/or 0-DOF compliance.

    Unifies friction scaling (`surface_friction_scale < 1.0`) and 0-DOF compliant surface
    layers (`solref`, `solimp`, `margin`, `gap`) into a single white-box `<contact><pair>`
    pass:
    - Structurally excludes robot hand subtrees (mocap wrist drivers and welded subtrees),
      never weakening fingertip grip stiffness or friction and keeping geom priority=0.
    - Never duplicates or overrides existing `<contact><pair>` (e.g. passive_patches) or
      `<contact><exclude>` declarations.
    - Combines two compliant parts symmetrically using series viscoelastic laws.
    """
    from .surface_solver import (
        check_compliant_timestep,
        combine_compliant_contact_params,
    )

    active_scales = {}
    for gname, raw_scale in (geom_friction_scales or {}).items():
        require(not isinstance(raw_scale, bool) and isinstance(raw_scale, (int, float)) and math.isfinite(raw_scale),
                f'Invalid surface_friction_scale for geom {gname!r}: {raw_scale!r}')
        scale = float(raw_scale)
        require(0.1 <= scale <= 1.0,
                f'surface_friction_scale for geom {gname!r} must lie in [0.1, 1.0], got {scale!r}')
        if scale < 1.0:
            active_scales[str(gname)] = scale

    active_compliant = {}
    for gname, raw_cc in (geom_compliant_contacts or {}).items():
        if raw_cc is None:
            continue
        active_compliant[str(gname)] = check_compliant_timestep(tree, raw_cc)

    if not active_scales and not active_compliant:
        return []

    defaults = {'main': dict(_MUJOCO_GEOM_DEFAULTS)}

    def collect_defaults(node, inherited):
        cls = node.get('class', 'main')
        attrs = dict(inherited)
        geom = node.find('geom')
        if geom is not None:
            attrs.update(geom.attrib)
        defaults[cls] = attrs
        for child in node.findall('default'):
            collect_defaults(child, attrs)

    for default in tree.findall('default'):
        collect_defaults(default, defaults['main'])

    world = tree.find('worldbody')
    require(world is not None, 'Explicit surface contact pairs require a worldbody')

    # Identify robot hand subtrees structurally (mocap wrist drivers and bodies welded to them),
    # so regional surface friction / compliance overrides target object-object and object-environment
    # contacts without emitting redundant hand-phalanx pairs or weakening fingertip grip stiffness/friction.
    mocap_bodies = {
        node.get('name')
        for node in world.iter('body')
        if node.get('mocap') == 'true' and node.get('name')
    }
    hand_root_bodies = set(mocap_bodies)
    equality = tree.find('equality')
    if equality is not None and mocap_bodies:
        for weld in equality.findall('weld'):
            b1 = weld.get('body1')
            b2 = weld.get('body2')
            if b1 in mocap_bodies and b2:
                hand_root_bodies.add(b2)
            elif b2 in mocap_bodies and b1:
                hand_root_bodies.add(b1)

    collidable_geoms = []
    seen_geom_names = set()
    welded_parents = {'world': None}

    def walk(node, welded, inherited_class, owning_body, in_hand_subtree):
        if node is world:
            body_name = 'world'
        elif node.tag == 'frame':
            body_name = owning_body
        else:
            body_name = node.get('name') or f'__anon_body_{id(node)}'
        now_in_hand = in_hand_subtree or (node.tag == 'body' and body_name in hand_root_bodies)
        if node.tag == 'body' and (
            node.find('joint') is not None
            or node.find('freejoint') is not None
            or node.get('mocap') == 'true'
        ):
            welded_parents[body_name] = welded
            welded = body_name
        child_class = node.get('childclass', inherited_class)
        for geom in node.findall('geom'):
            cls = geom.get('class', child_class)
            attrs = dict(defaults.get(cls, defaults['main']), **geom.attrib)
            contype = int(attrs['contype'])
            conaffinity = int(attrs['conaffinity'])
            if contype == 0 and conaffinity == 0:
                continue
            gname = geom.get('name')
            require(bool(gname), 'Every collidable geometry needs a name for explicit surface contact pairs')
            require(gname not in seen_geom_names, 'Duplicate collidable geometry name: ' + gname)
            seen_geom_names.add(gname)
            collidable_geoms.append((
                gname,
                attrs,
                contype,
                conaffinity,
                welded,
                body_name,
                active_scales.get(gname, 1.0),
                active_compliant.get(gname),
                now_in_hand,
            ))
        for child in node:
            if child.tag in ('body', 'frame'):
                walk(child, welded, child_class, body_name, now_in_hand)

    walk(world, 'world', 'main', 'world', False)

    missing_scales = sorted(set(active_scales) - seen_geom_names)
    require(not missing_scales, f'Surface friction scales reference absent or non-collidable geoms: {missing_scales}')
    missing_compliant = sorted(set(active_compliant) - seen_geom_names)
    require(not missing_compliant, f'Compliant contacts reference absent or non-collidable geoms: {missing_compliant}')

    contact = tree.find('contact')
    if contact is None:
        contact = ET.SubElement(tree, 'contact')
    excluded = {frozenset((x.attrib['body1'], x.attrib['body2'])) for x in contact.findall('exclude')}
    existing_pairs = {frozenset((x.attrib['geom1'], x.attrib['geom2'])) for x in contact.findall('pair')}
    existing_names = {x.get('name') for x in contact.findall('pair') if x.get('name')}

    option = tree.find('option')
    flags = None if option is None else option.find('flag')
    filter_parent = flags is None or flags.get('filterparent', 'enable') != 'disable'

    added = []
    friction_pair_index = 0
    compliant_pair_index = 0
    for i in range(len(collidable_geoms)):
        g1, a1, ct1, ca1, w1, b1, s1, c1, h1 = collidable_geoms[i]
        for j in range(i + 1, len(collidable_geoms)):
            g2, a2, ct2, ca2, w2, b2, s2, c2, h2 = collidable_geoms[j]
            if s1 >= 1.0 and s2 >= 1.0 and c1 is None and c2 is None:
                continue
            if h1 or h2:
                continue
            if b1 == b2 or w1 == w2:
                continue
            if frozenset((b1, b2)) in excluded:
                continue
            if filter_parent and w1 != 'world' and w2 != 'world' and (
                welded_parents[w1] == w2 or welded_parents[w2] == w1
            ):
                continue
            if not ((ct1 & ca2) or (ct2 & ca1)):
                continue
            if frozenset((g1, g2)) in existing_pairs:
                continue

            eff_scale = max(_MIN_EFFECTIVE_FRICTION_SCALE, s1 * s2)
            condim, base_friction, base_solref, base_solimp, base_margin, base_gap = _combine_mujoco_contact_params(a1, a2)
            solref, solimp, margin, gap = combine_compliant_contact_params(
                base_solref, base_solimp, base_margin, base_gap, c1, c2
            )
            slide = base_friction[0] * eff_scale
            torsion = base_friction[1] * eff_scale
            roll = base_friction[2] * eff_scale
            friction_str = f'{slide:.6g} {slide:.6g} {torsion:.6g} {roll:.6g} {roll:.6g}'

            if c1 is not None or c2 is not None:
                while True:
                    pair_name = f'rgb_surface_contact_pair_{compliant_pair_index:06d}'
                    compliant_pair_index += 1
                    if pair_name not in existing_names:
                        existing_names.add(pair_name)
                        break
            else:
                while True:
                    pair_name = f'rgb_friction_pair_{friction_pair_index:06d}'
                    friction_pair_index += 1
                    if pair_name not in existing_names:
                        existing_names.add(pair_name)
                        break

            pair_attrib = {
                'name': pair_name,
                'geom1': g1,
                'geom2': g2,
                'condim': str(condim),
                'friction': friction_str,
                'solref': fmt(solref),
                'solimp': fmt(solimp),
            }
            if margin != 0.0:
                pair_attrib['margin'] = fmt([margin])
            if gap != 0.0:
                pair_attrib['gap'] = fmt([gap])
            ET.SubElement(contact, 'pair', **pair_attrib)
            added.append(pair_name)
    return added


def finalize_surface_friction_pairs(tree, geom_friction_scales):
    """Emit explicit symmetric <contact><pair> overrides for low-friction collision geoms.

    Backward-compatible wrapper over `finalize_surface_contact_pairs`.
    """
    return finalize_surface_contact_pairs(tree, geom_friction_scales=geom_friction_scales)


def set_carrier_inertia(body, spec, mass, parts):
    """Write explicit body-local mass properties, integrating actual convex material."""
    require(math.isfinite(mass) and mass > 0, 'Positive carrier mass required')
    integrated = {}
    if 'carrier_inertia' in spec:
        supplied = spec['carrier_inertia']
    else:
        from .authored_geometry import convex_volume_moments
        require(bool(parts), 'Carrier inertia requires collision volume parts')
        values = [convex_volume_moments(path) for path in parts]
        volumes = np.asarray([v[0] for v in values])
        centers = np.asarray([v[1] for v in values])
        tensors = np.asarray([v[2] for v in values])
        names = [Path(path).stem for path in parts]
        material = _resolve_carrier_material(spec, parts, centers=centers)
        if material is not None:
            allowed_material_keys = {
                'mode',
                'parts',
                'surface_friction_scales',
                'compliant_contacts',
                'surface_solvers',
                'source_basis',
            }
            require(len(set(names)) == len(names)
                    and {'mode', 'parts'} <= set(material) <= allowed_material_keys
                    and set(material['parts']) == set(names),
                    'Material allocation must name every collision part exactly once')
            weights = np.asarray([material['parts'][name] for name in names],float)
            require(np.isfinite(weights).all() and np.all(weights > 0), 'Positive material weights required')
            if material['mode'] == 'mass_fractions':
                require(np.isclose(weights.sum(),1.,rtol=1e-12,atol=0), 'Part mass fractions must sum to one')
                masses = mass*weights/weights.sum()
            else:
                require(material['mode'] == 'density_weights', 'Unknown material allocation mode')
                masses = mass*volumes*weights/np.dot(volumes,weights)
        else:
            masses = mass*volumes/volumes.sum()
        center = np.einsum('i,ij->j',masses,centers)/mass
        delta = centers-center
        tensor = np.einsum('i,ijk->jk',masses/volumes,tensors)
        tensor += np.einsum('i,ijk->jk',masses,
            np.einsum('ij,ij->i',delta,delta)[:,None,None]*np.eye(3)-np.einsum('ij,ik->ijk',delta,delta))
        supplied = dict(center_of_mass_m=center, tensor_kg_m2=tensor,
                        basis='oriented tetrahedral volume integration of collision convex parts')
        integrated = dict(collision_volume_m3=float(volumes.sum()),
            part_names=names, part_centroids_local_m=centers.tolist(),
            part_mass_kg=masses.tolist(), part_volume_m3=volumes.tolist())
    require(isinstance(supplied, dict) and set(supplied) == {'center_of_mass_m', 'tensor_kg_m2', 'basis'}
            and isinstance(supplied['basis'], str) and supplied['basis'].strip(),
            'Carrier inertia needs a body-local center, tensor about that center and basis')
    center = np.asarray(supplied['center_of_mass_m'])
    tensor = np.asarray(supplied['tensor_kg_m2'])
    require(center.shape == (3,) and tensor.shape == (3,3) and
            all(a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in (center,tensor)) and
            np.allclose(tensor, tensor.T, rtol=1e-10, atol=1e-16), 'Invalid carrier inertia coordinates')
    moments = np.linalg.eigvalsh(tensor)
    require(moments[0] > 0 and moments[2] <= (moments[0] + moments[1])*(1+1e-12),
            'Carrier principal moments must be positive and satisfy the inertia triangle inequality')
    diag = np.diag(tensor)
    if np.allclose(tensor, np.diag(diag), atol=max(diag)*1e-13, rtol=0):
        attributes = dict(diaginertia=fmt(diag))
    else:
        attributes = dict(fullinertia=fmt([*diag,tensor[0,1],tensor[0,2],tensor[1,2]]))
    require(body.find('inertial') is None, 'Carrier inertia has already been assigned')
    ET.SubElement(body, 'inertial', mass=fmt([mass]), pos=fmt(center), **attributes)
    return dict(inertia_basis=supplied['basis'], center=center.tolist(), inertia_tensor_kg_m2=tensor.tolist(), **integrated)


def add_entities(inputs, products, tree, folder, *, support_entity=None, coacd_workers=None):
    m = inputs.document; world = tree.find('worldbody'); asset_root = tree.find('asset')
    if asset_root is None:
        asset_root = ET.SubElement(tree, 'asset')
    mapping = {}; dynamics = {}; collision = {}; patch_records = []
    geom_friction_scales = {}; geom_compliant_contacts = {}
    plane = support_plane(products)
    planar_surfaces = {}
    registered_support = None
    if m.get('hints'):
        registration=read_json(inputs.artifact(m['hints'])).get('registration',{})
        registered_support=(registration.get('support_plane') or {}).get('entity_id')
    physics = m['physics']; require(bool(physics.get('assumption_basis')), 'Physical prior basis required')
    friction = np.asarray(physics['friction'], float)
    require(friction.shape == (3,) and np.isfinite(friction).all() and np.all(friction >= 0), 'Invalid friction prior')
    from .surface_solver import contact_attributes, surface_material_attributes
    rigid_mat = (physics.get('surface_materials') or {}).get('rigid_default') if isinstance(physics.get('surface_materials'), dict) else None
    if rigid_mat is not None:
        rigid_contact = surface_material_attributes(tree, rigid_mat, fmt, context='surface_materials.rigid_default')
        rigid_contact.pop('friction', None)
    else:
        rigid_contact = contact_attributes(tree,physics['rigid_contact_solver'],fmt) if 'rigid_contact_solver' in physics else {}
    by_id = {a['id']: a for a in products['assets']['objects']}
    fit_ids = list(map(str,products['fit']['object_ids']))
    vertices_by_asset = {}
    entity_plans = []
    mesh_jobs = []
    for entity, spec in m['entities'].items():
        require(spec['asset_id'] in by_id, 'Missing newly fitted visual asset')
        asset = by_id[spec['asset_id']]; visual = inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']})
        # ASSETS.obj is already centered and scaled. Do not apply layout or scale again.
        v = obj_vertices(visual)
        vertices_by_asset[spec['asset_id']] = v
        patch = products.get('passive_patches', {}).get(spec['asset_id'])
        rgba = products.get('visual_rgba',{}).get(spec['asset_id'])
        plane_eligible = (plane is not None and spec['kind'] == 'static' and spec['role'] == 'work_surface'
                          and patch is None and not asset.get('parts'))
        representation = products.get('collision_representation', {}).get(spec['asset_id'],
            spec.get('collision_representation','support_plane' if plane_eligible else 'mesh'))
        base_review=products.get('support_base',{}).get(spec['asset_id'])
        if base_review is not None:
            support=spec['initial_support']
            support_assets={name for name,row in m['entities'].items() if name == registered_support or row['asset_id'] == registered_support}
            require(spec['kind']=='free' and representation=='mesh' and support['mode']=='environment' and
                    plane is not None and patch is None and not asset.get('parts') and
                    any(f'rgb_entity_{name}' in support['support_body_names'] for name in support_assets),
                    'A reviewed planar collision base requires a rigid object resting on the registered static support')
        require(representation in ('mesh','support_plane'), 'Unknown collision representation')
        if representation == 'support_plane':
            require(plane_eligible, 'A support plane requires a registered static work surface without mechanical parts')
        else:
            require(np.all(np.ptp(v,axis=0) > 0), 'Degenerate fitted object extent')
            mesh_jobs.append((entity, asset, folder / ('decomposition_' + entity)))
        entity_plans.append((entity, spec, asset, visual, v, patch, rgba, representation, base_review))

    decomposed = prepare_collision_parts(inputs, products, mesh_jobs, max_workers=coacd_workers)

    for entity, spec, asset, visual, v, patch, rgba, representation, base_review in entity_plans:
        body_name = 'rgb_entity_' + entity; body = ET.SubElement(world, 'body', name=body_name)
        if representation == 'support_plane':
            initial = products['fit']['T_world_object'][fit_ids.index(spec['asset_id']),0]
            planar_surfaces[entity] = (body, v, initial, rgba, spec)
            parts, description = [], dict(method='registered_support_plane', support_plane_world=plane.tolist())
            names = ['rgb_work_surface_' + entity]
            visual_geoms = names.copy()
        else:
            from joint_rgb.appearance import add_visual
            visual_geoms = add_visual(tree,body,visual,folder/'assets','rgb_visual_'+entity,rgba)
            parts, description = decomposed[entity]
            names = []
        resolved_material = None
        if spec['kind'] == 'free':
            mass_meta = {}
            if 'mass_kg' in spec and spec['mass_kg'] is not None:
                mass = float(spec['mass_kg'])
            elif physics.get('default_mass_mode') == 'volume_density' and parts:
                from .authored_geometry import convex_volume_moments
                density_kg_m3 = float(physics['default_density_kg_m3'])
                clamp_lo, clamp_hi = (float(v) for v in physics['default_mass_clamp_kg'])
                require(math.isfinite(density_kg_m3) and density_kg_m3 > 0 and 0 < clamp_lo <= clamp_hi,
                        'Invalid volume_density mass parameters')
                total_vol_m3 = float(sum(convex_volume_moments(p)[0] for p in parts))
                raw_mass = total_vol_m3 * density_kg_m3
                mass = float(np.clip(raw_mass, clamp_lo, clamp_hi))
                mass_meta = dict(
                    mass_source='default_volume_density',
                    default_density_kg_m3=density_kg_m3,
                    unclipped_volume_mass_kg=float(raw_mass),
                )
            else:
                require('default_mass_kg' in physics, f'Positive nominal mass required for {entity!r}')
                mass = float(physics['default_mass_kg'])
                mass_meta = dict(mass_source='default_mass_kg')
            require(math.isfinite(mass) and mass > 0, 'Positive nominal mass required')
            from .parts import part_mass
            element_mass = (0. if patch is None else len(patch['bases_m']) * patch['mass_per_element_kg']) + part_mass(asset.get('parts',[]))
            if mass_meta.get('mass_source') in ('default_volume_density', 'default_mass_kg') and element_mass > 0.:
                # Carrier-only defaults measure/specify the rigid carrier alone; total assembly mass includes child parts.
                mass = float(mass + element_mass)
            carrier_mass = mass - element_mass
            require(carrier_mass > 0., 'Passive elements must leave positive mass for their rigid carrier')
            ET.SubElement(body, 'freejoint', name='rgb_free_' + entity)
            resolved_material = _resolve_carrier_material(spec, parts)
            carrier_spec = (spec if resolved_material is None or 'carrier_material' in spec
                            else {**spec, 'carrier_material': resolved_material})
            dynamics[entity] = dict(mass_kg=mass, **mass_meta, **set_carrier_inertia(body, carrier_spec, carrier_mass, parts))
            if patch is not None:
                dynamics[entity].update(carrier_mass_kg=carrier_mass, passive_elements_mass_kg=element_mass)
        elif parts and ('carrier_material_spec' in spec or 'carrier_material' in spec):
            resolved_material = _resolve_carrier_material(spec, parts)
        if base_review is not None:
            from .support_base import planar_contact_parts
            first_pose=products['fit']['T_world_object'][fit_ids.index(spec['asset_id']),0]
            normal=plane[:3]@first_pose[:3,:3]
            calibration=m['initial_calibration']
            original_parts=parts
            parts,base=planar_contact_parts(original_parts,[obj_vertices(path) for path in original_parts],
                normal,np.asarray(dynamics[entity]['center']),calibration['max_translation_correction_m'],
                calibration.get('support_base_margin_m', calibration['penetration_tolerance_m']),
                folder/('support_base_'+entity))
            base.update(review=base_review,source_parts=[ref(path) for path in original_parts],
                        collision_parts=[ref(path) for path in parts],visual_source=ref(visual))
            description=dict(description,support_base=base)
        part_friction_scales = (
            resolved_material.get('surface_friction_scales')
            if isinstance(resolved_material, dict)
            else None
        )
        part_compliant_contacts = None
        if isinstance(resolved_material, dict):
            has_cc = 'compliant_contacts' in resolved_material
            has_ss = 'surface_solvers' in resolved_material
            require(not (has_cc and has_ss),
                    f'{entity}: specify at most one of compliant_contacts or surface_solvers')
            raw_part_cc = (
                resolved_material['compliant_contacts']
                if has_cc
                else resolved_material['surface_solvers']
                if has_ss
                else None
            )
            if raw_part_cc is not None:
                from .surface_solver import validate_compliant_contact
                require(isinstance(raw_part_cc, dict), f'{entity}: part compliant_contacts must be a dict')
                part_compliant_contacts = {
                    str(k): (
                        None
                        if v is None
                        else validate_compliant_contact(v, context=f'{entity}.compliant_contacts[{k!r}]')
                    )
                    for k, v in raw_part_cc.items()
                }
        default_entity_friction_scale = float(
            (spec.get('carrier_material_spec') or {}).get('default_surface_friction_scale', 1.0)
        )
        raw_default_cc = (spec.get('carrier_material_spec') or {}).get('default_compliant_contact')
        if raw_default_cc is not None:
            from .surface_solver import validate_compliant_contact
            default_entity_compliant = validate_compliant_contact(
                raw_default_cc, context=f'{entity}.default_compliant_contact'
            )
        else:
            default_entity_compliant = None
        entity_geom_friction = {}
        entity_geom_compliant = {}
        for i, path in enumerate(parts):
            obj_vertices(path)
            dest = copy_asset(path, folder / 'assets')
            suffix = description['part_names'][i] if 'part_names' in description else f'{i:03d}'
            name = f'rgb_collision_{entity}_{suffix}'
            ET.SubElement(asset_root, 'mesh', name=name, file='assets/' + dest.name)
            ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, contype='1', conaffinity='1',
                          density='0', friction=fmt(friction), group='3', rgba='.3 .7 .3 .2', **rigid_contact)
            names.append(name)
            stem = Path(path).stem
            if part_friction_scales:
                scale = float(part_friction_scales.get(stem, default_entity_friction_scale))
                if scale < 1.0:
                    geom_friction_scales[name] = scale
                    entity_geom_friction[name] = scale
            if part_compliant_contacts:
                c_spec = part_compliant_contacts.get(stem, default_entity_compliant)
                if c_spec is not None:
                    geom_compliant_contacts[name] = c_spec
                    entity_geom_compliant[name] = c_spec
        if patch is not None:
            from .passive_patches import add_passive_patches
            patch_names = add_passive_patches(tree, body, entity, patch, fmt)
            patch_records.append((patch_names, patch))
            names.extend(patch_names)
            description = dict(description, passive_patch=dict(parameters=copy.deepcopy(patch), contact_geoms=patch_names))
        from .parts import add_parts
        part_bindings = add_parts(tree,body,entity,asset.get('parts',[]),folder/'assets',friction,fmt,
            inputs=inputs, products=products, patch_records=patch_records)
        names.extend(g for part in part_bindings.values() for g in part.get('contact_geoms',[]))
        mapping[entity] = dict(body_name=body_name, kind=spec['kind'], role=spec['role'],parts=part_bindings,
                               asset_id=spec['asset_id'], collision_geoms=names, visual_geoms=visual_geoms,
                               visual_mesh_sha256=asset['sha256'])
        collision_entry = dict(description, parts=[ref(p) for p in parts], full_collision_equivalence_claimed=False)
        if entity_geom_friction:
            collision_entry['surface_friction_scales'] = entity_geom_friction
            if isinstance(resolved_material, dict) and 'source_basis' in resolved_material:
                collision_entry['surface_friction_source_basis'] = resolved_material['source_basis']
        if entity_geom_compliant:
            collision_entry['compliant_contacts'] = entity_geom_compliant
            if isinstance(resolved_material, dict) and 'source_basis' in resolved_material:
                collision_entry['compliant_contact_source_basis'] = resolved_material['source_basis']
        collision[entity] = collision_entry
    if products.get('passive_boxes'):
        from .authored_geometry import add_passive_boxes
        existing_for_passive = {
            e: (
                {**m_row, 'initial_support': m['entities'][e]['initial_support']}
                if (e in m['entities'] and 'initial_support' in m['entities'][e])
                else m_row
            )
            for e, m_row in mapping.items()
        }
        context = add_passive_boxes(world, products['passive_boxes'], existing_for_passive, friction, fmt, pose_array)
        mapping.update(context)
        for entry in context.values():
            for name in entry['collision_geoms']:
                world.find(f".//geom[@name='{name}']").attrib.update(rigid_contact)
    if planar_surfaces:
        primary = next((entity for entity in planar_surfaces
                        if entity == registered_support or mapping[entity]['asset_id'] == registered_support),
                       next(iter(planar_surfaces)))
        workspace = workspace_points(inputs, products, by_id, vertices_by_asset, fit_ids)
        for entity, (body, vertices, pose, rgba, spec) in planar_surfaces.items():
            is_primary = entity == primary
            origin_p, basis_2d, _ = _plane_orthonormal_frame(plane)
            world_verts = vertices @ pose[:3,:3].T + pose[:3,3]
            mesh_xy = (world_verts - origin_p[None,:]) @ basis_2d.T
            mesh_low, mesh_high = mesh_xy.min(axis=0), mesh_xy.max(axis=0)
            mesh_half_xy = (mesh_high - mesh_low) / 2.0
            mesh_center_xy = (mesh_low + mesh_high) / 2.0
            geom, half_size = add_work_surface(
                body, entity, vertices, pose, plane, m['initial_calibration']['penetration_tolerance_m'],
                friction, rgba, rigid_contact,
                workspace=workspace if is_primary else None,
                analytic_plane=is_primary)
            collision[entity].update(
                geom_type='plane' if is_primary else 'box',
                support_box_half_extents_m=half_size.tolist(),
                basis=('Analytic support plane covering the full object and hand motion envelope on the measured support surface'
                       if is_primary and len(workspace)
                       else 'Analytic support plane aligned to the measured support surface'
                       if is_primary
                       else 'Fitted footprint with a finite box top on the measured support plane'))
            if np.all(mesh_half_xy > 0):
                collision[entity].update(
                    work_surface_mesh_center_xy_m=mesh_center_xy.tolist(),
                    work_surface_mesh_half_xy_m=mesh_half_xy.tolist(),
                )
            if is_primary:
                collision[entity].update(
                    support_plane_size_m=[float(half_size[0]), float(half_size[1]), WORK_SURFACE_PLANE_SPACING_M],
                    support_horizontal_margin_m=WORK_SURFACE_MARGIN_M,
                    support_minimum_width_m=WORK_SURFACE_MIN_WIDTH_M,
                )
                geom.set('name','rgb_source_support')
                mapping[entity]['visual_geoms'] = mapping[entity]['collision_geoms'] = ['rgb_source_support']
            if 'carrier_material_spec' in spec:
                from authoring_adapter.state import validate_carrier_material_op
                validated_surface = validate_carrier_material_op(
                    {'op': 'set_carrier_material', **spec['carrier_material_spec']},
                    context='carrier_material_spec',
                )
                geom_name = geom.get('name')
                surface_scale = float(validated_surface.get('default_surface_friction_scale', 1.0))
                if surface_scale < 1.0:
                    geom_friction_scales[geom_name] = surface_scale
                    collision[entity]['surface_friction_scales'] = {geom_name: surface_scale}
                    collision[entity]['surface_friction_source_basis'] = validated_surface['source_basis']
                surface_compliant = validated_surface.get('default_compliant_contact')
                if surface_compliant is not None:
                    geom_compliant_contacts[geom_name] = surface_compliant
                    collision[entity]['compliant_contacts'] = {geom_name: surface_compliant}
                    collision[entity]['compliant_contact_source_basis'] = validated_surface['source_basis']
    elif plane is not None:
        position, quaternion = plane_pose(plane)
        support_parent = world
        if support_entity is not None:
            body_name = 'rgb_entity_' + support_entity
            support_parent = ET.SubElement(world, 'body', name=body_name)
            mapping[support_entity] = dict(body_name=body_name, kind='static', role='context',
                                          collision_geoms=['rgb_source_support'])
        ET.SubElement(support_parent, 'geom', name='rgb_source_support', type='plane', pos=fmt(position), quat=fmt(quaternion), size='1 1 .01',
                      contype='1', conaffinity='1', friction=fmt(friction), rgba=fmt(WORK_SURFACE_RGBA), **rigid_contact)
    from .passive_patches import finalize_passive_contacts
    finalize_passive_contacts(tree, patch_records, fmt)
    finalize_surface_contact_pairs(
        tree,
        geom_friction_scales=geom_friction_scales,
        geom_compliant_contacts=geom_compliant_contacts,
    )
    return mapping, dynamics, collision


def geometry_inventory(xml):
    inventory = []
    def walk(body, parents):
        name = body.get('name', 'world'); chain = parents + [name]
        for geom in body.findall('geom'):
            inventory.append({'id': len(inventory), 'name': geom.get('name', ''), 'body': name, 'body_ancestry': chain,
                              'xml_attributes': dict(geom.attrib)})
        for child in body.findall('body'):
            walk(child, chain)
    walk(ET.fromstring(xml).find('worldbody'), [])
    return inventory


def check_video_wrist_bounds(hands, camera_poses):
    """Report how the authored wrist moves relative to RGB and verify its SE(3) layout."""
    from scipy.spatial.transform import Rotation

    report = {}
    camera = np.asarray(camera_poses)[:, :3, 3]
    for side, hand in hands.items():
        wrist = pose_array(hand['wrist'], f'{side} authored wrist')
        raw = pose_array(hand['wrist_raw_video'], f'{side} RGB wrist')
        require(wrist.shape == raw.shape == (len(camera), 4, 4), f'{side}: wrist tracks differ from the source clock')
        rays = raw[:, :3, 3] - camera
        norms = np.linalg.norm(rays, axis=-1)
        valid = norms > 0.
        direction = np.divide(rays, norms[:, None], out=np.zeros_like(rays), where=valid[:, None])
        shift = wrist[:, :3, 3] - raw[:, :3, 3]
        depth = np.sum(shift * direction, axis=-1)
        lateral = np.linalg.norm(shift - depth[:, None] * direction, axis=-1)
        rotation = Rotation.from_matrix(wrist[:, :3, :3] @ raw[:, :3, :3].transpose(0, 2, 1)).magnitude()
        report[side] = dict(max_depth_displacement_m=float(np.abs(depth[valid]).max()) if valid.any() else None,
                            max_lateral_displacement_m=float(lateral[valid].max()) if valid.any() else None,
                            max_wrist_rotation_delta_rad=float(rotation.max()), missing_camera_rays=int((~valid).sum()))
    return report


def hand_reference_audit(hands, prior):
    """Verify immutable input bytes and record exactly which wrist and q were selected."""
    def digest(array):
        array = np.ascontiguousarray(array)
        return dict(shape=list(array.shape), dtype=array.dtype.str, sha256=hashlib.sha256(array.tobytes()).hexdigest())

    report = {}
    for side, hand in hands.items():
        video, q = np.asarray(hand['q_video']), np.asarray(hand['q'])
        require(side in prior and video.dtype == prior[side].dtype and video.shape == prior[side].shape
                and video.tobytes() == prior[side].tobytes(), f'{side}: raw q_video changed')
        require(q.shape == video.shape and np.isfinite(q).all(), f'{side}: invalid authored joint command')
        report[side] = dict(q_video=digest(video), q_command=digest(q), wrist=digest(hand['wrist']),
                            max_abs_joint_delta_rad=float(np.abs(q - video).max()))
    return dict(q_video_unchanged=True, hands=report)


def _initial_body_poses(document, products):
    fit = products['fit']
    ids = list(map(str, fit['object_ids']))
    poses = {name: fit['T_world_object'][ids.index(spec['asset_id']), 0]
             for name, spec in document['entities'].items()}
    poses.update({'hand_' + side: products['hands'][side]['wrist'][0] for side in document['hands']})
    return poses


def compile_scene_model(inputs, products, output):
    import mujoco

    document = inputs.document
    tree,folder,records=robot_scene(inputs,output,products['hands'])
    mapping,dynamics,collisions=add_entities(inputs,products,tree,folder,support_entity='source_support')
    for side,record in records.items():
        mapping['hand_'+side]=dict(body_name=record['root_body'],kind='robot',role='actor')
    for entity,pose in _initial_body_poses(document, products).items():
        body=tree.find(".//body[@name='%s']" % mapping[entity]['body_name'])
        quat=np.empty(4);mujoco.mju_mat2Quat(quat,np.ascontiguousarray(pose[:3,:3]).reshape(9))
        body.set('pos',fmt(pose[:3,3]));body.set('quat',fmt(quat))
        if mapping[entity]['kind']=='robot':
            side=entity.removeprefix('hand_');driver=tree.find(".//body[@name='%s']" % records[side]['wrist_driver'])
            driver.set('pos',fmt(pose[:3,3]));driver.set('quat',fmt(quat))
    from .passive_equilibrium import calibrate_passive_joint_equilibrium_xml
    eq_audit = calibrate_passive_joint_equilibrium_xml(tree, folder, document, products, mapping)
    if eq_audit.get('joints'):
        dump(folder / 'PASSIVE_EQUILIBRIUM_AUDIT.json', eq_audit)
        dynamics['_passive_joint_equilibrium'] = eq_audit
    model_path=folder/'scene.xml';ET.indent(tree);ET.ElementTree(tree).write(model_path,encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(model_path))
    return model, model_path, records, mapping, dynamics, collisions


def _geometry_cache_key(document, products=None):
    """Bind the actual XML inputs, including initial transforms, independently of later motion."""
    from authoring_adapter.state import digest
    from .area_contact_profile import normalize_physics_contact_profile

    spec = document['authoring_state']['spec']
    entity_materials = {}
    for name, entity_spec in sorted((document.get('entities') or {}).items()):
        if not isinstance(entity_spec, dict):
            continue
        mat = {
            key: entity_spec[key]
            for key in ('mass_kg', 'carrier_material', 'carrier_material_spec', 'carrier_inertia')
            if key in entity_spec
        }
        if mat:
            entity_materials[name] = mat
    embodiment_doc = document.get('robot_embodiment') or {}
    physics_doc = document.get('physics') or {}
    contact_profile = normalize_physics_contact_profile(
        physics_doc.get('physics_contact_profile')
        or (embodiment_doc.get('physics_contact_profile') if isinstance(embodiment_doc, dict) else None)
    )
    payload = dict(
        frontend=document['frontend_manifest']['sha256'],
        deployment=document['deployment']['sha256'],
        hints=document['hints']['sha256'],
        mesh_edits=spec['mesh_edits'],
        physics_contact_profile=contact_profile,
    )
    from .collision_fidelity import resolve_fidelity_escalation_policy
    from .passive_equilibrium import resolve_passive_equilibrium_config
    fid_policy = resolve_fidelity_escalation_policy(document.get('collision'), document=document)
    if fid_policy is not None:
        payload['collision_fidelity_policy_sha256'] = fid_policy['policy_sha256']
    eq_cfg = resolve_passive_equilibrium_config(document)
    payload['passive_equilibrium_config'] = eq_cfg.to_dict()
    if contact_profile == 'sharpa_se_pyrua_r49.v1':
        from hardware.profile_loader import hardware_profile_sha256
        payload['hardware_profile_sha256'] = hardware_profile_sha256(contact_profile)
    if isinstance(embodiment_doc, dict) and embodiment_doc:
        payload['robot_embodiment'] = embodiment_doc
    if entity_materials:
        payload['entity_materials'] = entity_materials
    if products is not None:
        payload['initial_poses'] = {name: np.asarray(pose).tolist()
                                    for name, pose in _initial_body_poses(document, products).items()}
        if products.get('support_base'):
            payload['base_supports'] = {
                name: spec['initial_support'] for name, spec in document['entities'].items()
                if spec['asset_id'] in products['support_base']}
    return digest(payload)


def cached_native_model(inputs, products, directory):
    """Load the identical compiled model selected by geometric identity (mesh edits + frontend/deployment/hints)."""
    import fcntl
    import mujoco

    cache = Path(directory) / 'geometry' / _geometry_cache_key(inputs.document, products)
    cache.mkdir(parents=True, exist_ok=True)
    ready = cache / 'COMPILED_MODEL.json'
    with (cache / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ready.exists():
            receipt = read_json(ready)
            if isinstance(receipt.get('robot_embodiment'), dict):
                inputs.document['robot_embodiment'] = copy.deepcopy(receipt['robot_embodiment'])
            else:
                from .area_contact_profile import build_area_contact_embodiment, normalize_physics_contact_profile
                physics_doc = inputs.document.get('physics') or {}
                emb_doc = inputs.document.get('robot_embodiment') or {}
                prof = normalize_physics_contact_profile(
                    physics_doc.get('physics_contact_profile')
                    or (emb_doc.get('physics_contact_profile') if isinstance(emb_doc, dict) else None)
                )
                if prof in ('sharpa_area_contact_v1', 'sharpa_se_pyrua_r49.v1') and isinstance(emb_doc, dict) and 'hands' in emb_doc:
                    inputs.document['robot_embodiment'] = build_area_contact_embodiment(emb_doc, profile=prof)
        else:
            import pass1  # noqa: F401
            from library.model import save_compiled_model_checked
            staging = Path(tempfile.mkdtemp(prefix='native.', dir=cache))
            model, path, records, mapping, dynamics, collisions = compile_scene_model(inputs, products, staging)
            binary = staging / 'scene.mjb'
            save_compiled_model_checked(model, binary)
            receipt = dict(
                geometry_key=cache.name,
                model=ref(binary),
                xml=ref(path),
                records=records,
                mapping=mapping,
                dynamics=dynamics,
                collision=collisions,
                robot_embodiment=copy.deepcopy(inputs.document.get('robot_embodiment')),
            )
            temporary = staging / ready.name
            dump(temporary, receipt)
            os.replace(temporary, ready)
        require(receipt.get('geometry_key') == cache.name, 'Compiled geometry cache identity differs')
        binary, path = (inputs.artifact(receipt[key], generated=False) for key in ('model', 'xml'))
        model = mujoco.MjModel.from_binary_path(str(binary))
    return (model, path, receipt['records'], receipt['mapping'], receipt['dynamics'],
            receipt['collision'], receipt['model'])


def bind_initial_declarations(document):
    try:
        from pass1.frontend.support_graph import resolve_opening_initial_supports
    except ImportError:
        from frontend.support_graph import resolve_opening_initial_supports

    sem_entities = document['authoring_state']['spec']['semantic_spec']['entities']
    entities_kind = {
        name: str(spec.get('kind') or 'free')
        for name, spec in document['entities'].items()
    }
    opening_by_ent = {
        entity: row['phases'][0]
        for entity, row in sem_entities.items()
    }
    resolved, _topo = resolve_opening_initial_supports(entities_kind, opening_by_ent)
    for entity in sem_entities:
        sup = resolved[entity]
        supports = sup['support_entities']
        body_names = [
            str(document['entities'][name].get('body_name') or f'rgb_entity_{name}')
            if name in document['entities']
            else f'rgb_entity_{name}'
            for name in supports
        ]
        document['entities'][entity]['initial_support'] = dict(
            mode=sup['mode'],
            support_body_names=body_names,
        )


OBJECT_INTERACTION_EVIDENCE_SCHEMA = 'pass1.object_interaction_evidence.v1'


def build_object_interaction_evidence_report(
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
    """Build consistent, diagnostic-only Stage 1/2 object near-field interaction facts.

    Shared across fresh Stage 2 checks, reused frozen states, fast mocap entry, Plan C
    auto-geometry publication, and post-calibration rechecks. Accurately classifies
    ``measured``, ``no_eligible_pairs``, ``insufficient_input``, ``partial_coverage``,
    ``truncated``, and ``unmeasured`` without introducing hard gates.
    """
    src_frames_list = [int(f) for f in (() if source_frames is None else source_frames)]
    src_frame_to_idx = {f: idx for idx, f in enumerate(src_frames_list)}
    obs_rgb_set = (
        {int(f) for f in observed_rgb_frames if not isinstance(f, bool) and isinstance(f, (int, np.integer))}
        if observed_rgb_frames is not None
        else None
    )
    changed_set = {
        int(f) for f in (() if changed_source_frames is None else changed_source_frames)
        if not isinstance(f, bool) and isinstance(f, (int, np.integer))
    }

    nf_raw = None
    if isinstance(geom_doc, dict):
        if 'near_field_interactions' in geom_doc and isinstance(geom_doc['near_field_interactions'], dict):
            nf_raw = geom_doc['near_field_interactions']
        elif 'pairs' in geom_doc and isinstance(geom_doc['pairs'], list):
            nf_raw = geom_doc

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
            changed_source_frames=sorted(changed_set),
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

    eff_min_frames = int(nf_raw.get('min_frames')) if isinstance(nf_raw.get('min_frames'), (int, np.integer)) and not isinstance(nf_raw.get('min_frames'), bool) else int(min_frames)
    eff_raw_present = raw_tracks_present if raw_tracks_present is not None else nf_raw.get('raw_tracks_present')
    eff_cur_present = cur_tracks_present if cur_tracks_present is not None else nf_raw.get('cur_tracks_present')
    nf_frame_count = nf_raw.get('frame_count')
    if not (isinstance(nf_frame_count, (int, np.integer)) and not isinstance(nf_frame_count, bool)):
        nf_frame_count = len(src_frames_list) if source_frames is not None else None

    insufficient_reasons = []
    if nf_raw.get('status') == 'insufficient_input' or nf_raw.get('insufficient_input') is True:
        insufficient_reasons.append(str(nf_raw.get('reason') or nf_raw.get('unmeasured_reason') or 'upstream_insufficient_input'))
    if eff_raw_present is False:
        insufficient_reasons.append('missing_raw_object_tracks')
    if eff_cur_present is False:
        insufficient_reasons.append('missing_current_object_tracks')
    raw_pairs_list = nf_raw.get('pairs') if isinstance(nf_raw.get('pairs'), list) else []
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
            changed_source_frames=sorted(changed_set),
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

    mask_by_entity = {}
    if object_observed_mask is not None and object_ids is not None:
        ids_list = [str(x) for x in object_ids]
        mask_arr = np.asarray(object_observed_mask, dtype=bool)
        if mask_arr.ndim == 2 and mask_arr.shape[0] == len(ids_list):
            if isinstance(entities_doc, dict):
                for ent_name, ent_spec in entities_doc.items():
                    if isinstance(ent_spec, dict) and str(ent_spec.get('asset_id')) in ids_list:
                        idx_o = ids_list.index(str(ent_spec['asset_id']))
                        mask_by_entity[str(ent_name)] = mask_arr[idx_o]
            for idx_o, aid in enumerate(ids_list):
                mask_by_entity.setdefault(aid, mask_arr[idx_o])

    def _opt_float(val):
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool) and np.isfinite(float(val)):
            return round(float(val), 4)
        return None

    def _opt_int(val):
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return int(val)
        return None

    pairs_out = []
    degraded_count = 0
    zero_stroke_count = 0
    uncovered_rgb_count = 0

    for row in (nf_raw.get('pairs') or ()):
        if not isinstance(row, dict):
            continue
        actor = str(row.get('actor') or '')
        target = str(row.get('target') or '')
        target_kind = str(row.get('target_kind') or 'unknown')
        raw_sf = row.get('source_frames')
        if isinstance(raw_sf, (list, tuple)) and len(raw_sf) == 2:
            sf_lo, sf_hi = int(raw_sf[0]), int(raw_sf[1])
            sf_range = [sf_lo, sf_hi]
        else:
            sf_lo, sf_hi = None, None
            sf_range = None

        raw_ws = row.get('window_s')
        if isinstance(raw_ws, (list, tuple)) and len(raw_ws) == 2:
            win_s = [_opt_float(raw_ws[0]), _opt_float(raw_ws[1])]
        elif sf_lo is not None and sf_hi is not None and source_clock_s is not None and sf_lo in src_frame_to_idx and sf_hi in src_frame_to_idx:
            win_s = [_opt_float(source_clock_s[src_frame_to_idx[sf_lo]]), _opt_float(source_clock_s[src_frame_to_idx[sf_hi]])]
        else:
            win_s = None

        missing_fields = [
            k for k in (
                'working_point_actor_local_m', 'raw_contact_coverage', 'edited_contact_coverage',
                'raw_effective_stroke_mm', 'edited_effective_stroke_mm',
                'raw_unmasked_stroke_mm', 'edited_unmasked_stroke_mm',
                'edited_max_contiguous_span_mm', 'raw_reversals', 'edited_reversals',
            )
            if row.get(k) is None
        ]

        raw_eff = _opt_float(row.get('raw_effective_stroke_mm'))
        edit_eff = _opt_float(row.get('edited_effective_stroke_mm'))
        collapsed_to_zero = bool(raw_eff is not None and raw_eff > 0.0 and edit_eff is not None and edit_eff == 0.0)
        if collapsed_to_zero:
            zero_stroke_count += 1

        status = str(row.get('status') or 'unmeasured')
        if status == 'degraded':
            degraded_count += 1

        # Missing object observation inputs over this interaction window.
        actor_unobs = None
        target_unobs = None
        cov_status = 'unmeasured'
        if sf_lo is not None and sf_hi is not None and src_frames_list and mask_by_entity:
            win_indices = [idx for idx, f in enumerate(src_frames_list) if sf_lo <= f <= sf_hi]
            if win_indices:
                a_mask = mask_by_entity.get(actor)
                t_mask = mask_by_entity.get(target) if target_kind != 'static' else None
                if a_mask is not None and max(win_indices) < len(a_mask):
                    actor_unobs = int(np.sum(~a_mask[win_indices]))
                if target_kind == 'static':
                    target_unobs = 0
                elif t_mask is not None and max(win_indices) < len(t_mask):
                    target_unobs = int(np.sum(~t_mask[win_indices]))
                if actor_unobs is not None and target_unobs is not None:
                    has_unobs = bool(actor_unobs > 0 or target_unobs > 0)
                    cov_status = 'partial_missing_observations' if has_unobs else 'complete'
                elif actor_unobs is not None or target_unobs is not None:
                    has_unobs = bool((actor_unobs or 0) > 0 or (target_unobs or 0) > 0)
                    cov_status = 'partial_missing_observations' if has_unobs else 'partial_coverage'

        # Corresponding RGB frames & coverage.
        rep_frames = []
        if sf_lo is not None and sf_hi is not None:
            if src_frames_list:
                in_win = [f for f in src_frames_list if sf_lo <= f <= sf_hi]
                if in_win:
                    rep_frames = sorted({in_win[0], in_win[len(in_win) // 2], in_win[-1]})
                else:
                    rep_frames = sorted({sf_lo, sf_hi})
            else:
                rep_frames = sorted({sf_lo, (sf_lo + sf_hi) // 2, sf_hi})

        if obs_rgb_set is None:
            reviewed_in_win = None
            rgb_covered = None
            uncovered_rgb_warning = None
        elif sf_lo is not None and sf_hi is not None:
            reviewed_in_win = sorted(f for f in obs_rgb_set if sf_lo <= f <= sf_hi)
            rgb_covered = bool(reviewed_in_win)
            uncovered_rgb_warning = not rgb_covered
            if uncovered_rgb_warning:
                uncovered_rgb_count += 1
        else:
            reviewed_in_win = []
            rgb_covered = False
            uncovered_rgb_warning = True
            uncovered_rgb_count += 1

        overlaps_cal = bool(
            sf_lo is not None and sf_hi is not None and any(sf_lo <= cf <= sf_hi for cf in changed_set)
        )
        diag_flags = []
        if status != 'preserved':
            diag_flags.append(status)
        if collapsed_to_zero:
            diag_flags.append('effective_stroke_collapsed_to_zero')
        if uncovered_rgb_warning is True:
            diag_flags.append('uncovered_by_reviewed_rgb')
        if cov_status == 'partial_missing_observations':
            diag_flags.append('missing_object_observations')
        elif cov_status == 'partial_coverage':
            diag_flags.append('partial_observation_coverage_unknown')
        if missing_fields:
            diag_flags.append('partial_unmeasured_fields')

        raw_pair_gap_m = _opt_float(row.get('raw_pair_gap_m'))
        raw_wp_dist_m = _opt_float(row.get('raw_wp_dist_m'))
        raw_pen_m = _opt_float(row.get('raw_penetration_depth_m'))
        edit_pair_gap_m = _opt_float(row.get('pair_gap_m'))
        edit_wp_dist_m = _opt_float(row.get('wp_dist_m'))
        edit_pen_m = _opt_float(row.get('penetration_depth_m'))

        pairs_out.append(dict(
            entity_pair=[actor, target],
            actor=actor,
            target=target,
            target_kind=target_kind,
            working_point=dict(
                definition='median_closest_actor_surface_point_in_raw_near_field',
                actor_local_m=(
                    [_opt_float(x) for x in row['working_point_actor_local_m']]
                    if isinstance(row.get('working_point_actor_local_m'), (list, tuple))
                    else None
                ),
                slide_axis_target_local=(
                    [_opt_float(x) for x in row['slide_axis_target_local']]
                    if isinstance(row.get('slide_axis_target_local'), (list, tuple))
                    else None
                ),
            ),
            source_frames=sf_range,
            window_s=win_s,
            raw_gap_mm=dict(
                min_signed_mm=_opt_float(raw_pair_gap_m * 1000.0) if raw_pair_gap_m is not None else None,
                wp_median_dist_mm=_opt_float(raw_wp_dist_m * 1000.0) if raw_wp_dist_m is not None else None,
                penetration_depth_mm=_opt_float(raw_pen_m * 1000.0) if raw_pen_m is not None else None,
            ),
            edited_gap_mm=dict(
                min_signed_mm=_opt_float(row.get('edited_min_gap_mm'))
                if row.get('edited_min_gap_mm') is not None
                else (_opt_float(edit_pair_gap_m * 1000.0) if edit_pair_gap_m is not None else None),
                median_signed_mm=_opt_float(row.get('edited_median_gap_mm')),
                wp_median_dist_mm=_opt_float(row.get('edited_wp_median_dist_mm'))
                if row.get('edited_wp_median_dist_mm') is not None
                else (_opt_float(edit_wp_dist_m * 1000.0) if edit_wp_dist_m is not None else None),
                penetration_depth_mm=_opt_float(edit_pen_m * 1000.0) if edit_pen_m is not None else None,
            ),
            contact_coverage=dict(
                raw=_opt_float(row.get('raw_contact_coverage')),
                edited=_opt_float(row.get('edited_contact_coverage')),
            ),
            effective_stroke_mm=dict(
                raw=raw_eff,
                edited=edit_eff,
                retention_ratio=_opt_float(row.get('stroke_retention_ratio')),
                collapsed_to_zero=collapsed_to_zero,
            ),
            unmasked_stroke_mm=dict(
                raw=_opt_float(row.get('raw_unmasked_stroke_mm')),
                edited=_opt_float(row.get('edited_unmasked_stroke_mm')),
            ),
            contiguous_span_mm=_opt_float(row.get('edited_max_contiguous_span_mm')),
            direction_changes=dict(
                raw_reversals=_opt_int(row.get('raw_reversals')),
                edited_reversals=_opt_int(row.get('edited_reversals')),
                raw_unmasked_reversals=_opt_int(row.get('raw_unmasked_reversals')),
                edited_unmasked_reversals=_opt_int(row.get('edited_unmasked_reversals')),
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
                rgb_covered=rgb_covered,
                uncovered_rgb_warning=uncovered_rgb_warning,
            ),
            overlaps_calibration_change=overlaps_cal,
            status=status,
            diagnostic_flags=diag_flags,
        ))

    warning_count = sum(1 for r in pairs_out if r['status'] != 'preserved')
    partial_coverage_pair_count = sum(
        1 for r in pairs_out
        if (
            r['missing_inputs']['coverage_status'] in ('partial_coverage', 'partial_missing_observations')
            or bool(r['missing_inputs']['missing_fields'])
            or r['rgb_frames']['rgb_covered'] is False
        )
    )
    raw_total_detected = nf_raw.get('total_detected_pairs')
    if not (isinstance(raw_total_detected, (int, np.integer)) and not isinstance(raw_total_detected, bool)):
        raw_total_detected = nf_raw.get('total_pair_count')
    total_detected_pairs = (
        int(raw_total_detected)
        if isinstance(raw_total_detected, (int, np.integer)) and not isinstance(raw_total_detected, bool)
        else len(pairs_out)
    )
    is_truncated = bool(
        nf_raw.get('truncated') is True
        or nf_raw.get('status') == 'truncated'
        or total_detected_pairs > len(pairs_out)
    )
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
        changed_source_frames=sorted(changed_set),
        pair_count=len(pairs_out),
        warning_count=int(warning_count),
        degraded_count=int(degraded_count),
        zero_effective_stroke_count=int(zero_stroke_count),
        uncovered_rgb_pair_count=int(uncovered_rgb_count),
        partial_coverage_pair_count=int(partial_coverage_pair_count),
        truncated=is_truncated,
        total_detected_pairs=int(max(total_detected_pairs, len(pairs_out))),
        pairs=pairs_out,
    )


def assemble(manifest, output, base=None, *, model_cache=None, before_build=lambda _inputs, _products: None,
             sync_settled_objects=False, retarget_mode=None, retarget_constraints_profile=None):
    """Materialize a complete single declaration directly from the original reconstruction.

    When sync_settled_objects=True, pure-object T=0 settling sync runs AFTER object_edits,
    followed by native 28-DoF contact-aware hand retargeting (when enabled/eligible) and
    Stage 3 hand_edits so relative hand edits bind directly to E*(t).
    """
    import pass1  # noqa: F401
    from authoring_adapter.scene_state import (
        materialize_hand_trajectories, materialize_object_trajectories,
        prepare_products,
    )
    from .contact_retarget_pass1 import (
        apply_contact_retarget_28dof_to_products,
        compute_synced_human_inputs,
    )

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if isinstance(manifest, (str, Path)):
        path = Path(manifest).resolve()
        document, base = read_json(path), path.parent
    else:
        document = copy.deepcopy(manifest)
        base = Path(base or '.')
    inputs = Inputs(document, base)
    products = load_products(inputs)
    require(not products.get('passive_patches') and not any(
        part.get('mechanism', {}).get('type') == 'passive_patch'
        for asset in products['assets']['objects'] for part in asset.get('parts', [])),
        'Pass 1 requires standard rigid CoACD geometry without passive patches')
    inputs.authoring_root = output / 'authored_assets'
    spec = prepare_products(inputs, products, inputs.authoring_root)
    hints = read_json(inputs.artifact(document['hints']))
    registration = hints['registration']['support_plane']
    products['semantic_plane_entity'] = registration['entity_id'] if registration else None
    products['authoring_initial_support'] = {name: copy.deepcopy(entity['initial_support'])
                                             for name, entity in document['entities'].items()}
    before_build(inputs, products)
    bind_initial_declarations(document)
    originals = materialize_object_trajectories(spec, document, products)
    if model_cache is None:
        compiled = compile_scene_model(inputs, products, output)
    else:
        *compiled, cached = cached_native_model(inputs, products, model_cache)
        products['cached_native_model'] = cached
    model, path, records, mapping, dynamics, collisions = compiled
    if sync_settled_objects:
        from authoring_adapter.inspection import synchronize_settled_object_tracks
        synced_ok, obj_preview, _, sync_report = synchronize_settled_object_tracks(
            model, document, products, mapping, records)
        products['opening_settled_synced'] = bool(synced_ok)
        products['opening_settled_preview'] = obj_preview
        products['opening_settled_sync'] = sync_report
    native_joint_limits = {
        side: position_control_limits(model, rec['joint_names'], rec['actuator_names'])
        for side, rec in records.items()
    }
    apply_contact_retarget_28dof_to_products(
        inputs,
        products,
        model,
        records,
        mapping,
        spec=spec,
        originals=originals,
        model_cache=model_cache,
        native_joint_limits=native_joint_limits,
        retarget_mode=retarget_mode,
        retarget_constraints_profile=retarget_constraints_profile,
    )
    if products.get('synced_human_inputs') is None:
        products['synced_human_inputs'] = compute_synced_human_inputs(
            spec,
            document,
            products,
            originals,
            mapping=mapping,
            retarget_constraints_profile=retarget_constraints_profile,
        )
    materialize_hand_trajectories(spec, document, products, originals, joint_limits=native_joint_limits)
    products['hand_support_preflight'] = evaluate_scene_hand_support_preflight(inputs, products, collisions)
    authoring_geom_doc = dict(
        mesh_edits=products['semantic_grounding'],
        collision=collisions,
        physical_parameters=dynamics,
        hand_support_preflight=products['hand_support_preflight'],
    )
    if products.get('contact_retarget_28dof') is not None:
        authoring_geom_doc['contact_retarget_28dof'] = products['contact_retarget_28dof']
    if isinstance(products.get('synced_human_inputs'), dict):
        authoring_geom_doc['synced_human_inputs'] = products['synced_human_inputs']['metadata']
    dump(output/'AUTHORING_GEOMETRY.json', authoring_geom_doc)
    return inputs, products, model, path, records, mapping, dynamics, collisions


def authored_reset_inputs(model, document, products, mapping, records):
    """Prepare the same explicit native opening for preview and conversion."""
    import mujoco
    from .embodiment import RobotEmbodimentSpec
    from library.model import set_free, pose_quaternion

    data = mujoco.MjData(model)
    ids = list(map(str, products['fit']['object_ids']))
    for entity, spec in document['entities'].items():
        if mapping[entity]['kind'] != 'free':
            continue
        body_id = model.body(mapping[entity]['body_name']).id
        joint_id = int(model.body_jntadr[body_id])
        pose = products['fit']['T_world_object'][ids.index(spec['asset_id']), 0]
        set_free(model, data, joint_id, pose, native=True)
    for side,record in records.items():
        pose=products['hands'][side]['wrist'][0]
        set_free(model,data,model.joint(record['free_joint']).id,pose,native=True)
        driver=int(model.body_mocapid[model.body(record['wrist_driver']).id])
        data.mocap_pos[driver]=pose[:3,3];data.mocap_quat[driver]=pose_quaternion(pose,native=True)
    for joint in range(model.njnt):
        if model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE:
            first=int(model.jnt_dofadr[joint])
            require(np.all(model.dof_armature[first:first+6]==0), 'Free body armature must be zero')
    for side,record in records.items():
        hand=products['hands'][side]
        for column,(joint,actuator) in enumerate(zip(record['joint_names'],record['actuator_names'])):
            jid=model.joint(joint).id;aid=model.actuator(actuator).id
            opening = hand['q'][0,column]
            data.qpos[model.jnt_qposadr[jid]]=opening;data.ctrl[aid]=opening
    p_names = products.get('passive_joint_names') or ()
    p_pos = products.get('passive_joint_positions')
    if p_names and p_pos is not None:
        for pj_col, pj_name in enumerate(p_names):
            pj_id = model.joint(str(pj_name)).id
            q0 = float(p_pos[0, pj_col])
            require(math.isfinite(q0), f'Non-finite initial passive joint coordinate for {pj_name!r}')
            data.qpos[model.jnt_qposadr[pj_id]] = q0
    mujoco.mj_forward(model,data)
    calibration=copy.deepcopy(document['initial_calibration'])
    calibration['hand_body_names']=[records[side]['root_body'] for side in document['hands']]
    try:
        from pass1.frontend.support_graph import topological_calibration_order
    except ImportError:
        from frontend.support_graph import topological_calibration_order

    all_cal_entries = {
        name: dict(
            body_name=mapping[name]['body_name'],
            kind=spec.get('kind'),
            initial_support=spec['initial_support'],
        )
        for name, spec in document['entities'].items()
    }
    for name in products.get('passive_boxes', {}):
        entity = mapping[name]
        all_cal_entries[name] = dict(
            body_name=entity['body_name'],
            kind=entity.get('kind'),
            initial_support=entity['initial_support'],
        )
    calibration['entities'] = {
        name: dict(
            body_name=all_cal_entries[name]['body_name'],
            initial_support=all_cal_entries[name]['initial_support'],
        )
        for name in topological_calibration_order(all_cal_entries)
    }
    if 'adjacent_hand_penetration_limit_m' in calibration:
        calibration['adjacent_hand_body_pairs'] = RobotEmbodimentSpec.from_dict(
            document['robot_embodiment']).adjacent_rubbing_pairs(model)
    return data, calibration


def convert(manifest, output, base=None, *, model_cache=None, stage3_mode: str = 'privileged_rehearsal',
            retarget_mode=None, retarget_constraints_profile=None, allow_hand_draft_diagnostics: bool = False):
    """Certify one authored scene and freeze its exact formal reset."""
    import mujoco
    import pass1  # noqa: F401
    from measurement_adapter.export_original_reset import InitialCalibrationError, calibrate_initial_state, export_formal_reset
    from evaluation_adapter.bind_reference import build_contract
    from bimanual_reference import VALID_STAGE3_MODES, export_reference
    from authoring_adapter.native_scene import NativeScene, authored_kinematics
    from library.phase_interactions import compile_phases, validate

    require(stage3_mode in VALID_STAGE3_MODES,
            f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
    require(not allow_hand_draft_diagnostics or stage3_mode == 'geometric_init_v1',
            'allow_hand_draft_diagnostics is only permitted when stage3_mode=="geometric_init_v1"')
    output = Path(output).resolve()
    candidate = read_json(manifest) if isinstance(manifest, (str, Path)) else manifest
    require('video_semantic_spec' in candidate, 'Canonical video_semantic_spec is required')
    def bind_interactions(inputs, products):
        document = inputs.document
        semantic = read_json(inputs.artifact(document['video_semantic_spec'], generated=False))
        validate(semantic, frontend_sha256=document['frontend_manifest']['sha256'],
                 video_sha256=document['source']['video']['sha256'], frames=products['frames'],
                 entities=document['entities'], hands=document['hands'], observed_frames=set(semantic['reviewed_frames']))
        products['phase_interaction_contract'] = compile_phases(semantic, products['frames'], products['time_s'])
        declared = document['authoring_state']['spec']['semantic_spec']['entities']
        require(declared == semantic['entities'], 'Semantic review must bind the same complete authoring declaration')

    assemble_kwargs = dict(model_cache=model_cache, before_build=bind_interactions, sync_settled_objects=True)
    if retarget_mode is not None:
        assemble_kwargs['retarget_mode'] = retarget_mode
    if retarget_constraints_profile is not None:
        assemble_kwargs['retarget_constraints_profile'] = retarget_constraints_profile
    inputs, products, model, model_path, records, mapping, dynamics, collisions = assemble(
        manifest, output, base, **assemble_kwargs)
    document = inputs.document
    initial_support_check = check_initial_support(inputs, products)
    hand_support_preflight = products.get('hand_support_preflight') or evaluate_scene_hand_support_preflight(
        inputs, products, collisions)
    raw_video_joints = {side: hand['q_video'].copy() for side, hand in products['hands'].items()}
    audit = products['semantic_grounding']
    audit['hand_support_preflight'] = hand_support_preflight
    if products.get('contact_retarget_28dof') is not None:
        audit['contact_retarget_28dof'] = products['contact_retarget_28dof']
    authored = authored_kinematics(model, document, products, records)
    audit['kinematics'] = authored
    video_joint_audit = hand_reference_audit(products['hands'], raw_video_joints)
    wrist_audit = check_video_wrist_bounds(products['hands'], products['fit']['T_world_camera'])
    from library.model import save_compiled_model_checked
    model_binary = output / 'scene.mjb'
    save_compiled_model_checked(model, model_binary)
    model_hash=sha(model_binary)
    cached = products.get('cached_native_model', ref(model_binary))
    require(model_hash == cached['sha256'], 'Verification model differs from the compiled probe model')
    audit['compiled_model_sha256'] = model_hash
    if authored['joint_position_failures']:
        audit['native_sweep'] = NativeScene(model, document, products, mapping, records).penetration_sweep()
        dump(output/'GEOMETRY_CALIBRATION.json', audit)
        raise ReferenceGateError('Authored joint positions exceeded native joint or servo limits')
    refinement = dict(schema='reference_refinement.report.v1', backend='agent_authored_native_verification',
                      policy=copy.deepcopy(document['reference_refinement']), model_sha256=model_hash,
                      source_clock_preserved=True, reference_optimization_steps=0,
                      video_joint_audit=video_joint_audit, camera_ray_wrist_audit=wrist_audit,
                      hand_support_preflight=hand_support_preflight,
                      physical_success_claimed=False)
    if products.get('contact_retarget_28dof') is not None:
        refinement['contact_retarget_28dof'] = products['contact_retarget_28dof']
    data, calibration = authored_reset_inputs(model, document, products, mapping, records)
    for side, record in records.items():
        root = model.body(record['root_body']).id
        mapping['hand_' + side]['collision_geoms'] = [model.geom(g).name for g in range(model.ngeom)
            if (model.geom_contype[g] or model.geom_conaffinity[g]) and
            _body_descends(model, int(model.geom_bodyid[g]), root)]
    from .contact_retarget_pass1 import compute_synced_human_inputs, compute_synced_inputs_metadata_digest
    from .settled_reference import synchronize_formal_reset
    from library.model import body_pose
    pre_cal_obj_tracks = (
        np.asarray(products['fit']['T_world_object'], dtype=np.float64).copy()
        if isinstance(products.get('fit'), dict) and products['fit'].get('T_world_object') is not None
        else None
    )
    pre_cal_synced = products.get('synced_human_inputs')
    try:
        report = calibrate_initial_state(model, data, calibration)
        if products.get('opening_settled_synced'):
            # Object track E*(t) was already synchronized before hand edits in assemble();
            # align frame 0 exactly to the verified settled opening without re-shifting E*(t).
            fit = products['fit']
            ids = list(map(str, fit['object_ids']))
            for entity, entity_spec in document['entities'].items():
                if mapping[entity]['kind'] != 'free':
                    continue
                fit['T_world_object'][ids.index(entity_spec['asset_id']), 0] = body_pose(
                    data, model.body(mapping[entity]['body_name']).id)
            report['opening_reference_sync'] = copy.deepcopy(products.get('opening_settled_sync', {}))
        else:
            report['opening_reference_sync'] = synchronize_formal_reset(model, data, document, products, mapping, calibration)
    except InitialCalibrationError as error:
        audit['initial_calibration'] = error.report()
        audit['native_sweep'] = NativeScene(model, document, products, mapping, records).penetration_sweep()
        dump(output/'GEOMETRY_CALIBRATION.json', audit)
        raise ReferenceGateError(str(error)) from error

    # Post-compile articulated mechanism verification gate (mj_kinematics sweep + jnt_range + mobility).
    p_names_gate = list(products.get('passive_joint_names') or ())
    p_pos_gate = products.get('passive_joint_positions')
    if p_names_gate and p_pos_gate is not None:
        from .auto_mechanism_discovery import verify_compiled_articulated_mechanisms

        gate_records = []
        q_ref_map = {}
        for entity_id, mrow in mapping.items():
            for part_id, pbind in (mrow.get('parts') or {}).items():
                jname = pbind.get('joint_name')
                if not jname or jname not in p_names_gate:
                    continue
                col_idx = p_names_gate.index(jname)
                q_col = np.asarray(p_pos_gate[:, col_idx], dtype=np.float64)
                obs_rng = pbind.get('observed_range') or [float(np.min(q_col)), float(np.max(q_col))]
                mech_spec = pbind.get('mechanism') or {}
                gate_records.append({
                    'joint_name': jname,
                    'parent_id': entity_id,
                    'parent_body_name': mrow['body_name'],
                    'body_name': pbind['body_name'],
                    'joint_type': str(mech_spec.get('joint_type', 'hinge')),
                    'observed_range': [float(obs_rng[0]), float(obs_rng[1])],
                    'expected_T_object_part': pbind.get('T_object_part'),
                    'expected_axis_child': mech_spec.get('axis'),
                    'expected_pivot_child': mech_spec.get('pos'),
                    'fit_report': mech_spec.get('fit_report'),
                })
                q_ref_map[jname] = q_col
        if gate_records:
            comp_verify = verify_compiled_articulated_mechanisms(
                model,
                mechanism_records=gate_records,
                q_ref_by_joint=q_ref_map,
                initial_data=data,
                run_mobility_check=True,
                run_settle_check=True,
            )
            audit['articulated_compile_verification'] = comp_verify
            if not comp_verify['passed']:
                dump(output/'GEOMETRY_CALIBRATION.json', audit)
                raise ReferenceGateError(
                    f"Post-compile articulated mechanism verification failed: {comp_verify['failures']}"
                )

    # Detect whether formal calibration altered any object pose frames; if so (and always for
    # final export consistency), compute synced human inputs ONCE directly from immutable raw
    # inputs -> final fit['T_world_object'] (NEVER double-applying a transform on already-synced points).
    changed_source_frames = []
    if pre_cal_obj_tracks is not None and isinstance(products.get('fit'), dict) and products['fit'].get('T_world_object') is not None:
        post_cal_obj_tracks = np.asarray(products['fit']['T_world_object'], dtype=np.float64)
        if post_cal_obj_tracks.shape == pre_cal_obj_tracks.shape and post_cal_obj_tracks.ndim == 4:
            changed_idx = np.flatnonzero(
                np.any(np.abs(post_cal_obj_tracks - pre_cal_obj_tracks) > 1e-12, axis=(0, 2, 3))
            )
            frames_arr = np.asarray(products['frames'], dtype=np.int64)
            changed_source_frames = [int(frames_arr[i]) for i in changed_idx if 0 <= int(i) < len(frames_arr)]

    final_synced = compute_synced_human_inputs(
        document['authoring_state']['spec'],
        document,
        products,
        originals=None,
        mapping=mapping,
        retarget_constraints_profile=retarget_constraints_profile,
    )
    max_kp_shift_m = 0.0
    max_wrist_shift_m = 0.0
    if (
        isinstance(pre_cal_synced, dict)
        and pre_cal_synced.get('keypoints_synced') is not None
        and final_synced.get('keypoints_synced') is not None
        and pre_cal_synced['keypoints_synced'].shape == final_synced['keypoints_synced'].shape
    ):
        max_kp_shift_m = float(np.max(np.linalg.norm(
            final_synced['keypoints_synced'] - pre_cal_synced['keypoints_synced'], axis=-1
        )))
    if (
        isinstance(pre_cal_synced, dict)
        and pre_cal_synced.get('wrist_synced') is not None
        and final_synced.get('wrist_synced') is not None
        and pre_cal_synced['wrist_synced'].shape == final_synced['wrist_synced'].shape
    ):
        max_wrist_shift_m = float(np.max(np.linalg.norm(
            final_synced['wrist_synced'][..., :3, 3] - pre_cal_synced['wrist_synced'][..., :3, 3], axis=-1
        )))
    final_synced['metadata']['calibration_changed_object_tracks'] = bool(changed_source_frames)
    final_synced['metadata']['calibration_changed_source_frames'] = list(changed_source_frames)
    final_synced['metadata']['recomputed_from_raw_once_after_calibration'] = bool(changed_source_frames)
    final_synced['metadata']['max_synced_kp_shift_from_pre_cal_m'] = float(max_kp_shift_m)
    final_synced['metadata']['max_synced_wrist_shift_from_pre_cal_m'] = float(max_wrist_shift_m)
    final_synced['metadata']['synced_inputs_digest'] = compute_synced_inputs_metadata_digest(
        final_synced['metadata']
    )
    products['synced_human_inputs'] = final_synced
    audit['synced_human_inputs'] = copy.deepcopy(final_synced['metadata'])
    refinement['synced_human_inputs'] = copy.deepcopy(final_synced['metadata'])

    audit['initial_calibration'] = dict(passed=True, **report)
    native_final = NativeScene(model, document, products, mapping, records)
    sweep = native_final.penetration_sweep()
    audit['native_sweep'] = sweep
    try:
        from authoring_adapter.inspection import measure_near_field_interactions
        nf_final = measure_near_field_interactions(native_final)
    except Exception:
        nf_final = None
    semantic_reviewed_frames = None
    try:
        semantic_doc_for_obj = read_json(inputs.artifact(document['video_semantic_spec'], generated=False))
        if isinstance(semantic_doc_for_obj, dict) and isinstance(semantic_doc_for_obj.get('reviewed_frames'), list):
            semantic_reviewed_frames = semantic_doc_for_obj['reviewed_frames']
    except Exception:
        semantic_reviewed_frames = None
    fit_for_obj = products.get('fit') or {}
    obj_interaction_evidence = build_object_interaction_evidence_report(
        nf_final,
        source_frames=products.get('frames'),
        source_clock_s=products.get('time_s'),
        observed_rgb_frames=semantic_reviewed_frames,
        object_observed_mask=fit_for_obj.get('object_observed_mask'),
        object_ids=fit_for_obj.get('object_ids'),
        entities_doc=document.get('entities'),
        entry_point='post_calibration_recheck' if changed_source_frames else 'final_conversion_check',
        rechecked_after_calibration=bool(changed_source_frames),
        changed_source_frames=changed_source_frames,
        raw_tracks_present=(fit_for_obj.get('T_world_object_raw') is not None),
        cur_tracks_present=(fit_for_obj.get('T_world_object') is not None),
    )
    products['object_interaction_evidence'] = obj_interaction_evidence
    audit['object_interaction_evidence'] = copy.deepcopy(obj_interaction_evidence)
    refinement['object_interaction_evidence'] = copy.deepcopy(obj_interaction_evidence)
    hand_owners = {'hand_' + side for side in document['hands']}
    sweep_failures = list(sweep.get('failures') or ())
    hand_sweep_failures = [
        row for row in sweep_failures
        if any(ent in hand_owners for ent in (row.get('entities') or ()))
    ]
    non_hand_sweep_failures = [
        row for row in sweep_failures
        if not any(ent in hand_owners for ent in (row.get('entities') or ()))
    ]
    authored_hand_failures = [
        dict(hand=str(h_side), **f_row)
        for h_side, h_row in (authored.get('hands') or {}).items()
        if isinstance(h_row, dict)
        for f_row in (h_row.get('failures') or ())
        if isinstance(f_row, dict)
    ]
    global_hand_kinematics_verified = bool(authored['passed'])
    global_hand_geometry_verified = bool(len(hand_sweep_failures) == 0)
    if allow_hand_draft_diagnostics:
        hand_draft_diag = dict(
            allow_hand_draft_diagnostics=True,
            scene_and_reset_hard_verified=True,
            global_hand_kinematics_verified=global_hand_kinematics_verified,
            global_hand_geometry_verified=global_hand_geometry_verified,
            non_hand_penetration_sweep_passed=bool(len(non_hand_sweep_failures) == 0),
            hand_sweep_failure_count=len(hand_sweep_failures),
            non_hand_sweep_failure_count=len(non_hand_sweep_failures),
            hand_sweep_max_penetration_m=max((-float(r['signed_gap_m']) for r in hand_sweep_failures), default=0.0),
            hand_sweep_max_excess_m=max((float(r['excess_m']) for r in hand_sweep_failures), default=0.0),
            hand_sweep_failures=copy.deepcopy(hand_sweep_failures[:32]),
            hand_kinematics_failure_count=len(authored_hand_failures),
            hand_kinematics_failures=copy.deepcopy(authored_hand_failures[:32]),
        )
        audit['hand_draft_diagnostics'] = hand_draft_diag
        refinement['hand_draft_diagnostics'] = copy.deepcopy(hand_draft_diag)
        refinement['scene_and_reset_hard_verified'] = True
        refinement['global_hand_kinematics_verified'] = global_hand_kinematics_verified
        refinement['global_hand_geometry_verified'] = global_hand_geometry_verified
    dump(output/'GEOMETRY_CALIBRATION.json', audit)
    if non_hand_sweep_failures:
        raise ReferenceGateError('Authored scene/object reference exceeded a deployed non-hand native geometry bound')
    if not allow_hand_draft_diagnostics and (not authored['passed'] or not sweep['passed']):
        raise ReferenceGateError('Authored reference exceeded a deployed kinematics or native geometry bound')

    require(hand_reference_audit(products['hands'], raw_video_joints) == video_joint_audit,
            'Native calibration changed the prescribed wrist or joint trajectory')
    save_compiled_model_checked(model, model_binary)
    require(sha(model_binary)==model_hash,'Initial calibration changed the compiled model')
    formal_reset=export_formal_reset(model,data,model_hash,output/'formal_reset',report)
    contract=build_contract(model,document,mapping,model_sha256=model_hash)
    dump(output/'WHOLE_HAND_CONTRACT.json',contract)
    dump(output/'INPUT_MANIFEST.json',document)
    dump(output/'COLLISION_PREPARATION.json',collisions)
    dump(output/'GEOMETRY_INVENTORY.json',dict(model_sha256=model_hash,entities=mapping,
        geoms=[dict(id=g,name=model.geom(g).name,body=model.body(int(model.geom_bodyid[g])).name)
               for g in range(model.ngeom)],physical_parameters=dynamics))
    refinement['semantic_grounding'] = products['semantic_grounding']
    export_ref_kwargs = dict(
        model=model, data=data, document=document, products=products, model_path=model_path,
        mapping=mapping, robot_records=records, formal_reset=formal_reset,
        whole_hand_contract=ref(output/'WHOLE_HAND_CONTRACT.json'), input_manifest=ref(output/'INPUT_MANIFEST.json'),
        reference_report=refinement, reference_report_path=output/'REFERENCE_REFINEMENT.json',
        output=output/'reference', stage3_mode=stage3_mode,
    )
    if allow_hand_draft_diagnostics:
        export_ref_kwargs['allow_hand_draft_diagnostics'] = True
    export_reference(**export_ref_kwargs)
    bundle=ref(output/'reference/RESULT.json')
    measurement=dict(schema='reference_bundle.measurement_inputs.v1',reference_bundle=bundle,
        formal_reset=formal_reset,compiled_model_sha256=model_hash,entities=mapping,
        whole_hand_contract=ref(output/'WHOLE_HAND_CONTRACT.json'),assistance='none')
    dump(output/'MEASUREMENT_INPUTS.json',measurement)
    receipt=dict(schema='video_only.scene_adapter_receipt.v1',status='conversion_complete',
        stage3_mode=stage3_mode,
        reference_bundle=bundle,formal_reset=formal_reset,model=ref(model_path),compiled_model=ref(model_binary),
        compiled_model_sha256=model_hash,native_compilations=1,initial_calibration=report,
        geometry_inventory=ref(output/'GEOMETRY_INVENTORY.json'),measurement_inputs=ref(output/'MEASUREMENT_INPUTS.json'),
        input_manifest=ref(output/'INPUT_MANIFEST.json'),reference_refinement=ref(output/'REFERENCE_REFINEMENT.json'),frontend_manifest=document['frontend_manifest'],
        hints=document['hints'],input_fingerprints=inputs.fingerprints,
        initial_support_check=initial_support_check,hand_support_preflight=hand_support_preflight,
        physical_success_claimed=False)
    if allow_hand_draft_diagnostics:
        # Read post-export_reference merged flags (includes coupling_modes hand penetration diagnostics).
        receipt['scene_and_reset_hard_verified'] = bool(refinement.get('scene_and_reset_hard_verified', True))
        receipt['global_hand_kinematics_verified'] = bool(
            refinement.get('global_hand_kinematics_verified', global_hand_kinematics_verified)
        )
        receipt['global_hand_geometry_verified'] = bool(
            refinement.get('global_hand_geometry_verified', global_hand_geometry_verified)
        )
        receipt['hand_draft_diagnostics'] = copy.deepcopy(
            refinement.get('hand_draft_diagnostics', audit['hand_draft_diagnostics'])
        )
    dump(output/'ADAPTER_RECEIPT.json',receipt)
    return receipt


def _body_descends(model,body,root):
    while body and body!=root: body=int(model.body_parentid[body])
    return body==root
