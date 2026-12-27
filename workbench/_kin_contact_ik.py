"""White-box contact-keyframe IK, SSOT force preload, contact rolling continuation, and path interpolation.

Design invariants (strictly embodiment-agnostic & white-box):
- Zero hardcoded digit names, actuator names, object IDs, or task recipes: every hand, chain,
  region, and collision geom is discovered dynamically from ``ctx.meta`` and ``ctx.model``.
- Strictly read-only on ``ctx.data`` and zero hidden ``mj_step``: contact-keyframe IK uses
  ``ctx.kin.hand_fk`` / ``ctx.kin.hand_gaps`` + private ``mujoco.MjData(model)`` with exact
  affine position-servo mapping (``resolve_affine_position_servo_map``) and oriented geom-pair
  witnesses (``orient_geom_pair_distance``); force preload delegates 100% to
  ``ctx.kin.force_to_ctrl_delta``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ._kin_comotion import _clip_f4_safe_1d, _interp_pose_track
from ._kin_hand_geom import (
    _as_float_array,
    _resolve_hand_kinematics,
    compute_hand_fk,
    compute_hand_gaps,
    get_chains_fast,
    get_static_meta_fast,
    orient_geom_pair_distance,
    pose_hand_and_obj_scratch,
    prepare_obj_gap_geometry,
    resolve_affine_position_servo_map,
)
from ._kin_memo import (
    canonical_digest,
    chains_signature_for_sides,
    compute_model_fingerprint,
)
from .candidate import Candidate, RolloutResult, _copy_mutable_dense
from .kinematics_math import Pose, quat_hemisphere_align, quat_normalize_wxyz

# Physical / numerical defaults (all exposed as explicit parameters on public functions):
# - _DEFAULT_PRIOR_SCALE: soft trust radii (15 mm wrist pos, 0.14 rad ~8 deg wrist rot, 0.24 rad ~14 deg joint)
# - _DEFAULT_GOAL_SIGMA_M: 3.0 mm landmark weighting scale
# - _DEFAULT_GAP_SIGMA_M: 0.8 mm exact contact gap weighting scale (matches hardware/arm_hand_kinematics.py:POS_TOL_M)
# - _DEFAULT_PIN_SIGMA_M: 0.25 mm material-point witness pin weighting scale for contact rolling
# - _DEFAULT_CLEAR_M: 1.5 mm non-contact link clearance buffer against target object
# - _LIMIT_SNAP_TOL_RAD: 1e-4 rad numerical guard preventing dogbox ftol stall when starting within fp32 noise of bounds
# - _DIGIT_BARRIER_SCAN_MARGIN_M: 6.0 mm broad-phase proximity buffer beyond requested inter-chain clearance
# - _DEFAULT_STEP_LIMIT_SCALE: 0.65 trust-region step damping factor for damped Gauss-Newton updates
# - _DEFAULT_MAX_STEP_FRACTION: 0.80 under-relaxation ceiling on linearized contact-IK Gauss-Newton steps
# - _DEFAULT_CONV_TOL: 3e-3 normalized step-norm convergence criterion
# - _DEFAULT_SMOOTH_S: 0.030 s (~3.75x nominal 8 ms control step) Gaussian command smoothing
# - _DEFAULT_RAMP_IN_S: 0.150 s C^2 quintic blend ramp
_DEFAULT_PRIOR_SCALE: tuple[float, float, float] = (0.015, 0.14, 0.24)
_DEFAULT_GOAL_SIGMA_M: float = 0.003
_DEFAULT_GAP_SIGMA_M: float = 0.0008
_DEFAULT_PIN_SIGMA_M: float = 0.00025
_DEFAULT_CLEAR_M: float = 0.0015
_LIMIT_SNAP_TOL_RAD: float = 1e-4
_DIGIT_BARRIER_SCAN_MARGIN_M: float = 0.006
_DEFAULT_STEP_LIMIT_SCALE: float = 0.65
_DEFAULT_MAX_STEP_FRACTION: float = 0.8
_DEFAULT_CONV_TOL: float = 3e-3
_DEFAULT_SMOOTH_S: float = 0.03
_DEFAULT_RAMP_IN_S: float = 0.15


def _require_bool(name: str, val: Any) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f'{name} must be bool, got {type(val).__name__}')
    return bool(val)


def _require_int_not_bool(name: str, val: Any, *, min_val: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f'{name} must be an integer (not bool), got {val!r}')
    out = int(val)
    if min_val is not None and out < int(min_val):
        raise ValueError(f'{name} must be >= {int(min_val)}, got {out}')
    return out


def _require_finite_float_not_bool(
    name: str,
    val: Any,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite real numeric scalar (not bool/complex), got {val!r}')
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f'{name} must be finite, got {val!r}')
    if min_val is not None:
        if strict_min and out <= float(min_val):
            raise ValueError(f'{name} must be > {min_val}, got {out}')
        if not strict_min and out < float(min_val):
            raise ValueError(f'{name} must be >= {min_val}, got {out}')
    if max_val is not None and out > float(max_val):
        raise ValueError(f'{name} must be <= {max_val}, got {out}')
    return out


def _require_pose7_wxyz(name: str, val: Any) -> np.ndarray:
    if isinstance(val, Pose):
        arr = _as_float_array(name, val.as_pose7())
    elif isinstance(val, Mapping):
        p_raw = val.get('pos_m', val.get('pos_world_m', val.get('pos')))
        q_raw = val.get('quat_wxyz', val.get('quat'))
        if p_raw is None or q_raw is None:
            raise ValueError(f"{name} mapping must contain ('pos_m'|'pos_world_m') and 'quat_wxyz'")
        p_arr = _as_float_array(f'{name}.pos', p_raw)
        q_arr = _as_float_array(f'{name}.quat_wxyz', q_raw)
        if p_arr.ndim != 1 or p_arr.shape != (3,) or q_arr.ndim != 1 or q_arr.shape != (4,):
            raise ValueError(f'{name} mapping must have 1D 3D pos and 1D 4D quat_wxyz, got {p_arr.shape} and {q_arr.shape}')
        arr = np.concatenate([p_arr, q_arr])
    else:
        if isinstance(val, (str, bytes, bool, np.bool_, complex, np.complexfloating)):
            raise TypeError(f'{name} must be 7D xyz+wxyz, Pose, or pose dict (not {type(val).__name__})')
        arr = _as_float_array(name, val)
    if arr.ndim != 1 or arr.shape != (7,) or not bool(np.isfinite(arr).all()):
        raise ValueError(f'{name} must be finite 1D 7D xyz+wxyz, got shape {arr.shape}')
    qn = float(np.linalg.norm(arr[3:7]))
    if not math.isfinite(qn) or qn < 1e-8:
        raise ValueError(f'{name} quaternion has near-zero or non-finite norm')
    out = arr.copy()
    out[3:7] /= qn
    return out


def _resolve_obj_pose7(
    ctx: Any,
    kin_api: Any,
    obj_id: Any,
    obj_pose: Any,
    *,
    keyframe: Any = None,
    fallback_t_s: Any = None,
) -> np.ndarray:
    """Resolve explicit 7D/Pose/dict ``obj_pose``, reuse matching ``keyframe['obj_pose']``, or sample reference track at ``t_s``."""
    if obj_pose is not None:
        return _require_pose7_wxyz('obj_pose', obj_pose)
    if isinstance(keyframe, Mapping) and keyframe.get('obj_pose') is not None:
        bound_oid = keyframe.get('obj_pose_obj_id')
        if bound_oid is None or str(bound_oid) == str(obj_id):
            return _require_pose7_wxyz('keyframe.obj_pose', keyframe['obj_pose'])
    if fallback_t_s is None:
        raise ValueError("obj_pose=None requires keyframe dict with 't_s' (e.g. from ctx.kin.sample_keyframe)")
    t_val = _require_finite_float_not_bool('t_s', fallback_t_s)
    tr = kin_api.object_reference_track(obj_id)
    rt = np.asarray(tr['times_s'], dtype=np.float64).reshape(-1)
    if rt.size == 0:
        raise ValueError(f'Reference track for {obj_id!r} is empty')
    dt_tol = float(get_static_meta_fast(ctx).get('dt_s') or 0.01) + 1e-6
    if t_val < float(rt[0]) - dt_tol or t_val > float(rt[-1]) + dt_tol:
        raise ValueError(
            f"keyframe t_s={t_val:.4f}s exceeds reference track range [{float(rt[0]):.4f}, {float(rt[-1]):.4f}]s for {obj_id!r}"
        )
    p_o, q_o = _interp_pose_track(rt, tr['pos_world_m'], tr['quat_wxyz'], np.array([t_val]))
    return _require_pose7_wxyz('obj_pose', np.concatenate([p_o[0], q_o[0]]))


def _is_collision_geom(model: mujoco.MjModel, gid: int) -> bool:
    return (
        0 <= int(gid) < int(model.ngeom)
        and (int(model.geom_contype[int(gid)]) != 0 or int(model.geom_conaffinity[int(gid)]) != 0)
    )


def _chain_endpoint_collision_geom(
    model: mujoco.MjModel,
    chain: Mapping[str, Any],
    allowed_gids: set[int] | None = None,
) -> int | None:
    """Deterministically resolve a chain's distal endpoint collision geom ID (SSOT across kin & clearance_map)."""
    ep_bid = chain.get('endpoint_body_id')
    col_gids = [
        int(g) for g in (chain.get('geom_ids') or ())
        if _is_collision_geom(model, int(g)) and (allowed_gids is None or int(g) in allowed_gids)
    ]
    if not col_gids:
        return None
    if ep_bid is not None:
        ep_col = [g for g in col_gids if int(model.geom_bodyid[g]) == int(ep_bid)]
        if ep_col:
            return int(ep_col[-1])
    return int(col_gids[-1])


def _resolve_hand_contact_geom_id(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    key: Any,
    chain_gid_set: set[int],
    *,
    label: str,
) -> int:
    """Resolve an integer collision geom ID, MuJoCo geom name, ``chain_id``, or unique ``region_tag`` on ``side``."""
    valid_col_gids = {int(g) for g in chain_gid_set if _is_collision_geom(model, int(g))}
    if isinstance(key, (bool, np.bool_)):
        raise TypeError(f'{label} key must be geom_id int or chain_id/region_tag/geom str (not bool)')
    if isinstance(key, (int, np.integer)):
        gid = int(key)
        if gid not in valid_col_gids:
            raise ValueError(f'{label} geom_id {gid} is not a chain collision geom on side {side!r}')
        return gid
    if isinstance(key, str):
        raw = key.strip()
        if not raw:
            raise ValueError(f'{label} key must be non-empty')
        low = raw.lower()
        side_chains = [c for c in chains if str(c.get('side')) == str(side)]
        cid_hits = [c for c in side_chains if str(c.get('chain_id') or '').strip().lower() == low]
        if cid_hits:
            gid = _chain_endpoint_collision_geom(model, cid_hits[0], valid_col_gids)
            if gid is None:
                raise ValueError(f'{label} chain {raw!r} on side {side!r} has no collision geom')
            return gid
        tag_hits = [
            c for c in side_chains
            if low in {str(t).strip().lower() for t in (c.get('region_tags') or ())}
        ]
        if len(tag_hits) == 1:
            gid = _chain_endpoint_collision_geom(model, tag_hits[0], valid_col_gids)
            if gid is None:
                raise ValueError(f'{label} region {raw!r} on side {side!r} has no collision geom')
            return gid
        if len(tag_hits) > 1:
            cids = [str(c.get('chain_id')) for c in tag_hits]
            raise ValueError(f'{label} region_tag {raw!r} is ambiguous on side {side!r} (matches {cids}); use chain_id or geom_id')
        gid_name = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, raw))
        if gid_name >= 0:
            if gid_name not in valid_col_gids:
                raise ValueError(f'{label} geom {raw!r} (id={gid_name}) is not a chain collision geom on side {side!r}')
            return gid_name
        avail = [
            (str(c.get('chain_id')), list(c.get('region_tags') or ()), _chain_endpoint_collision_geom(model, c, valid_col_gids))
            for c in side_chains
        ]
        raise ValueError(f'{label} key {raw!r} did not match any chain_id, region_tag, or collision geom on side {side!r}; available={avail}')
    raise TypeError(f'{label} key must be geom_id int or chain_id/region_tag/geom str, got {type(key).__name__}')


def _require_rollout_result(row: Any, fn_name: str) -> RolloutResult:
    """Validate that ``row`` is a single materialized ``RolloutResult`` with an actionable hint on ``BatchResult``."""
    if isinstance(row, RolloutResult):
        return row
    hint = ' (pass br.best or br.rows[0])' if (hasattr(row, 'best') and hasattr(row, 'rows')) else ''
    raise TypeError(f'{fn_name} expects a RolloutResult{hint}, got {type(row).__name__}')


def _require_float_sequence(name: str, val: Any) -> np.ndarray:
    """Accept a finite real scalar (not bool/complex) or non-empty 1D sequence of finite real floats."""
    if isinstance(val, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
        raise TypeError(f'{name} must be a finite real float or 1D sequence of floats (not {type(val).__name__})')
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f'{name} must be finite, got {val!r}')
        return np.array([f], dtype=np.float64)
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_ or val.dtype.kind == 'b':
            raise TypeError(f'{name} must not be a boolean array')
        if val.dtype.kind not in ('i', 'u', 'f'):
            raise TypeError(f'{name} must be a real numeric 1D array, got dtype {val.dtype}')
        if val.ndim != 1 or val.size == 0:
            raise ValueError(f'{name} must be a non-empty 1D array of finite real floats, got shape {val.shape}')
        arr = np.asarray(val, dtype=np.float64)
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f'{name} must contain only finite floats')
        return arr.copy()
    if not isinstance(val, Sequence):
        raise TypeError(f'{name} must be a finite real float or 1D sequence of floats, got {type(val).__name__}')
    items = list(val)
    if not items:
        raise ValueError(f'{name} must be a non-empty 1D sequence of finite real floats')
    out = np.empty((len(items),), dtype=np.float64)
    for i, item in enumerate(items):
        if isinstance(item, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise TypeError(f'{name}[{i}] must be a real float (not {type(item).__name__})')
        fv = float(item)
        if not math.isfinite(fv):
            raise ValueError(f'{name}[{i}] must be finite, got {item!r}')
        out[i] = fv
    return out


def _quintic_ramp(u: np.ndarray | float) -> np.ndarray:
    """C^2 minimum-jerk quintic smoothstep on [0, 1]."""
    r = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return r * r * r * (10.0 + r * (-15.0 + 6.0 * r))


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.ndim == 1:
        qn = quat_normalize_wxyz(q.reshape(1, 4))[0]
        return Rotation.from_quat(qn[[1, 2, 3, 0]])
    qn = quat_normalize_wxyz(q)
    return Rotation.from_quat(qn[:, [1, 2, 3, 0]])


def _rot_to_quat_wxyz(rot: Rotation) -> np.ndarray:
    q_xyzw = np.asarray(rot.as_quat(), dtype=np.float64)
    if q_xyzw.ndim == 1:
        return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    return np.roll(q_xyzw, 1, axis=-1)


def _extract_cand_and_dense(cand: Any) -> tuple[Candidate, Mapping[str, Any]]:
    base = cand.cand if (hasattr(cand, 'cand') and hasattr(cand, 'ok') and isinstance(cand.cand, Candidate)) else cand
    if isinstance(base, RolloutResult):
        base = base.as_candidate()
    if not isinstance(base, Candidate):
        raise TypeError(f'Expected Candidate, EditOutcome, or RolloutResult, got {type(cand).__name__}')
    return base, base.as_dense().dense_commands


def _unpack_keyframe(keyframe: Any, nu: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    """Accept either a keyframe dict ``{'pos_m','quat_wxyz','ctrl',...}`` or 3-tuple ``(pos, quat, ctrl)``."""
    t_s: float | None = None
    if isinstance(keyframe, Mapping):
        p_raw = keyframe.get('pos_m', keyframe.get('wrist_pos_m'))
        q_raw = keyframe.get('quat_wxyz', keyframe.get('wrist_quat_wxyz'))
        u_raw = keyframe.get('ctrl', keyframe.get('actuator_target'))
        if keyframe.get('t_s') is not None:
            t_s = _require_finite_float_not_bool('keyframe.t_s', keyframe['t_s'])
    elif isinstance(keyframe, (tuple, list)) and len(keyframe) == 3:
        p_raw, q_raw, u_raw = keyframe
    else:
        raise TypeError(
            "Expected keyframe dict ({'pos_m','quat_wxyz','ctrl'}) or (pos, quat, ctrl) 3-tuple"
        )
    p = _as_float_array('pos_m', p_raw).reshape(-1)
    q = _as_float_array('quat_wxyz', q_raw).reshape(-1)
    u = _as_float_array('ctrl', u_raw).reshape(-1)
    if p.size != 3 or q.size != 4 or u.size != int(nu):
        raise ValueError(f'Keyframe shapes must be pos(3), quat(4), ctrl({nu}); got {p.shape}, {q.shape}, {u.shape}')
    if not (bool(np.isfinite(p).all()) and bool(np.isfinite(q).all()) and bool(np.isfinite(u).all())):
        raise ValueError('Keyframe contains non-finite values')
    qn = float(np.linalg.norm(q))
    if qn < 1e-8:
        raise ValueError('Keyframe quaternion has near-zero norm')
    return p.copy(), (q / qn).copy(), u.copy(), t_s


_Z_MESH_T = int(mujoco.mjtGeom.mjGEOM_MESH)
_Z_CAPSULE_T = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_Z_CYL_T = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_Z_SPHERE_T = int(mujoco.mjtGeom.mjGEOM_SPHERE)


def _prepare_geom_z_specs(model: mujoco.MjModel, geom_ids: np.ndarray) -> list[tuple[int, Any]]:
    """Precompute immutable per-geom shape specs for repeated ``_geom_min_world_z`` queries."""
    specs: list[tuple[int, Any]] = []
    for gid in geom_ids.tolist():
        g = int(gid)
        gt = int(model.geom_type[g])
        if gt == _Z_MESH_T:
            mid = int(model.geom_dataid[g])
            adr = int(model.mesh_vertadr[mid])
            num = int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[adr : adr + num] if num > 0 else None
            specs.append((_Z_MESH_T, verts))
        elif gt == _Z_SPHERE_T:
            specs.append((_Z_SPHERE_T, float(model.geom_size[g, 0])))
        elif gt == _Z_CAPSULE_T:
            sz = model.geom_size[g]
            specs.append((_Z_CAPSULE_T, (float(sz[0]), float(sz[1]))))
        elif gt == _Z_CYL_T:
            sz = model.geom_size[g]
            specs.append((_Z_CYL_T, (float(sz[0]), float(sz[1]))))
        else:
            sz = model.geom_size[g]
            specs.append((-1, (float(sz[0]), float(sz[1]), float(sz[2]))))
    return specs


def _geom_min_world_z(
    model: mujoco.MjModel,
    geom_ids: np.ndarray,
    fk_xyz: np.ndarray,
    fk_rot: np.ndarray,
    *,
    z_specs: Sequence[tuple[int, Any]] | None = None,
) -> np.ndarray:
    """Exact minimum world-Z height of each collision geom in ``fk_xyz[G,3], fk_rot[G,3,3]``."""
    h = np.asarray(fk_xyz[:, 2], dtype=np.float64).copy()
    specs = _prepare_geom_z_specs(model, geom_ids) if z_specs is None else z_specs
    for i, (gt, payload) in enumerate(specs):
        z_local = fk_rot[i, 2, :]
        if gt == _Z_MESH_T:
            if payload is not None:
                h[i] += float(np.min(payload @ z_local))
        elif gt == _Z_SPHERE_T:
            h[i] -= payload
        elif gt == _Z_CAPSULE_T:
            h[i] -= payload[0] + payload[1] * abs(float(z_local[2]))
        elif gt == _Z_CYL_T:
            h[i] -= payload[0] * math.hypot(float(z_local[0]), float(z_local[1])) + payload[1] * abs(float(z_local[2]))
        else:
            h[i] -= (
                payload[0] * abs(float(z_local[0]))
                + payload[1] * abs(float(z_local[1]))
                + payload[2] * abs(float(z_local[2]))
            )
    return h


def _precompute_inter_chain_pairs(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute sorted colliding inter-chain geom pairs and summed bounding radii for ``side``."""
    chain_geoms = [list(c['geom_ids']) for c in chains if str(c.get('side')) == str(side)]
    pairs: set[tuple[int, int]] = set()
    for i, ch_a in enumerate(chain_geoms):
        for ch_b in chain_geoms[:i]:
            for ga in ch_a:
                gi = int(ga)
                for gb in ch_b:
                    gj = int(gb)
                    if gi != gj:
                        pairs.add((gi, gj) if gi < gj else (gj, gi))
    ga_list: list[int] = []
    gb_list: list[int] = []
    rb_list: list[float] = []
    contype = model.geom_contype
    conaff = model.geom_conaffinity
    rbound = model.geom_rbound
    for ga, gb in sorted(pairs):
        if not ((int(contype[ga]) & int(conaff[gb])) or (int(contype[gb]) & int(conaff[ga]))):
            continue
        ga_list.append(ga)
        gb_list.append(gb)
        rb_a = float(rbound[ga])
        rb_b = float(rbound[gb])
        rb_list.append((rb_a + rb_b) if (rb_a > 0.0 and rb_b > 0.0) else -1.0)
    return (
        np.asarray(ga_list, dtype=np.int64),
        np.asarray(gb_list, dtype=np.int64),
        np.asarray(rb_list, dtype=np.float64),
    )


def _inter_chain_barrier_rows(
    ctx: Any,
    side: str,
    ctrl: np.ndarray,
    aids: np.ndarray,
    jids: np.ndarray,
    dq_du: np.ndarray,
    q_off: np.ndarray,
    margin_m: float,
    *,
    scan_margin_m: float = _DIGIT_BARRIER_SCAN_MARGIN_M,
    scratch: mujoco.MjData,
    hull_cache: dict[int, Any] | None = None,
    kin_api: Any = None,
    precomputed_pose: bool = False,
    precomputed_pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    dof_ids: np.ndarray | None = None,
    jac_a: np.ndarray | None = None,
    jac_b: np.ndarray | None = None,
) -> list[tuple[int, int, float, np.ndarray]]:
    """Linearized inter-chain soft clearance constraints on a private ``MjData`` (zero ``ctx.data`` mutation).

    Uses SSOT ``orient_geom_pair_distance`` (immune to MuJoCo 3.3.7 swapped endpoints on mixed geom types)
    and exact affine position-servo mapping ``q_eq = ctrl * dq_du + q_off`` for both FK and control gradients.
    Inter-chain distances and joint-space gradients are strictly SE(3)-invariant under rigid hand-root motion,
    so when ``precomputed_pose=True`` this directly reuses the already-posed ``scratch`` after
    ``mj_kinematics`` + ``mj_comPos`` without re-running full-scene ``mj_fwdPosition``.
    """
    m = ctx.model
    if not precomputed_pose:
        mujoco.mj_resetData(m, scratch)
        scratch.qpos[m.jnt_qposadr[jids]] = ctrl[aids] * dq_du + q_off
        mujoco.mj_kinematics(m, scratch)
        mujoco.mj_comPos(m, scratch)

    if precomputed_pairs is None:
        ga_arr, gb_arr, rb_sum = _precompute_inter_chain_pairs(m, get_chains_fast(ctx, kin_api), side)
    else:
        ga_arr, gb_arr, rb_sum = precomputed_pairs
    if ga_arr.size == 0:
        return []

    scan_max = float(margin_m) + float(scan_margin_m)
    xpos = scratch.geom_xpos
    diffs = xpos[ga_arr] - xpos[gb_arr]
    c_dists = np.sqrt(np.einsum('ij,ij->i', diffs, diffs))
    near_idx = np.flatnonzero((rb_sum <= 0.0) | ((c_dists - rb_sum) < scan_max))
    if near_idx.size == 0:
        return []

    ja = np.zeros((3, int(m.nv)), dtype=np.float64) if jac_a is None else jac_a
    jb = np.zeros((3, int(m.nv)), dtype=np.float64) if jac_b is None else jac_b
    dofs = np.asarray(m.jnt_dofadr[jids], dtype=np.int64) if dof_ids is None else dof_ids
    geom_bodyid = m.geom_bodyid
    rows: list[tuple[int, int, float, np.ndarray]] = []
    for k_idx in near_idx.tolist():
        ga = int(ga_arr[k_idx])
        gb = int(gb_arr[k_idx])
        res_pair = orient_geom_pair_distance(m, scratch, ga, gb, scan_max, hull_cache=hull_cache)
        if res_pair is None:
            continue
        dist, pt_a, pt_b, n = res_pair
        if n is None or dist >= scan_max - 1e-3:
            continue
        ja.fill(0.0)
        jb.fill(0.0)
        mujoco.mj_jac(m, scratch, ja, None, pt_a, int(geom_bodyid[ga]))
        mujoco.mj_jac(m, scratch, jb, None, pt_b, int(geom_bodyid[gb]))
        grad_u = ((n @ (ja - jb))[dofs]) * dq_du
        rows.append((ga, gb, dist, grad_u))
    return rows


def sample_hand_keyframe(cand: Any, side: str, t_s: float) -> dict[str, Any]:
    """Sample nearest command-start keyframe ``{'t_s', 'pos_m', 'quat_wxyz', 'ctrl'}`` from ``cand``."""
    t_val = _require_finite_float_not_bool('t_s', t_s)
    _, dense = _extract_cand_and_dense(cand)
    hand_order = list(dense.get('hand_order') or ())
    hand_slots = {str(s): i for i, s in enumerate(hand_order)}
    if str(side) not in hand_slots:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_idx = hand_slots[str(side)]
    ref_full = np.asarray(dense['reference_time_s'], dtype=np.float64).reshape(-1)
    if ref_full.size < 2:
        raise ValueError('Candidate has no control commands')
    ts = ref_full[:-1]
    idx = int(np.argmin(np.abs(ts - t_val)))
    return {
        't_s': float(ts[idx]),
        'pos_m': np.asarray(dense['wrist_position_world_m'][idx, h_idx], dtype=np.float64).copy(),
        'quat_wxyz': quat_normalize_wxyz(
            np.asarray(dense['wrist_quaternion_wxyz'][idx, h_idx], dtype=np.float64).reshape(1, 4)
        )[0].copy(),
        'ctrl': np.asarray(dense['actuator_target'][idx], dtype=np.float64).copy(),
    }


def transport_hand_keyframe(
    keyframe: Any,
    from_obj_pose: Sequence[float] | np.ndarray,
    to_obj_pose: Sequence[float] | np.ndarray,
    *,
    nu: int | None = None,
) -> dict[str, Any]:
    """Rigidly transport a hand keyframe between two 7D world object poses ``(xyz + wxyz)``."""
    p_old = _require_pose7_wxyz('from_obj_pose', from_obj_pose)
    p_new = _require_pose7_wxyz('to_obj_pose', to_obj_pose)
    if nu is not None:
        eff_nu = _require_int_not_bool('nu', nu, min_val=0)
    else:
        eff_nu = int(len(keyframe['ctrl']) if isinstance(keyframe, Mapping) else len(keyframe[2]))
    pos, quat, ctrl, t_s = _unpack_keyframe(keyframe, eff_nu)
    r_old = _quat_wxyz_to_rot(p_old[3:7])
    r_new = _quat_wxyz_to_rot(p_new[3:7])
    dr = r_new * r_old.inv()
    new_pos = p_new[:3] + dr.apply(pos - p_old[:3])
    new_quat = _rot_to_quat_wxyz(dr * _quat_wxyz_to_rot(quat))
    return {
        't_s': t_s,
        'pos_m': np.asarray(new_pos, dtype=np.float64),
        'quat_wxyz': np.asarray(new_quat, dtype=np.float64),
        'ctrl': ctrl.copy(),
    }


def fit_contact_keyframe(
    ctx: Any,
    kin_api: Any,
    side: str,
    obj_id: Any,
    obj_pose: Sequence[float] | np.ndarray | Pose | Mapping[str, Any] | None,
    prior_key: Any,
    *,
    goals: Mapping[int | str, Sequence[float] | np.ndarray] | None = None,
    gaps: Mapping[int | str, float] | None = None,
    pins: Mapping[int | str, tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] | None = None,
    init_key: Any = None,
    clear_m: float | None = _DEFAULT_CLEAR_M,
    digit_clear_m: float | None = None,
    floor_z_m: float | None = 0.0,
    prior_scale: Sequence[float] = _DEFAULT_PRIOR_SCALE,
    local_sigma_m: float | None = None,
    goal_sigma_m: float = _DEFAULT_GOAL_SIGMA_M,
    gap_sigma_m: float = _DEFAULT_GAP_SIGMA_M,
    pin_sigma_m: float = _DEFAULT_PIN_SIGMA_M,
    max_iters: int = 12,
    snap_limits: bool = True,
    limit_snap_tol_rad: float = _LIMIT_SNAP_TOL_RAD,
    digit_scan_margin_m: float = _DIGIT_BARRIER_SCAN_MARGIN_M,
    step_limit_scale: float = _DEFAULT_STEP_LIMIT_SCALE,
    max_step_fraction: float = _DEFAULT_MAX_STEP_FRACTION,
    conv_tol: float = _DEFAULT_CONV_TOL,
) -> dict[str, Any]:
    """Bounded damped least-squares contact-keyframe IK over wrist 6-DoF + active hand hinges.

    ``obj_pose`` accepts 7D ``xyz+wxyz``, ``Pose``, pose dict, or ``None`` (samples ``obj_id``
    reference pose at ``prior_key['t_s']``). Keys in ``goals`` / ``gaps`` / ``pins`` accept integer
    collision ``geom_id``, ``chain_id``, unique ``region_tag``, or MuJoCo geom name on ``side``.
    Pass ``clear_m=None`` to explicitly disable non-contact object clearance inequalities.
    Runs strictly on private ``MjData`` (zero ``ctx.data`` mutation, zero physics stepping).
    Returned dict is directly usable as a keyframe (contains ``pos_m``, ``quat_wxyz``, ``ctrl``, ``t_s``)
    along with convergence and per-geom diagnostic summaries (``geom_reports``).
    """
    m = ctx.model
    nu = int(m.nu)
    max_iters_i = _require_int_not_bool('max_iters', max_iters, min_val=1)
    snap_limits_b = _require_bool('snap_limits', snap_limits)
    goal_sig = _require_finite_float_not_bool('goal_sigma_m', goal_sigma_m, min_val=0.0, strict_min=True)
    gap_sig = _require_finite_float_not_bool('gap_sigma_m', gap_sigma_m, min_val=0.0, strict_min=True)
    pin_sig = _require_finite_float_not_bool('pin_sigma_m', pin_sigma_m, min_val=0.0, strict_min=True)
    snap_tol = _require_finite_float_not_bool('limit_snap_tol_rad', limit_snap_tol_rad, min_val=0.0)
    scan_margin = _require_finite_float_not_bool('digit_scan_margin_m', digit_scan_margin_m, min_val=0.0)
    step_scale_lim = _require_finite_float_not_bool('step_limit_scale', step_limit_scale, min_val=0.0, strict_min=True)
    max_step_frac_f = _require_finite_float_not_bool('max_step_fraction', max_step_fraction, min_val=0.0, strict_min=True)
    if max_step_frac_f > 1.0:
        raise ValueError(f'max_step_fraction must be <= 1.0, got {max_step_frac_f}')
    conv_tol_f = _require_finite_float_not_bool('conv_tol', conv_tol, min_val=0.0, strict_min=True)
    clear_val: float | None = None if clear_m is None else _require_finite_float_not_bool('clear_m', clear_m)
    digit_clear_val: float | None = (
        None if digit_clear_m is None else _require_finite_float_not_bool('digit_clear_m', digit_clear_m, min_val=0.0)
    )
    floor_z_val: float | None = (
        None if floor_z_m is None else _require_finite_float_not_bool('floor_z_m', floor_z_m)
    )
    local_sig: float | None = (
        None if local_sigma_m is None else _require_finite_float_not_bool('local_sigma_m', local_sigma_m, min_val=0.0, strict_min=True)
    )
    ps_arr = _as_float_array('prior_scale', prior_scale).reshape(-1)
    if ps_arr.size != 3 or not bool(np.isfinite(ps_arr).all()) or bool(np.any(ps_arr <= 0.0)):
        raise ValueError('prior_scale must be 3 positive floats (pos_m, rot_rad, joint_rad)')

    p0, q0, a0, t_s0 = _unpack_keyframe(prior_key, nu)
    pose7 = _resolve_obj_pose7(ctx, kin_api, obj_id, obj_pose, keyframe=prior_key, fallback_t_s=t_s0)
    r0 = _quat_wxyz_to_rot(q0)
    if init_key is not None:
        p, q, a, _ = _unpack_keyframe(init_key, nu)
    else:
        p, q, a = p0.copy(), q0.copy(), a0.copy()
    r = _quat_wxyz_to_rot(q)

    root, root_jnt, chain_gids, aids, jids = _resolve_hand_kinematics(m, kin_api.chains, side, None)
    chain_gid_set = set(chain_gids.tolist())
    root_col_gids = [
        int(g)
        for g in range(int(m.body_geomadr[root]), int(m.body_geomadr[root]) + int(m.body_geomnum[root]))
        if _is_collision_geom(m, g)
    ]
    allowed_gid_set = chain_gid_set | set(root_col_gids)

    goals_map: dict[int, np.ndarray] = {}
    if goals is not None:
        if not isinstance(goals, Mapping):
            raise TypeError(f'goals must be a mapping of {{geom_or_chain: xyz_m}}, got {type(goals).__name__}')
        seen_goal_raw: dict[int, Any] = {}
        for gid_raw, pt in goals.items():
            gid = _resolve_hand_contact_geom_id(m, kin_api.chains, side, gid_raw, allowed_gid_set, label='goals')
            if gid in seen_goal_raw:
                raise ValueError(f'Duplicate resolved geom_id {gid} in goals (keys {seen_goal_raw[gid]!r} and {gid_raw!r})')
            arr_g = _as_float_array(f'goals[{gid_raw!r}]', pt)
            if arr_g.ndim != 1 or arr_g.shape != (3,) or not bool(np.isfinite(arr_g).all()):
                raise ValueError(f'Goal for {gid_raw!r} must be finite 1D 3D xyz, got shape {arr_g.shape}')
            seen_goal_raw[gid] = gid_raw
            goals_map[gid] = arr_g
    gaps_map: dict[int, float] = {}
    if gaps is not None:
        if not isinstance(gaps, Mapping):
            raise TypeError(f'gaps must be a mapping of {{geom_or_chain: gap_m}}, got {type(gaps).__name__}')
        seen_gap_raw: dict[int, Any] = {}
        for gid_raw, dv in gaps.items():
            gid = _resolve_hand_contact_geom_id(m, kin_api.chains, side, gid_raw, allowed_gid_set, label='gaps')
            if gid in seen_gap_raw:
                raise ValueError(f'Duplicate resolved geom_id {gid} in gaps (keys {seen_gap_raw[gid]!r} and {gid_raw!r})')
            seen_gap_raw[gid] = gid_raw
            gaps_map[gid] = _require_finite_float_not_bool(f'gaps[{gid_raw!r}]', dv)
    pins_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if pins is not None:
        if not isinstance(pins, Mapping):
            raise TypeError(f'pins must be a mapping of {{geom_or_chain: (local_pt_m, world_goal_m)}}, got {type(pins).__name__}')
        seen_pin_raw: dict[int, Any] = {}
        for gid_raw, pair in pins.items():
            gid = _resolve_hand_contact_geom_id(m, kin_api.chains, side, gid_raw, allowed_gid_set, label='pins')
            if gid in seen_pin_raw:
                raise ValueError(f'Duplicate resolved geom_id {gid} in pins (keys {seen_pin_raw[gid]!r} and {gid_raw!r})')
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f'Pin for {gid_raw!r} must be (local_pt_m, world_goal_m)')
            loc_p = _as_float_array(f'pins[{gid_raw!r}][0]', pair[0])
            w_g = _as_float_array(f'pins[{gid_raw!r}][1]', pair[1])
            if loc_p.ndim != 1 or loc_p.shape != (3,) or w_g.ndim != 1 or w_g.shape != (3,) or not (bool(np.isfinite(loc_p).all()) and bool(np.isfinite(w_g).all())):
                raise ValueError(f'Pin vectors for {gid_raw!r} must be finite 1D 3D')
            seen_pin_raw[gid] = gid_raw
            pins_map[gid] = (loc_p, w_g)

    extra_root_gids = [
        g for g in dict.fromkeys((*goals_map.keys(), *gaps_map.keys(), *pins_map.keys()))
        if g not in chain_gid_set
    ]
    active_gids = (
        np.concatenate((chain_gids, np.asarray(extra_root_gids, dtype=np.int64)))
        if extra_root_gids
        else chain_gids
    )

    servo = resolve_affine_position_servo_map(m, aids, jids, side)
    dq_du = servo['dq_du']
    q_off = servo['q_offset']
    bounds_lo = servo['eff_lo']
    bounds_hi = servo['eff_hi']

    from .kin_api import (
        KinematicsWorkbenchAPI,
        _body_geoms_for_surface,
        _geom_local_surface_sdf_and_normal,
        _resolve_body_or_geom,
    )

    _use_fast_kin = (
        isinstance(kin_api, KinematicsWorkbenchAPI)
        and 'hand_gaps' not in kin_api.__dict__
        and 'hand_fk' not in kin_api.__dict__
        and type(kin_api).hand_gaps is KinematicsWorkbenchAPI.hand_gaps
        and type(kin_api).hand_fk is KinematicsWorkbenchAPI.hand_fk
    )

    skip_obj_gaps = (clear_val is None) and (not gaps_map)
    obj_b = -1
    obj_geoms: list[int] = []
    obj_precomp: dict[str, Any] | None = None
    scratch = mujoco.MjData(m)
    if _use_fast_kin and not skip_obj_gaps:
        obj_b, obj_g = _resolve_body_or_geom(m, obj_id, model_meta=get_static_meta_fast(ctx))
        obj_geoms = _body_geoms_for_surface(m, obj_b, obj_g)
        obj_precomp = prepare_obj_gap_geometry(m, root, obj_b, obj_geoms, active_gids, scratch=scratch)

    memo = getattr(kin_api, '_ik_memo', None) if _use_fast_kin else None
    memo_key: str | None = None
    if memo is not None and memo.enabled and memo.max_entries > 0:
        memo_key = canonical_digest(
            'fit_contact_keyframe.v1',
            compute_model_fingerprint(m),
            chains_signature_for_sides(kin_api.chains, (side,)),
            str(side),
            str(obj_id),
            int(obj_b),
            tuple(int(g) for g in obj_geoms),
            pose7,
            p0,
            q0,
            a0,
            t_s0,
            p,
            q,
            a,
            active_gids,
            tuple((int(gid), arr) for gid, arr in goals_map.items()),
            tuple((int(gid), float(val)) for gid, val in gaps_map.items()),
            tuple((int(gid), loc_p, w_g) for gid, (loc_p, w_g) in pins_map.items()),
            clear_val,
            digit_clear_val,
            floor_z_val,
            ps_arr,
            local_sig,
            goal_sig,
            gap_sig,
            pin_sig,
            max_iters_i,
            snap_limits_b,
            snap_tol,
            scan_margin,
            step_scale_lim,
            max_step_frac_f,
            conv_tol_f,
        )
        cached = memo.get(memo_key)
        if cached is not None:
            return cached

    # Scale actuator control variables so |x_j| = 1 always equals prior_scale[2] in physical joint radians.
    s_vec = np.concatenate((np.repeat(ps_arr[:2], 3), ps_arr[2] / np.abs(dq_du)))
    n_var = int(s_vec.size)
    root_qadr = int(m.jnt_qposadr[root_jnt])
    j_qadr = np.asarray(m.jnt_qposadr[jids], dtype=np.int64)
    j_dof = np.asarray(m.jnt_dofadr[jids], dtype=np.int64)
    eye3 = np.eye(3, dtype=np.float64)
    jac_buf = np.zeros((3, int(m.nv)), dtype=np.float64)
    jac_ic_a = np.zeros((3, int(m.nv)), dtype=np.float64)
    jac_ic_b = np.zeros((3, int(m.nv)), dtype=np.float64)
    hull_cache = getattr(kin_api, '_hull_cache', None)
    resolved_hand = (root, root_jnt, active_gids, aids, jids)
    z_specs = _prepare_geom_z_specs(m, active_gids)
    inter_chain_pairs = (
        _precompute_inter_chain_pairs(m, kin_api.chains, side)
        if digit_clear_val is not None
        else None
    )

    floor_margin = 0.0 if clear_val is None else max(0.0, clear_val)
    converged = False
    last_step_norm = math.inf
    ids_list = active_gids.tolist()
    id_to_pos = {gid: pos for pos, gid in enumerate(ids_list)}
    goal_idx = [id_to_pos[gid] for gid in goals_map]
    goal_targets = np.asarray(list(goals_map.values()), dtype=np.float64).reshape(-1, 3) if goals_map else np.zeros((0, 3), dtype=np.float64)
    default_gap_tgt = 0.0 if clear_val is None else clear_val
    target_gaps = np.asarray([gaps_map.get(gid, default_gap_tgt) for gid in ids_list], dtype=np.float64)
    eq_mask = np.asarray([gid in gaps_map for gid in ids_list], dtype=bool)
    ineq_base_mask = (~eq_mask) & (clear_val is not None)
    eye_nvar = np.eye(n_var, dtype=np.float64)

    # Optional SE(3)-invariant wrist-frame endpoint shape prior: preserves human chain-tip geometry
    # in the moving wrist frame while leaving global wrist 6-DoF translation/rotation unconstrained.
    local_end_idx: list[int] = []
    local_targets = np.zeros((0, 3), dtype=np.float64)
    if local_sig is not None:
        local_end_idx = [
            id_to_pos[int(ch['geom_ids'][-1])]
            for ch in kin_api.chains
            if ch['side'] == side and len(ch['geom_ids']) and int(ch['geom_ids'][-1]) in id_to_pos
        ]
        if local_end_idx:
            if _use_fast_kin:
                prior_xyz = compute_hand_fk(
                    m,
                    kin_api.chains,
                    side,
                    p0,
                    q0,
                    a0,
                    active_gids,
                    jac=False,
                    scratch=scratch,
                    resolved_hand=resolved_hand,
                    servo_map=servo,
                )['xyz'][0]
            else:
                prior_xyz = kin_api.hand_fk(side, p0, q0, a0, active_gids)['xyz'][0]
            local_targets = (prior_xyz[local_end_idx] - p0) @ r0.as_matrix()

    for _it in range(max_iters_i):
        if _use_fast_kin:
            pose_hand_and_obj_scratch(
                m,
                scratch,
                root_qadr,
                j_qadr,
                aids,
                dq_du,
                q_off,
                p,
                q,
                a,
                obj_precomp=obj_precomp,
                obj_pose7=pose7,
            )
            if skip_obj_gaps:
                gap_arr = np.ones((len(ids_list),), dtype=np.float64)
                grad_arr = np.zeros((len(ids_list), n_var), dtype=np.float64)
            else:
                g_res = compute_hand_gaps(
                    m,
                    kin_api.chains,
                    side,
                    p,
                    q,
                    a,
                    obj_b,
                    obj_geoms,
                    pose7,
                    active_gids,
                    sdf_normal_fn=_geom_local_surface_sdf_and_normal,
                    hull_cache=hull_cache,
                    scratch=scratch,
                    precomputed_pose=True,
                    resolved_hand=resolved_hand,
                    servo_map=servo,
                    obj_precomp=obj_precomp,
                )
                gap_arr = g_res['gap'][0]
                grad_arr = g_res['gradient'][0]

            fk_res = compute_hand_fk(
                m,
                kin_api.chains,
                side,
                p,
                q,
                a,
                active_gids,
                jac=True,
                scratch=scratch,
                precomputed_pose=True,
                resolved_hand=resolved_hand,
                servo_map=servo,
            )
        else:
            if skip_obj_gaps:
                gap_arr = np.ones((len(ids_list),), dtype=np.float64)
                grad_arr = np.zeros((len(ids_list), n_var), dtype=np.float64)
            else:
                g_res = kin_api.hand_gaps(side, p, q, a, obj_id, pose7, active_gids)
                gap_arr = g_res['gap'][0]
                grad_arr = g_res['gradient'][0]

            fk_res = kin_api.hand_fk(side, p, q, a, active_gids, jac=True)

        xyz = fk_res['xyz'][0]
        rot_g = fk_res['rot'][0]
        j_fk = fk_res['jac'][0]
        h_z = _geom_min_world_z(m, active_gids, xyz, rot_g, z_specs=z_specs)

        prior_res = np.concatenate((p - p0, (r * r0.inv()).as_rotvec(), a[aids] - a0[aids])) / s_vec
        valid = np.isfinite(grad_arr).all(axis=1) & np.isfinite(gap_arr)
        valid_eq = valid & eq_mask
        valid_ineq = valid & ineq_base_mask
        gap_err = gap_arr - target_gaps

        m_blocks = [eye_nvar]
        b_blocks = [prior_res]
        if local_sig is not None and local_end_idx:
            j_local = j_fk[local_end_idx].reshape(-1, n_var).copy()
            # Wrist 6-DoF columns vanish identically in ||R(x_loc(a) - x_loc_0)||^2.
            j_local[:, :6] = 0.0
            m_blocks.append((j_local * s_vec) / local_sig)
            b_blocks.append(((xyz[local_end_idx] - p - local_targets @ r.as_matrix().T) / local_sig).ravel())
        if goal_idx:
            m_blocks.append((j_fk[goal_idx].reshape(-1, n_var) * s_vec) / goal_sig)
            b_blocks.append(((xyz[goal_idx] - goal_targets) / goal_sig).ravel())
        if bool(valid_eq.any()):
            m_blocks.append((grad_arr[valid_eq] * s_vec) / gap_sig)
            b_blocks.append(gap_err[valid_eq] / gap_sig)

        if pins_map:
            if not _use_fast_kin:
                mujoco.mj_resetData(m, scratch)
                scratch.qpos[root_qadr : root_qadr + 3] = p
                scratch.qpos[root_qadr + 3 : root_qadr + 7] = q
                scratch.qpos[j_qadr] = a[aids] * dq_du + q_off
                mujoco.mj_kinematics(m, scratch)
                mujoco.mj_comPos(m, scratch)
            for gid, (loc_pt, goal_w) in pins_map.items():
                gx = id_to_pos[gid]
                pt_w = xyz[gx] + rot_g[gx] @ loc_pt
                jac_buf.fill(0.0)
                mujoco.mj_jac(m, scratch, jac_buf, None, pt_w, int(m.geom_bodyid[gid]))
                j_pin = np.column_stack((eye3, np.cross(eye3, pt_w - p).T, jac_buf[:, j_dof] * dq_du[None, :]))
                m_blocks.append((j_pin * s_vec) / pin_sig)
                b_blocks.append((pt_w - goal_w) / pin_sig)

        n_blocks: list[np.ndarray] = []
        d_blocks: list[np.ndarray] = []
        if bool(valid_ineq.any()):
            n_blocks.append((grad_arr[valid_ineq] * s_vec) / gap_sig)
            d_blocks.append(gap_err[valid_ineq] / gap_sig)
        if floor_z_val is not None:
            # Soft clearance above table plane with non-negative clear_m margin weighted at gap_sigma_m (SSOT)
            n_blocks.append((j_fk[:, 2, :] * s_vec) / gap_sig)
            d_blocks.append((h_z - floor_z_val - floor_margin) / gap_sig)
        if digit_clear_val is not None:
            for _ga, _gb, dist_ab, grad_u in _inter_chain_barrier_rows(
                ctx,
                side,
                a,
                aids,
                jids,
                dq_du,
                q_off,
                digit_clear_val,
                scan_margin_m=scan_margin,
                scratch=scratch,
                hull_cache=hull_cache,
                kin_api=kin_api,
                precomputed_pose=_use_fast_kin,
                precomputed_pairs=inter_chain_pairs,
                dof_ids=j_dof,
                jac_a=jac_ic_a,
                jac_b=jac_ic_b,
            ):
                row_full = np.concatenate((np.zeros(6, dtype=np.float64), grad_u))
                n_blocks.append(((row_full * s_vec) / gap_sig).reshape(1, -1))
                d_blocks.append(np.array([(dist_ab - digit_clear_val) / gap_sig], dtype=np.float64))

        lim_lo = np.where(np.isfinite(bounds_lo), (bounds_lo - a[aids]) / s_vec[6:], -1.0)
        lim_hi = np.where(np.isfinite(bounds_hi), (bounds_hi - a[aids]) / s_vec[6:], 1.0)
        lo = np.concatenate((np.full(6, -1.0), np.maximum(-1.0, lim_lo)))
        hi = np.concatenate((np.full(6, 1.0), np.minimum(1.0, lim_hi)))
        # Ensure strict feasibility lo <= hi even if initial ctrl slightly exceeded bounds
        lo = np.minimum(lo, hi)
        if snap_limits_b and snap_tol > 0.0:
            snap_lo_n = snap_tol / float(ps_arr[2])
            snap_mask_lo = (lim_lo < 0.0) & (lim_lo > -snap_lo_n)
            snap_mask_hi = (lim_hi > 0.0) & (lim_hi < snap_lo_n)
            lo[6:][snap_mask_lo] = 0.0
            hi[6:][snap_mask_hi] = 0.0

        # Ensure box bounds have non-zero width for dogbox (fixed axes stay pinned via x0)
        pinned = np.abs(hi - lo) < 1e-12
        free_idx = np.flatnonzero(~pinned)
        if free_idx.size == 0:
            converged = True
            last_step_norm = 0.0
            break
        x_base = np.where(pinned, 0.5 * (lo + hi), 0.0)
        x0_free = np.clip(np.zeros(free_idx.size, dtype=np.float64), lo[free_idx], hi[free_idx])

        m_mat = np.vstack(m_blocks)
        b_vec = np.concatenate(b_blocks)
        n_mat_active: np.ndarray | None = None
        d_vec_active: np.ndarray | None = None
        if n_blocks:
            n_mat_all = np.vstack(n_blocks)
            d_vec_all = np.concatenate(d_blocks)
            # Exact box-bound pruning (zero approximation): rows whose exact minimum over the
            # feasible box [eff_lo, eff_hi] is >= 1e-12 can never become < 0, so their contribution
            # to min(n @ x + d, 0) and its Jacobian is identically zero everywhere in the box.
            eff_lo = np.where(pinned, x_base, lo)
            eff_hi = np.where(pinned, x_base, hi)
            row_min = d_vec_all + np.sum(
                np.minimum(n_mat_all * eff_lo[None, :], n_mat_all * eff_hi[None, :]),
                axis=1,
            )
            can_activate = ~(row_min >= 1e-12)
            if bool(np.any(can_activate)):
                n_mat_active = n_mat_all[can_activate]
                d_vec_active = d_vec_all[can_activate]

        if n_mat_active is not None and d_vec_active is not None:
            def _fun(x: np.ndarray) -> np.ndarray:
                return np.concatenate((m_mat @ x + b_vec, np.minimum(n_mat_active @ x + d_vec_active, 0.0)))

            def _jac(x: np.ndarray) -> np.ndarray:
                active = (n_mat_active @ x + d_vec_active) < 0.0
                return np.vstack((m_mat, n_mat_active * active[:, None]))
        else:
            def _fun(x: np.ndarray) -> np.ndarray:
                return m_mat @ x + b_vec

            def _jac(x: np.ndarray) -> np.ndarray:
                return m_mat

        if pinned.any():
            def _fun_f(xf: np.ndarray) -> np.ndarray:
                xf_full = x_base.copy()
                xf_full[free_idx] = xf
                return _fun(xf_full)

            def _jac_f(xf: np.ndarray) -> np.ndarray:
                xf_full = x_base.copy()
                xf_full[free_idx] = xf
                return _jac(xf_full)[:, free_idx]

            ls_res = least_squares(
                _fun_f, x0_free, jac=_jac_f, bounds=(lo[free_idx], hi[free_idx]), max_nfev=14, method='dogbox'
            )
            x_sol = x_base.copy()
            x_sol[free_idx] = ls_res.x
        else:
            ls_res = least_squares(_fun, x0_free, jac=_jac, bounds=(lo, hi), max_nfev=14, method='dogbox')
            x_sol = ls_res.x

        max_abs = float(np.max(np.abs(x_sol))) if x_sol.size else 0.0
        alpha_step = min(max_step_frac_f, step_scale_lim / max(1e-12, max_abs))
        step = x_sol * s_vec * alpha_step
        p = p + step[:3]
        r = Rotation.from_rotvec(step[3:6]) * r
        q = _rot_to_quat_wxyz(r)
        a_next = a[aids] + step[6:]
        for k_i in range(len(aids)):
            a_next[k_i] = float(_clip_f4_safe_1d(np.array([a_next[k_i]]), bounds_lo[k_i], bounds_hi[k_i])[0])
        a[aids] = a_next
        last_step_norm = float(np.linalg.norm(x_sol))
        if last_step_norm < conv_tol_f:
            converged = True
            break

    # Final diagnostic summary on solved keyframe (pure read-only FK + gaps)
    if _use_fast_kin:
        pose_hand_and_obj_scratch(
            m,
            scratch,
            root_qadr,
            j_qadr,
            aids,
            dq_du,
            q_off,
            p,
            q,
            a,
            obj_precomp=obj_precomp,
            obj_pose7=pose7,
        )
        fk_fin = compute_hand_fk(
            m,
            kin_api.chains,
            side,
            p,
            q,
            a,
            active_gids,
            jac=False,
            scratch=scratch,
            precomputed_pose=True,
            resolved_hand=resolved_hand,
            servo_map=servo,
        )
        xyz_fin = fk_fin['xyz'][0]
        h_fin = _geom_min_world_z(m, active_gids, xyz_fin, fk_fin['rot'][0], z_specs=z_specs)
        if skip_obj_gaps:
            gap_fin = np.full((len(ids_list),), np.nan, dtype=np.float64)
            nrm_fin = np.full((len(ids_list), 3), np.nan, dtype=np.float64)
        else:
            g_fin = compute_hand_gaps(
                m,
                kin_api.chains,
                side,
                p,
                q,
                a,
                obj_b,
                obj_geoms,
                pose7,
                active_gids,
                sdf_normal_fn=_geom_local_surface_sdf_and_normal,
                hull_cache=hull_cache,
                scratch=scratch,
                precomputed_pose=True,
                resolved_hand=resolved_hand,
                servo_map=servo,
                obj_precomp=obj_precomp,
            )
            gap_fin = g_fin['gap'][0]
            nrm_fin = g_fin['gradient'][0, :, :3]
    else:
        fk_fin = kin_api.hand_fk(side, p, q, a, active_gids, jac=False)
        xyz_fin = fk_fin['xyz'][0]
        h_fin = _geom_min_world_z(m, active_gids, xyz_fin, fk_fin['rot'][0], z_specs=z_specs)
        if skip_obj_gaps:
            gap_fin = np.full((len(ids_list),), np.nan, dtype=np.float64)
            nrm_fin = np.full((len(ids_list), 3), np.nan, dtype=np.float64)
        else:
            g_fin = kin_api.hand_gaps(side, p, q, a, obj_id, pose7, active_gids)
            gap_fin = g_fin['gap'][0]
            nrm_fin = g_fin['gradient'][0, :, :3]

    geom_to_chain_id = {
        int(g): str(ch.get('chain_id'))
        for ch in kin_api.chains
        if str(ch.get('side')) == str(side)
        for g in (ch.get('geom_ids') or ())
    }
    geom_reports: list[dict[str, Any]] = []
    for i, gid in enumerate(ids_list):
        if (
            gid in goals_map
            or gid in gaps_map
            or gid in pins_map
            or (math.isfinite(float(gap_fin[i])) and float(gap_fin[i]) < 0.001)
            or (floor_z_val is not None and float(h_fin[i]) < floor_z_val + 0.001)
        ):
            geom_reports.append({
                'geom_id': int(gid),
                'chain_id': geom_to_chain_id.get(int(gid)),
                'rel_obj_mm': [round(float(v), 2) for v in (1e3 * (xyz_fin[i] - pose7[:3]))],
                'gap_mm': round(float(gap_fin[i]) * 1e3, 3) if math.isfinite(float(gap_fin[i])) else None,
                'z_min_mm': round(float(h_fin[i]) * 1e3, 2),
                'normal_world': [round(float(v), 3) for v in nrm_fin[i]] if bool(np.isfinite(nrm_fin[i]).all()) else None,
            })

    dq_phys = (a[aids] - a0[aids]) * dq_du if aids.size else np.zeros((0,), dtype=np.float64)
    result = {
        't_s': t_s0,
        'pos_m': p,
        'quat_wxyz': q,
        'ctrl': a,
        'obj_pose': pose7.copy(),
        'obj_pose_obj_id': str(obj_id),
        'converged': bool(converged),
        'last_step_norm': round(float(last_step_norm), 5),
        'wrist_delta_mm': round(float(np.linalg.norm(p - p0)) * 1e3, 3),
        'wrist_delta_deg': round(float(np.degrees(np.linalg.norm((r * r0.inv()).as_rotvec()))), 3),
        'joint_rms_deg': round(float(np.degrees(np.sqrt(np.mean(dq_phys ** 2)))), 3) if dq_phys.size else 0.0,
        'geom_reports': geom_reports,
    }
    if memo is not None and memo_key is not None:
        memo.put(memo_key, result)
    return result


def apply_contact_preload(
    ctx: Any,
    kin_api: Any,
    side: str,
    obj_id: Any,
    obj_pose: Sequence[float] | np.ndarray | Pose | Mapping[str, Any] | None,
    keyframe: Any,
    normal_forces_n: Mapping[int | str, float],
    *,
    clip_to_bounds: bool = True,
) -> dict[str, Any]:
    """Apply inward normal contact preload forces (N) by geom ID, ``chain_id``, or ``region_tag`` via SSOT ``force_to_ctrl_delta``.

    ``obj_pose`` accepts 7D ``xyz+wxyz``, ``Pose``, pose dict, or ``None`` (samples ``obj_id``
    reference pose at ``keyframe['t_s']``). Computes exact surface witness points and separation
    normals via ``ctx.kin.hand_gaps`` on a private ``MjData``, maps desired inward hand-on-object
    forces ``-F_n * n_out`` through exact affine position-servo virtual work (``force_to_ctrl_delta``),
    and returns a new keyframe dict carrying ``preload_report`` (achievable torques & saturation flags).
    """
    m = ctx.model
    do_clip = _require_bool('clip_to_bounds', clip_to_bounds)
    p, q, a, t_s = _unpack_keyframe(keyframe, int(m.nu))
    pose7 = _resolve_obj_pose7(ctx, kin_api, obj_id, obj_pose, keyframe=keyframe, fallback_t_s=t_s)
    if not isinstance(normal_forces_n, Mapping) or not normal_forces_n:
        raise ValueError('normal_forces_n must be a non-empty {geom_or_chain: force_n} mapping')

    _, _, chain_gids, _, _ = _resolve_hand_kinematics(m, kin_api.chains, side, None)
    chain_gid_set = set(chain_gids.tolist())
    req_gids: list[int] = []
    req_forces: list[float] = []
    seen_preload_raw: dict[int, Any] = {}
    for raw_g, raw_f in normal_forces_n.items():
        gid = _resolve_hand_contact_geom_id(m, kin_api.chains, side, raw_g, chain_gid_set, label='normal_forces_n')
        if gid in seen_preload_raw:
            raise ValueError(
                f'Duplicate resolved geom_id {gid} in normal_forces_n (keys {seen_preload_raw[gid]!r} and {raw_g!r})'
            )
        req_f = _require_finite_float_not_bool(f'normal_forces_n[{raw_g!r}]', raw_f, min_val=0.0)
        seen_preload_raw[gid] = raw_g
        req_gids.append(gid)
        req_forces.append(req_f)

    g_res = kin_api.hand_gaps(side, p, q, a, obj_id, pose7, req_gids)
    pts_w = g_res['point'][0]
    n_out = g_res['gradient'][0, :, :3]
    if not (bool(np.isfinite(pts_w).all()) and bool(np.isfinite(n_out).all())):
        raise ValueError(
            f'Degenerate contact witness/normal for geoms {req_gids} against {obj_id!r}; '
            'fit a near-contact keyframe before applying preload'
        )
    # Inward force applied BY hand ON object is along -n_out (since n_out = d(gap)/d(p_hand) points away from object)
    f_world = -np.asarray(req_forces, dtype=np.float64)[:, None] * n_out
    body_ids = [int(m.geom_bodyid[gid]) for gid in req_gids]

    fc_res = kin_api.force_to_ctrl_delta(
        side,
        p,
        q,
        a,
        body_ids,
        pts_w,
        f_world,
        clip_to_bounds=do_clip,
    )
    return {
        't_s': t_s,
        'pos_m': p,
        'quat_wxyz': q,
        'ctrl': np.asarray(fc_res['ctrl_target'][0], dtype=np.float64).copy(),
        'obj_pose': pose7.copy(),
        'obj_pose_obj_id': str(obj_id),
        'preload_report': {
            'geom_ids': req_gids,
            'requested_forces_n': req_forces,
            'actuator_ids': fc_res['actuator_ids'].tolist(),
            'delta_ctrl': fc_res['delta_ctrl'][0].copy(),
            'joint_torque_nm': fc_res['joint_torque_nm'][0].copy(),
            'clamped_torque_nm': fc_res['clamped_torque_nm'][0].copy(),
            'force_saturated': bool(np.any(fc_res['force_saturated'])),
            'ctrl_saturated': bool(np.any(fc_res['ctrl_saturated'])),
        },
    }


def _blend_keyframes(k_a: dict[str, Any], k_b: dict[str, Any], w: float) -> dict[str, Any]:
    ra = _quat_wxyz_to_rot(k_a['quat_wxyz'])
    rb = _quat_wxyz_to_rot(k_b['quat_wxyz'])
    r_mix = Rotation.from_rotvec(float(w) * (rb * ra.inv()).as_rotvec()) * ra
    return {
        't_s': k_a.get('t_s'),
        'pos_m': (1.0 - float(w)) * k_a['pos_m'] + float(w) * k_b['pos_m'],
        'quat_wxyz': _rot_to_quat_wxyz(r_mix),
        'ctrl': (1.0 - float(w)) * k_a['ctrl'] + float(w) * k_b['ctrl'],
    }


def roll_contact_keyframes(
    ctx: Any,
    kin_api: Any,
    side: str,
    obj_id: Any,
    obj_pose: Sequence[float] | np.ndarray | Pose | Mapping[str, Any] | None,
    start_key: Any,
    target_prior: Any,
    *,
    pin_geom_ids: Sequence[int | str],
    steps: int = 4,
    gap_m: float = 0.0,
    **fit_kwargs: Any,
) -> list[dict[str, Any]]:
    """Multi-step contact-pinned rolling continuation from ``start_key`` toward ``target_prior`` on ``obj_id``.

    Updates material-point witness pins at each intermediate step so contacting links can roll smoothly
    without jumping across the surface. ``pin_geom_ids`` accepts integer collision geom IDs, ``chain_id``,
    unique ``region_tag``, or geom names on ``side``.
    """
    steps_i = _require_int_not_bool('steps', steps, min_val=1)
    gap_val = _require_finite_float_not_bool('gap_m', gap_m)
    if isinstance(pin_geom_ids, np.ndarray):
        if pin_geom_ids.dtype == np.bool_ or pin_geom_ids.dtype.kind == 'b':
            raise TypeError('pin_geom_ids must not be a boolean array')
        if pin_geom_ids.ndim != 1:
            raise ValueError(f'pin_geom_ids ndarray must be 1D, got shape {pin_geom_ids.shape}')
        pin_items: list[Any] = pin_geom_ids.tolist()
    elif isinstance(pin_geom_ids, (str, bytes)) or not isinstance(pin_geom_ids, Sequence):
        raise TypeError('pin_geom_ids must be a 1D array or sequence of geom_id ints or chain_id/region_tag strings')
    else:
        pin_items = list(pin_geom_ids)
    m = ctx.model
    _, _, chain_gids, _, _ = _resolve_hand_kinematics(m, kin_api.chains, side, None)
    chain_gid_set = set(chain_gids.tolist())
    pin_ids: list[int] = []
    seen_pin: dict[int, Any] = {}
    for g in pin_items:
        gid = _resolve_hand_contact_geom_id(m, kin_api.chains, side, g, chain_gid_set, label='pin_geom_ids')
        if gid in seen_pin:
            raise ValueError(f'Duplicate resolved geom_id {gid} in pin_geom_ids (items {seen_pin[gid]!r} and {g!r})')
        seen_pin[gid] = g
        pin_ids.append(gid)
    if not pin_ids:
        raise ValueError('pin_geom_ids must be non-empty')
    nu = int(m.nu)
    p_s, q_s, u_s, t_s = _unpack_keyframe(start_key, nu)
    p_e, q_e, u_e, _ = _unpack_keyframe(target_prior, nu)
    cur = {'t_s': t_s, 'pos_m': p_s, 'quat_wxyz': q_s, 'ctrl': u_s}
    end_k = {'t_s': t_s, 'pos_m': p_e, 'quat_wxyz': q_e, 'ctrl': u_e}
    pose7 = _resolve_obj_pose7(ctx, kin_api, obj_id, obj_pose, keyframe=start_key, fallback_t_s=t_s)

    out: list[dict[str, Any]] = [cur]
    for step_i in range(1, steps_i + 1):
        frac = float(step_i) / float(steps_i)
        g_now = kin_api.hand_gaps(side, cur['pos_m'], cur['quat_wxyz'], cur['ctrl'], obj_id, pose7, pin_ids)
        fk_now = kin_api.hand_fk(side, cur['pos_m'], cur['quat_wxyz'], cur['ctrl'], pin_ids, jac=False)
        pins_now: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for j, gid in enumerate(pin_ids):
            pt_w = g_now['point'][0, j]
            if not bool(np.isfinite(pt_w).all()):
                raise ValueError(f'Non-finite witness point for pinned geom {gid} at rolling step {step_i}')
            loc_pt = fk_now['rot'][0, j].T @ (pt_w - fk_now['xyz'][0, j])
            pins_now[gid] = (loc_pt, pt_w.copy())
        prior_step = _blend_keyframes(cur, end_k, frac)
        cur = fit_contact_keyframe(
            ctx,
            kin_api,
            side,
            obj_id,
            pose7,
            prior_step,
            gaps=dict.fromkeys(pin_ids, gap_val),
            pins=pins_now,
            init_key=cur,
            **fit_kwargs,
        )
        out.append(cur)
    return out


def interpolate_hand_path(
    ctx: Any,
    cand: Any,
    side: str,
    keyframes: Sequence[Any],
    *,
    obj_track: Any = None,
    smooth_s: float = _DEFAULT_SMOOTH_S,
    ramp_in_s: float = _DEFAULT_RAMP_IN_S,
    end_s: float | None = None,
    ramp_out_s: float = 0.0,
) -> Candidate:
    """Interpolate ordered hand keyframes via PCHIP in object frame (if ``obj_track`` given) or world frame.

    Accepts ``keyframes`` as ``[(t_s, keyframe_dict_or_tuple), ...]`` or ``[keyframe_dict_with_t_s, ...]``.
    ``obj_track`` accepts either the dict returned by ``ctx.kin.object_reference_track(obj_id)`` or
    a ``(times_s, poses_Nx7)`` tuple. Applies Gaussian smoothing on the actual clock, $C^2$ quintic
    blend ramps, and float32-safe hardware actuator clamping. Holds the last keyframe relative to
    ``obj_track`` through ``end_s`` (default candidate end).
    """
    smooth_val = _require_finite_float_not_bool('smooth_s', smooth_s, min_val=0.0)
    ramp_in_val = _require_finite_float_not_bool('ramp_in_s', ramp_in_s, min_val=0.0)
    ramp_out_val = _require_finite_float_not_bool('ramp_out_s', ramp_out_s, min_val=0.0)

    base_cand, dense_ro = _extract_cand_and_dense(cand)
    dense = _copy_mutable_dense(dense_ro)
    hand_order = list(dense.get('hand_order') or ())
    hand_slots = {str(s): i for i, s in enumerate(hand_order)}
    if str(side) not in hand_slots:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_idx = hand_slots[str(side)]
    hand_meta = next((h for h in (get_static_meta_fast(ctx).get('hands') or ()) if str(h.get('side')) == str(side)), None)
    if hand_meta is None:
        raise ValueError(f'Hand side {side!r} not found in ctx.meta["hands"]')
    aids = np.asarray(hand_meta['actuator_ids'], dtype=np.int64)
    nu = int(ctx.model.nu)

    ts = np.asarray(dense['reference_time_s'], dtype=np.float64)[:-1]
    t_act = np.asarray(dense['actual_time_s'], dtype=np.float64)[:-1]
    if ts.size < 3:
        raise ValueError('Candidate requires at least 3 control steps')

    knots_list: list[float] = []
    pos_list: list[np.ndarray] = []
    quat_list: list[np.ndarray] = []
    ctrl_list: list[np.ndarray] = []
    for idx_k, item in enumerate(keyframes or ()):
        if isinstance(item, Mapping):
            t_k = item.get('t_s')
            if t_k is None:
                raise ValueError(f'Keyframe dict at slot {idx_k} missing t_s (or pass (t_s, keyframe) tuple)')
            t_kf = _require_finite_float_not_bool(f'keyframes[{idx_k}].t_s', t_k)
            pk, qk, uk, _ = _unpack_keyframe(item, nu)
            knots_list.append(t_kf)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            t_k_raw, kf_raw = item
            t_kf = _require_finite_float_not_bool(f'keyframes[{idx_k}][0]', t_k_raw)
            pk, qk, uk, _ = _unpack_keyframe(kf_raw, nu)
            knots_list.append(t_kf)
        else:
            raise TypeError(f'Unsupported keyframe entry at slot {idx_k}: expected (t_s, keyframe) or dict with t_s')
        pos_list.append(pk)
        quat_list.append(qk)
        ctrl_list.append(uk)

    knots = np.asarray(knots_list, dtype=np.float64)
    if knots.size < 2 or not bool(np.all(np.diff(knots) > 0.0)):
        raise ValueError('interpolate_hand_path requires >= 2 strictly increasing keyframe times')

    eff_end = float(ts[-1]) if end_s is None else _require_finite_float_not_bool('end_s', end_s)
    if eff_end <= float(knots[0]):
        raise ValueError(f'end_s ({eff_end}) must be finite and > first keyframe time ({knots[0]})')

    ix = np.flatnonzero((ts >= float(knots[0]) - 1e-9) & (ts <= eff_end + 1e-9))
    if ix.size < 3:
        raise ValueError(f'Edit span [{knots[0]}, {eff_end}] covers fewer than 3 command steps')
    t_sub = ts[ix]
    dt_act = float(np.median(np.diff(t_act[ix]))) if ix.size > 1 else 0.0
    if not (math.isfinite(dt_act) and dt_act > 0.0):
        raise ValueError('Candidate actual_time_s must strictly advance over the edited span')

    # Resolve optional object reference track
    tr_t: np.ndarray | None = None
    tr_pos: np.ndarray | None = None
    tr_quat: np.ndarray | None = None
    if obj_track is not None:
        if isinstance(obj_track, Mapping):
            tr_t = _as_float_array('obj_track.times_s', obj_track['times_s']).reshape(-1)
            tr_pos = _as_float_array('obj_track.pos_world_m', obj_track['pos_world_m']).reshape(-1, 3)
            raw_oq = _as_float_array('obj_track.quat_wxyz', obj_track['quat_wxyz']).reshape(-1, 4)
        elif isinstance(obj_track, (tuple, list)) and len(obj_track) == 2:
            tr_t = _as_float_array('obj_track[0]', obj_track[0]).reshape(-1)
            p7 = _as_float_array('obj_track[1]', obj_track[1]).reshape(-1, 7)
            tr_pos = p7[:, :3]
            raw_oq = p7[:, 3:7]
        else:
            raise TypeError('obj_track must be object_reference_track dict or (times_s, poses_Nx7) tuple')
        oq_norms = np.linalg.norm(raw_oq, axis=1)
        if not (bool(np.isfinite(tr_t).all()) and bool(np.isfinite(tr_pos).all()) and bool(np.isfinite(raw_oq).all())) or bool(np.any(oq_norms < 1e-8)):
            raise ValueError('obj_track contains non-finite values or near-zero quaternions')
        tr_quat = quat_hemisphere_align(quat_normalize_wxyz(raw_oq))

    def _sample_base_frame(query_t: np.ndarray) -> tuple[np.ndarray, Rotation]:
        if tr_t is None or tr_pos is None or tr_quat is None:
            return np.zeros((query_t.size, 3), dtype=np.float64), Rotation.identity(query_t.size)
        bp, bq = _interp_pose_track(tr_t, tr_pos, tr_quat, query_t)
        return bp, _quat_wxyz_to_rot(bq)

    o_k, r_k = _sample_base_frame(knots)
    p_k = np.asarray(pos_list, dtype=np.float64)
    q_k = quat_hemisphere_align(np.asarray(quat_list, dtype=np.float64))
    a_k = np.asarray(ctrl_list, dtype=np.float64)

    wr_k = r_k.inv() * _quat_wxyz_to_rot(q_k)
    t_clamped = np.clip(t_sub, float(knots[0]), float(knots[-1]))

    # Piecewise local-increment C^1 PCHIP interpolation on SO(3): eliminates the global ||v||=2*pi
    # exponential-map singularity so arbitrary multi-turn coaxial AND non-coaxial 3D rotations
    # interpolate smoothly without 360-degree wrap-around flips.
    k_cnt = int(knots.size)
    h_seg = np.diff(knots)
    delta_seg = np.empty((k_cnt - 1, 3), dtype=np.float64)
    for j in range(k_cnt - 1):
        delta_seg[j] = (wr_k[j + 1] * wr_k[j].inv()).as_rotvec()
    m_seg = delta_seg / h_seg[:, None]
    omega = np.zeros((k_cnt, 3), dtype=np.float64)
    if k_cnt == 2:
        omega[0] = m_seg[0]
        omega[1] = m_seg[0]
    else:
        for j in range(1, k_cnt - 1):
            w1 = 2.0 * float(h_seg[j]) + float(h_seg[j - 1])
            w2 = float(h_seg[j]) + 2.0 * float(h_seg[j - 1])
            for c_ax in range(3):
                m_prev = float(m_seg[j - 1, c_ax])
                m_next = float(m_seg[j, c_ax])
                if m_prev * m_next > 0.0:
                    omega[j, c_ax] = (w1 + w2) / (w1 / m_prev + w2 / m_next)
        # Standard Fritsch-Carlson / SciPy PCHIP shape-preserving endpoint slopes
        d0 = ((2.0 * float(h_seg[0]) + float(h_seg[1])) * m_seg[0] - float(h_seg[0]) * m_seg[1]) / (
            float(h_seg[0]) + float(h_seg[1])
        )
        d_end = ((2.0 * float(h_seg[-1]) + float(h_seg[-2])) * m_seg[-1] - float(h_seg[-1]) * m_seg[-2]) / (
            float(h_seg[-1]) + float(h_seg[-2])
        )
        for c_ax in range(3):
            if d0[c_ax] * m_seg[0, c_ax] <= 0.0:
                d0[c_ax] = 0.0
            elif m_seg[0, c_ax] * m_seg[1, c_ax] <= 0.0 and abs(d0[c_ax]) > 3.0 * abs(m_seg[0, c_ax]):
                d0[c_ax] = 3.0 * m_seg[0, c_ax]
            if d_end[c_ax] * m_seg[-1, c_ax] <= 0.0:
                d_end[c_ax] = 0.0
            elif m_seg[-1, c_ax] * m_seg[-2, c_ax] <= 0.0 and abs(d_end[c_ax]) > 3.0 * abs(m_seg[-1, c_ax]):
                d_end[c_ax] = 3.0 * m_seg[-1, c_ax]
        omega[0] = d0
        omega[-1] = d_end

    seg_idx = np.clip(np.searchsorted(knots, t_clamped, side='right') - 1, 0, k_cnt - 2)
    h_q = h_seg[seg_idx]
    u_q = (t_clamped - knots[seg_idx]) / h_q
    u2 = u_q * u_q
    u3 = u2 * u_q
    h01 = 3.0 * u2 - 2.0 * u3
    h10 = u3 - 2.0 * u2 + u_q
    h11 = u3 - u2
    phi_q = (
        h01[:, None] * delta_seg[seg_idx]
        + (h10 * h_q)[:, None] * omega[seg_idx]
        + (h11 * h_q)[:, None] * omega[seg_idx + 1]
    )
    wr_interp = Rotation.from_rotvec(phi_q) * wr_k[seg_idx]

    y_knots = np.column_stack((r_k.inv().apply(p_k - o_k), a_k[:, aids]))
    y_interp = PchipInterpolator(knots, y_knots, axis=0)(t_clamped)

    o_s, r_s = _sample_base_frame(t_sub)
    p_path = o_s + r_s.apply(y_interp[:, :3])
    r_path = r_s * wr_interp
    q_path = quat_hemisphere_align(_rot_to_quat_wxyz(r_path))
    a_path = y_interp[:, 3:]

    if smooth_val > 0.0:
        sig_steps = smooth_val / dt_act
        p_path = gaussian_filter1d(p_path, sig_steps, axis=0, mode='nearest')
        q_sm = gaussian_filter1d(q_path, sig_steps, axis=0, mode='nearest')
        q_path = quat_hemisphere_align(quat_normalize_wxyz(q_sm))
        a_path = gaussian_filter1d(a_path, sig_steps, axis=0, mode='nearest')

    # Compute C^2 blend weights against base candidate controls
    w = np.ones((ix.size,), dtype=np.float64)
    if ramp_in_val > 0.0:
        w = w * _quintic_ramp((t_sub - float(t_sub[0])) / ramp_in_val)
    if ramp_out_val > 0.0:
        w = w * _quintic_ramp((float(t_sub[-1]) - t_sub) / ramp_out_val)

    p_orig = np.asarray(dense['wrist_position_world_m'][ix, h_idx], dtype=np.float64)
    q_orig = quat_normalize_wxyz(np.asarray(dense['wrist_quaternion_wxyz'][ix, h_idx], dtype=np.float64))
    a_orig = np.asarray(dense['actuator_target'][ix][:, aids], dtype=np.float64)

    p_blend = (1.0 - w[:, None]) * p_orig + w[:, None] * p_path
    r_orig = _quat_wxyz_to_rot(q_orig)
    r_blend = Rotation.from_rotvec(w[:, None] * (_quat_wxyz_to_rot(q_path) * r_orig.inv()).as_rotvec()) * r_orig
    q_blend = _rot_to_quat_wxyz(r_blend)
    q_blend[np.sum(q_blend * q_orig, axis=1) < 0.0] *= -1.0
    a_blend = (1.0 - w[:, None]) * a_orig + w[:, None] * a_path

    # Hardware-safe float32 clamping for modified hand actuators
    m = ctx.model
    for j, aid in enumerate(aids.tolist()):
        if bool(m.actuator_ctrllimited[aid]):
            lo_j, hi_j = float(m.actuator_ctrlrange[aid, 0]), float(m.actuator_ctrlrange[aid, 1])
            a_blend[:, j] = _clip_f4_safe_1d(a_blend[:, j], lo_j, hi_j)

    pos_out = np.asarray(dense['wrist_position_world_m'], dtype=np.float64).copy()
    quat_out = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64).copy()
    ctrl_out = np.asarray(dense['actuator_target'], dtype=np.float64).copy()
    pos_out[ix, h_idx] = p_blend
    quat_out[ix, h_idx] = q_blend
    ctrl_out[np.ix_(ix, aids)] = a_blend
    dense['wrist_position_world_m'] = pos_out
    dense['wrist_quaternion_wxyz'] = quat_out
    dense['actuator_target'] = ctrl_out

    rec = {
        'op': 'interpolate_hand_path',
        'side': str(side),
        'n_keyframes': int(knots.size),
        't_range_s': [round(float(knots[0]), 6), round(float(eff_end), 6)],
        'object_frame': obj_track is not None,
    }
    return base_cand.with_dense(dense, edit_record=rec)


__all__ = [
    'apply_contact_preload',
    'fit_contact_keyframe',
    'interpolate_hand_path',
    'roll_contact_keyframes',
    'sample_hand_keyframe',
    'transport_hand_keyframe',
]
