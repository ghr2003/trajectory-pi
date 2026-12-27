"""Slim white-box ``WorkbenchContext`` (6 attrs incl. ``ctx.kin``, ``ctx.math``, 12 primitives, ``help()``) & extension hooks."""
from __future__ import annotations

from collections import OrderedDict
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from core.sim.command_plan import canonicalize_dense_arrays, clip_dense_controls
from core.sim.model_meta import extract_model_meta

from . import kinematics_math
from ._results import format_eval_summary
from .candidate import (
    UNMEASURED,
    BatchResult,
    Candidate,
    RolloutResult,
    freeze_readonly,
    resolve_failure_info,
    unfreeze_for_json,
)
from .contact_diff import compute_contact_plan_digest, diff_contacts, normalize_contact_plan
from .kin_api import KinematicsWorkbenchAPI
from .kinematics_math import Pose
from .native_eval import (
    eval_native_batch,
    get_or_compile_base_prefix_plan,
    load_batch as _load_batch_impl,
    load_candidate_controls,
    resolve_candidate_dir_strict,
)
from .renderer import PersistentRenderer, ShowReceipt
from .sandbox import MAX_CODE_CHARS, _FrozenProxyMeta, _SafeModuleProxy, clone_readonly_model, execute_sandboxed, model_physics_fingerprint
from ._state_query import (
    _load_step_series_cached,
    build_default_dense,
    query_contact_frame,
    query_history,
    query_intent,
    resolve_data_for_ref,
)
from .telemetry import (
    build_contact_lookup,
    build_eval_diagnostics,
    slice_step_series_and_compute_telemetry,
    slice_step_series_window_and_compute_telemetry,
)
from .workspace import FlatWorkspace

_MAX_RECEIPTS = 32
_MAX_ROLLOUT_CACHE = 128
# Memory safety bound for per-turn primitive timing events (~1 MB worst case);
# overflow count is surfaced explicitly via _consume_op_timing()["dropped_events"].
_MAX_OP_TIMING_LOG = 4096

# ---------------------------------------------------------------------------
# Decoupled Extension Seam (for M5 motor_memory; zero overhead when empty)
# ---------------------------------------------------------------------------

_EXT_LOCK = threading.Lock()
_EXT_GEN: int = 0
_CONTEXT_EXTENSIONS: dict[str, Callable[['WorkbenchContext'], Any]] = {}
_CONTEXT_EXT_VERSIONS: dict[str, int] = {}


def register_context_extension(name: str, factory: Callable[['WorkbenchContext'], Any]) -> None:
    """Register a lazy attribute factory attached onto ``WorkbenchContext`` instances (versioned)."""
    global _EXT_GEN
    clean = str(name).strip()
    if not clean or clean.startswith('_') or not clean.isidentifier():
        raise ValueError(f'Invalid extension name: {name!r}')
    if not callable(factory):
        raise TypeError('extension factory must be callable')
    with _EXT_LOCK:
        _EXT_GEN += 1
        _CONTEXT_EXTENSIONS[clean] = factory
        _CONTEXT_EXT_VERSIONS[clean] = _EXT_GEN


def unregister_context_extension(name: str) -> None:
    global _EXT_GEN
    clean = str(name).strip()
    with _EXT_LOCK:
        _EXT_GEN += 1
        _CONTEXT_EXTENSIONS.pop(clean, None)
        _CONTEXT_EXT_VERSIONS.pop(clean, None)


def _list_context_extensions() -> dict[str, Callable[['WorkbenchContext'], Any]]:
    with _EXT_LOCK:
        return dict(_CONTEXT_EXTENSIONS)


def _lookup_context_extension(name: str) -> tuple[Callable[['WorkbenchContext'], Any] | None, int | None]:
    with _EXT_LOCK:
        return _CONTEXT_EXTENSIONS.get(name), _CONTEXT_EXT_VERSIONS.get(name)


# ---------------------------------------------------------------------------
# GoalAccessor (3-layer Goal access + callable -> self compatibility)
# ---------------------------------------------------------------------------

class GoalAccessor(metaclass=_FrozenProxyMeta):
    """Wrapper around an optional M2 ``goal_adapter`` providing read/update Goal API (blocks ``record_*``)."""

    def __init__(self, context: 'WorkbenchContext', adapter: Any = None) -> None:
        self._ctx = context
        self._adapter = adapter

    def __call__(self) -> 'GoalAccessor':
        return self

    def status(self) -> MappingProxyType:
        if self._adapter is not None and callable(getattr(self._adapter, 'status', None)):
            return freeze_readonly(dict(self._adapter.status()))
        if self._adapter is not None and callable(getattr(self._adapter, 'summary', None)):
            return freeze_readonly(dict(self._adapter.summary()))
        return freeze_readonly(dict(
            demo_fidelity_verdict='pending_independent_review',
            tri_evidence_complete=False,
            window_s=list(self._ctx._window_s),
        ))

    def update_intent(self, goal_id: str | None = None, **kwargs: Any) -> Any:
        if self._adapter is not None and callable(getattr(self._adapter, 'update_intent', None)):
            if goal_id is not None:
                return self._adapter.update_intent(goal_id=goal_id, **kwargs)
            return self._adapter.update_intent(**kwargs)
        raise RuntimeError('GoalAccessor has no registered goal adapter for update_intent')

    def update_contact_plan(self, contact_plan: Any, **kwargs: Any) -> Any:
        if self._adapter is not None and callable(getattr(self._adapter, 'update_contact_plan', None)):
            return self._adapter.update_contact_plan(contact_plan, **kwargs)
        raise RuntimeError('GoalAccessor has no registered goal adapter for update_contact_plan')

    def __getattr__(self, item: str) -> Any:
        if str(item).startswith('record_'):
            raise AttributeError(f'GoalAccessor blocks direct solver mutation via {item!r}')
        if self._adapter is not None and hasattr(self._adapter, item):
            return getattr(self._adapter, item)
        raise AttributeError(f'GoalAccessor has no attribute {item!r}')

    def __repr__(self) -> str:
        return f'GoalAccessor(window_s={list(self._ctx._window_s)!r}, adapter={type(self._adapter).__name__ if self._adapter else None!r})'


def _timed_primitive(
    op_name: str,
    meta_fn: Callable[[Any], Mapping[str, Any] | None] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a ``WorkbenchContext`` primitive with monotonic host timing (depth-tracked, signature-preserving)."""
    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def _wrapped(self: 'WorkbenchContext', *args: Any, **kwargs: Any) -> Any:
            depth = self._op_timing_depth
            self._op_timing_depth += 1
            t0 = time.perf_counter()
            ok = True
            result: Any = None
            try:
                result = fn(self, *args, **kwargs)
                return result
            except BaseException:
                ok = False
                raise
            finally:
                dt = max(0.0, time.perf_counter() - t0)
                self._op_timing_depth = max(0, self._op_timing_depth - 1)
                entry: dict[str, Any] = {
                    'op': str(op_name),
                    'wall_s': round(dt, 6),
                    'depth': int(depth),
                    'nested': bool(depth > 0),
                    'ok': bool(ok),
                }
                if ok and meta_fn is not None:
                    try:
                        extra = meta_fn(result)
                        if isinstance(extra, Mapping):
                            entry.update(extra)
                    except Exception:
                        pass
                if depth == 0:
                    op_key = str(op_name)
                    self._op_timing_top_wall_s += dt
                    self._op_timing_by_op_wall[op_key] = self._op_timing_by_op_wall.get(op_key, 0.0) + dt
                    self._op_timing_by_op_count[op_key] = self._op_timing_by_op_count.get(op_key, 0) + 1
                    if op_key in ('show', 'watch'):
                        self._op_timing_render_calls += 1
                bref_ev = entry.get('batch_ref')
                if isinstance(bref_ev, str) and bref_ev and bref_ev not in self._op_timing_seen_brefs:
                    self._op_timing_seen_brefs.add(bref_ev)
                    self._op_timing_batch_refs.append(bref_ev)
                self._op_timing_log.append(entry)
                if len(self._op_timing_log) > _MAX_OP_TIMING_LOG:
                    overflow = len(self._op_timing_log) - _MAX_OP_TIMING_LOG
                    del self._op_timing_log[:overflow]
                    self._op_timing_dropped += overflow
        return _wrapped
    return _decorator


def _eval_batch_timing_meta(br: Any) -> dict[str, Any]:
    ep = getattr(br, 'effective_params', None)
    st = ep.get('stage_timing') if isinstance(ep, Mapping) else None
    out: dict[str, Any] = {
        'batch_ref': getattr(br, 'batch_ref', None),
        'n_requested': getattr(br, 'n_requested', None),
        'n_unique': getattr(br, 'n_unique', None),
    }
    if isinstance(st, Mapping):
        out['stage_timing'] = unfreeze_for_json(st)
    return out


def _show_receipt_timing_meta(rec: Any) -> dict[str, Any]:
    return {
        'artifact_id': getattr(rec, 'artifact_id', None),
        'role': getattr(rec, 'role', None),
        'render_ms': getattr(rec, 'render_ms', None),
        'n_times': len(getattr(rec, 'times_s', ()) or ()),
    }


# ---------------------------------------------------------------------------
# WorkbenchContext
# ---------------------------------------------------------------------------

_CTX_DATA_STATE_SPEC: int = int(mujoco.mjtState.mjSTATE_INTEGRATION)


class _CandidateRuntimeHook:
    """Thin read-only hook bound to ``Candidate`` instances for frame lookup & logging."""

    def __init__(self, ctx: 'WorkbenchContext') -> None:
        self._ctx = ctx

    @property
    def model(self) -> mujoco.MjModel:
        return self._ctx.model

    def log(self, line: str) -> None:
        self._ctx._emit_log(line)

    def resolve_frame_poses(self, frame: str, frame_source: str, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._ctx._resolve_frame_poses(frame, frame_source, times_s)


class WorkbenchContext(metaclass=_FrozenProxyMeta):
    """Slim Pass-2 Workbench: 6 attrs (incl. ``ctx.kin``), ``ctx.math``, 12 core primitives, and ``ctx.help()``."""

    math = _SafeModuleProxy(kinematics_math)

    def __init__(
        self,
        *,
        model: mujoco.MjModel | None = None,
        data: mujoco.MjData | None = None,
        scene: Any = None,
        workspace_root: str | Path,
        batch_root: str | Path | None = None,
        render_dir: str | Path | None = None,
        window_s: tuple[float, float] = (0.0, 1.0),
        base_source: str = 'pass1_ref',
        phase_contract: Mapping[str, Any] | None = None,
        ref_tracks: Mapping[str, Any] | None = None,
        staged_ref_tracks: Mapping[str, Any] | None = None,
        video_ref_tracks: Mapping[str, Any] | None = None,
        goal_adapter: Any = None,
        committed_history: Sequence[Mapping[str, Any]] = (),
        head_preview: Mapping[str, Any] | None = None,
        budget_summary: Mapping[str, Any] | None = None,
        start_state: np.ndarray | None = None,
        start_state_digest: str = '',
        prior_digest: str = '',
        anchored_end_s: float | None = None,
        scene_factory: Callable[[], Any] | None = None,
        worker_eval_fn: Callable[..., dict[str, Any]] | None = None,
        native_pool_getter: Callable[[], Any] | None = None,
        rgb_resolver: Callable[[float], Any] | None = None,
        staged_snapshot_resolver: Callable[[float], Mapping[str, Any] | None] | None = None,
        camera_track: Mapping[str, Any] | None = None,
        on_worker_trace_compress: Callable[..., Any] | None = None,
        stdout_write: Callable[[str], Any] | None = None,
    ) -> None:
        eff_model = model if model is not None else getattr(scene, 'm', None)
        if eff_model is None:
            raise ValueError('WorkbenchContext requires a MuJoCo model or live scene.m')
        self._scene = scene
        self.model: mujoco.MjModel = clone_readonly_model(eff_model)
        # Double-buffered MjData: self._data is the private authoritative state read by all
        # internal primitives (contact_frame, snapshot_state, ctx.kin, show); self._public_data
        # is the isolated mirror exposed via ctx.data so arbitrary user writes can never corrupt
        # internal workbench queries.
        self._data: mujoco.MjData = mujoco.MjData(self.model)
        self._public_data: mujoco.MjData = mujoco.MjData(self.model)
        int_sz = int(mujoco.mj_stateSize(self.model, _CTX_DATA_STATE_SPEC))
        exact_init: np.ndarray | None = None
        if data is not None:
            buf = np.empty(int_sz, dtype=np.float64)
            mujoco.mj_getState(eff_model, data, buf, _CTX_DATA_STATE_SPEC)
            mujoco.mj_setState(self.model, self._data, buf, _CTX_DATA_STATE_SPEC)
            exact_init = buf
        elif start_state is not None:
            arr_s = np.asarray(start_state, dtype=np.float64).reshape(-1)
            self._apply_flat_state(self._data, arr_s)
            if arr_s.size == int_sz:
                exact_init = arr_s.copy()
        elif hasattr(scene, 'reset') and getattr(scene, 'reset') is not None:
            arr_r = np.asarray(getattr(scene, 'reset'), dtype=np.float64).reshape(-1)
            self._apply_flat_state(self._data, arr_r)
            if arr_r.size == int_sz:
                exact_init = arr_r.copy()
        mujoco.mj_forward(self.model, self._data)
        if exact_init is not None:
            # Preserve exact mjSTATE_INTEGRATION bytes (including qacc_warmstart) without mj_forward drift.
            mujoco.mj_setState(self.model, self._data, exact_init, _CTX_DATA_STATE_SPEC)
            self._initial_state = exact_init.copy()
        else:
            self._initial_state = np.empty(int_sz, dtype=np.float64)
            mujoco.mj_getState(self.model, self._data, self._initial_state, _CTX_DATA_STATE_SPEC)
        self._sync_public_data()

        self._window_s = (float(window_s[0]), float(window_s[1]))
        self._base_source = str(base_source or 'pass1_ref')
        self._phase_contract = dict(phase_contract) if isinstance(phase_contract, Mapping) else {}
        self._ref_tracks: dict[str, Any] = dict(ref_tracks) if isinstance(ref_tracks, Mapping) else {}
        self._staged_ref_tracks: dict[str, Any] = dict(staged_ref_tracks) if isinstance(staged_ref_tracks, Mapping) else {}
        self._video_ref_tracks: dict[str, Any] = dict(video_ref_tracks) if isinstance(video_ref_tracks, Mapping) else {}
        self._committed_history: list[dict[str, Any]] = [dict(x) for x in (committed_history or ())]
        self._head_preview = dict(head_preview) if isinstance(head_preview, Mapping) else {}
        self._budget_summary = dict(budget_summary) if isinstance(budget_summary, Mapping) else {}
        self._scene_identity = str(getattr(scene, 'identity', '') or f'model:{self.model.nq}_{self.model.nv}_{self.model.nu}')
        self._start_state_digest = str(
            start_state_digest
            or getattr(scene, 'execution_start_digest', '')
            or self._compute_state_digest(self._initial_state)
        )
        self._prior_digest = str(prior_digest or '')
        self._anchored_end_s = float(anchored_end_s) if anchored_end_s is not None else self._window_s[1]
        self._scene_factory = scene_factory
        self._worker_eval_fn = worker_eval_fn
        self._native_pool_getter = native_pool_getter
        self._rgb_resolver = rgb_resolver
        self._staged_snapshot_resolver = staged_snapshot_resolver
        self._camera_track: dict[str, Any] | None = dict(camera_track) if isinstance(camera_track, Mapping) else None
        self._on_worker_trace_compress = on_worker_trace_compress
        self._stdout_write = stdout_write or (lambda _s: None)

        self._ws_root = Path(workspace_root).resolve()
        self._batch_root = Path(batch_root).resolve() if batch_root is not None else (self._ws_root / 'batches')
        self._render_dir = Path(render_dir).resolve() if render_dir is not None else (self._ws_root / 'renders')
        self._batch_root.mkdir(parents=True, exist_ok=True)
        self._render_dir.mkdir(parents=True, exist_ok=True)

        binding = getattr(scene, 'b', None)
        embodiment = getattr(scene, 'embodiment', None)
        self._static_meta: dict[str, Any] = dict(extract_model_meta(self.model, binding=binding, embodiment=embodiment))
        scene_t = getattr(scene, 't', None) if scene is not None else None
        if scene_t is not None:
            arr_st = np.asarray(scene_t, dtype=np.float64).reshape(-1)
            if arr_st.size > 0 and np.all(np.isfinite(arr_st)) and float(arr_st[-1]) > 0.0:
                self._static_meta['task_end_reference_s'] = float(arr_st[-1])
        self._lookup = build_contact_lookup(scene, model_meta=self._static_meta)

        self._schema_info = dict(
            command_arrays={
                'wrist_position_world_m': {'shape': '(T, n_hands, 3)', 'dtype': '<f4'},
                'wrist_quaternion_wxyz': {'shape': '(T, n_hands, 4)', 'dtype': '<f4'},
                'actuator_target': {'shape': '(T, nu)', 'dtype': '<f4'},
                'actual_time_s': {'shape': '(T+1,)', 'dtype': '<f8'},
                'reference_time_s': {'shape': '(T+1,)', 'dtype': '<f8'},
            },
            kin_schemas={
                'arm_reachability': {
                    'signature': 'ctx.kin.arm_reachability(side, wrist_pos, wrist_quat, prev_arm_q=None, *, include_wrist_camera=None) -> dict',
                    'returns': ['status', 'same_frame', 'enforced', 'reachable', 'pose_ok', 'clearance_ok', 'needs_reconfigure', 'arm_q', 'nearest_reachable_pose', 'min_clearance_m', 'clearance_pair', 'joint_margin_rad', 'pos_err_m', 'rot_err_rad'],
                },
                'all_chain_fidelity': {
                    'signature': 'ctx.kin.all_chain_fidelity(row_or_dense, t0=None, t1=None, *, max_fk_samples=None) -> dict',
                    'returns': ['chains', 'worst_idle_chain', 'worst_active_chain', 'contact_partition_status', 'status'],
                },
                'object_reference_track': {
                    'signature': 'ctx.kin.object_reference_track(obj_id, *, t0=None, t1=None) -> dict',
                    'returns': ['entity_id', 'body_id', 'body_name', 'times_s', 'pos_world_m', 'quat_wxyz'],
                },
                'fit_contact_keyframe': {
                    'signature': 'ctx.kin.fit_contact_keyframe(side, obj_id, obj_pose, prior_key, *, goals=None, gaps=None, pins=None, init_key=None, clear_m=0.0015, digit_clear_m=None, floor_z_m=0.0, ...) -> dict',
                    'returns': ['t_s', 'pos_m', 'quat_wxyz', 'ctrl', 'converged', 'wrist_delta_mm', 'wrist_delta_deg', 'joint_rms_deg', 'geom_reports'],
                },
                'apply_contact_preload': {
                    'signature': 'ctx.kin.apply_contact_preload(side, obj_id, obj_pose, keyframe, normal_forces_n, *, clip_to_bounds=True) -> dict',
                    'returns': ['t_s', 'pos_m', 'quat_wxyz', 'ctrl', 'preload_report'],
                },
                'interpolate_hand_path': {
                    'signature': 'ctx.kin.interpolate_hand_path(cand, side, keyframes, *, obj_track=None, smooth_s=0.03, ramp_in_s=0.15, end_s=None, ramp_out_s=0.0) -> Candidate',
                    'returns': ['Candidate'],
                },
                'review_rollout': {
                    'signature': 'ctx.kin.review_rollout(row, side, t_range, *, obj_id=None, n_samples=61, include_trace=False, force_threshold_n=0.05, onset_fraction=1/3, pre_onset_window_s=0.05) -> dict',
                    'returns': ['wrist_pos_mm', 'wrist_dz_mean_mm', 'wrist_rot_deg', 'joint_rms_deg', 'posture_mm', 'tips_world_mm', 'obj_pos_mm', 'obj_rot_deg', 'obj_tilt_deg', 'chain_mean_load_n', 'load_span_s', 'onset_backtrace'],
                },
                'polish_trajectory': {
                    'signature': 'ctx.kin.polish_trajectory(row, side, t_range, *, strengths=(0.2, 0.45, 0.8), chains=None, ...) -> list[Candidate]',
                    'returns': ['list[Candidate]'],
                },
                'trim_carry_pose': {
                    'signature': 'ctx.kin.trim_carry_pose(row, side, obj_id, t_range, *, gains=(0.35, 0.65, 0.95), relative_to=None, ...) -> list[Candidate]',
                    'returns': ['list[Candidate]'],
                },
                'detect_rotation_strokes': {
                    'signature': 'ctx.kin.detect_rotation_strokes(obj_id, *, t_range=None, axis_world=None, min_speed_deg_s=30.0, min_arc_deg=8.0, merge_gap_s=0.18, smooth_s=0.032, side=None) -> dict',
                    'returns': ['obj_id', 'axis_world', 'net_arc_deg', 'total_abs_arc_deg', 'strokes', 'interaction_windows_s'],
                },
                'plan_axial_gait': {
                    'signature': 'ctx.kin.plan_axial_gait(cand, side, obj_id, strokes, *, axis_world=None, contact_geoms=None, counter_side=None, counter_angle_gain=0.0, normal_force_n=4.0, tangential_force_n=0.0, open_margin_m=0.004, axial_lift_m=0.0, stroke_axial_relief_m=0.0, unwind_fraction=1.0, stroke_scale=1.0, stroke_overrides=None, lead_s=0.0, compensate_damping=True, exit_window_s=None, ...) -> Candidate',
                    'returns': ['Candidate'],
                },
                'synthesize_contact_span': {
                    'signature': 'ctx.kin.synthesize_contact_span(cand, side, obj_id, t_span, keyframe, *, normal_forces=None, entry_s=0.30, exit_s=0.30, entry_lift_m=0.010, clear_m=0.005, digit_clear_m=0.0008, lead_s=0.12, smooth_s=0.030, ...) -> Candidate | list[Candidate]',
                    'returns': ['Candidate | list[Candidate]'],
                },
                'discover_contact_spans': {
                    'signature': 'ctx.kin.discover_contact_spans(cand=None, *, entities=None, sides=None, near_margin_m=0.018, tip_bias_m=0.002, accel_smooth_s=0.04, safety_factor=2.0, min_carry_force_n=3.0, contact_force_n=1.0, inertial_accel_cap_g=2.0) -> list[dict]',
                    'returns': ['list[{span_idx, entity_id, body_id, kinematic_mode, is_whole_free_rigid, side, carry, t_span_s, active_span_s, seed_t_s, pads, chain_ids, partner_sides, mass_kg, friction_mu, accel_p90_m_s2, est_normal_force_n, min_gap_mm}]'],
                },
                'balance_contact_forces': {
                    'signature': 'ctx.kin.balance_contact_forces(obj_id, obj_pose, contacts, *, balance_ratio=0.92, gravity_comp=1.0, external_wrench_world=None, wrench_reg=0.01, wrist_feedforward=True, max_wrist_ff_m=0.03, max_wrist_ff_rad=0.25, clip_to_bounds=True) -> dict',
                    'returns': ['obj_id', 'obj_pose', 'mass_kg', 'characteristic_arm_m', 'keyframes', 'per_hand', 'net_raw_wrench', 'net_internal_wrench_residual', 'target_load_wrench', 'achieved_load_wrench', 'wrench_counterexample?'],
                },
                'compile_contact_spans': {
                    'signature': 'ctx.kin.compile_contact_spans(cand=None, spans=None, *, overrides=None, force_scales=1.0, balance_ratio=0.92, gravity_comp=1.0, wrist_feedforward=True, entry_s=0.25, exit_s=0.25, entry_lift_m=0.0, exit_lift_m=0.0, clear_m=0.005, lead_s=0.015, smooth_s=0.025, follow_excursion=0.0, restore_idle=0.0, guard_after_release=False, return_report=False, ...) -> Candidate | list[Candidate] | dict',
                    'returns': ['Candidate | list[Candidate] | dict'],
                },
                'discover_passive_mechanisms': {
                    'signature': 'ctx.kin.discover_passive_mechanisms() -> list[dict]',
                    'returns': ['list[{joint_id, joint_name, joint_type, body_id, body_name, root_entity_id, root_is_free, range, limit_margin, physical_range, stiffness, damping, frictionloss, child_collision_geoms}]'],
                },
                'passive_joint_reference_track': {
                    'signature': 'ctx.kin.passive_joint_reference_track(joint_or_part, *, t0=None, t1=None) -> dict | None',
                    'returns': ['joint_name', 'times_s', 'qpos', 'source'],
                },
                'mechanism_generalized_demand': {
                    'signature': 'ctx.kin.mechanism_generalized_demand(joint_or_part, *, q_target=None, qdot=0.0, qddot=0.0, motion_dir=None, base_pose=None) -> dict',
                    'returns': ['joint_id', 'joint_name', 'joint_type', 'tau_bias', 'tau_inertial', 'tau_passive', 'tau_inverse', 'tau_friction_margin', 'tau_required', 'unit'],
                },
                'mechanism_demand_profile': {
                    'signature': 'ctx.kin.mechanism_demand_profile(joint_or_part, t_span=None, *, n_samples=25, base_pose=None) -> dict',
                    'returns': ['joint_id', 'joint_name', 'times_s', 'q_ref', 'tau_bias', 'tau_required', 'gravity_assisted', 'sign_flip_times_s', 'motion_onset_s', 'motion_end_s', 'peak_resist_tau', 'peak_assist_tau'],
                },
                'body_local_surface_frame': {
                    'signature': 'ctx.kin.body_local_surface_frame(body_or_part, *, t_s=None, q_passive=None, base_pose=None) -> dict',
                    'returns': ['body_id', 'body_name', 'pos_world_m', 'rot_world_3x3', 'bbox_local_min_m', 'bbox_local_max_m', 'extents_local_m', 'thickness_m', 'thin_axis_world', 'principal_axes_world_3x3', 'surface_faces_world', 'joint_axis_world?'],
                },
                'audit_mechanism_rollout': {
                    'signature': 'ctx.kin.audit_mechanism_rollout(row, joint_or_part, t_span=None, *, n_samples=41, divergence_tol=None, contact_threshold_n=0.05) -> dict',
                    'returns': ['joint_id', 'joint_name', 'q_err_max_abs', 'q_err_rms', 'q_err_terminal', 'peak_error', 'first_divergence', 'base_drift_max_mm', 'base_rot_drift_max_deg', 'hand_child_contact_n'],
                },
                'solve_mechanism_drive': {
                    'signature': 'ctx.kin.solve_mechanism_drive(side, joint_or_part, keyframe, *, target_tau_q=None, target_q_delta=None, q_current=None, qdot=0.0, qddot=0.0, base_pose=None, contact_geoms=None, safety_factor=1.5, min_drive_effort=0.0, assist_mode="brake", wrist_feedforward=True, ...) -> dict',
                    'returns': ['ok', 'reason', 'tau_required', 'tau_achieved', 'gravity_assisted', 'realization_ratio', 'keyframe', 'net_applied_wrench_on_assembly_world', 'counterexample?'],
                },
                'solve_base_stabilization': {
                    'signature': 'ctx.kin.solve_base_stabilization(hold_side, root_entity, hold_keyframe, applied_wrench_world, *, base_pose=None, passive_qpos=None, support_normal_world=None, support_friction_mu=None, contact_geoms=None, safety_factor=1.5, wrist_feedforward=True, ...) -> dict',
                    'returns': ['ok', 'reason', 'required_hold_normal_n', 'achieved_hold_normal_n', 'realization_ratio', 'before_support', 'after_support', 'keyframe'],
                },
                'compile_mechanism_drive': {
                    'signature': 'ctx.kin.compile_mechanism_drive(cand=None, *, joint_or_part, drive_side, t_span, hold_side=None, force_scales=(1.0,), assist_mode="brake", n_knots=5, return_report=False, ...) -> Candidate | list[Candidate] | dict',
                    'returns': ['Candidate | list[Candidate] | dict'],
                },
                'support_balance': {
                    'signature': 'ctx.kin.support_balance(obj_id, *, applied_wrench_world=(0,0,0,0,0,0), applied_point_world_m=None, base_pose=None, passive_qpos=None, support_normal_world=None, support_point_world_m=None, support_friction_mu=None, pivot_axis_world=None, contact_friction_mu=None) -> dict',
                    'returns': ['normal_load_n', 'tangential_load_n', 'friction_capacity_n', 'sliding_margin_n', 'supported', 'no_slip', 'body_name', 'subtree_mass_kg'],
                },
                'eval_diagnostics': {
                    'schema': 'trajectory.eval_diagnostics.v1',
                    'fields': ['first_failure', 'slip_vec', 'torque_deficit_axis', 'arm_reachability_violations', 'all_chain_posture_drift', 'contact_load_summary', 'in_hand_stability'],
                },
            },
            eval_native_params={
                'window_s': 'Optional (t0, t1) local rollout horizon; slices controls up to t1',
                'stop_on_failure': 'bool (default True); breaks immediately on first hard failure (pass False for post-failure diagnostics)',
                'max_workers': 'int | None (default None: auto-uses persistent daemon ProcessPoolExecutor for batches >= 2; 1 otherwise)',
                'top_k_materialize': 'int (default 8); top-K rows retaining in-memory dense_commands',
            },
            batch_schema='trajectory.batch_handle.v1',
            step_series_schema='trajectory.candidate_step_series.v2',
            dt_s=self._static_meta.get('dt_s'),
        )
        self._kin = KinematicsWorkbenchAPI(self)
        from ._preflight_diag import build_diag_namespace
        self._diag = build_diag_namespace(self, clock_fn=time.perf_counter)
        from ._meta_cards import build_embodiment_card
        self._embodiment_card: dict[str, Any] = build_embodiment_card(self.model, self._kin.chains)

        self.workspace: FlatWorkspace = FlatWorkspace(
            self._ws_root,
            context_meta=dict(
                window_s=list(self._window_s),
                start_state_digest=self._start_state_digest,
            ),
            stdout_write=self._stdout_write,
            exec_globals={'ctx': self},
        )
        self._goal_accessor = GoalAccessor(self, adapter=goal_adapter)
        self._hook = _CandidateRuntimeHook(self)
        self._renderer: PersistentRenderer | None = None
        self._receipts: list[ShowReceipt] = []
        self._receipt_seq: int = 0
        self._show_receipts: list[dict[str, Any]] = []
        self._contact_diff_receipts: list[dict[str, Any]] = []
        self._contact_diff_seq: int = 0
        self._batch_history: list[dict[str, Any]] = []
        self._batch_seq: int = 0
        self._evidence_window_active: bool = False
        self._evidence_receipt_floor: int | None = None
        self._evidence_diff_floor: int | None = None
        self._rollouts_by_cid: OrderedDict[str, RolloutResult] = OrderedDict()
        self._sim_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._step_series_cache: OrderedDict[tuple[str, str], Mapping[str, Any]] = OrderedDict()
        self._dense_cache: OrderedDict[tuple[str, str], Mapping[str, Any]] = OrderedDict()
        self._ext_cache: dict[str, Any] = {}
        self._instance_extensions: dict[str, Any] = {}
        self._op_timing_log: list[dict[str, Any]] = []
        self._op_timing_depth: int = 0
        self._op_timing_dropped: int = 0
        self._op_timing_top_wall_s: float = 0.0
        self._op_timing_by_op_wall: dict[str, float] = {}
        self._op_timing_by_op_count: dict[str, int] = {}
        self._op_timing_render_calls: int = 0
        self._op_timing_batch_refs: list[str] = []
        self._op_timing_seen_brefs: set[str] = set()
        self._opening_summary: dict[str, Any] | None = None
        self._initialized: bool = True

    @property
    def data(self) -> mujoco.MjData:
        """Isolated public mirror of authoritative ``self._data`` (mutations never affect internal primitives)."""
        pub = self.__dict__.get('_public_data')
        if pub is None:
            m = self.__dict__.get('model')
            d = self.__dict__.get('_data')
            if m is not None and d is not None:
                self._sync_public_data()
                pub = self.__dict__.get('_public_data')
        return pub if pub is not None else self._data

    @data.setter
    def data(self, value: mujoco.MjData) -> None:
        if self.__dict__.get('_initialized') or '_data' in self.__dict__:
            raise AttributeError('ctx.data is read-only; use ctx.set_state(...) instead')
        if not isinstance(value, mujoco.MjData):
            raise TypeError(f'ctx.data must be a mujoco.MjData, got {type(value).__name__}')
        m = self.__dict__.get('model')
        if m is not None:
            if int(value.qpos.size) != int(m.nq) or int(value.qvel.size) != int(m.nv) or int(value.ctrl.size) != int(m.nu):
                raise ValueError(
                    f'ctx.data dimensions (nq={value.qpos.size}, nv={value.qvel.size}, nu={value.ctrl.size}) '
                    f'do not match ctx.model (nq={m.nq}, nv={m.nv}, nu={m.nu})'
                )
        object.__setattr__(self, '_data', value)
        if m is not None:
            self._sync_public_data()

    def _sync_public_data(self) -> None:
        """Mirror authoritative ``self._data`` state into isolated ``self._public_data``."""
        m = self.__dict__.get('model')
        d = self.__dict__.get('_data')
        if m is None or d is None:
            return
        if int(d.qpos.size) != int(m.nq) or int(d.qvel.size) != int(m.nv) or int(d.ctrl.size) != int(m.nu):
            raise ValueError(
                f'ctx.data dimensions (nq={d.qpos.size}, nv={d.qvel.size}, nu={d.ctrl.size}) '
                f'do not match ctx.model (nq={m.nq}, nv={m.nv}, nu={m.nu})'
            )
        pub = self.__dict__.get('_public_data')
        if pub is None:
            pub = mujoco.MjData(m)
            self._public_data = pub
        sz = int(mujoco.mj_stateSize(m, _CTX_DATA_STATE_SPEC))
        buf = np.empty(sz, dtype=np.float64)
        mujoco.mj_getState(m, d, buf, _CTX_DATA_STATE_SPEC)
        mujoco.mj_resetData(m, pub)
        mujoco.mj_setState(m, pub, buf, _CTX_DATA_STATE_SPEC)
        mujoco.mj_forward(m, pub)
        mujoco.mj_setState(m, pub, buf, _CTX_DATA_STATE_SPEC)

    def _set_internal_state_bytes(self, raw_state_bytes: bytes) -> None:
        """Reset and apply exact ``mjSTATE_INTEGRATION`` bytes to authoritative ``self._data`` and mirror to ``ctx.data``."""
        arr = np.frombuffer(raw_state_bytes, dtype=np.float64).copy()
        mujoco.mj_resetData(self.model, self._data)
        mujoco.mj_setState(self.model, self._data, arr, _CTX_DATA_STATE_SPEC)
        mujoco.mj_forward(self.model, self._data)
        mujoco.mj_setState(self.model, self._data, arr, _CTX_DATA_STATE_SPEC)
        self._sync_public_data()

    def set_opening_summary(self, summary: Mapping[str, Any] | None) -> None:
        self._opening_summary = unfreeze_for_json(dict(summary)) if isinstance(summary, Mapping) else None

    @staticmethod
    def _compute_state_digest(state: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(state, dtype='<f8').tobytes()).hexdigest()

    @property
    def kin(self) -> KinematicsWorkbenchAPI:
        """White-box kinematics, contact-Jacobian, surface-alignment, and chain-fidelity API."""
        return self._kin

    @property
    def diag(self) -> Any:
        """Read-only preflight clearance & clock-drift diagnostics (``screen_clearance``, ``diagnose_clock_drift``)."""
        return self._diag

    @property
    def meta(self) -> MappingProxyType:
        """Dynamic read-only metadata reflecting live budget, goal, window_s, and committed history."""
        goal_summary = {}
        try:
            goal_summary = unfreeze_for_json(self._goal_accessor.status())
        except Exception:
            goal_summary = {}
        from ._meta_cards import extract_phase_breakpoints_s

        meta_doc = dict(self._static_meta)
        meta_doc.update(dict(
            window_s=list(self._window_s),
            base_source=self._base_source,
            scene_identity=self._scene_identity,
            start_state_digest=self._start_state_digest,
            phase_contract=self._phase_contract,
            phase_contract_breakpoints_s=extract_phase_breakpoints_s(self._phase_contract),
            embodiment_card=self._embodiment_card,
            head_preview=self._head_preview,
            committed_history=self._committed_history,
            budget=self._budget_summary,
            goal=goal_summary,
            schemas=self._schema_info,
            kin_schemas=self._schema_info['kin_schemas'],
            command_arrays=self._schema_info['command_arrays'],
            chains=unfreeze_for_json(list(self._kin.chains)),
            eval_native_params=self._schema_info['eval_native_params'],
            opening_summary=self._opening_summary,
        ))
        return freeze_readonly(meta_doc)

    @property
    def goal(self) -> GoalAccessor:
        return self._goal_accessor

    def refresh_runtime_state(
        self,
        *,
        initial_state: np.ndarray | None = None,
        window_s: tuple[float, float] | None = None,
        start_state_digest: str | None = None,
        committed_history: Sequence[Mapping[str, Any]] | None = None,
        head_preview: Mapping[str, Any] | None = None,
        budget_summary: Mapping[str, Any] | None = None,
        anchored_end_s: float | None = None,
        prior_digest: str | None = None,
        phase_contract: Mapping[str, Any] | None = None,
        worker_eval_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        """Refresh mutable session state across ``commit`` / ``rewind`` without rebuilding renderer."""
        if initial_state is not None:
            int_sz = int(mujoco.mj_stateSize(self.model, _CTX_DATA_STATE_SPEC))
            arr_s = np.asarray(initial_state, dtype=np.float64).reshape(-1)
            if arr_s.size == int_sz:
                self._initial_state = arr_s.copy()
            else:
                mujoco.mj_resetData(self.model, self._data)
                self._apply_flat_state(self._data, arr_s)
                mujoco.mj_forward(self.model, self._data)
                self._initial_state = np.empty(int_sz, dtype=np.float64)
                mujoco.mj_getState(self.model, self._data, self._initial_state, _CTX_DATA_STATE_SPEC)
            self._set_internal_state_bytes(self._initial_state.tobytes())
            self._start_state_digest = str(start_state_digest or self._compute_state_digest(self._initial_state))
            self._sim_cache.clear()
        elif start_state_digest is not None:
            self._start_state_digest = str(start_state_digest)
        if window_s is not None:
            self._window_s = (float(window_s[0]), float(window_s[1]))
        if worker_eval_fn is not None:
            self._worker_eval_fn = worker_eval_fn
        self._step_series_cache.clear()
        self._dense_cache.clear()
        if committed_history is not None:
            self._committed_history = [dict(x) for x in committed_history]
        if head_preview is not None:
            self._head_preview = dict(head_preview)
        if budget_summary is not None:
            self._budget_summary = dict(budget_summary)
        if anchored_end_s is not None:
            self._anchored_end_s = float(anchored_end_s)
        if prior_digest is not None:
            self._prior_digest = str(prior_digest)
        if phase_contract is not None:
            self._phase_contract = dict(phase_contract)

    def _emit_log(self, line: str) -> None:
        text = str(line)
        if not text.endswith('\n'):
            text += '\n'
        self._stdout_write(text)

    def _apply_flat_state(self, d: mujoco.MjData, state_arr: Any) -> None:
        arr = np.asarray(state_arr, dtype=np.float64).reshape(-1)
        int_sz = int(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        fp_sz = int(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        if arr.size == int_sz:
            mujoco.mj_setState(self.model, d, arr, mujoco.mjtState.mjSTATE_INTEGRATION)
        elif arr.size == fp_sz:
            mujoco.mj_setState(self.model, d, arr, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        else:
            raise ValueError(f'State vector size {arr.size} matches neither mjSTATE_INTEGRATION ({int_sz}) nor mjSTATE_FULLPHYSICS ({fp_sz})')

    def _trim_receipt_caches(self) -> None:
        floor_r = self._evidence_receipt_floor if self._evidence_window_active else None
        while len(self._receipts) > _MAX_RECEIPTS:
            evict_idx = next(
                (
                    i for i, r in enumerate(self._receipts)
                    if not r.pinned and (floor_r is None or r.receipt_seq is None or int(r.receipt_seq) < floor_r)
                ),
                None,
            )
            if evict_idx is None:
                break
            self._receipts.pop(evict_idx)
        if len(self._show_receipts) > _MAX_RECEIPTS:
            if floor_r is not None:
                keep_new = [d for d in self._show_receipts if d.get('receipt_seq') is not None and int(d['receipt_seq']) >= floor_r]
                keep_old = [d for d in self._show_receipts if d.get('receipt_seq') is None or int(d['receipt_seq']) < floor_r]
                old_quota = max(0, _MAX_RECEIPTS - len(keep_new))
                self._show_receipts = (keep_old[-old_quota:] if old_quota > 0 else []) + keep_new
            else:
                self._show_receipts = self._show_receipts[-_MAX_RECEIPTS:]

        floor_d = self._evidence_diff_floor if self._evidence_window_active else None
        if len(self._contact_diff_receipts) > _MAX_RECEIPTS:
            if floor_d is not None:
                keep_new_d = [d for d in self._contact_diff_receipts if d.get('_diff_seq') is not None and int(d['_diff_seq']) >= floor_d]
                keep_old_d = [d for d in self._contact_diff_receipts if d.get('_diff_seq') is None or int(d['_diff_seq']) < floor_d]
                old_quota_d = max(0, _MAX_RECEIPTS - len(keep_new_d))
                self._contact_diff_receipts = (keep_old_d[-old_quota_d:] if old_quota_d > 0 else []) + keep_new_d
            else:
                self._contact_diff_receipts = self._contact_diff_receipts[-_MAX_RECEIPTS:]

    def _append_receipt(self, receipt: ShowReceipt) -> None:
        self._receipts.append(receipt)
        self._show_receipts.append(receipt.to_metadata_dict())
        self._trim_receipt_caches()

    def _record_contact_diff(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        dseq = self._contact_diff_seq
        self._contact_diff_seq += 1
        doc = dict(entry, _diff_seq=dseq)
        self._contact_diff_receipts.append(doc)
        self._trim_receipt_caches()
        return doc

    def _reset_op_timing(self) -> None:
        self._op_timing_log.clear()
        self._op_timing_depth = 0
        self._op_timing_dropped = 0
        self._op_timing_top_wall_s = 0.0
        self._op_timing_by_op_wall.clear()
        self._op_timing_by_op_count.clear()
        self._op_timing_render_calls = 0
        self._op_timing_batch_refs.clear()
        self._op_timing_seen_brefs.clear()

    def _consume_op_timing(self) -> dict[str, Any]:
        events = list(self._op_timing_log)
        dropped = int(self._op_timing_dropped)
        by_op_wall = dict(self._op_timing_by_op_wall)
        by_op_count = dict(self._op_timing_by_op_count)
        top_total = float(self._op_timing_top_wall_s)
        render_calls = int(self._op_timing_render_calls)
        batch_refs = list(self._op_timing_batch_refs)
        self._reset_op_timing()
        return {
            'schema': 'trajectory.workbench_op_timing.v1',
            'top_level_wall_s': round(top_total, 6),
            'by_op_top_level_s': {k: round(v, 6) for k, v in sorted(by_op_wall.items())},
            'by_op_top_level_count': dict(sorted(by_op_count.items())),
            'render_calls': int(render_calls),
            'batch_refs': batch_refs,
            'dropped_events': dropped,
            'events': events,
        }

    def begin_evidence_window(self) -> tuple[int, int, int]:
        self._evidence_window_active = True
        self._evidence_receipt_floor = self._receipt_seq
        self._evidence_diff_floor = self._contact_diff_seq
        return self._batch_seq, self._receipt_seq, self._contact_diff_seq

    def end_evidence_window(self) -> None:
        self._evidence_window_active = False
        self._evidence_receipt_floor = None
        self._evidence_diff_floor = None
        self._trim_receipt_caches()

    def receipts_since(self, before_seq: int) -> list[ShowReceipt]:
        return [
            r for r in self._receipts
            if r.receipt_seq is not None and int(r.receipt_seq) >= int(before_seq)
        ]

    def show_receipts_since(self, before_seq: int) -> list[dict[str, Any]]:
        return [
            d for d in self._show_receipts
            if isinstance(d, Mapping) and d.get('receipt_seq') is not None and int(d['receipt_seq']) >= int(before_seq)
        ]

    def contact_diffs_since(self, before_seq: int) -> list[dict[str, Any]]:
        return [
            d for d in self._contact_diff_receipts
            if isinstance(d, Mapping) and d.get('_diff_seq') is not None and int(d['_diff_seq']) >= int(before_seq)
        ]

    def batches_since(self, before_seq: int) -> list[dict[str, Any]]:
        return [
            b for b in self._batch_history
            if isinstance(b, Mapping) and b.get('_batch_seq') is not None and int(b['_batch_seq']) >= int(before_seq)
        ]

    def _lock_eval_native(self) -> None:
        object.__setattr__(self, '_eval_native_locked', True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == 'eval_native' and self.__dict__.get('_eval_native_locked'):
            raise AttributeError('ctx.eval_native is locked by the metered worker harness')
        if self.__dict__.get('_initialized') and name in ('model', 'workspace', '_data', '_public_data', '_initialized'):
            raise AttributeError(f'ctx.{name} is read-only')
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name == 'eval_native' and self.__dict__.get('_eval_native_locked'):
            raise AttributeError('ctx.eval_native is locked by the metered worker harness')
        if name in ('model', 'workspace', 'data', '_data', '_public_data', '_initialized') and (
            self.__dict__.get('_initialized') or '_data' in self.__dict__
        ):
            raise AttributeError(f'ctx.{name} is read-only')
        object.__delattr__(self, name)

    def _bind_instance_extension(self, name: str, value: Any) -> None:
        """Host-only internal helper binding an immutable per-context extension strictly to this instance."""
        clean = str(name).strip()
        if not clean or clean.startswith('_') or not clean.isidentifier():
            raise ValueError(f'Invalid instance extension name: {name!r}')
        if hasattr(type(self), clean) or clean in self.__dict__:
            raise ValueError(f'Refusing to shadow WorkbenchContext attribute {clean!r}')
        inst = self.__dict__.setdefault('_instance_extensions', {})
        inst[clean] = value
        self.__dict__.get('_ext_cache', {}).pop(clean, None)

    def _unbind_instance_extension(self, name: str) -> None:
        clean = str(name).strip()
        inst = self.__dict__.get('_instance_extensions')
        if isinstance(inst, dict):
            inst.pop(clean, None)
        cache = self.__dict__.get('_ext_cache')
        if isinstance(cache, dict):
            cache.pop(clean, None)

    def __getattr__(self, name: str) -> Any:
        # 1) Per-instance bound extensions take strict precedence (isolated across Arm A/B and bundle versions)
        inst_exts = self.__dict__.get('_instance_extensions')
        if isinstance(inst_exts, dict) and name in inst_exts:
            return inst_exts[name]
        # 2) Versioned process-global extension lookup (evicts stale cache on re-register or unregister — Codex P0-4)
        ext_cache = self.__dict__.setdefault('_ext_cache', {})
        factory, cur_ver = _lookup_context_extension(name)
        if factory is None or cur_ver is None:
            ext_cache.pop(name, None)
            raise AttributeError(f'{type(self).__name__!r} object has no attribute {name!r}')
        cached = ext_cache.get(name)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cur_ver:
            return cached[1]
        val = factory(self)
        ext_cache[name] = (cur_ver, val)
        return val

    def _default_hand_names(self) -> tuple[str, ...]:
        hands = self._static_meta.get('hands')
        if isinstance(hands, Mapping) and hands:
            return tuple(str(k) for k in hands.keys())
        b = getattr(self._scene, 'b', None) if self._scene is not None else None
        b_hands = getattr(b, 'hands', None) if b is not None else None
        if isinstance(b_hands, (list, tuple)) and b_hands:
            sides = [str(h['side']) for h in b_hands if isinstance(h, Mapping) and h.get('side')]
            if sides:
                return tuple(sides)
        if self._ref_tracks:
            return tuple(sorted(self._ref_tracks.keys()))
        if self._video_ref_tracks:
            return tuple(sorted(self._video_ref_tracks.keys()))
        if self._staged_ref_tracks:
            return tuple(sorted(self._staged_ref_tracks.keys()))
        if int(self.model.nmocap) > 0:
            return tuple(f'hand_{i}' for i in range(int(self.model.nmocap)))
        return ('hand_0',)

    def _hand_mocap_ids(self, hand_order: Sequence[str] | None = None) -> list[int]:
        b = getattr(self._scene, 'b', None) if self._scene is not None else None
        b_hands = getattr(b, 'hands', None) if b is not None else None
        if isinstance(b_hands, (list, tuple)) and b_hands:
            by_side = {str(h['side']): int(h['mocap_id']) for h in b_hands if isinstance(h, Mapping) and 'mocap_id' in h}
            if by_side:
                if hand_order:
                    return [by_side.get(str(h), -1) for h in hand_order]
                return [int(h['mocap_id']) for h in b_hands if isinstance(h, Mapping) and 'mocap_id' in h]
        return list(range(int(self.model.nmocap)))

    def _resolve_frame_poses(self, frame: str, frame_source: str, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        del frame_source
        t = np.asarray(times_s, dtype=np.float64).reshape(-1)
        T = len(t)
        f_str = str(frame).strip()
        if f_str.lower() == 'world':
            return np.zeros((T, 3), dtype=np.float64), np.broadcast_to(np.eye(3, dtype=np.float64), (T, 3, 3)).copy()
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f_str)
        if bid < 0 and f_str.startswith('hand:'):
            side = f_str.removeprefix('hand:')
            b = getattr(self._scene, 'b', None) if self._scene is not None else None
            b_hands = getattr(b, 'hands', None) if b is not None else None
            if isinstance(b_hands, (list, tuple)):
                for h in b_hands:
                    if isinstance(h, Mapping) and str(h.get('side')) == side and 'body_id' in h:
                        bid = int(h['body_id'])
                        break
        if bid >= 0:
            pos = np.broadcast_to(np.asarray(self._data.xpos[bid], dtype=np.float64)[None, :], (T, 3)).copy()
            mat = np.broadcast_to(np.asarray(self._data.xmat[bid], dtype=np.float64).reshape(3, 3)[None, :, :], (T, 3, 3)).copy()
            return pos, mat
        raise ValueError(f'Unknown frame {frame!r}')

    def _build_default_dense(self, *, end_s: float) -> dict[str, Any]:
        return build_default_dense(self, end_s=end_s)

    # -----------------------------------------------------------------------
    # 11 Callable Primitives + help()
    # -----------------------------------------------------------------------

    @_timed_primitive('snapshot_state')
    def snapshot_state(self, ref: Any = 'actual', t: float | None = None, *, native_step: int | None = None) -> dict[str, Any]:
        """Return writable ``.copy()`` state arrays ready for ``mujoco.mj_setState`` or ``set_state``."""
        d_work = self._resolve_data_for_ref(ref, t, native_step=native_step)
        int_sz = int(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        int_buf = np.empty(int_sz, dtype=np.float64)
        mujoco.mj_getState(self.model, d_work, int_buf, mujoco.mjtState.mjSTATE_INTEGRATION)
        snap = dict(
            integration_state=int_buf.copy(),
            qpos=np.array(d_work.qpos, dtype=np.float64, copy=True),
            qvel=np.array(d_work.qvel, dtype=np.float64, copy=True),
            ctrl=np.array(d_work.ctrl, dtype=np.float64, copy=True),
            mocap_pos=np.array(d_work.mocap_pos, dtype=np.float64, copy=True),
            mocap_quat=np.array(d_work.mocap_quat, dtype=np.float64, copy=True),
            time_s=float(d_work.time),
        )
        for v in snap.values():
            if isinstance(v, np.ndarray):
                assert v.flags.writeable
        return snap

    def _resolve_data_for_ref(self, ref: Any, t: float | None, *, native_step: int | None = None) -> mujoco.MjData:
        from ._primitives import unwrap_candidate
        return resolve_data_for_ref(self, unwrap_candidate(ref), t, native_step=native_step)

    def _load_observed_rollout_states(self, row: Any) -> dict[str, Any]:
        """Strictly load saved native ``STEP_SERIES`` / ``STATES.npz`` integration states (ZERO hidden ``mj_step``)."""
        from ._primitives import unwrap_candidate
        from ._state_query import _load_states_npz_cached

        ref = unwrap_candidate(row)
        if not isinstance(ref, RolloutResult) or not ref.batch_ref:
            raise ValueError(
                'Requires a materialized native RolloutResult from ctx.eval_native(...) '
                f'(got {type(row).__name__})'
            )
        # Strict single-segment batch_root containment + registration gate before any cache/disk read.
        resolve_candidate_dir_strict(self._batch_root, ref.batch_ref, ref.cid, require_registered=True)
        ss = _load_step_series_cached(self, ref.batch_ref, ref.cid)
        si = ss.get('state_integration') if isinstance(ss, Mapping) else None
        sc = ss.get('state_ctrl') if isinstance(ss, Mapping) else None
        rt = (
            np.asarray(ss.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
            if isinstance(ss, Mapping)
            else np.zeros((0,), dtype=np.float64)
        )
        if not (isinstance(si, np.ndarray) and si.ndim == 2 and len(si) > 0):
            st_doc = _load_states_npz_cached(self, ref.batch_ref, ref.cid)
            if isinstance(st_doc, Mapping) and isinstance(st_doc.get('state_integration'), np.ndarray):
                si = st_doc['state_integration']
                sc = st_doc.get('state_ctrl')
                if rt.size == 0 and st_doc.get('reference_times_s') is not None:
                    rt = np.asarray(st_doc['reference_times_s'], dtype=np.float64).reshape(-1)
        int_sz = int(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        if not (isinstance(si, np.ndarray) and si.ndim == 2 and len(si) > 0 and si.shape[1] == int_sz):
            raise ValueError(
                f'RolloutResult {ref.cid!r} has no materialized integration states on disk; '
                're-evaluate with top_k_materialize >= 1 (zero hidden simulation allowed)'
            )
        if rt.size != len(si):
            if rt.size > len(si):
                rt = rt[: len(si)]
            else:
                raise ValueError(
                    f'RolloutResult {ref.cid!r} reference_times_s length ({rt.size}) < state_integration ({len(si)})'
                )
        return {
            'reference_times_s': rt,
            'state_integration': si,
            'state_ctrl': sc if (isinstance(sc, np.ndarray) and sc.ndim == 2) else None,
        }

    @_timed_primitive('set_state')
    def set_state(self, ref: Any = 'actual', t: float | None = None, *, native_step: int | None = None, replay: bool = False) -> dict[str, Any]:
        """Set internal ``ctx._data`` to the requested state, run ``mj_forward``, and mirror to ``ctx.data``."""
        d_new = self._resolve_data_for_ref(ref, t, native_step=native_step)
        int_sz = int(mujoco.mj_stateSize(self.model, _CTX_DATA_STATE_SPEC))
        buf = np.empty(int_sz, dtype=np.float64)
        mujoco.mj_getState(self.model, d_new, buf, _CTX_DATA_STATE_SPEC)
        self._set_internal_state_bytes(buf.tobytes())
        snap = self.snapshot_state()
        snap['replay'] = bool(replay)
        return snap

    @_timed_primitive('intent')
    def intent(
        self,
        t0: float | None = None,
        t1: float | None = None,
        *,
        entities: Sequence[str] | None = None,
        num_samples: int | None = None,
        dt_s: float | None = None,
        include_staged_reference: bool = False,
    ) -> dict[str, Any]:
        """Unified ``intent(t)`` / ``intent_span(t0, t1)`` returning ``HandReferenceTrack`` + vectorized ``ref_track``."""
        return query_intent(
            self,
            t0=t0,
            t1=t1,
            entities=entities,
            num_samples=num_samples,
            dt_s=dt_s,
            include_staged_reference=include_staged_reference,
        )

    def _candidate_from_disk(self, cid: str, batch_ref: str, *, tail: str | None = None) -> Candidate:
        loaded = load_candidate_controls(batch_ref, cid, batch_root=self._batch_root)
        return self.from_dense(
            loaded['dense_commands'],
            tail=str(tail or loaded['tail_mode'] or 'pass1_ref'),
            window_s=tuple(loaded['window_s']) or self._window_s,
            provenance=dict(source='load_candidate_controls', cid=cid, batch_ref=loaded['batch_ref']),
        )

    @_timed_primitive('base')
    def base(
        self,
        cid: str | None = None,
        *,
        tail: str | None = None,
        batch_ref: str | None = None,
        execution_id: str | None = None,
        base_source: str | None = None,
    ) -> Candidate:
        """Return baseline ``Candidate`` from cache or persisted batch controls on disk (never recursive)."""
        if cid is not None:
            if batch_ref is not None:
                return self._candidate_from_disk(cid, batch_ref, tail=tail)
            row = self._rollouts_by_cid.get(cid)
            if row is not None:
                if row.dense_commands is not None:
                    return self.from_dense(
                        row.dense_commands,
                        tail=str(tail or 'pass1_ref'),
                        window_s=row.window_s or self._window_s,
                        provenance=dict(source='rollout_cache', cid=row.cid, batch_ref=row.batch_ref),
                    )
                if row.batch_ref:
                    return self._candidate_from_disk(row.cid, row.batch_ref, tail=tail)
            for b_item in reversed(self._batch_history):
                bref_cand = b_item.get('batch_ref')
                if bref_cand:
                    try:
                        return self._candidate_from_disk(cid, str(bref_cand), tail=tail)
                    except (KeyError, FileNotFoundError):
                        continue

        eff_bs = str(base_source or self._base_source)
        eff_tail = str(tail or 'pass1_ref')
        end_anchored = min(self._window_s[1], self._anchored_end_s)

        def _build_fn() -> Mapping[str, Any]:
            return self._build_default_dense(end_s=end_anchored)

        def _tail_fn() -> Mapping[str, Any]:
            return self._build_default_dense(end_s=self._window_s[1])

        dense, cache_hit = get_or_compile_base_prefix_plan(
            scene_identity=self._scene_identity,
            start_state_digest=self._start_state_digest,
            base_source=eff_bs,
            prior_digest=self._prior_digest,
            window_s=self._window_s,
            build_fn=_build_fn,
            nominal_tail_fn=_tail_fn if end_anchored < self._window_s[1] - 1e-9 else None,
        )
        return Candidate(
            base_cid=cid or 'base',
            tail_mode=eff_tail,
            cut_time_s=self._window_s[1],
            window_s=self._window_s,
            start_state_digest=self._start_state_digest,
            dense_commands=dense,
            runtime_hook=self._hook,
            generator_id='dense_direct',
            representation='dense',
            provenance=dict(source=eff_bs, cache_hit=cache_hit, execution_id=execution_id, batch_ref=batch_ref),
            is_fitted=True,
        )

    @_timed_primitive('from_dense')
    def from_dense(
        self,
        wrist_position_world_m: Any,
        wrist_quaternion_wxyz: Any = None,
        actuator_target: Any = None,
        actual_time_s: Any = None,
        reference_time_s: Any = None,
        *,
        control_valid: Any = None,
        provenance: Mapping[str, Any] | None = None,
        clip_to_bounds: bool = False,
        label: str = '',
        tail: str = 'pass1_ref',
        window_s: tuple[float, float] | None = None,
    ) -> Candidate:
        """Create an immutable ``Candidate`` directly from dense arrays (``clip_to_bounds=False`` default)."""
        if isinstance(wrist_position_world_m, Mapping) and wrist_quaternion_wxyz is None:
            d = dict(wrist_position_world_m)
            pos_in = d['wrist_position_world_m']
            quat_in = d['wrist_quaternion_wxyz']
            ctrl_in = d['actuator_target']
            act_t_in = d.get('actual_time_s', d.get('reference_time_s'))
            ref_t_in = d.get('reference_time_s', act_t_in)
            cv_in = control_valid if control_valid is not None else d.get('control_valid')
            hand_order = list(d.get('hand_order') or self._default_hand_names())
        else:
            pos_in = wrist_position_world_m
            quat_in = wrist_quaternion_wxyz
            ctrl_in = actuator_target
            act_t_in = actual_time_s
            ref_t_in = reference_time_s if reference_time_s is not None else actual_time_s
            cv_in = control_valid
            hand_order = list(self._default_hand_names())

        from .native_eval import _has_nonreal_clock_dtype

        for cname_fd, craw_fd in (('actual_time_s', act_t_in), ('reference_time_s', ref_t_in)):
            if craw_fd is not None:
                if _has_nonreal_clock_dtype(craw_fd):
                    raise TypeError(f'{cname_fd} must be real numeric float64, not bool or complex')
                arr_chk = np.asarray(craw_fd, dtype='<f8')
                if arr_chk.ndim != 1:
                    raise ValueError(f'{cname_fd} must be a 1D array, got shape {tuple(arr_chk.shape)}')
        pos = np.asarray(pos_in, dtype=np.float64)
        quat = np.asarray(quat_in, dtype=np.float64)
        ctrl = np.asarray(ctrl_in, dtype=np.float64)
        act_t = np.asarray(act_t_in, dtype='<f8') if act_t_in is not None else np.zeros((0,), dtype='<f8')
        ref_t = np.asarray(ref_t_in, dtype='<f8') if ref_t_in is not None else np.zeros((0,), dtype='<f8')

        if pos.ndim == 2 and pos.shape[1] == 3:
            pos = pos[:, None, :]
        if quat.ndim == 2 and quat.shape[1] == 4:
            quat = quat[:, None, :]

        T = int(pos.shape[0])
        if len(act_t) == T and T >= 1:
            dt_a = float(act_t[-1] - act_t[-2]) if T >= 2 else float(self._static_meta.get('dt_s') or 0.002)
            act_t = np.concatenate([act_t, np.array([act_t[-1] + dt_a], dtype='<f8')])
        if len(ref_t) == T and T >= 1:
            dt_r = float(ref_t[-1] - ref_t[-2]) if T >= 2 else float(self._static_meta.get('dt_s') or 0.002)
            ref_t = np.concatenate([ref_t, np.array([ref_t[-1] + dt_r], dtype='<f8')])

        clip_report = None
        if clip_to_bounds and ctrl.size > 0 and int(self.model.nu) == ctrl.shape[1]:
            limited = np.asarray(self.model.actuator_ctrllimited, dtype=bool)
            cr = np.asarray(self.model.actuator_ctrlrange, dtype=np.float64)
            lo = np.where(limited, cr[:, 0], -np.inf)
            hi = np.where(limited, cr[:, 1], np.inf)
            ctrl_clipped, clip_report = clip_dense_controls(ctrl, lower=lo, upper=hi)
            canon = canonicalize_dense_arrays(pos, quat, ctrl_clipped, act_t, ref_t)
        else:
            canon = canonicalize_dense_arrays(pos, quat, ctrl, act_t, ref_t)

        win = (float(window_s[0]), float(window_s[1])) if window_s is not None else (
            (float(ref_t[0]), float(ref_t[-1])) if ref_t.size >= 2 else self._window_s
        )
        act_names = [str(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f'act_{i}') for i in range(int(self.model.nu))]
        b_obj = getattr(self._scene, 'b', None) if self._scene is not None else None
        if b_obj is not None and hasattr(b_obj, 'jids'):
            joint_names = [str(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or f'j_{j}') for j in b_obj.jids]
        else:
            joint_names = list(act_names)

        dense = dict(
            canon,
            hand_order=hand_order,
            actuator_names=act_names,
            joint_names=joint_names,
        )
        if cv_in is not None:
            cv_arr = np.asarray(cv_in)
            if cv_arr.dtype != np.bool_:
                raise ValueError(f'control_valid must have bool dtype (|b1), got {cv_arr.dtype}')
            n_hands_dense = int(pos.shape[1]) if pos.ndim == 3 else 1
            if cv_arr.ndim not in (1, 2) or cv_arr.shape[0] != T or (cv_arr.ndim == 2 and cv_arr.shape[1] != n_hands_dense):
                raise ValueError(
                    f'control_valid shape {cv_arr.shape} invalid (expected ({T},) or ({T}, {n_hands_dense}))'
                )
            if not bool(cv_arr.all()):
                raise ValueError('control_valid contains False entries (invalid_control)')
            cv_1d = cv_arr.all(axis=1) if cv_arr.ndim == 2 else cv_arr
            dense['control_valid'] = np.ascontiguousarray(cv_1d, dtype='|b1')
        prov = dict(provenance or {})
        prov.setdefault('source', 'from_dense')
        prov.setdefault('clip_to_bounds', bool(clip_to_bounds))
        if clip_report is not None:
            prov['clip_report'] = clip_report
        if label:
            prov['label'] = str(label)
        return Candidate(
            base_cid=label or str(prov.get('cid') or 'from_dense'),
            tail_mode=str(tail),
            cut_time_s=win[1],
            window_s=win,
            start_state_digest=self._start_state_digest,
            dense_commands=dense,
            runtime_hook=self._hook,
            generator_id='dense_direct',
            representation='dense',
            provenance=prov,
            is_fitted=True,
        )

    def _record_rollout(self, row: RolloutResult) -> None:
        self._rollouts_by_cid[row.cid] = row
        self._rollouts_by_cid.move_to_end(row.cid)
        while len(self._rollouts_by_cid) > _MAX_ROLLOUT_CACHE:
            self._rollouts_by_cid.popitem(last=False)

    @_timed_primitive('eval_native', _eval_batch_timing_meta)
    def eval_native(
        self,
        X: Candidate | Sequence[Candidate] | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        window_s: tuple[float, float] | None = None,
        stop_on_failure: bool = True,
        *,
        ids: Sequence[str] | None = None,
        label: str | None = None,
        top_k_materialize: int = 8,
        max_workers: int | None = None,
        worker_eval_fn: Callable[..., dict[str, Any]] | None = None,
        on_worker_trace_compress: Callable[..., Any] | None = None,
        on_worker_trace_compress_spec: tuple[str, str, Mapping[str, Any] | None] | None = None,
        on_worker_trace_results: Callable[[Sequence[Any], Mapping[str, Any]], Any] | None = None,
        source_video_family_id: str | None = None,
    ) -> BatchResult:
        """Evaluate 1..N Candidates in native MuJoCo via ``eval_native_batch``."""
        head_step = int((self._head_preview.get('start_ref') or {}).get('native_step') or 0)
        eff_win = (float(window_s[0]), float(window_s[1])) if window_s is not None else self._window_s
        if eff_win[1] < eff_win[0]:
            raise ValueError(f'eval_native window_s end ({eff_win[1]}) < start ({eff_win[0]})')
        # Reject non-candidate string/byte sequences before touching any pool
        if isinstance(X, (str, bytes, bytearray)):
            raise TypeError(f'eval_native expects Candidate(s) or Mapping(s), got {type(X).__name__}')
        from ._primitives import unwrap_candidate
        X_unwrapped = unwrap_candidate(X)
        X_eff = (
            X_unwrapped
            if isinstance(X_unwrapped, (Candidate, Mapping))
            else [unwrap_candidate(item) for item in X_unwrapped]
        )
        raw_count = 1 if isinstance(X_eff, (Candidate, Mapping)) else len(X_eff)
        distinct_objs = 1 if isinstance(X_eff, (Candidate, Mapping)) else len({id(item) for item in X_eff})
        has_inproc_compressor = (
            (on_worker_trace_compress is not None or self._on_worker_trace_compress is not None)
            and on_worker_trace_compress_spec is None
        )
        shared_exec = None
        if max_workers is None:
            if raw_count >= 2 and distinct_objs >= 2 and not has_inproc_compressor and callable(self._native_pool_getter):
                try:
                    cand_exec = self._native_pool_getter()
                    if cand_exec is not None and not getattr(cand_exec, '_broken', False) and not getattr(cand_exec, '_shutdown', False):
                        shared_exec = cand_exec
                except (ImportError, PermissionError):
                    raise
                except Exception:
                    shared_exec = None
            if shared_exec is not None:
                raw_cap = getattr(shared_exec, '_max_workers', None)
                pool_cap = raw_cap if (isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap > 0) else 1
                eff_max_workers = min(pool_cap, distinct_objs)
                if eff_max_workers <= 1:
                    shared_exec = None
            else:
                eff_max_workers = 1
        else:
            if isinstance(max_workers, bool) or not isinstance(max_workers, int):
                raise TypeError(f'max_workers must be a positive int or None, got {type(max_workers).__name__}')
            if max_workers <= 0:
                raise ValueError(f'max_workers must be >= 1, got {max_workers}')
            eff_max_workers = max_workers
            if eff_max_workers > 1 and raw_count >= 2 and distinct_objs >= 2 and callable(self._native_pool_getter):
                try:
                    cand_exec = self._native_pool_getter()
                    if cand_exec is not None and not getattr(cand_exec, '_broken', False) and not getattr(cand_exec, '_shutdown', False):
                        shared_exec = cand_exec
                except (ImportError, PermissionError):
                    raise
                except Exception:
                    shared_exec = None
        br = eval_native_batch(
            X_eff,
            batch_root=self._batch_root,
            window_s=eff_win,
            slice_to_window=(window_s is not None),
            stop_on_failure=bool(stop_on_failure),
            scene=self._scene,
            scene_factory=self._scene_factory,
            worker_eval_fn=worker_eval_fn or self._worker_eval_fn,
            ref_tracks=self._ref_tracks,
            phase_contract=self._phase_contract,
            lookup=self._lookup,
            model_meta=self._static_meta,
            start_step=head_step,
            start_state=self._initial_state,
            max_workers=eff_max_workers,
            executor=shared_exec,
            ids=ids,
            label=label,
            top_k_materialize=top_k_materialize,
            model_digest=model_physics_fingerprint(self.model),
            source_video_family_id=source_video_family_id,
            on_worker_trace_compress=on_worker_trace_compress or self._on_worker_trace_compress,
            on_worker_trace_compress_spec=on_worker_trace_compress_spec,
            on_worker_trace_results=on_worker_trace_results,
            as_candidate_hook=lambda r, tail=None: (
                self.from_dense(
                    r.dense_commands,
                    tail=tail or 'pass1_ref',
                    window_s=r.window_s or self._window_s,
                    provenance=dict(source='rollout_as_candidate', cid=r.cid, batch_ref=r.batch_ref, compiled_digest=r.compiled_digest),
                )
                if r.dense_commands is not None
                else self._candidate_from_disk(r.cid, r.batch_ref, tail=tail)
            ),
        )
        cand_entries: list[dict[str, Any]] = []
        for row in br.rows:
            self._record_rollout(row)
            st = row.slice_telemetry or {}
            cand_entries.append(dict(
                cid=row.cid,
                batch_ref=row.batch_ref,
                compiled_digest=row.compiled_digest,
                qualified=row.qualified,
                horizon_complete=row.horizon_complete,
                native_steps=row.native_steps,
                max_valid_time_s=row.max_valid_time_s,
                wrist_pos_drift_mm=row.wrist_pos_drift_mm,
                wrist_rot_drift_deg=row.wrist_rot_drift_deg,
                joint_drift_deg=row.joint_drift_deg,
                max_self_pen_mm=st.get('max_self_pen_mm', (row.metrics or {}).get('max_self_pen_mm', 0.0)),
                max_obj_table_pen_mm=st.get('max_obj_table_pen_mm', (row.metrics or {}).get('max_obj_table_pen_mm', 0.0)),
                wrist_max_force_n=st.get('wrist_max_force_n', (row.metrics or {}).get('wrist_max_force_n', UNMEASURED)),
                palm_table_max_force_n=st.get('palm_table_max_force_n', (row.metrics or {}).get('palm_table_max_force_n', 0.0)),
                smoothness=unfreeze_for_json(row.smoothness) if row.smoothness else {},
                contact_telemetry=unfreeze_for_json(row.contact_telemetry) if row.contact_telemetry else {},
                first_failure=unfreeze_for_json(row.first_failure),
                checkpoints=[unfreeze_for_json(c) for c in (row.checkpoints or ())],
                best_checkpoint_id=row.best_checkpoint_id,
                metrics=unfreeze_for_json(row.metrics),
                diagnostics=unfreeze_for_json((row.metrics or {}).get('diagnostics')),
            ))
        bseq = self._batch_seq
        self._batch_seq += 1
        self._batch_history.append(dict(
            _batch_seq=bseq,
            eval_summary=format_eval_summary(br),
            batch_ref=br.batch_ref,
            label=label,
            n_unique=br.n_unique,
            n_requested=br.n_requested,
            window_s=list(eff_win),
            candidates=cand_entries,
        ))
        return br

    @_timed_primitive('load_batch', lambda br: {'batch_ref': getattr(br, 'batch_ref', None), 'n_unique': getattr(br, 'n_unique', None)})
    def load_batch(self, batch_ref: str | Path, *, load_features: bool = False) -> BatchResult:
        """Load persisted batch (``load_features=False`` scalar-summary fast path + GC pre-validation)."""
        br = _load_batch_impl(
            batch_ref,
            load_features=load_features,
            batch_root=self._batch_root,
            as_candidate_hook=lambda r, tail=None: (
                self.from_dense(
                    r.dense_commands,
                    tail=tail or 'pass1_ref',
                    window_s=r.window_s or self._window_s,
                    provenance=dict(source='load_batch', cid=r.cid, batch_ref=r.batch_ref, compiled_digest=r.compiled_digest),
                )
                if r.dense_commands is not None
                else self._candidate_from_disk(r.cid, r.batch_ref, tail=tail)
            ),
        )
        for row in br.rows:
            self._record_rollout(row)
        return br

    def _ensure_renderer(self) -> PersistentRenderer:
        if self._renderer is None:
            self._renderer = PersistentRenderer()
        return self._renderer

    @_timed_primitive('show', _show_receipt_timing_meta)
    def show(
        self,
        ref: Any = None,
        times_s: str | float | Sequence[float | str] | None = None,
        views: Sequence[str] = ('rgb', 'camera', 'top'),
        *,
        compare: Sequence[Any] | None = None,
        scale: str = 'manipulation',
        focus: str = 'auto',
        collision: bool = False,
        width: int = 384,
        height: int = 216,
        label: str | None = None,
        pinned: bool = False,
        fail_offsets_s: Sequence[float] | None = None,
        contact_plan: str | Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> ShowReceipt:
        """Render composite comparison sheet with ``is_three_way_complete`` & ``contact_plan`` reprojection."""
        from ._primitives import unwrap_candidate
        ref = unwrap_candidate(ref)
        if times_s is None:
            t_list = [self._window_s[0], self._window_s[1]]
        elif isinstance(times_s, (int, float, np.number)):
            t_list = [float(times_s)]
        elif isinstance(times_s, str):
            finfo = resolve_failure_info(ref)
            ft = finfo['time_s'] if finfo['has_failure'] and finfo['time_s'] is not None else self._window_s[0]
            offs = list(fail_offsets_s) if fail_offsets_s is not None else [-0.05, 0.0, 0.05]
            t_list = [max(self._window_s[0], min(self._window_s[1], float(ft) + float(o))) for o in offs]
        else:
            t_list = [float(x) for x in times_s]

        cols = tuple(str(c) for c in (compare if compare is not None else views))
        resolved_contact_plan = contact_plan
        resolved_goal_id: str | None = None
        if isinstance(contact_plan, str):
            cp_ref = contact_plan.strip()
            if not cp_ref:
                raise ValueError("contact_plan string reference must not be empty; pass 'goal:<goal_id>', a registered goal_id, or a plan dict/list")
            want_gid = cp_ref[len('goal:'):].strip() if cp_ref.startswith('goal:') else cp_ref
            if not want_gid:
                raise ValueError(f"Invalid contact_plan={contact_plan!r}: missing goal_id after 'goal:'")
            g_doc = self._goal_accessor.get(want_gid) if self._goal_accessor is not None else None
            if not isinstance(g_doc, Mapping):
                raise ValueError(
                    f"contact_plan={contact_plan!r} refers to unknown goal_id={want_gid!r}; "
                    "register the goal via ctx.goal.set_operational_goals(...) first"
                )
            reg_cp = g_doc.get('contact_plan')
            if reg_cp is None:
                raise ValueError(
                    f"contact_plan={contact_plan!r}: goal {want_gid!r} has no registered contact_plan; "
                    f"call ctx.goal.update_contact_plan(plan, goal_id={want_gid!r}) first"
                )
            unfrozen_cp = unfreeze_for_json(reg_cp)
            norm_cp = normalize_contact_plan(unfrozen_cp)
            if not norm_cp.get('items'):
                raise ValueError(
                    f"contact_plan={contact_plan!r}: goal {want_gid!r} has no registered contact_plan; "
                    f"call ctx.goal.update_contact_plan(plan, goal_id={want_gid!r}) first"
                )
            resolved_contact_plan = unfrozen_cp
            resolved_goal_id = want_gid
        elif resolved_contact_plan is not None:
            # Fail fast BEFORE rendering/evaluation with exact field name on invalid/empty contact_plan!
            norm_cp = normalize_contact_plan(unfreeze_for_json(resolved_contact_plan))
            if not norm_cp.get('items'):
                raise ValueError("contact_plan must contain at least one contact target item")

        rows: list[dict[str, Any]] = []
        target_cid = getattr(ref, 'cid', None) if isinstance(ref, RolloutResult) else (getattr(ref, 'base_cid', None) if isinstance(ref, Candidate) else None)
        target_cdig = getattr(ref, 'compiled_digest', None) if isinstance(ref, RolloutResult) else None

        for t_s in t_list:
            row_doc: dict[str, Any] = {'time_s': t_s}
            if callable(self._rgb_resolver):
                row_doc['rgb_frame'] = self._rgb_resolver(t_s)
            if callable(self._staged_snapshot_resolver):
                row_doc['staged'] = self._staged_snapshot_resolver(t_s)
            if ref is not None:
                snap_sim = self.snapshot_state(ref, t_s)
                snap_sim['compiled_digest'] = target_cdig
                snap_sim['candidate_id'] = target_cid
                cf_sim = self.contact_frame(ref=ref, t=t_s, include_near=True)
                snap_sim['contacts'] = cf_sim.get('contacts', [])
                snap_sim['near_pairs'] = cf_sim.get('near_pairs', [])
                row_doc['sim'] = snap_sim
            rows.append(row_doc)

        seq = self._receipt_seq
        self._receipt_seq += 1
        out_path = self._render_dir / f'show_{seq:04d}.png'
        res = self._ensure_renderer().render_compare_sheet(
            model=self.model,
            rows=rows,
            compare=cols,
            scale=scale,
            focus=focus,
            collision=collision,
            width=width,
            height=height,
            out_path=out_path,
            label=label,
            contact_plan=resolved_contact_plan,
            actual_compiled_digest=target_cdig,
            actual_candidate_id=target_cid,
            lookup=self._lookup,
            rgb_resolver=self._rgb_resolver,
            camera_track=self._camera_track,
            binding=getattr(self._scene, 'b', None),
        )
        cd_summary = res.get('contact_diff_summary')
        if isinstance(cd_summary, Mapping):
            cd_summary = dict(cd_summary)
            target_bref = getattr(ref, 'batch_ref', None) if isinstance(ref, RolloutResult) else None
            target_nsteps = getattr(ref, 'native_steps', None) if isinstance(ref, RolloutResult) else None
            if target_bref is None and target_cid and target_cid in self._rollouts_by_cid:
                target_bref = getattr(self._rollouts_by_cid[target_cid], 'batch_ref', None)
                target_nsteps = getattr(self._rollouts_by_cid[target_cid], 'native_steps', None)
            sim_measured = bool(cd_summary.get('sim_measured'))
            sim_bound = bool(cd_summary.get('sim_bound_candidate'))
            n_miss = cd_summary.get('n_missing_planned')
            n_extra = cd_summary.get('n_unplanned_active')
            n_est = cd_summary.get('n_established')
            n_gap = cd_summary.get('n_near_gap')
            has_pos = (
                (isinstance(n_est, int) and not isinstance(n_est, bool) and n_est > 0)
                or (isinstance(n_gap, int) and not isinstance(n_gap, bool) and n_gap > 0)
            )
            miss_zero = isinstance(n_miss, int) and not isinstance(n_miss, bool) and n_miss == 0
            extra_zero = isinstance(n_extra, int) and not isinstance(n_extra, bool) and n_extra == 0
            raw_missing = list(res.get('missing_times_s') or ())
            missing_times = [
                round(float(x['time_s']), 6)
                if isinstance(x, Mapping) and x.get('time_s') is not None
                else (round(float(x), 6) if isinstance(x, (int, float)) and not isinstance(x, bool) else x)
                for x in raw_missing
            ]
            sim_passed = bool(
                sim_measured
                and sim_bound
                and not missing_times
                and miss_zero
                and extra_zero
                and has_pos
            )
            if resolved_goal_id is not None:
                cd_summary['goal_id'] = resolved_goal_id
                cd_summary['resolved_from_goal_id'] = resolved_goal_id
            cd_summary['sim_passed'] = sim_passed
            if missing_times and (sim_measured or isinstance(ref, RolloutResult)):
                cd_summary['remediation_hint'] = (
                    f"incomplete show: missing requested times_s={missing_times} "
                    "(re-sample within candidate window [t0, t1] so all times are present)"
                )
            elif sim_measured and sim_bound:
                if sim_passed:
                    cd_summary['remediation_hint'] = (
                        f"sim contact_plan aligned (established={n_est}, near_gap={n_gap}, missing=0, extra=0; "
                        f"bound to {target_cid or 'candidate'})"
                    )
                else:
                    cd_summary['remediation_hint'] = (
                        f"sim contact_plan mismatch (established={n_est}, missing={n_miss}, extra={n_extra}); "
                        "inspect contact_diff_summary['per_time'] or adjust contact before commit"
                    )
            elif sim_measured:
                cd_summary['remediation_hint'] = (
                    "unbound sim preview (not recorded as candidate contact evidence); "
                    "pass an evaluated RolloutResult row from ctx.eval_native(...)"
                )
            else:
                cd_summary['remediation_hint'] = (
                    "staged-only diagnostic (not candidate sim evidence); "
                    "pass ref=row with compare=('rgb','staged','sim') to verify candidate contacts"
                )
            contacts_ok_on_measured = bool(sim_measured and sim_bound and miss_zero and extra_zero and has_pos)
            if not (missing_times and contacts_ok_on_measured):
                # Incomplete show where measured contacts passed grants ZERO positive credit (sim_passed=False)
                # and does not emit a false native_sim failure that would permanently poison a valid candidate;
                # genuine contact failures on measured frames are still recorded truthfully.
                cd_rec = dict(
                    cd_summary,
                    source='show',
                    artifact_id=f'show_{seq:04d}',
                    source_trust='native_sim' if (sim_measured and sim_bound) else ('kinematic_forecast' if sim_measured else 'unmeasured_geometric_only'),
                    sampled_times_s=list(cd_summary.get('sim_sampled_times_s') or ()),
                    diff_passed=sim_passed if (sim_measured and sim_bound) else False,
                )
                # Bind candidate-level contact diff via (compiled_digest, contact_plan_digest, sampled_times_s)
                # rather than direct goal_id so discarded exploratory candidates never permanently poison a goal
                # after the Solver switches candidate or updates the goal's contact_plan.
                cd_rec.pop('goal_id', None)
                if target_bref:
                    cd_rec['batch_ref'] = str(target_bref)
                if isinstance(target_nsteps, int) and target_nsteps > 0:
                    cd_rec['native_step_range'] = [0, int(target_nsteps)]
                self._record_contact_diff(cd_rec)

        receipt = ShowReceipt(
            path=res['path'],
            artifact_id=f'show_{seq:04d}',
            wire_b64=res['wire_b64'],
            wire_mime_type=res['wire_mime_type'],
            wire_bytes=res['wire_bytes'],
            wire_chunks=res.get('wire_chunks'),
            times_s=res['times_s'],
            views=res['views'],
            focus=res['focus'],
            collision=res['collision'],
            role='compare_sheet',
            pinned=bool(pinned),
            render_ms=res['render_ms'],
            png_bytes=res['png_bytes'],
            clearances_by_time=res['clearances_by_time'],
            clearances_text=res['clearances_text'],
            penetration_markers_drawn=res['penetration_markers_drawn'],
            camera_fallback=res['camera_fallback'],
            camera_statuses=res.get('camera_statuses') or (),
            closeup_provenance=res.get('closeup_provenance') or (),
            panel_headers=res['panel_headers'],
            missing_times_s=res['missing_times_s'],
            scale=res['scale'],
            compare=res['compare'],
            columns=res['columns'],
            sampled_times_s=res['sampled_times_s'],
            is_three_way_complete=res['is_three_way_complete'],
            candidate_id=res['candidate_id'],
            compiled_digest=res['compiled_digest'],
            contact_plan_digest=res['contact_plan_digest'],
            contact_overlay_counts=res['contact_overlay_counts'],
            contact_diff_summary=cd_summary,
            receipt_seq=seq,
        )
        self._append_receipt(receipt)
        return receipt

    @_timed_primitive('watch', _show_receipt_timing_meta)
    def watch(
        self,
        t0: float,
        t1: float,
        *,
        ref: Any = None,
        fps: float = 2.0,
        max_frames: int = 6,
        max_frames_limit: int = 12,
        mode: str = 'rgb_and_staged',
        width: int = 480,
        height: int = 270,
        focus: str = 'auto',
        collision: bool = False,
        label: str | None = None,
        pinned: bool = False,
    ) -> ShowReceipt:
        """Render temporal filmstrip over ``[t0, t1]`` (``mode='rgb_and_staged'`` default)."""
        from ._primitives import unwrap_candidate
        ref = unwrap_candidate(ref)
        seq = self._receipt_seq
        self._receipt_seq += 1
        out_path = self._render_dir / f'watch_{seq:04d}.png'
        cand_res = (lambda t_s: self.snapshot_state(ref, t_s)) if ref is not None else None
        res = self._ensure_renderer().render_watch_strip(
            model=self.model,
            t0=t0,
            t1=t1,
            out_path=out_path,
            fps=fps,
            max_frames=max_frames,
            max_frames_limit=max_frames_limit,
            mode=mode,
            width=width,
            height=height,
            staged_snapshot_resolver=self._staged_snapshot_resolver,
            candidate_snapshot_resolver=cand_res,
            rgb_resolver=self._rgb_resolver,
            focus=focus,
            collision=collision,
            label=label,
            camera_track=self._camera_track,
        )
        receipt = ShowReceipt(
            path=res['path'],
            artifact_id=f'watch_{seq:04d}',
            wire_b64=res['wire_b64'],
            wire_mime_type=res['wire_mime_type'],
            wire_bytes=res['wire_bytes'],
            wire_chunks=res.get('wire_chunks'),
            times_s=res['times_s'],
            views=res['views'],
            focus=res['focus'],
            collision=res['collision'],
            role='watch_strip',
            pinned=bool(pinned),
            render_ms=res['render_ms'],
            png_bytes=res['png_bytes'],
            clearances_by_time=res['clearances_by_time'],
            clearances_text=res['clearances_text'],
            penetration_markers_drawn=res['penetration_markers_drawn'],
            camera_fallback=res['camera_fallback'],
            camera_statuses=res.get('camera_statuses') or (),
            closeup_provenance=res.get('closeup_provenance') or (),
            panel_headers=res['panel_headers'],
            missing_times_s=res['missing_times_s'],
            mode=res['mode'],
            sampled_times_s=res['sampled_times_s'],
            receipt_seq=seq,
        )
        self._append_receipt(receipt)
        return receipt

    @_timed_primitive('contact_frame')
    def contact_frame(
        self,
        entity_a: str | None = None,
        entity_b: str | None = None,
        *,
        ref: Any = None,
        t: float | None = None,
        frame: str = 'world',
        include_near: bool = False,
        dist_cutoff_m: float = 0.05,
        step_idx: int | None = None,
        native_step: int | None = None,
    ) -> dict[str, Any]:
        """Extract active MuJoCo contacts with body-local ``mj_contactForce`` wrenches & frame transforms."""
        return query_contact_frame(
            self,
            entity_a,
            entity_b,
            ref=ref,
            t=t,
            frame=frame,
            include_near=include_near,
            dist_cutoff_m=dist_cutoff_m,
            step_idx=step_idx,
            native_step=native_step,
        )

    @_timed_primitive('history')
    def history(
        self,
        times_s: Sequence[float] | None = None,
        *,
        branch: str = 'committed',
        clock: str = 'reference',
        include_contacts: bool = False,
        entities: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query committed segment history or batch traces with timestamp interpolation & contact filter."""
        return query_history(
            self,
            times_s=times_s,
            branch=branch,
            clock=clock,
            include_contacts=include_contacts,
            entities=entities,
        )

    @_timed_primitive('diagnose')
    def diagnose(
        self,
        row_or_batch: Any,
        t: float | tuple[float, float] | None = None,
        *,
        detail: bool = True,
    ) -> dict[str, Any]:
        """Inspect compact ``trajectory.eval_diagnostics.v1`` summary at batch, rollout, or timestamp granularity."""
        parsed_window: tuple[float, float] | None = None
        parsed_time: float | None = None
        if t is not None:
            if isinstance(t, (tuple, list)):
                if len(t) != 2:
                    raise ValueError(f"Invalid diagnostic time window {t!r}: expected 2-element (w0, w1)")
                if isinstance(t[0], (bool, np.bool_)) or isinstance(t[1], (bool, np.bool_)):
                    raise ValueError(f"Invalid diagnostic time window ({t[0]!r}, {t[1]!r}): booleans are not valid timestamps")
                try:
                    w0_v, w1_v = float(t[0]), float(t[1])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid diagnostic time window ({t[0]!r}, {t[1]!r}): expected finite w0 <= w1") from exc
                if not (math.isfinite(w0_v) and math.isfinite(w1_v)) or w0_v > w1_v:
                    raise ValueError(f"Invalid diagnostic time window ({t[0]!r}, {t[1]!r}): expected finite w0 <= w1")
                parsed_window = (w0_v, w1_v)
            else:
                if isinstance(t, (bool, np.bool_)):
                    raise ValueError(f"Invalid diagnostic timestamp {t!r}: booleans are not valid timestamps")
                try:
                    qt_v = float(t)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid diagnostic timestamp {t!r}: expected finite float or (w0, w1)") from exc
                if not math.isfinite(qt_v):
                    raise ValueError(f"Invalid diagnostic timestamp {t!r}: expected finite float")
                parsed_time = qt_v

        if isinstance(row_or_batch, BatchResult):
            best = row_or_batch.best
            best_diag = self.diagnose(best, t=t, detail=detail) if best is not None else None
            by_cid_map: dict[str, Any] = {}
            compact_rows: list[dict[str, Any]] = []
            for r in row_or_batch.rows:
                is_best = best is not None and (r is best or r.cid == best.cid)
                if t is None:
                    r_diag = (r.metrics or {}).get('diagnostics') or (r.known or {}).get('diagnostics')
                    r_diag_map = r_diag if isinstance(r_diag, Mapping) else (best_diag if is_best else None)
                    if detail:
                        by_cid_map[r.cid] = (
                            dict(r_diag_map) if isinstance(r_diag_map, Mapping)
                            else self.diagnose(r, t=None, detail=False)
                        )
                else:
                    if is_best and isinstance(best_diag, Mapping):
                        r_diag_map = (
                            {k: ([] if k == 'contacts' else v) for k, v in best_diag.items()}
                            if (parsed_time is not None and detail)
                            else best_diag
                        )
                    else:
                        r_diag_map = self.diagnose(r, t=t, detail=False)
                    if detail:
                        by_cid_map[r.cid] = r_diag_map
                q_scope = 'window' if parsed_window is not None else ('point' if parsed_time is not None else 'full_rollout')
                compact_rows.append(self._compact_batch_row_summary(r, r_diag_map, query_scope=q_scope))
            out: dict[str, Any] = dict(
                schema='trajectory.eval_diagnostics.v1',
                batch_ref=row_or_batch.batch_ref,
                n_unique=row_or_batch.n_unique,
                qualified_count=len(row_or_batch.qualified),
                best_cid=best.cid if best is not None else None,
                metrics_scope='window' if parsed_window is not None else ('point' if parsed_time is not None else 'full_rollout'),
                rows=compact_rows,
                diagnostics=best_diag,
            )
            if parsed_window is not None:
                out['window_s'] = [float(parsed_window[0]), float(parsed_window[1])]
            elif parsed_time is not None:
                out['time_s'] = float(parsed_time)
            if detail:
                out['by_cid'] = by_cid_map
            return unfreeze_for_json(out)

        if isinstance(row_or_batch, RolloutResult):
            ss = _load_step_series_cached(self, row_or_batch.batch_ref, row_or_batch.cid) if row_or_batch.batch_ref else None
            if t is None:
                base_diag = (row_or_batch.metrics or {}).get('diagnostics') or (row_or_batch.known or {}).get('diagnostics')
                if isinstance(base_diag, Mapping):
                    doc = unfreeze_for_json(dict(base_diag))
                else:
                    doc = build_eval_diagnostics(
                        first_failure=row_or_batch.first_failure,
                        step_series=ss,
                        telemetry=row_or_batch.slice_telemetry or {'contact_telemetry': row_or_batch.contact_telemetry},
                        model=self.model,
                        model_meta=self._static_meta,
                        ref_tracks=self._ref_tracks,
                        arm_reachability_fn=self._kin.arm_reachability,
                    )
                if detail:
                    doc['cid'] = row_or_batch.cid
                    doc['qualified'] = bool(row_or_batch.qualified)
                    doc['max_valid_time_s'] = float(row_or_batch.max_valid_time_s)
                    doc['drift_by_hand'] = unfreeze_for_json(row_or_batch.drift_by_hand)
                return doc

            if parsed_window is not None:
                w0, w1 = parsed_window
                global_ff = (
                    unfreeze_for_json(dict(row_or_batch.first_failure))
                    if isinstance(row_or_batch.first_failure, Mapping)
                    else {'status': 'none'}
                )
                g_status = str(global_ff.get('status') or 'none').strip().lower()
                if g_status in ('', 'none'):
                    window_ff: dict[str, Any] = {'status': 'none', 'in_window': False}
                else:
                    ref_t_raw = global_ff.get('reference_time_s')
                    ff_t_raw = ref_t_raw if ref_t_raw is not None else global_ff.get('time_s')
                    if (
                        not isinstance(ff_t_raw, (bool, np.bool_))
                        and isinstance(ff_t_raw, (int, float, np.number))
                        and math.isfinite(float(ff_t_raw))
                    ):
                        ff_t = float(ff_t_raw)
                        if (w0 - 1e-9) <= ff_t <= (w1 + 1e-9):
                            window_ff = {**global_ff, 'in_window': True}
                        else:
                            window_ff = {'status': 'none', 'in_window': False}
                    else:
                        window_ff = {
                            'status': UNMEASURED,
                            'in_window': None,
                            'reason': 'failure_missing_reference_time',
                        }

                if isinstance(ss, Mapping):
                    window_ss, window_tel = slice_step_series_window_and_compute_telemetry(
                        ss, w0, w1, ref_tracks=self._ref_tracks
                    )
                    win_steps = int(window_ss.get('n_steps', 0) or 0)
                    win_status = 'measured' if win_steps > 0 else 'empty_window'
                else:
                    window_ss, window_tel = None, None
                    win_steps = 0
                    win_status = 'missing_step_series'

                if win_steps > 0:
                    chain_doc = self._kin.all_chain_fidelity(row_or_batch, w0, w1)
                else:
                    chain_doc = dict(
                        chains=[],
                        worst_idle_chain=None,
                        worst_active_chain=None,
                        contact_partition_status=UNMEASURED,
                        status=UNMEASURED,
                    )
                doc = build_eval_diagnostics(
                    first_failure=window_ff,
                    step_series=window_ss if win_steps > 0 else None,
                    telemetry=window_tel if win_steps > 0 else None,
                    model=self.model if win_steps > 0 else None,
                    model_meta=self._static_meta,
                    ref_tracks=self._ref_tracks,
                    arm_reachability_fn=(self._kin.arm_reachability if (win_steps > 0 and self._kin.is_arm_enforced) else None),
                    precomputed_chain_drift=chain_doc,
                )
                # Populate true local-window scalar/smoothness metrics from window_tel & chain_doc
                win_metrics: dict[str, Any] = dict(
                    wrist_pos_drift_mm=UNMEASURED,
                    wrist_rot_drift_deg=UNMEASURED,
                    joint_drift_deg=UNMEASURED,
                    wrist_max_force_n=UNMEASURED,
                    smoothness=None,
                )
                if isinstance(window_tel, Mapping) and win_steps > 0:
                    wd_map = window_tel.get('wrist_drift_vs_pass1')
                    if isinstance(wd_map, Mapping):
                        wp_vals = [
                            float(hm['wrist_pos_drift_mm'])
                            for hm in wd_map.values()
                            if isinstance(hm, Mapping)
                            and isinstance(hm.get('wrist_pos_drift_mm'), (int, float))
                            and not isinstance(hm.get('wrist_pos_drift_mm'), bool)
                            and math.isfinite(float(hm['wrist_pos_drift_mm']))
                        ]
                        wr_vals = [
                            float(hm['wrist_rot_drift_deg'])
                            for hm in wd_map.values()
                            if isinstance(hm, Mapping)
                            and isinstance(hm.get('wrist_rot_drift_deg'), (int, float))
                            and not isinstance(hm.get('wrist_rot_drift_deg'), bool)
                            and math.isfinite(float(hm['wrist_rot_drift_deg']))
                        ]
                        jd_vals = [
                            float(hm['joint_drift_deg'])
                            for hm in wd_map.values()
                            if isinstance(hm, Mapping)
                            and isinstance(hm.get('joint_drift_deg'), (int, float))
                            and not isinstance(hm.get('joint_drift_deg'), bool)
                            and math.isfinite(float(hm['joint_drift_deg']))
                        ]
                        if wp_vals:
                            win_metrics['wrist_pos_drift_mm'] = round(max(wp_vals), 3)
                        if wr_vals:
                            win_metrics['wrist_rot_drift_deg'] = round(max(wr_vals), 3)
                        if jd_vals:
                            win_metrics['joint_drift_deg'] = round(max(jd_vals), 3)
                    wf_raw = window_tel.get('wrist_max_force_n')
                    if (
                        not isinstance(wf_raw, (bool, np.bool_))
                        and isinstance(wf_raw, (int, float, np.number))
                        and math.isfinite(float(wf_raw))
                    ):
                        win_metrics['wrist_max_force_n'] = round(float(wf_raw), 4)
                    if isinstance(window_tel.get('smoothness'), Mapping):
                        win_metrics['smoothness'] = window_tel['smoothness']
                if win_metrics['joint_drift_deg'] == UNMEASURED and isinstance(chain_doc, Mapping):
                    ch_drifts = [
                        float(ch['max_joint_drift_deg'])
                        for ch in (chain_doc.get('chains') or ())
                        if isinstance(ch, Mapping)
                        and isinstance(ch.get('max_joint_drift_deg'), (int, float))
                        and not isinstance(ch.get('max_joint_drift_deg'), bool)
                        and math.isfinite(float(ch['max_joint_drift_deg']))
                    ]
                    if ch_drifts:
                        win_metrics['joint_drift_deg'] = round(max(ch_drifts), 3)
                doc['window_metrics'] = win_metrics
                doc['global_first_failure'] = global_ff
                doc['window_s'] = [w0, w1]
                doc['window_step_count'] = win_steps
                doc['window_status'] = win_status
                return unfreeze_for_json(doc)

            qt = float(parsed_time)
            cf = self.contact_frame(ref=row_or_batch, t=qt)
            chain_pt = self._kin.all_chain_fidelity(row_or_batch, qt, qt)
            d_q = self._resolve_data_for_ref(row_or_batch, qt)
            b_hands = ((self._static_meta.get('hands') or ()) if isinstance(self._static_meta, Mapping) else ())
            arm_enforced = bool(self._kin.is_arm_enforced)
            arm_by_side: dict[str, Any] = {}
            arm_viol_total = 0
            arm_status = UNMEASURED
            for hm in b_hands:
                hs = str(hm.get('side') or '')
                rbid = int(hm.get('body_id', -1))
                if not hs or rbid < 0:
                    continue
                ar = (
                    self._kin.arm_reachability(
                        hs,
                        np.asarray(d_q.xpos[rbid], dtype=np.float64),
                        kinematics_math.mat3_to_quat_wxyz(np.asarray(d_q.xmat[rbid], dtype=np.float64).reshape(3, 3)),
                    )
                    if arm_enforced
                    else {'status': UNMEASURED}
                )
                if ar.get('status') == 'measured':
                    arm_status = 'measured'
                    v_cnt = 0 if ar.get('reachable') else 1
                    arm_viol_total += v_cnt
                    mc_val = ar.get('min_clearance_m', UNMEASURED)
                    arm_by_side[hs] = dict(
                        violation_frames=v_cnt,
                        new_violation_frames=v_cnt,
                        baseline_t0_reachable=bool(ar.get('reachable')),
                        baseline_t0_clearance_m=mc_val,
                        max_pos_err_m=ar.get('pos_err_m', UNMEASURED),
                        min_clearance_m=mc_val,
                        needs_reconfigure_frames=1 if ar.get('needs_reconfigure') else 0,
                    )
                else:
                    arm_by_side[hs] = dict(
                        violation_frames=0,
                        new_violation_frames=0,
                        baseline_t0_reachable=None,
                        baseline_t0_clearance_m=UNMEASURED,
                        max_pos_err_m=UNMEASURED,
                        min_clearance_m=UNMEASURED,
                        needs_reconfigure_frames=0,
                    )
            from ._contact_telemetry import _normalize_contact_owner
            from .candidate import _STATIC_ENV_OWNERS
            from .telemetry import _is_dynamic_object_entity

            static_set = set(_STATIC_ENV_OWNERS)
            if isinstance(ss, Mapping):
                static_set.update(str(e) for e in (ss.get('static_entities') or ()))
            static_set.update(str(e) for e in (self._static_meta.get('static_entities') or ()))
            hands_set = {str(hm.get('side') or '') for hm in b_hands if isinstance(hm, Mapping) and hm.get('side')}
            if isinstance(ss, Mapping):
                hands_set.update(str(h) for h in (ss.get('hands') or ()))

            contacts_list = cf.get('contacts', [])
            by_obj: dict[str, dict[str, Any]] = {}
            for c_item in contacts_list:
                if not isinstance(c_item, Mapping):
                    continue
                oa = _normalize_contact_owner(str(c_item.get('owner_a') or ''), hands_set)
                ob = _normalize_contact_owner(str(c_item.get('owner_b') or ''), hands_set)
                obj_key: str | None = None
                if oa.startswith('hand:') and _is_dynamic_object_entity(ob, static_set):
                    obj_key = ob
                elif ob.startswith('hand:') and _is_dynamic_object_entity(oa, static_set):
                    obj_key = oa
                if obj_key is None:
                    continue
                fn_val = float(c_item.get('normal_force_n', 0.0) or 0.0)
                if math.isfinite(fn_val) and fn_val > 0.0:
                    ent = by_obj.setdefault(obj_key, {'_forces': []})
                    ent['_forces'].append(fn_val)

            # Extract single-step tangential slip from cached step_series at nearest reference timestamp
            slip_pt: dict[str, Any] = dict(
                world_m_s=[0.0, 0.0, 0.0],
                speed_m_s=0.0,
                peak_speed_m_s=0.0,
                sustained=False,
                sustained_steps=0,
                contact_steps=0,
                status=UNMEASURED,
            )
            if isinstance(ss, Mapping):
                ref_ts = np.asarray(ss.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
                ct_ss = ss.get('contact_table') or {}
                offs = np.asarray(ct_ss.get('step_offsets', ()), dtype=np.int64).reshape(-1)
                tv_arr = np.asarray(ct_ss.get('tangential_relative_velocity_world_m_s', ()), dtype=np.float64)
                tvk_arr = np.asarray(ct_ss.get('tangential_velocity_known', ()), dtype=bool)
                fn_arr = np.asarray(ct_ss.get('normal_force_n', ()), dtype=np.float64)
                o_ents = ct_ss.get('obj_entity') or ()
                h_sides = ct_ss.get('hand_side') or ()
                if ref_ts.size > 0 and offs.size == ref_ts.size + 1 and tv_arr.ndim == 2 and tv_arr.shape[1] == 3:
                    t_idx = int(np.argmin(np.abs(ref_ts - qt)))
                    c0, c1 = int(offs[t_idx]), int(offs[t_idx + 1])
                    pair_acc: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
                    for ci in range(c0, min(c1, len(tv_arr))):
                        if ci >= len(tvk_arr) or not tvk_arr[ci]:
                            continue
                        fv = float(fn_arr[ci]) if ci < len(fn_arr) else 0.0
                        if not (math.isfinite(fv) and fv > 0.0) or not np.all(np.isfinite(tv_arr[ci])):
                            continue
                        oe = str(o_ents[ci]).strip() if ci < len(o_ents) else ''
                        if not oe or not _is_dynamic_object_entity(oe, static_set):
                            continue
                        hs = str(h_sides[ci]).strip() if ci < len(h_sides) else 'hand'
                        prev = pair_acc.get((hs, oe))
                        pair_acc[(hs, oe)] = (tv_arr[ci] * fv, fv) if prev is None else (prev[0] + tv_arr[ci] * fv, prev[1] + fv)
                    if pair_acc:
                        best_p = max(
                            ((float(np.linalg.norm(vs / max(fs, 1e-12))), vs / max(fs, 1e-12), pk[0], pk[1]) for pk, (vs, fs) in pair_acc.items()),
                            key=lambda x: x[0],
                        )
                        slip_pt = dict(
                            world_m_s=[round(float(x), 6) for x in best_p[1]],
                            speed_m_s=round(best_p[0], 6),
                            peak_speed_m_s=round(best_p[0], 6),
                            sustained=False,
                            sustained_steps=0,
                            contact_steps=1,
                            hand_side=best_p[2],
                            entity=best_p[3],
                            status='measured',
                        )

            contact_load_by_obj = {
                k: {
                    'mean_force_n': round(sum(v['_forces']) / len(v['_forces']), 6),
                    'peak_force_n': round(max(v['_forces']), 6),
                    'contact_frames': len(v['_forces']),
                }
                for k, v in by_obj.items() if v['_forces']
            }
            return unfreeze_for_json(dict(
                schema='trajectory.eval_diagnostics.v1',
                cid=row_or_batch.cid,
                time_s=round(qt, 6),
                first_failure=row_or_batch.first_failure,
                slip_vec=slip_pt,
                torque_deficit_axis={
                    'world_dir': [0.0, 0.0, 0.0],
                    'magnitude_n_m': UNMEASURED,
                    'rot_err_rad': UNMEASURED,
                    'rot_err_deg': UNMEASURED,
                    'status': UNMEASURED,
                },
                n_contacts=int(cf.get('n_contacts', 0)),
                contacts=contacts_list if detail else [],
                all_chain_posture_drift=chain_pt,
                arm_reachability_violations=dict(
                    by_side=arm_by_side,
                    total_violation_frames=arm_viol_total,
                    total_new_violation_frames=arm_viol_total,
                    same_frame=arm_enforced,
                    enforced=arm_enforced,
                    status=arm_status,
                ),
                contact_load_summary=dict(
                    by_object=contact_load_by_obj,
                    status='measured' if contact_load_by_obj else UNMEASURED,
                ),
            ))

        # Unevaluated Candidate or dense Mapping
        w0, w1 = parsed_window if parsed_window is not None else (
            (parsed_time, parsed_time) if parsed_time is not None else self._window_s
        )
        chain_cand = self._kin.all_chain_fidelity(row_or_batch, w0, w1)
        return unfreeze_for_json(dict(
            schema='trajectory.eval_diagnostics.v1',
            first_failure={'status': 'none'},
            slip_vec={'world_m_s': [0.0, 0.0, 0.0], 'speed_m_s': 0.0, 'peak_speed_m_s': 0.0, 'sustained': False, 'sustained_steps': 0, 'contact_steps': 0, 'status': UNMEASURED},
            torque_deficit_axis={'world_dir': [0.0, 0.0, 0.0], 'magnitude_n_m': UNMEASURED, 'rot_err_rad': UNMEASURED, 'rot_err_deg': UNMEASURED, 'status': UNMEASURED},
            arm_reachability_violations={'by_side': {}, 'total_violation_frames': 0, 'total_new_violation_frames': 0, 'same_frame': bool(self._kin.is_arm_enforced), 'enforced': bool(self._kin.is_arm_enforced), 'status': UNMEASURED},
            all_chain_posture_drift=chain_cand,
            contact_load_summary={'by_object': {}, 'status': UNMEASURED},
        ))

    @staticmethod
    def _compact_batch_row_summary(
        row: RolloutResult,
        diag: Mapping[str, Any] | None,
        *,
        query_scope: str = 'full_rollout',
    ) -> dict[str, Any]:
        """Build a compact per-row comparison entry honoring local window/point scope without silent full-rollout leakage."""
        drift_doc = diag.get('all_chain_posture_drift') if isinstance(diag, Mapping) else None
        worst_idle = drift_doc.get('worst_idle_chain') if isinstance(drift_doc, Mapping) else None
        worst_act = drift_doc.get('worst_active_chain') if isinstance(drift_doc, Mapping) else None
        slip_doc = diag.get('slip_vec') if isinstance(diag, Mapping) else None
        stab_doc = diag.get('in_hand_stability') if isinstance(diag, Mapping) else None
        stab_by_obj = stab_doc.get('by_object') if isinstance(stab_doc, Mapping) else None
        peak_ang_p95: float | str = UNMEASURED
        peak_fw: float | str = UNMEASURED
        if isinstance(stab_by_obj, Mapping):
            ang_vals = [
                float(v['in_hand_ang_vel_deg_s_p95'])
                for v in stab_by_obj.values()
                if isinstance(v, Mapping)
                and isinstance(v.get('in_hand_ang_vel_deg_s_p95'), (int, float))
                and not isinstance(v.get('in_hand_ang_vel_deg_s_p95'), bool)
                and math.isfinite(float(v['in_hand_ang_vel_deg_s_p95']))
            ]
            fw_vals = [
                float(v['peak_force_to_weight_ratio'])
                for v in stab_by_obj.values()
                if isinstance(v, Mapping)
                and isinstance(v.get('peak_force_to_weight_ratio'), (int, float))
                and not isinstance(v.get('peak_force_to_weight_ratio'), bool)
                and math.isfinite(float(v['peak_force_to_weight_ratio']))
            ]
            if ang_vals:
                peak_ang_p95 = round(max(ang_vals), 3)
            if fw_vals:
                peak_fw = round(max(fw_vals), 3)
        ff_src = (diag.get('first_failure') if isinstance(diag, Mapping) and diag.get('first_failure') is not None else row.first_failure)
        ff_info = resolve_failure_info(ff_src)
        mvt_raw = row.max_valid_time_s
        mvt_clean: float | str = UNMEASURED
        if (
            not isinstance(mvt_raw, (bool, np.bool_))
            and isinstance(mvt_raw, (int, float, np.number))
            and math.isfinite(float(mvt_raw))
        ):
            mvt_clean = round(float(mvt_raw), 6)

        def _extract_joint_spikes_and_seam(sm_src: Any) -> tuple[dict[str, Any] | str, dict[str, Any] | str]:
            sm_doc = sm_src if isinstance(sm_src, Mapping) else {}
            sm_by_hand = sm_doc.get('by_hand') if isinstance(sm_doc.get('by_hand'), Mapping) else {}
            jsp: dict[str, Any] = {}
            for h_side, h_map in sorted(sm_by_hand.items()):
                if not isinstance(h_map, Mapping):
                    continue
                h_sp: dict[str, Any] = {}
                if isinstance(h_map.get('joint_cmd_step_delta_peak'), Mapping):
                    h_sp['joint_cmd_step_delta_peak'] = dict(h_map['joint_cmd_step_delta_peak'])
                if isinstance(h_map.get('joint_qpos_acc_peak'), Mapping):
                    h_sp['joint_qpos_acc_peak'] = dict(h_map['joint_qpos_acc_peak'])
                if h_sp:
                    jsp[str(h_side)] = h_sp
            seam = dict(sm_doc['seam']) if isinstance(sm_doc.get('seam'), Mapping) and sm_doc['seam'].get('status') == 'measured' else UNMEASURED
            return (jsp if jsp else UNMEASURED), seam

        field_scopes: dict[str, str] = {
            'qualified': 'full_rollout',
            'max_valid_time_s': 'full_rollout',
            'first_failure': query_scope,
            'worst_idle_chain': query_scope if isinstance(worst_idle, Mapping) else 'unmeasured',
            'worst_active_chain': query_scope if isinstance(worst_act, Mapping) else 'unmeasured',
            'slip_speed_m_s': query_scope if (isinstance(slip_doc, Mapping) and slip_doc.get('status') == 'measured') else 'unmeasured',
            'in_hand_ang_vel_p95_deg_s': query_scope if peak_ang_p95 != UNMEASURED else 'unmeasured',
            'peak_force_to_weight_ratio': query_scope if peak_fw != UNMEASURED else 'unmeasured',
        }

        if query_scope == 'full_rollout':
            wp_mm: Any = row.wrist_pos_drift_mm
            wr_deg: Any = row.wrist_rot_drift_deg
            jd_deg: Any = row.joint_drift_deg
            wf_n: Any = row.wrist_max_force_n
            joint_spikes, seam_info = _extract_joint_spikes_and_seam(getattr(row, 'smoothness', None))
            for k, val in (
                ('wrist_pos_drift_mm', wp_mm),
                ('wrist_rot_drift_deg', wr_deg),
                ('joint_drift_deg', jd_deg),
                ('wrist_max_force_n', wf_n),
                ('joint_spikes', joint_spikes),
                ('seam_smoothness', seam_info),
            ):
                field_scopes[k] = 'full_rollout' if val != UNMEASURED else 'unmeasured'
        elif query_scope == 'window':
            wm = diag.get('window_metrics') if isinstance(diag, Mapping) and isinstance(diag.get('window_metrics'), Mapping) else {}
            wp_mm = wm.get('wrist_pos_drift_mm', UNMEASURED)
            wr_deg = wm.get('wrist_rot_drift_deg', UNMEASURED)
            jd_deg = wm.get('joint_drift_deg', UNMEASURED)
            wf_n = wm.get('wrist_max_force_n', UNMEASURED)
            joint_spikes, seam_info = _extract_joint_spikes_and_seam(wm.get('smoothness'))
            for k, val in (
                ('wrist_pos_drift_mm', wp_mm),
                ('wrist_rot_drift_deg', wr_deg),
                ('joint_drift_deg', jd_deg),
                ('wrist_max_force_n', wf_n),
                ('joint_spikes', joint_spikes),
                ('seam_smoothness', seam_info),
            ):
                field_scopes[k] = 'window' if val != UNMEASURED else 'unmeasured'
        else:
            # Point query: never copy full-rollout peaks silently as point metrics.
            wp_mm = UNMEASURED
            wr_deg = UNMEASURED
            jd_deg = UNMEASURED
            if isinstance(drift_doc, Mapping):
                ch_d = [
                    float(ch['max_joint_drift_deg'])
                    for ch in (drift_doc.get('chains') or ())
                    if isinstance(ch, Mapping)
                    and isinstance(ch.get('max_joint_drift_deg'), (int, float))
                    and not isinstance(ch.get('max_joint_drift_deg'), bool)
                    and math.isfinite(float(ch['max_joint_drift_deg']))
                ]
                if ch_d:
                    jd_deg = round(max(ch_d), 3)
            wf_n = UNMEASURED
            joint_spikes = UNMEASURED
            seam_info = UNMEASURED
            for k, val in (
                ('wrist_pos_drift_mm', wp_mm),
                ('wrist_rot_drift_deg', wr_deg),
                ('joint_drift_deg', jd_deg),
                ('wrist_max_force_n', wf_n),
                ('joint_spikes', joint_spikes),
                ('seam_smoothness', seam_info),
            ):
                field_scopes[k] = 'point' if val != UNMEASURED else 'unmeasured'

        return dict(
            cid=row.cid,
            metrics_scope=query_scope,
            field_scopes=field_scopes,
            qualified=bool(row.qualified),
            max_valid_time_s=mvt_clean,
            first_failure=dict(
                status=ff_info['status'],
                time_s=ff_info['time_s'],
                entity=ff_info['entity'],
                condition_id=ff_info['condition_id'],
            ) if ff_info['has_failure'] else {'status': ff_info['status']},
            wrist_pos_drift_mm=wp_mm,
            wrist_rot_drift_deg=wr_deg,
            joint_drift_deg=jd_deg,
            wrist_max_force_n=wf_n,
            joint_spikes=joint_spikes,
            seam_smoothness=seam_info,
            worst_idle_chain=(
                {'chain_id': worst_idle.get('chain_id'), 'max_joint_drift_deg': worst_idle.get('max_joint_drift_deg')}
                if isinstance(worst_idle, Mapping)
                else UNMEASURED
            ),
            worst_active_chain=(
                {'chain_id': worst_act.get('chain_id'), 'max_joint_drift_deg': worst_act.get('max_joint_drift_deg')}
                if isinstance(worst_act, Mapping)
                else UNMEASURED
            ),
            slip_speed_m_s=(
                slip_doc.get('speed_m_s', UNMEASURED)
                if isinstance(slip_doc, Mapping) and slip_doc.get('status') == 'measured'
                else UNMEASURED
            ),
            in_hand_ang_vel_p95_deg_s=peak_ang_p95,
            peak_force_to_weight_ratio=peak_fw,
        )

    def help(self, topic: str | None = None, *, search: str | None = None) -> str:
        """Read-only, capability-aware directory/symbol/search help for ``WorkbenchContext``."""
        from ._help_index import render_help
        return render_help(self, topic=topic, search=search)

    def close(self) -> None:
        """Idempotently release offscreen renderer and bounded internal state caches."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._sim_cache.clear()
        self._step_series_cache.clear()
        self._dense_cache.clear()
        self._rollouts_by_cid.clear()
        self._ext_cache.clear()


def run_workbench_python(
    code: str,
    *,
    ctx: WorkbenchContext,
    timeout_s: float | None = 30.0,
    extra_globals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute sandboxed Workbench Python script with preloaded scientific helpers & artifact collection."""
    t0 = time.perf_counter()
    if len(code) > MAX_CODE_CHARS:
        return dict(
            status='validation_error',
            error=f'Code exceeds max length ({MAX_CODE_CHARS} chars)',
            stdout='',
            tail_repr=None,
            artifacts=[],
            wall_s=round(time.perf_counter() - t0, 4),
        )

    before_seq = ctx._receipt_seq

    def _tracked_diff_contacts(plan: Any, state_source: Any, **kwargs: Any) -> dict[str, Any]:
        res = diff_contacts(plan, state_source, model=ctx.model, data=getattr(ctx, '_data', ctx.data), lookup=ctx._lookup, **kwargs)
        regimes = res.get('regimes') or {}
        t_obs = None
        src_trust = 'kinematic_forecast'
        if isinstance(state_source, Mapping):
            for tk in ('reference_time_s', 'time_s'):
                raw_t = state_source.get(tk)
                if raw_t is not None and not isinstance(raw_t, bool):
                    try:
                        ft = float(raw_t)
                        if math.isfinite(ft):
                            t_obs = round(ft, 6)
                            break
                    except (TypeError, ValueError):
                        pass
            if state_source.get('source_trust'):
                src_trust = str(state_source['source_trust'])
            elif res.get('compiled_digest'):
                src_trust = 'native_sim'
        sim_measured_flag = bool(res.get('compiled_digest')) and src_trust == 'native_sim'
        rec: dict[str, Any] = dict(
            source='sandbox_diff_contacts',
            source_trust=src_trust,
            contact_plan_digest=res.get('contact_plan_digest'),
            compiled_digest=res.get('compiled_digest') if sim_measured_flag else None,
            candidate_id=res.get('candidate_id') if sim_measured_flag else None,
            missing=res.get('missing', []),
            unexpected_extra=res.get('unexpected_extra', []),
            established=res.get('established', []),
            load_bearing=regimes.get('load_bearing', []),
            near_gap=regimes.get('near_gap', []),
            observed_counts=regimes.get('observed_counts', {}),
            penetrations=res.get('penetrations', []),
            self_collisions=res.get('self_collisions', []),
            n_missing_planned=len(res.get('missing', [])),
            n_unplanned_active=len(res.get('unexpected_extra', [])),
            n_established=len(res.get('established', [])),
            n_load_bearing=len(regimes.get('load_bearing', [])),
            n_near_gap=len(regimes.get('near_gap', [])),
            sim_measured=sim_measured_flag,
            source_channel='sim' if sim_measured_flag else 'direct',
        )
        if t_obs is not None:
            rec['reference_time_range'] = [t_obs, t_obs]
            rec['sampled_times_s'] = [t_obs]
        ctx._record_contact_diff(rec)
        return res

    ns: dict[str, Any] = {
        'ctx': ctx,
        'np': np,
        'mujoco': mujoco,
        'math': math,
        'json': json,
        'Rotation': Rotation,
        'Pose': Pose,
        'diff_contacts': _tracked_diff_contacts,
        'normalize_contact_plan': normalize_contact_plan,
        'compute_contact_plan_digest': compute_contact_plan_digest,
    }
    if extra_globals:
        for k, v in extra_globals.items():
            if not str(k).startswith('_'):
                ns[str(k)] = v

    buf: list[str] = []
    orig_write = ctx._stdout_write

    def _write(chunk: Any) -> None:
        s = str(chunk)
        buf.append(s)
        if orig_write is not None:
            orig_write(s)

    ws = getattr(ctx, 'workspace', None)
    set_src = getattr(ws, 'set_script_source', None) if ws is not None else None
    prev_script_src = set_src(code) if callable(set_src) else None
    allow_p2_rollout = not bool(getattr(ctx, '_research_mode', False))
    try:
        tail_val = execute_sandboxed(
            code,
            globals_map=ns,
            stdout_write=_write,
            timeout_s=timeout_s,
            allow_pass2_rollout=allow_p2_rollout,
            protected_datas=(ctx.data, ctx._data),
        )
    except ValueError as exc:
        return dict(
            status='validation_error',
            error=f'{type(exc).__name__}: {exc}',
            stdout=''.join(buf),
            tail_repr=None,
            tail_value=None,
            artifacts=[],
            wall_s=round(time.perf_counter() - t0, 4),
        )
    except Exception as exc:
        return dict(
            status='error',
            error=f'{type(exc).__name__}: {exc}',
            stdout=''.join(buf),
            tail_repr=None,
            tail_value=None,
            artifacts=[],
            wall_s=round(time.perf_counter() - t0, 4),
        )
    finally:
        if callable(set_src):
            set_src(prev_script_src)

    if callable(getattr(ctx, 'receipts_since', None)):
        new_receipts = ctx.receipts_since(before_seq)
    else:
        new_receipts = [
            r for r in ctx._receipts
            if (r.receipt_seq is not None and int(r.receipt_seq) >= before_seq)
            or ('_' in r.artifact_id and r.artifact_id.rsplit('_', 1)[-1].isdigit()
                and int(r.artifact_id.rsplit('_', 1)[-1]) >= before_seq)
        ]
    seen_ids: set[str] = set()
    artifacts: list[dict[str, Any]] = []
    for r in new_receipts:
        if r.artifact_id in seen_ids:
            continue
        seen_ids.add(r.artifact_id)
        artifacts.append(r.to_metadata_dict())

    stdout = ''.join(buf)
    if artifacts:
        footer = ' '.join(f"{a['artifact_id']}:{a['path']}" for a in artifacts)
        if stdout and not stdout.endswith('\n'):
            stdout += '\n'
        stdout += f'[artifacts] {footer}\n'

    return dict(
        status='ok',
        stdout=stdout,
        tail_repr=repr(tail_val) if tail_val is not None else None,
        tail_value=tail_val,
        artifacts=artifacts,
        wall_s=round(time.perf_counter() - t0, 4),
    )


__all__ = [
    'GoalAccessor',
    'WorkbenchContext',
    'register_context_extension',
    'run_workbench_python',
    'unregister_context_extension',
]
