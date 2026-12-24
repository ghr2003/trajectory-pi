"""Strictly read-only ``RolloutResult``, ``BatchResult``, and verdict formatters."""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

UNMEASURED = 'unmeasured'
_SHORT_HAND = {'left': 'L', 'right': 'R'}
_NO_FAILURE_STATUSES = frozenset(('', 'none', 'none_in_window', 'unknown'))
# Display-only bounds for auto-appended single-line [eval] summaries (never affects physics or ranking;
# full untrimmed dicts remain accessible on RolloutResult.contact_telemetry / slice_telemetry).
DEFAULT_EVAL_SUMMARY_MAX_ZONES = 8
DEFAULT_EVAL_SUMMARY_MAX_CHARS = 1500
DEFAULT_EVAL_SUMMARY_TRUNCATE_CHARS = 1450


def freeze_readonly(value: Any) -> Any:
    """Recursively freeze numpy arrays, dicts, and lists into read-only structures."""
    if isinstance(value, np.ndarray):
        arr = value.copy()
        arr.flags.writeable = False
        return arr
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, dict):
        return MappingProxyType({k: freeze_readonly(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_readonly(v) for v in value)
    return value


def unfreeze_for_json(value: Any) -> Any:
    """Recursively convert frozen structures and NumPy values into JSON-safe Python primitives."""
    if isinstance(value, (MappingProxyType, dict)):
        return {str(k): unfreeze_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [unfreeze_for_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_, complex, np.complexfloating)):
        return None
    if isinstance(val, str) and val == UNMEASURED:
        return None
    if isinstance(val, np.ndarray):
        if val.size != 1 or val.dtype.kind in ('b', 'c'):
            return None
        val = val.reshape(-1)[0]
        if isinstance(val, (bool, np.bool_, complex, np.complexfloating)) or (isinstance(val, str) and val == UNMEASURED):
            return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _finite_or_unmeasured(val: Any, *, ndigits: int = 3) -> float | str:
    fv = _finite_float_or_none(val)
    return round(fv, ndigits) if fv is not None else UNMEASURED


def _short_region_tag(token: str) -> str:
    s = str(token).strip().lower()
    return s if len(s) <= 2 else s[:2]


def format_drift_summary(pos_mm: Any, rot_deg: Any, jnt_deg: Any) -> str | None:
    p_v, r_v, j_v = _finite_float_or_none(pos_mm), _finite_float_or_none(rot_deg), _finite_float_or_none(jnt_deg)
    if p_v is None and r_v is None and j_v is None:
        return None
    p_s = f'{p_v:.1f}mm' if p_v is not None else UNMEASURED
    r_s = f'{r_v:.1f}deg' if r_v is not None else UNMEASURED
    j_s = f'{j_v:.1f}deg' if j_v is not None else UNMEASURED
    return f'drift={p_s}/{r_s}/j={j_s}'


def format_force_summary(
    wrist_max_force_n: Any,
    palm_table_max_force_n: Any,
    wrist_max_torque_nm: Any = UNMEASURED,
) -> str | None:
    w_v = _finite_float_or_none(wrist_max_force_n)
    t_v = _finite_float_or_none(wrist_max_torque_nm)
    p_v = _finite_float_or_none(palm_table_max_force_n)
    if w_v is None and t_v is None and p_v is None:
        return None
    w_s = f'{w_v:.1f}N' if w_v is not None else UNMEASURED
    t_part = f'/{t_v:.2f}Nm' if t_v is not None else ''
    p_s = f'{p_v:.1f}N' if p_v is not None else UNMEASURED
    return f'force=wrist:{w_s}{t_part}/palm_tbl:{p_s}'


def format_smoothness_summary(smoothness: Any, *, include_p99: bool = False) -> str | None:
    if not isinstance(smoothness, Mapping) or not smoothness:
        return None
    by_hand = smoothness.get('by_hand')
    parts: list[str] = []
    if isinstance(by_hand, Mapping):
        for h_name in sorted(by_hand):
            h_map = by_hand.get(h_name)
            if not isinstance(h_map, Mapping):
                continue
            h_tag = _SHORT_HAND.get(str(h_name).lower(), str(h_name))
            q_peak = _finite_float_or_none(h_map.get('wrist_qpos_lin_acc_peak_m_s2'))
            c_peak = _finite_float_or_none(h_map.get('wrist_cmd_lin_acc_peak_m_s2'))
            jcmd_pk = h_map.get('joint_cmd_step_delta_peak') if isinstance(h_map.get('joint_cmd_step_delta_peak'), Mapping) else None
            jacc_pk = h_map.get('joint_qpos_acc_peak') if isinstance(h_map.get('joint_qpos_acc_peak'), Mapping) else None
            sub_toks: list[str] = []
            if q_peak is not None or c_peak is not None:
                q_s = f'{q_peak:.2f}' if q_peak is not None else UNMEASURED
                c_s = f'{c_peak:.2f}' if c_peak is not None else UNMEASURED
                sub_toks.append(f'q={q_s}/c={c_s}m/s2')
                if include_p99:
                    p99 = [_finite_float_or_none(h_map.get(f'wrist_{src}_lin_acc_p99_m_s2'))
                           for src in ('qpos', 'cmd')]
                    sub_toks.append('p99(q/c)=' + '/'.join(f'{v:.2f}' if v is not None else '?' for v in p99))
            elif h_map.get('status') == 'ref_stationary':
                sub_toks.append('ref_stat')
            if jcmd_pk is not None and _finite_float_or_none(jcmd_pk.get('value_rad')) is not None:
                v_c = float(jcmd_pk['value_rad'])
                t_c = _finite_float_or_none(jcmd_pk.get('reference_time_s'))
                jn_c = str(jcmd_pk.get('joint_name') or '?')
                st_c = jcmd_pk.get('native_step')
                sm_c = ',seam' if jcmd_pk.get('is_seam') else ''
                t_tag = f'@{t_c:.3f}s' if t_c is not None else ''
                sub_toks.append(f'jcmd={v_c:.4f}rad({jn_c},s{st_c}{t_tag}{sm_c})')
            if jacc_pk is not None and _finite_float_or_none(jacc_pk.get('value_rad_s2')) is not None:
                v_a = float(jacc_pk['value_rad_s2'])
                t_a = _finite_float_or_none(jacc_pk.get('reference_time_s'))
                jn_a = str(jacc_pk.get('joint_name') or '?')
                st_a = jacc_pk.get('native_step')
                sm_a = ',seam' if jacc_pk.get('is_seam') else ''
                t_tag_a = f'@{t_a:.3f}s' if t_a is not None else ''
                sub_toks.append(f'jacc={v_a:.1f}rad/s2({jn_a},s{st_a}{t_tag_a}{sm_a})')
            if sub_toks:
                parts.append(f"{h_tag}:{','.join(sub_toks)}")
    seam = smoothness.get('seam')
    if isinstance(seam, Mapping) and seam.get('status') == 'measured':
        s_acc = _finite_float_or_none(seam.get('seam_wrist_lin_acc_m_s2'))
        s_d = _finite_float_or_none(seam.get('seam_joint_step_delta_rad'))
        s_ja = _finite_float_or_none(seam.get('seam_joint_qpos_acc_rad_s2'))
        if s_acc is not None or s_d is not None or s_ja is not None:
            sa_s = f'{s_acc:.2f}' if s_acc is not None else UNMEASURED
            sd_s = f'{s_d:.4f}' if s_d is not None else UNMEASURED
            sja_s = f'{s_ja:.1f}' if s_ja is not None else UNMEASURED
            parts.append(f'seam={sa_s}m/s2,{sd_s}rad,{sja_s}rad/s2')
    return f"smooth=[{' '.join(parts)}]" if parts else None


def format_diagnostics_summary(diagnostics: Any) -> str | None:
    if not isinstance(diagnostics, Mapping) or not diagnostics:
        return None
    parts: list[str] = []
    arm = diagnostics.get('arm_reachability_violations')
    if isinstance(arm, Mapping) and arm.get('status') == 'measured' and arm.get('enforced', True):
        nv = arm.get('total_new_violation_frames', arm.get('total_violation_frames'))
        tv = arm.get('total_violation_frames')
        if isinstance(nv, int) and not isinstance(nv, bool):
            tv_ok = isinstance(tv, int) and not isinstance(tv, bool)
            parts.append(f'arm_new_viol={nv}' if (not tv_ok or tv == nv) else f'arm_new_viol={nv}(raw={tv})')
    drift = diagnostics.get('all_chain_posture_drift')
    if isinstance(drift, Mapping) and drift.get('status') == 'measured':
        wi = drift.get('worst_idle_chain')
        wa = drift.get('worst_active_chain')
        wi_deg = _finite_float_or_none(wi.get('max_joint_drift_deg')) if isinstance(wi, Mapping) else None
        wa_deg = _finite_float_or_none(wa.get('max_joint_drift_deg')) if isinstance(wa, Mapping) else None
        if wi_deg is not None:
            parts.append(f"idle_max={wi.get('chain_id','?')}:{wi_deg:.1f}deg")
        if wa_deg is not None:
            parts.append(f"act_max={wa.get('chain_id','?')}:{wa_deg:.1f}deg")
    slip = diagnostics.get('slip_vec')
    if isinstance(slip, Mapping) and slip.get('status') == 'measured':
        spd = _finite_float_or_none(slip.get('speed_m_s'))
        if spd is not None:
            tag = '' if slip.get('sustained', True) else '(1-step)'
            parts.append(f'slip={spd:.3f}m/s{tag}')
    return f"diag=[{' '.join(parts)}]" if parts else None


def format_contact_telemetry_summary(contact_telemetry: Any) -> str | None:
    if not isinstance(contact_telemetry, Mapping) or not contact_telemetry:
        return None
    by_obj = contact_telemetry.get('by_object')
    if not isinstance(by_obj, Mapping) or not by_obj:
        return None
    parts: list[str] = []
    for obj_id in sorted(by_obj):
        entry = by_obj.get(obj_id)
        if not isinstance(entry, Mapping):
            continue
        reg_ratios = entry.get('region_ratios') if isinstance(entry.get('region_ratios'), Mapping) else {}
        if not reg_ratios:
            continue
        reg_s = ','.join(
            f'{_short_region_tag(rk)}={float(rv):.2f}'
            for rk, rv in sorted(reg_ratios.items())
            if isinstance(rv, (int, float)) and not isinstance(rv, bool) and math.isfinite(float(rv))
        )
        if reg_s:
            parts.append(f'{obj_id}:[{reg_s}]')
    return f"obj_contacts=[{' '.join(parts)}]" if parts else None


def format_finger_contact_ratios(ratios: Any) -> str:
    if not isinstance(ratios, Mapping) or not ratios:
        return UNMEASURED
    grouped: dict[str, list[str]] = {}
    ungrouped: list[str] = []
    for raw_k, raw_v in ratios.items():
        fv = _finite_float_or_none(raw_v)
        if fv is None:
            continue
        k = str(raw_k).removeprefix('hand:')
        if ':' in k:
            h, reg = k.split(':', 1)
            grouped.setdefault(_SHORT_HAND.get(h.lower(), h), []).append(f'{_short_region_tag(reg)}={fv:.2f}')
        else:
            ungrouped.append(f'{_short_region_tag(k)}={fv:.2f}')
    parts = [f"{h}:{','.join(grouped[h])}" for h in sorted(grouped)]
    if ungrouped:
        parts.append(','.join(ungrouped))
    return ' '.join(parts) if parts else UNMEASURED


def _extract_failure_entity(ff: Mapping[str, Any]) -> str | None:
    for k in ('entity_or_relation', 'entity', 'object'):
        v = ff.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    cid = ff.get('condition_id') or ff.get('metric')
    if isinstance(cid, str) and cid.strip():
        parts = cid.strip().split(':')
        return parts[1] if (len(parts) >= 2 and parts[1]) else cid.strip()
    return None


def resolve_failure_info(row_or_preview: Any) -> MappingProxyType:
    """Unified, source-honest failure resolver shared by RolloutResult, previews, and renderers."""
    empty = dict(
        has_failure=False, status='none', reference_time_s=None, actual_time_s=None,
        time_s=None, clock=None, entity=None, condition_id=None,
        local_step=None, native_step=None, source='none',
    )
    if row_or_preview is None:
        return freeze_readonly(empty)

    def _from_ff_mapping(ff: Mapping[str, Any], prefix: str) -> dict[str, Any]:
        status_raw = ff.get('status')
        status_s = str(status_raw).strip() if status_raw is not None else ''
        ref_t = _finite_float_or_none(ff.get('reference_time_s'))
        explicit_t = _finite_float_or_none(ff.get('time_s'))
        act_t = _finite_float_or_none(ff.get('actual_time_s'))
        cond_raw = ff.get('condition_id') or ff.get('metric')
        cond_s = str(cond_raw).strip() if isinstance(cond_raw, str) and cond_raw.strip() else None
        ent_s = _extract_failure_entity(ff)
        lstep_raw = ff.get('local_step', ff.get('step'))
        lstep = int(lstep_raw) if isinstance(lstep_raw, (int, np.integer)) and not isinstance(lstep_raw, bool) else None
        nstep_raw = ff.get('native_step')
        nstep = int(nstep_raw) if isinstance(nstep_raw, (int, np.integer)) and not isinstance(nstep_raw, bool) else None
        if status_s in _NO_FAILURE_STATUSES and not (
            status_s == '' and (ref_t is not None or explicit_t is not None or cond_s is not None or ent_s is not None)
        ):
            return dict(empty, status=status_s or 'none', source=status_s or 'none')
        if ref_t is not None:
            resolved_t, clock_lbl, src_lbl = ref_t, 'reference_time_s', f'{prefix}.reference_time_s'
        elif explicit_t is not None:
            resolved_t, clock_lbl, src_lbl = explicit_t, 'time_s', f'{prefix}.time_s'
        else:
            resolved_t, clock_lbl, src_lbl = None, None, f'{prefix}.missing_time'
        return dict(
            has_failure=True, status=status_s or 'observed', reference_time_s=ref_t, actual_time_s=act_t,
            time_s=resolved_t, clock=clock_lbl, entity=ent_s, condition_id=cond_s,
            local_step=lstep, native_step=nstep, source=src_lbl,
        )

    if not isinstance(row_or_preview, Mapping) and hasattr(row_or_preview, 'first_failure'):
        ff = getattr(row_or_preview, 'first_failure', None)
        if isinstance(ff, Mapping):
            parsed = _from_ff_mapping(ff, 'first_failure')
            if parsed['has_failure'] or parsed['status'] == 'none_in_window':
                return freeze_readonly(parsed)
        return freeze_readonly(dict(
            empty,
            status=str(ff.get('status') or 'none') if isinstance(ff, Mapping) else 'none',
            source=str(ff.get('status') or 'none') if isinstance(ff, Mapping) else 'none',
        ))

    if isinstance(row_or_preview, Mapping):
        if isinstance(row_or_preview.get('first_failure'), Mapping):
            parsed = _from_ff_mapping(row_or_preview['first_failure'], 'first_failure')
            if parsed['has_failure'] or parsed['status'] == 'none_in_window':
                return freeze_readonly(parsed)
        elif any(k in row_or_preview for k in ('status', 'condition_id', 'metric', 'reference_time_s', 'time_s')):
            parsed = _from_ff_mapping(row_or_preview, 'first_failure')
            if parsed['has_failure'] or parsed['status'] == 'none_in_window':
                return freeze_readonly(parsed)
    return freeze_readonly(empty)


def format_failure(row_or_preview: Any) -> str:
    info = resolve_failure_info(row_or_preview)
    if not info['has_failure']:
        return str(info['status'] or 'none')
    ent = info['entity'] or info['condition_id'] or info['status']
    return f"{ent}@{float(info['time_s']):.3f}s" if info['time_s'] is not None else f'{ent}@unknown_t'


def _parse_region_entity_name(name: str) -> dict[str, str] | None:
    parts = [p for p in str(name).strip().split(':') if p]
    if len(parts) < 3:
        return None
    if parts[0] == 'hand' and len(parts) >= 4:
        return dict(name=str(name), hand=parts[1], region=parts[2], entity=':'.join(parts[3:]), side_region=f'{parts[1]}:{parts[2]}')
    return dict(name=str(name), hand=parts[0], region=parts[1], entity=':'.join(parts[2:]), side_region=f'{parts[0]}:{parts[1]}')


class RolloutResult:
    """Strictly read-only result container for one evaluated candidate trajectory."""

    __slots__ = (
        'cid', 'batch_ref', 'backend', 'row_index', 'requested_indices',
        'params', 'requested_params', 'clamped_indices',
        'qualified', 'horizon_complete', 'max_valid_time_s', 'native_steps', 'first_failure',
        'checkpoints', 'best_checkpoint_id', 'features', 'known', 'field_meta', 'metrics',
        'max_self_pen_mm', 'max_obj_table_pen_mm', 'finger_contact_ratios',
        'wrist_pos_drift_mm', 'wrist_rot_drift_deg', 'joint_drift_deg', 'drift_by_hand',
        'wrist_max_force_n', 'wrist_max_torque_nm', 'palm_table_max_force_n', 'wrist_force_by_hand', 'palm_table_force_by_hand',
        'window_s', 'control_times_s',
        'generator_id', 'representation', 'compiled_digest', 'command_plan_ref',
        '_dense_commands', 'materialized', 'commit_blocked_reason',
        'smoothness', 'contact_telemetry', 'slice_telemetry',
        '_pair_names', '_region_entity_channels', '_as_candidate_hook',
    )

    def __init__(
        self,
        *,
        cid: str, batch_ref: str, backend: str, row_index: int,
        requested_indices: Sequence[int] = (0,),
        params: np.ndarray | None = None,
        requested_params: np.ndarray | None = None,
        clamped_indices: Sequence[int] = (),
        qualified: bool = False, horizon_complete: bool = False, max_valid_time_s: float = 0.0,
        native_steps: int | None = None,
        first_failure: Mapping[str, Any] | None = None, checkpoints: Sequence[Mapping[str, Any]] = (),
        best_checkpoint_id: str | None = None, features: Mapping[str, Any] = (),
        known: Mapping[str, Any] = (), field_meta: Mapping[str, Any] = (),
        metrics: Mapping[str, Any] = (),
        max_self_pen_mm: float | str = UNMEASURED, max_obj_table_pen_mm: float | str = UNMEASURED,
        finger_contact_ratios: Mapping[str, float] | str | None = UNMEASURED,
        wrist_pos_drift_mm: float | str | None = UNMEASURED,
        wrist_rot_drift_deg: float | str | None = UNMEASURED,
        joint_drift_deg: float | str | None = UNMEASURED,
        drift_by_hand: Mapping[str, Any] | None = None,
        wrist_max_force_n: float | str | None = UNMEASURED,
        wrist_max_torque_nm: float | str | None = UNMEASURED,
        palm_table_max_force_n: float | str | None = UNMEASURED,
        wrist_force_by_hand: Mapping[str, Any] | None = None,
        palm_table_force_by_hand: Mapping[str, Any] | None = None,
        pair_names: Sequence[str] = (),
        region_entity_names: Sequence[str] = (),
        region_entity_channels: Sequence[Mapping[str, Any]] = (),
        window_s: Sequence[float] | None = None,
        control_times_s: Sequence[float] | None = None,
        generator_id: str = 'dense_direct',
        representation: str | None = None,
        compiled_digest: str | None = None,
        command_plan_ref: Mapping[str, Any] | None = None,
        dense_commands: Mapping[str, Any] | None = None,
        materialized: bool = True,
        commit_blocked_reason: str | None = None,
        smoothness: Mapping[str, Any] | None = None,
        contact_telemetry: Mapping[str, Any] | None = None,
        slice_telemetry: Mapping[str, Any] | None = None,
        as_candidate_hook: Callable[..., Any] | None = None,
    ):
        if str(backend) not in ('native', 'gpu'):
            raise ValueError(f'backend must be "native" or "gpu", got {backend!r}')
        fm_in = dict(field_meta or {})
        feat_in = dict(features or {})

        def _meta_list(field_k: str, meta_k: str, explicit: Sequence[Any]) -> tuple[Any, ...]:
            if explicit:
                return tuple(explicit)
            fm_entry = fm_in.get(field_k)
            return tuple(fm_entry[meta_k]) if (isinstance(fm_entry, Mapping) and fm_entry.get(meta_k)) else ()

        eff_pair_names = tuple(str(p) for p in _meta_list('pair_contact_loads_n', 'pair_names', pair_names))
        eff_re_names = tuple(str(x) for x in _meta_list('region_entity_contact_loads_n', 'region_entity_names', region_entity_names))
        raw_re_ch = _meta_list('region_entity_contact_loads_n', 'region_entity_channels', region_entity_channels)
        eff_re_channels = tuple(freeze_readonly(dict(c)) for c in raw_re_ch if isinstance(c, Mapping)) if raw_re_ch else tuple(
            freeze_readonly(p) for nm in eff_re_names if (p := _parse_region_entity_name(nm)) is not None
        )

        w_pos = _finite_or_unmeasured(wrist_pos_drift_mm)
        w_rot = _finite_or_unmeasured(wrist_rot_drift_deg)
        j_deg = _finite_or_unmeasured(joint_drift_deg)
        w_frc = _finite_or_unmeasured(wrist_max_force_n, ndigits=4)
        w_trq = _finite_or_unmeasured(wrist_max_torque_nm, ndigits=4)
        pt_frc = _finite_or_unmeasured(palm_table_max_force_n, ndigits=4)

        metrics_d = dict(metrics or {})
        metrics_d.setdefault('wrist_pos_drift_mm', w_pos)
        metrics_d.setdefault('wrist_rot_drift_deg', w_rot)
        metrics_d.setdefault('joint_drift_deg', j_deg)
        metrics_d.setdefault('wrist_max_force_n', w_frc)
        metrics_d.setdefault('wrist_max_torque_nm', w_trq)
        metrics_d.setdefault('palm_table_max_force_n', pt_frc)
        metrics_d.setdefault('cumulative_video_cost_vs_pass1', UNMEASURED)

        eff_smooth = smoothness if isinstance(smoothness, Mapping) else (feat_in.get('smoothness') if isinstance(feat_in.get('smoothness'), Mapping) else None)
        eff_ct = contact_telemetry if isinstance(contact_telemetry, Mapping) else (feat_in.get('contact_telemetry') if isinstance(feat_in.get('contact_telemetry'), Mapping) else None)
        eff_st = slice_telemetry if isinstance(slice_telemetry, Mapping) else (feat_in.get('slice_telemetry') if isinstance(feat_in.get('slice_telemetry'), Mapping) else None)

        vals = dict(
            cid=str(cid), batch_ref=str(batch_ref), backend=str(backend), row_index=int(row_index),
            requested_indices=tuple(int(i) for i in requested_indices),
            params=freeze_readonly(np.asarray(params, dtype=np.float64).reshape(-1)) if params is not None else None,
            requested_params=freeze_readonly(np.asarray(requested_params, dtype=np.float64).reshape(-1)) if requested_params is not None else None,
            clamped_indices=tuple(int(i) for i in clamped_indices),
            qualified=bool(qualified), horizon_complete=bool(horizon_complete), max_valid_time_s=float(max_valid_time_s),
            native_steps=int(native_steps) if native_steps is not None else None,
            first_failure=freeze_readonly(dict(first_failure) if isinstance(first_failure, Mapping) else {'status': 'none'}),
            checkpoints=tuple(freeze_readonly(dict(c)) for c in (checkpoints or ())),
            best_checkpoint_id=str(best_checkpoint_id) if best_checkpoint_id else None,
            features=freeze_readonly(feat_in), known=freeze_readonly(dict(known or {})),
            field_meta=freeze_readonly(fm_in), metrics=freeze_readonly(metrics_d),
            max_self_pen_mm=_finite_or_unmeasured(max_self_pen_mm),
            max_obj_table_pen_mm=_finite_or_unmeasured(max_obj_table_pen_mm),
            finger_contact_ratios=freeze_readonly(dict(finger_contact_ratios)) if isinstance(finger_contact_ratios, Mapping) and finger_contact_ratios else UNMEASURED,
            wrist_pos_drift_mm=w_pos, wrist_rot_drift_deg=w_rot, joint_drift_deg=j_deg,
            drift_by_hand=freeze_readonly(dict(drift_by_hand)) if isinstance(drift_by_hand, Mapping) and drift_by_hand else MappingProxyType({}),
            wrist_max_force_n=w_frc, wrist_max_torque_nm=w_trq, palm_table_max_force_n=pt_frc,
            wrist_force_by_hand=freeze_readonly(dict(wrist_force_by_hand)) if isinstance(wrist_force_by_hand, Mapping) and wrist_force_by_hand else MappingProxyType({}),
            palm_table_force_by_hand=freeze_readonly(dict(palm_table_force_by_hand)) if isinstance(palm_table_force_by_hand, Mapping) and palm_table_force_by_hand else MappingProxyType({}),
            window_s=(float(window_s[0]), float(window_s[1])) if (isinstance(window_s, (list, tuple, np.ndarray)) and len(window_s) == 2) else None,
            control_times_s=tuple(float(t) for t in control_times_s) if (isinstance(control_times_s, (list, tuple, np.ndarray)) and len(control_times_s) > 0) else None,
            generator_id=str(generator_id or 'dense_direct'), representation=str(representation or 'dense'),
            compiled_digest=str(compiled_digest).strip() if (compiled_digest is not None and str(compiled_digest).strip()) else None,
            command_plan_ref=freeze_readonly(dict(command_plan_ref)) if isinstance(command_plan_ref, Mapping) else None,
            _dense_commands=freeze_readonly(dict(dense_commands)) if isinstance(dense_commands, Mapping) else None,
            materialized=bool(materialized),
            commit_blocked_reason=str(commit_blocked_reason).strip() if (commit_blocked_reason is not None and str(commit_blocked_reason).strip()) else None,
            smoothness=freeze_readonly(dict(eff_smooth)) if isinstance(eff_smooth, Mapping) and eff_smooth else MappingProxyType({}),
            contact_telemetry=freeze_readonly(dict(eff_ct)) if isinstance(eff_ct, Mapping) and eff_ct else MappingProxyType({}),
            slice_telemetry=freeze_readonly(dict(eff_st)) if isinstance(eff_st, Mapping) and eff_st else MappingProxyType({}),
            _pair_names=eff_pair_names, _region_entity_channels=eff_re_channels, _as_candidate_hook=as_candidate_hook,
        )
        for k, v in vals.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('RolloutResult is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('RolloutResult is read-only')

    @property
    def self_pen_mm(self) -> float | str:
        return self.max_self_pen_mm

    @property
    def obj_table_pen_mm(self) -> float | str:
        return self.max_obj_table_pen_mm

    @property
    def dense_commands(self) -> MappingProxyType | None:
        return self._dense_commands

    def contacts(self, entity: str | None = None, t_range: tuple[float, float] | None = None) -> MappingProxyType:
        ent_filter = str(entity).strip() if isinstance(entity, str) and entity.strip() else None
        loads_re = self.features.get('region_entity_contact_loads_n')
        act_re = self.features.get('region_entity_contact_active')
        loads_pair = self.features.get('pair_contact_loads_n')
        times_s = np.asarray(self.control_times_s, dtype=np.float64) if self.control_times_s else np.zeros((0,), dtype=np.float64)
        mask = np.ones((len(times_s),), dtype=bool)
        if t_range is not None and len(times_s) > 0:
            t0, t1 = float(t_range[0]), float(t_range[1])
            mask = (times_s >= t0 - 1e-12) & (times_s <= t1 + 1e-12)

        def _extract_vec(raw: Any, ch_idx: int) -> np.ndarray | None:
            if raw is None or isinstance(raw, (bool, str)):
                return None
            arr = np.asarray(raw, dtype=np.float64)
            vec = arr[:, ch_idx] if (arr.ndim == 2 and 0 <= ch_idx < arr.shape[1]) else (arr if arr.ndim == 1 else None)
            if vec is None:
                return None
            return vec[mask] if (len(mask) == len(vec) and len(vec) > 0) else vec

        pair_forces: dict[str, float] = {}
        for idx, ch in enumerate(self._region_entity_channels):
            if ent_filter and ent_filter not in str(ch.get('entity', '')) and ent_filter not in str(ch.get('name', '')):
                continue
            vec = _extract_vec(loads_re, idx)
            if vec is not None and vec.size > 0 and np.isfinite(vec).any():
                pair_forces[str(ch.get('name', f'ch_{idx}'))] = round(float(np.nanmax(vec)), 4)
        if not pair_forces and self._pair_names:
            for idx, pname in enumerate(self._pair_names):
                if ent_filter and ent_filter not in pname:
                    continue
                vec = _extract_vec(loads_pair, idx)
                if vec is not None and vec.size > 0 and np.isfinite(vec).any():
                    pair_forces[pname] = round(float(np.nanmax(vec)), 4)

        active_ratios: dict[str, float] = {}
        for idx, ch in enumerate(self._region_entity_channels):
            if ent_filter and ent_filter not in str(ch.get('entity', '')) and ent_filter not in str(ch.get('name', '')):
                continue
            vec = _extract_vec(act_re, idx)
            if vec is not None and vec.size > 0 and np.isfinite(vec).any():
                active_ratios[str(ch.get('name', f'ch_{idx}'))] = round(float(np.mean(vec > 0.5)), 4)

        return freeze_readonly(dict(
            entity=ent_filter,
            t_range=[float(t_range[0]), float(t_range[1])] if t_range is not None else None,
            pair_forces_n=pair_forces,
            active_ratios=active_ratios,
            finger_contact_ratios=self.finger_contact_ratios,
            contact_telemetry=self.contact_telemetry,
        ))

    def as_candidate(self, *, tail: str | None = None) -> Any:
        if tail is not None and tail not in ('pass1_ref', 'hold_last'):
            raise ValueError(f"tail must be 'pass1_ref' or 'hold_last', got {tail!r}")
        if self._as_candidate_hook is None:
            raise RuntimeError('RolloutResult is not bound to a workbench context for as_candidate()')
        return self._as_candidate_hook(self) if tail is None else self._as_candidate_hook(self, tail=tail)

    def __repr__(self) -> str:
        tag = 'gpu[proxy]' if self.backend == 'gpu' else 'native'
        fail_s = format_failure(self)
        sp = f'{self.max_self_pen_mm:.1f}mm' if isinstance(self.max_self_pen_mm, (int, float)) else UNMEASURED
        tp = f'{self.max_obj_table_pen_mm:.1f}mm' if isinstance(self.max_obj_table_pen_mm, (int, float)) else UNMEASURED
        drift_s = format_drift_summary(self.wrist_pos_drift_mm, self.wrist_rot_drift_deg, self.joint_drift_deg)
        force_s = format_force_summary(self.wrist_max_force_n, self.palm_table_max_force_n, self.wrist_max_torque_nm)
        smooth_s = format_smoothness_summary(self.smoothness)
        ct_s = format_contact_telemetry_summary(self.contact_telemetry)
        diag_s = format_diagnostics_summary(self.metrics.get('diagnostics'))
        extra = ''.join(f', {s}' for s in (drift_s, force_s, smooth_s, ct_s, diag_s) if s)
        blk = f', commit_blocked={self.commit_blocked_reason!r}' if self.commit_blocked_reason else ''
        return (
            f"RolloutResult(cid={self.cid!r}, {tag}, qual={self.qualified}, valid={self.max_valid_time_s:.6f}s, "
            f"fail={fail_s}, self_pen={sp}, obj_tbl_pen={tp}{extra}{blk}, "
            f"fingers=[{format_finger_contact_ratios(self.finger_contact_ratios)}], ckpt={self.best_checkpoint_id or 'none'!r})"
        )


def _rank_rollout_key(row: RolloutResult) -> tuple:
    ok = str(row.metrics.get('status', 'predicted')) == 'predicted'
    adopt = bool(row.metrics.get('spline_adoptable', False) or row.best_checkpoint_id)
    prog = float(row.max_valid_time_s) if math.isfinite(row.max_valid_time_s) else -1.0
    c = row.metrics.get('total_cost')
    e = row.metrics.get('worst_error_ratio')
    return (
        not ok, not adopt, not row.qualified, -prog,
        float(c) if isinstance(c, (int, float)) and math.isfinite(float(c)) else math.inf,
        float(e) if isinstance(e, (int, float)) and math.isfinite(float(e)) else math.inf,
        row.cid,
    )


class BatchResult:
    """Strictly read-only result container for a Native batch evaluation."""

    __slots__ = (
        'batch_ref', 'backend', 'n_requested', 'n_unique', 'requested_to_row',
        'clamped_counts', 'ids', 'rows', 'by_id', 'best', 'qualified',
        'features', 'known', 'field_meta', 'effective_params',
        'control_window_s', 'observed_horizon_s', 'tail_mode',
    )

    def __init__(
        self,
        *,
        batch_ref: str, backend: str, n_requested: int, requested_to_row: np.ndarray,
        clamped_counts: np.ndarray, rows: Sequence[RolloutResult], features: Mapping[str, Any],
        known: Mapping[str, Any], field_meta: Mapping[str, Any], effective_params: Mapping[str, Any],
        control_window_s: Sequence[float] | None = None, observed_horizon_s: float | None = None, tail_mode: str | None = None,
    ):
        if str(backend) not in ('native', 'gpu'):
            raise ValueError(f'backend must be "native" or "gpu", got {backend!r}')
        rows_t = tuple(rows)
        cw = (float(control_window_s[0]), float(control_window_s[1])) if (isinstance(control_window_s, (list, tuple, np.ndarray)) and len(control_window_s) == 2) else None
        oh = _finite_float_or_none(observed_horizon_s)
        vals = dict(
            batch_ref=str(batch_ref), backend=str(backend), n_requested=int(n_requested), n_unique=len(rows_t),
            requested_to_row=freeze_readonly(np.asarray(requested_to_row, dtype=np.int32).reshape(-1)),
            clamped_counts=freeze_readonly(np.asarray(clamped_counts, dtype=np.int32).reshape(-1)),
            ids=tuple(r.cid for r in rows_t), rows=rows_t,
            by_id=MappingProxyType({r.cid: r for r in rows_t}),
            best=min(rows_t, key=_rank_rollout_key) if rows_t else None,
            qualified=tuple(r for r in rows_t if r.qualified),
            features=freeze_readonly(dict(features or {})), known=freeze_readonly(dict(known or {})),
            field_meta=freeze_readonly(dict(field_meta or {})), effective_params=freeze_readonly(dict(effective_params or {})),
            control_window_s=cw, observed_horizon_s=oh, tail_mode=str(tail_mode) if tail_mode is not None else None,
        )
        for k, v in vals.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('BatchResult is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('BatchResult is read-only')

    def __len__(self) -> int:
        return self.n_unique

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, key: int | slice | str) -> Any:
        return self.by_id[key] if isinstance(key, str) else self.rows[key]

    @property
    def has_param_vec(self) -> np.ndarray:
        if self.n_unique == 0:
            empty = np.zeros((0,), dtype=bool)
            empty.flags.writeable = False
            return empty
        arr = np.asarray([r.params is not None for r in self.rows], dtype=bool)
        arr.flags.writeable = False
        return arr

    @property
    def params(self) -> np.ndarray:
        if self.n_unique == 0:
            empty = np.zeros((0, 0), dtype=np.float64)
            empty.flags.writeable = False
            return empty
        vec_rows = [np.asarray(r.params, dtype=np.float64).reshape(-1) if r.params is not None else None for r in self.rows]
        non_none = [v for v in vec_rows if v is not None]
        if not non_none:
            empty = np.zeros((len(self.rows), 0), dtype=np.float64)
            empty.flags.writeable = False
            return empty
        dim = len(non_none[0])
        if len(non_none) == len(self.rows) and all(len(v) == dim for v in non_none):
            arr = np.stack(non_none, axis=0)
        else:
            arr = np.full((len(self.rows), max(len(v) for v in non_none)), np.nan, dtype=np.float64)
            for idx_r, v in enumerate(vec_rows):
                if v is not None:
                    arr[idx_r, :len(v)] = v
        arr.flags.writeable = False
        return arr

    def for_input(self, i: int) -> RolloutResult:
        return self.rows[int(self.requested_to_row[int(i)])]

    def __repr__(self) -> str:
        b = self.best
        if b is None:
            b_s = 'best=none'
        else:
            sp = f'{b.max_self_pen_mm:.1f}mm' if isinstance(b.max_self_pen_mm, (int, float)) else UNMEASURED
            tp = f'{b.max_obj_table_pen_mm:.1f}mm' if isinstance(b.max_obj_table_pen_mm, (int, float)) else UNMEASURED
            drift_s = format_drift_summary(b.wrist_pos_drift_mm, b.wrist_rot_drift_deg, b.joint_drift_deg)
            force_s = format_force_summary(b.wrist_max_force_n, b.palm_table_max_force_n, b.wrist_max_torque_nm)
            smooth_s = format_smoothness_summary(b.smoothness)
            diag_s = format_diagnostics_summary(b.metrics.get('diagnostics'))
            contacts = format_contact_telemetry_summary(b.contact_telemetry)
            extra = ''.join(f' {s}' for s in (drift_s, force_s, smooth_s, diag_s, contacts) if s)
            b_s = f'best={b.cid!r} valid={b.max_valid_time_s:.6f}s self_pen={sp} obj_tbl_pen={tp}{extra}'
        return f"BatchResult(ref={self.batch_ref!r}, native, n={self.n_unique}/{self.n_requested} unique, qual={len(self.qualified)}/{self.n_unique}, {b_s})"


def _peak_drift_text(hands: Any) -> str:
    if not isinstance(hands, Mapping):
        return UNMEASURED
    parts = []
    for side, d in hands.items():
        if not isinstance(d, Mapping):
            continue
        peaks = []
        for axis, unit in (('pos', 'mm'), ('rot', 'deg')):
            v = _finite_float_or_none(d.get(f'wrist_{axis}_drift_{unit}'))
            t = _finite_float_or_none(d.get(f'wrist_{axis}_drift_time_s'))
            value = f'{v:.1f}{unit}' if v is not None else UNMEASURED
            peaks.append(value + (f'@{t:.3f}s' if v is not None and t is not None else ''))
        side_str = str(side)
        parts.append(f"{_SHORT_HAND.get(side_str.lower(), side_str)}({','.join(peaks)})")
    return ' '.join(parts) or UNMEASURED


def _load_share_text(telemetry: Any) -> str:
    # Share of each object's integrated normal loads, distinct from contact occupancy.
    if not isinstance(telemetry, Mapping):
        return UNMEASURED
    nls = telemetry.get('normal_load_shares')
    if not isinstance(nls, Mapping):
        return UNMEASURED
    parts = []
    for obj, rec in nls.items():
        if not isinstance(rec, Mapping):
            continue
        shares = rec.get('region_shares')
        if not isinstance(shares, Mapping):
            continue
        ranked = sorted(((k, v) for k, raw in shares.items()
                         if (v := _finite_float_or_none(raw)) is not None), key=lambda kv: -kv[1])
        if not ranked:
            continue
        top = ','.join(f'{key}={val:.1%}' for key, val in ranked[:DEFAULT_EVAL_SUMMARY_MAX_ZONES])
        more = f',+{len(ranked) - DEFAULT_EVAL_SUMMARY_MAX_ZONES}' if len(ranked) > DEFAULT_EVAL_SUMMARY_MAX_ZONES else ''
        parts.append(f'{obj}({top}{more})')
    return ' '.join(parts) or UNMEASURED


def _preflight_failures_text(metrics: Any) -> str | None:
    if not isinstance(metrics, Mapping):
        return None

    def _fmt_item(item: Any) -> str:
        if isinstance(item, Mapping):
            cid = str(item.get('condition_id') or item.get('metric') or item.get('reason') or item.get('check') or item.get('name') or '?')
            val = _finite_float_or_none(item.get('value'))
            thr = _finite_float_or_none(item.get('threshold') if item.get('threshold') is not None else item.get('limit'))
            if val is not None and thr is not None:
                cmp_raw = str(item.get('comparison') or '').strip().lower()
                if cmp_raw in ('le', '<='):
                    op = '>'
                elif cmp_raw in ('lt', '<'):
                    op = '>='
                elif cmp_raw in ('ge', '>='):
                    op = '<'
                elif cmp_raw in ('gt', '>'):
                    op = '<='
                else:
                    op = 'vs'
                return f'{cid}({val:.2f}{op}{thr:.2f})'
            return cid
        return str(item)[:48]

    def _coerce_items(raw: Any) -> list[Any]:
        if raw is None or isinstance(raw, (bool, np.bool_)):
            return []
        if isinstance(raw, np.ndarray):
            if raw.size == 0 or raw.dtype.kind == 'b':
                return []
            if raw.ndim == 0:
                return _coerce_items(raw.item())
            return [x for x in raw.reshape(-1).tolist() if x is not None and not isinstance(x, (bool, np.bool_)) and x != '']
        if raw == '' or raw == () or raw == []:
            return []
        if isinstance(raw, (list, tuple)):
            return list(raw)
        if isinstance(raw, Mapping) or isinstance(raw, str):
            return [raw]
        return [raw]

    out_parts: list[str] = []
    pf_items = _coerce_items(metrics.get('final_review_preflight_failures'))
    if pf_items:
        tags = [_fmt_item(it) for it in pf_items[:4]]
        more = f',+{len(pf_items) - 4}' if len(pf_items) > 4 else ''
        out_parts.append(f"preflight_fail=[{','.join(tags)}{more}]")
    unk_items = _coerce_items(metrics.get('final_review_preflight_unknowns'))
    if unk_items:
        utags = [_fmt_item(it) for it in unk_items[:3]]
        umore = f',+{len(unk_items) - 3}' if len(unk_items) > 3 else ''
        out_parts.append(f"preflight_unknown=[{','.join(utags)}{umore}]")
    pf_err = metrics.get('final_review_preflight_error')
    pf_err_s = str(pf_err).strip() if pf_err is not None else ''
    if pf_err_s:
        out_parts.append(f"preflight_err={pf_err_s[:64]}")
    return ' '.join(out_parts) if out_parts else None


def format_eval_summary(batch: BatchResult) -> str:
    """Describe only this native batch. No history lookup, extra simulation or re-ranking."""
    row = batch.best
    head = f'[eval] ref={batch.batch_ref} best={row.cid if row else "none"} qual={len(batch.qualified)}/{batch.n_unique}'
    if row is None:
        return head
    slice_tel = row.slice_telemetry if isinstance(row.slice_telemetry, Mapping) else {}
    video = slice_tel.get('wrist_drift_vs_video')
    smooth = format_smoothness_summary(row.smoothness, include_p99=True) or f'smooth={UNMEASURED}'
    mvt = _finite_float_or_none(row.max_valid_time_s)
    valid_s = f'{mvt:.6f}s' if mvt is not None else UNMEASURED
    w_frc = row.wrist_max_force_n if row.wrist_max_force_n != UNMEASURED else slice_tel.get('wrist_max_force_n', UNMEASURED)
    w_trq = row.wrist_max_torque_nm if row.wrist_max_torque_nm != UNMEASURED else slice_tel.get('wrist_max_torque_nm', UNMEASURED)
    pt_frc = row.palm_table_max_force_n if row.palm_table_max_force_n != UNMEASURED else slice_tel.get('palm_table_max_force_n', UNMEASURED)
    force_s = format_force_summary(w_frc, pt_frc, w_trq)
    pf_s = _preflight_failures_text(row.metrics)
    diag_s = format_diagnostics_summary(row.metrics.get('diagnostics')) if isinstance(row.metrics, Mapping) else None
    parts = [
        head, f'valid={valid_s} fail={format_failure(row)}',
        *([pf_s] if pf_s else []),
        *([force_s] if force_s else []),
        f'video_peak={_peak_drift_text(video)}', f'stage3_peak={_peak_drift_text(row.drift_by_hand)}',
        smooth,
        *([diag_s] if diag_s else []),
        f'load_share={_load_share_text(row.contact_telemetry)}',
        f'contact_fraction={format_finger_contact_ratios(row.finger_contact_ratios)}',
    ]
    # Bound unusually large multi-object summaries. All values remain available on the row.
    text = ' '.join(' '.join(part.split()) for part in parts)
    if len(text) <= DEFAULT_EVAL_SUMMARY_MAX_CHARS:
        return text
    return text[:DEFAULT_EVAL_SUMMARY_TRUNCATE_CHARS] + ' … (truncated, inspect row)'


__all__ = [
    'BatchResult',
    'DEFAULT_EVAL_SUMMARY_MAX_CHARS',
    'DEFAULT_EVAL_SUMMARY_MAX_ZONES',
    'DEFAULT_EVAL_SUMMARY_TRUNCATE_CHARS',
    'RolloutResult',
    'UNMEASURED',
    '_rank_rollout_key',
    'format_contact_telemetry_summary',
    'format_drift_summary',
    'format_eval_summary',
    'format_failure',
    'format_finger_contact_ratios',
    'format_force_summary',
    'format_smoothness_summary',
    'freeze_readonly',
    'resolve_failure_info',
    'unfreeze_for_json',
]
