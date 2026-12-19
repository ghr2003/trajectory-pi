"""Per-channel evidence provenance and compact preflight summary across RGB and mocap frontends.

Provides transparent, task-agnostic provenance across five observation channels:
  1. object_pose
  2. hand_keypoints
  3. contact
  4. support_surface
  5. video_frames

Never fabricates missing measurements: unrecorded channels are marked explicitly
as 'unknown', inferred contact is never labeled as measured ground truth, and
synthetic virtual-camera renders are distinguished explicitly from real camera footage.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

EVIDENCE_PROVENANCE_SCHEMA = "evidence_channel_provenance.v1"
EVIDENCE_PREFLIGHT_SCHEMA = "evidence_preflight.v1"

CHANNEL_NAMES: tuple[str, ...] = (
    "object_pose",
    "hand_keypoints",
    "contact",
    "support_surface",
    "video_frames",
)

PROXIMITY_PROVENANCE_TOKENS: tuple[str, ...] = (
    "proximity",
    "geometric",
    "derived",
    "distance",
    "inferred",
    "threshold",
)

UNMEASURED_CONTACT_PROVENANCE_TOKENS: tuple[str, ...] = (
    "unmeasured",
    "not_available",
    "unknown",
)

_NON_MEASURED_SUPPORT_TOKENS: tuple[str, ...] = (
    "derived",
    "inferred",
    "estimated",
    "fallback",
    "lowest_observed",
    "override",
    "prior",
)


def _is_positive_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _to_python_nested(mask: Any) -> Any:
    if hasattr(mask, "tolist"):
        return mask.tolist()
    return mask


def _as_bool_1d(mask: Any) -> list[bool]:
    if mask is None:
        return []
    raw = _to_python_nested(mask)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Expected 1D sequence for valid_mask, got {type(mask).__name__}")
    out: list[bool] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            raise ValueError("compute_anomaly_intervals expects a 1D per-frame validity mask")
        out.append(bool(item))
    return out


def compute_anomaly_intervals(
    valid_mask: Any,
    *,
    fps: float | None = None,
    reason: str = "missing_or_invalid",
    max_intervals: int = 12,
) -> list[dict[str, Any]]:
    """Return contiguous [start_frame, end_frame] runs where valid_mask is False."""
    flags = _as_bool_1d(valid_mask)
    if not flags:
        return []
    has_fps = _is_positive_finite(fps)
    fps_val = float(fps) if has_fps else None
    intervals: list[dict[str, Any]] = []
    n = len(flags)
    idx = 0
    while idx < n:
        if flags[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n and not flags[end + 1]:
            end += 1
        row: dict[str, Any] = {
            "start_frame": int(idx),
            "end_frame": int(end),
            "frame_count": int(end - idx + 1),
            "reason": str(reason),
        }
        if fps_val is not None:
            row["start_s"] = round(float(idx) / fps_val, 4)
            row["end_s"] = round(float(end) / fps_val, 4)
        intervals.append(row)
        idx = end + 1
    if max_intervals is not None and max_intervals >= 0:
        return intervals[: int(max_intervals)]
    return intervals


def is_proximity_derived_contact_provenance(upstream_contact_provenance: Any) -> bool:
    """Return True if an upstream contact provenance string indicates geometric/proximity derivation."""
    if not isinstance(upstream_contact_provenance, str) or not upstream_contact_provenance.strip():
        return False
    lowered = upstream_contact_provenance.lower()
    return any(token in lowered for token in PROXIMITY_PROVENANCE_TOKENS)


def is_unmeasured_contact_provenance(upstream_contact_provenance: Any) -> bool:
    """Return True if an upstream contact provenance string explicitly declares unmeasured contact."""
    if not isinstance(upstream_contact_provenance, str) or not upstream_contact_provenance.strip():
        return False
    lowered = upstream_contact_provenance.lower()
    return any(token in lowered for token in UNMEASURED_CONTACT_PROVENANCE_TOKENS)


def classify_mocap_contact_provenance(
    *,
    has_label: bool,
    upstream_contact_provenance: str | None = None,
) -> dict[str, Any]:
    """Classify mocap hand-object contact provenance honestly without mislabeling inferred contact."""
    raw_up = (
        upstream_contact_provenance.strip()
        if isinstance(upstream_contact_provenance, str) and upstream_contact_provenance.strip()
        else None
    )
    if not has_label:
        return {
            "channel_source": "mocap_distance_inferred_25mm",
            "hint_evidence": "distance_inferred_contact_25mm",
            "measured": False,
            "trust_tier": "geometric_inferred",
            "region_assignment": "geometric_proximity_inferred",
            "upstream_contact_provenance": raw_up,
            "summary_prefix": "Distance-inferred contact (<=25mm)",
            "notes": (
                "Contact presence inferred from 25mm hand-to-object surface distance "
                "(no attributed clip contact labels); anatomical region assignment is "
                "geometric_proximity_inferred."
            ),
        }
    if is_unmeasured_contact_provenance(raw_up):
        return {
            "channel_source": "mocap_upstream_unmeasured",
            "hint_evidence": "clip_contact_proximity_derived",
            "measured": False,
            "trust_tier": "unmeasured",
            "region_assignment": "geometric_proximity_inferred",
            "upstream_contact_provenance": raw_up,
            "summary_prefix": f"Unmeasured clip contact ({raw_up})",
            "notes": (
                f"Upstream clip contact provenance is explicitly unmeasured ({raw_up}), "
                "not tactile/force sensor ground truth; exact contact onset/release timing "
                "must be verified visually against Real RGB."
            ),
        }
    if is_proximity_derived_contact_provenance(raw_up):
        return {
            "channel_source": "mocap_upstream_proximity_derived",
            "hint_evidence": "clip_contact_proximity_derived",
            "measured": False,
            "trust_tier": "geometric_inferred",
            "region_assignment": "geometric_proximity_inferred",
            "upstream_contact_provenance": raw_up,
            "summary_prefix": f"Proximity-derived clip contact ({raw_up})",
            "notes": (
                f"Upstream clip contact array was geometrically derived ({raw_up}), "
                "not measured by tactile/force sensors; anatomical region assignment "
                "is geometric_proximity_inferred."
            ),
        }
    return {
        "channel_source": "mocap_labeled_contact",
        "hint_evidence": "mocap_labeled_contact_region_inferred",
        "measured": True,
        "trust_tier": "labeled_mocap",
        "region_assignment": "geometric_proximity_inferred",
        "upstream_contact_provenance": raw_up,
        "summary_prefix": "Mocap-labeled contact (region geometrically inferred)",
        "notes": (
            "Clip provides labeled hand-object contact presence; anatomical region "
            "assignment is geometric_proximity_inferred rather than per-region force measurement."
        ),
    }


def _stats_from_mask(
    valid_1d: list[bool] | None,
    *,
    total_frames: int | None,
    fps: float | None,
    reason: str,
    max_intervals: int,
) -> tuple[int | None, int | None, float | None, list[dict[str, Any]]]:
    if valid_1d is not None:
        total = len(valid_1d)
        valid_count = sum(1 for flag in valid_1d if flag)
        ratio = round(valid_count / total, 4) if total > 0 else None
        intervals = compute_anomaly_intervals(valid_1d, fps=fps, reason=reason, max_intervals=max_intervals)
        return valid_count, total, ratio, intervals
    t_int = int(total_frames) if isinstance(total_frames, int) and not isinstance(total_frames, bool) and total_frames >= 0 else None
    return None, t_int, None, []


def _extract_2d_object_mask(mask: Any) -> tuple[list[bool] | None, list[list[bool]] | None]:
    """Normalize 1D (N,) or 2D (M, N) object validity mask -> (all_valid_1d, per_row_2d)."""
    if mask is None:
        return None, None
    raw = _to_python_nested(mask)
    if not isinstance(raw, (list, tuple)) or not raw:
        return [], None
    if not isinstance(raw[0], (list, tuple)):
        return [bool(v) for v in raw], None
    rows = [[bool(v) for v in row] for row in raw]
    n_frames = len(rows[0])
    if any(len(row) != n_frames for row in rows):
        raise ValueError("object_valid_mask rows must all share the same frame count")
    agg = [all(row[t] for row in rows) for t in range(n_frames)]
    return agg, rows


def _extract_hand_masks(
    mask: Any,
    *,
    hand_sides: Sequence[str] | None,
) -> tuple[list[bool] | None, list[list[bool]] | None]:
    """Normalize 1D (N,), 2D (H, N), or 3D (N, H, J) hand validity mask -> (all_valid_1d, per_hand_2d)."""
    if mask is None:
        return None, None
    raw = _to_python_nested(mask)
    if not isinstance(raw, (list, tuple)) or not raw:
        return [], None
    first = raw[0]
    if not isinstance(first, (list, tuple)):
        return [bool(v) for v in raw], None
    if first and isinstance(first[0], (list, tuple)):
        # 3D (N, H, J) layout (e.g., canonical hands_valid_21).
        n_frames = len(raw)
        n_hands = len(first)
        per_hand: list[list[bool]] = [[] for _ in range(n_hands)]
        for t in range(n_frames):
            frame_hands = raw[t]
            for h in range(n_hands):
                per_hand[h].append(all(bool(j) for j in frame_hands[h]))
        agg = [all(per_hand[h][t] for h in range(n_hands)) for t in range(n_frames)]
        return agg, per_hand
    # 2D (H, N) layout.
    rows = [[bool(v) for v in row] for row in raw]
    if hand_sides is not None and len(rows) != len(hand_sides) and rows and len(rows[0]) == len(hand_sides):
        # Handle transposed (N, H) defensively when hand_sides disambiguates orientation.
        n_frames = len(rows)
        n_hands = len(hand_sides)
        rows = [[rows[t][h] for t in range(n_frames)] for h in range(n_hands)]
    n_frames = len(rows[0]) if rows else 0
    if any(len(row) != n_frames for row in rows):
        raise ValueError("hands_valid_mask rows must all share the same frame count")
    agg = [all(row[t] for row in rows) for t in range(n_frames)]
    return agg, rows


def _infer_mocap_support_measured(support_source: str) -> tuple[bool, str]:
    lowered = support_source.lower()
    if any(token in lowered for token in _NON_MEASURED_SUPPORT_TOKENS):
        return False, "geometric_inferred"
    return True, "calibrated_mocap_plane"


def build_channel_provenance(
    *,
    modality: str = "unknown",
    total_frames: int | None = None,
    fps: float | None = None,
    object_valid_mask: Any = None,
    object_ids: Sequence[str] | None = None,
    object_pose_source: str | None = None,
    object_pose_measured: bool | str | None = None,
    object_pose_trust_tier: str | None = None,
    object_pose_notes: str | None = None,
    object_pose_anomaly_reason: str | None = None,
    hands_valid_mask: Any = None,
    hand_sides: Sequence[str] | None = None,
    hand_keypoints_source: str | None = None,
    hand_keypoints_measured: bool | str | None = None,
    hand_keypoints_trust_tier: str | None = None,
    hand_keypoints_notes: str | None = None,
    hand_keypoints_anomaly_reason: str | None = None,
    contact_has_label: bool = False,
    contact_valid_mask: Any = None,
    upstream_contact_provenance: str | None = None,
    contact_source: str | None = None,
    contact_measured: bool | str | None = None,
    contact_trust_tier: str | None = None,
    contact_region_assignment: str | None = None,
    contact_notes: str | None = None,
    support_surface_source: str | None = None,
    support_surface_measured: bool | str | None = None,
    support_surface_trust_tier: str | None = None,
    support_plane_observed: bool | None = None,
    support_surface_details: Mapping[str, Any] | None = None,
    support_surface_notes: str | None = None,
    video_capture_source: str | None = None,
    synthetic_render: bool | None = None,
    renderer_backend: str | None = None,
    encoder_backend: str | None = None,
    virtual_camera_derived_from: str | None = None,
    video_valid_mask: Any = None,
    video_notes: str | None = None,
    real_rgb_views: Sequence[Mapping[str, Any]] | None = None,
    frame_mapping_mode: str | None = None,
    synthetic_companion_video: Mapping[str, Any] | str | None = None,
    max_intervals: int = 12,
) -> dict[str, Any]:
    """Build the unified 5-channel evidence provenance block shared by RGB and mocap frontends."""
    mod = modality if modality in ("rgb", "mocap", "unknown") else "unknown"

    obj_agg, obj_rows = _extract_2d_object_mask(object_valid_mask)
    hand_agg, hand_rows = _extract_hand_masks(hands_valid_mask, hand_sides=hand_sides)
    contact_agg = _as_bool_1d(contact_valid_mask) if contact_valid_mask is not None else None
    video_agg = _as_bool_1d(video_valid_mask) if video_valid_mask is not None else None

    inferred_total = total_frames
    if inferred_total is None:
        for seq in (obj_agg, hand_agg, contact_agg, video_agg):
            if seq is not None and len(seq) > 0:
                inferred_total = len(seq)
                break

    # 1. object_pose
    if mod == "mocap":
        op_source = object_pose_source or "mocap_metric_pose"
        op_trust = object_pose_trust_tier or "measured_mocap"
        op_measured: bool | str = True if object_pose_measured is None else object_pose_measured
        op_reason = object_pose_anomaly_reason or "invalid_pose_filled"
        op_notes = object_pose_notes or (
            "Metric 3D object poses from mocap clip; invalid frames in anomaly_intervals "
            "were filled with nearest valid poses."
        )
    elif mod == "rgb":
        op_source = object_pose_source or "monocular_rgb_joint_fit"
        op_trust = object_pose_trust_tier or "monocular_rgb_estimated"
        op_measured = False if object_pose_measured is None else object_pose_measured
        op_reason = object_pose_anomaly_reason or "unobserved_object_frame"
        op_notes = object_pose_notes or (
            "Monocular RGB joint-fit object pose estimate with unverified metric scale; "
            "unobserved frames are interpolated/regularized."
        )
    else:
        op_source = object_pose_source or "unknown"
        op_trust = object_pose_trust_tier or "unknown"
        op_measured = "unknown" if object_pose_measured is None else object_pose_measured
        op_reason = object_pose_anomaly_reason or "missing_or_invalid"
        op_notes = object_pose_notes or "Object pose provenance not recorded."

    op_valid, op_total, op_ratio, op_anoms = _stats_from_mask(
        obj_agg, total_frames=inferred_total, fps=fps, reason=op_reason, max_intervals=max_intervals
    )
    object_pose_ch: dict[str, Any] = {
        "source": op_source,
        "trust_tier": op_trust,
        "measured": op_measured,
        "valid_frame_count": op_valid,
        "total_frame_count": op_total,
        "valid_ratio": op_ratio,
        "anomaly_intervals": op_anoms,
        "notes": op_notes,
    }
    if obj_rows is not None and object_ids is not None and len(obj_rows) == len(object_ids):
        per_object: dict[str, Any] = {}
        for oid, row in zip(object_ids, obj_rows):
            vc, tc, vr, ai = _stats_from_mask(
                row, total_frames=inferred_total, fps=fps, reason=op_reason, max_intervals=max_intervals
            )
            per_object[str(oid)] = {
                "valid_frame_count": vc,
                "total_frame_count": tc,
                "valid_ratio": vr,
                "anomaly_intervals": ai,
            }
        object_pose_ch["per_object"] = per_object

    # 2. hand_keypoints
    if mod == "mocap":
        hk_source = hand_keypoints_source or "mocap_canonical_keypoints"
        hk_trust = hand_keypoints_trust_tier or "measured_mocap"
        hk_measured: bool | str = True if hand_keypoints_measured is None else hand_keypoints_measured
        hk_reason = hand_keypoints_anomaly_reason or "invalid_hand_keypoint_frame"
        hk_notes = hand_keypoints_notes or "Canonical 21-point 3D hand keypoints from mocap clip."
    elif mod == "rgb":
        hk_source = hand_keypoints_source or "monocular_rgb_hand_estimator"
        hk_trust = hand_keypoints_trust_tier or "monocular_rgb_estimated"
        hk_measured = False if hand_keypoints_measured is None else hand_keypoints_measured
        hk_reason = hand_keypoints_anomaly_reason or "missing_hand_detection"
        hk_notes = hand_keypoints_notes or (
            "Monocular RGB 3D hand keypoint estimate subject to occlusion and depth ambiguity."
        )
    else:
        hk_source = hand_keypoints_source or "unknown"
        hk_trust = hand_keypoints_trust_tier or "unknown"
        hk_measured = "unknown" if hand_keypoints_measured is None else hand_keypoints_measured
        hk_reason = hand_keypoints_anomaly_reason or "missing_or_invalid"
        hk_notes = hand_keypoints_notes or "Hand keypoint provenance not recorded."

    hk_valid, hk_total, hk_ratio, hk_anoms = _stats_from_mask(
        hand_agg, total_frames=inferred_total, fps=fps, reason=hk_reason, max_intervals=max_intervals
    )
    hand_keypoints_ch: dict[str, Any] = {
        "source": hk_source,
        "trust_tier": hk_trust,
        "measured": hk_measured,
        "valid_frame_count": hk_valid,
        "total_frame_count": hk_total,
        "valid_ratio": hk_ratio,
        "anomaly_intervals": hk_anoms,
        "notes": hk_notes,
    }
    if hand_rows is not None and hand_sides is not None and len(hand_rows) == len(hand_sides):
        per_hand: dict[str, Any] = {}
        for side, row in zip(hand_sides, hand_rows):
            vc, tc, vr, ai = _stats_from_mask(
                row, total_frames=inferred_total, fps=fps, reason=hk_reason, max_intervals=max_intervals
            )
            per_hand[str(side)] = {
                "valid_frame_count": vc,
                "total_frame_count": tc,
                "valid_ratio": vr,
                "anomaly_intervals": ai,
            }
        hand_keypoints_ch["per_hand"] = per_hand

    # 3. contact
    contact_extra: dict[str, Any] = {}
    if mod == "mocap":
        cinfo = classify_mocap_contact_provenance(
            has_label=bool(contact_has_label),
            upstream_contact_provenance=upstream_contact_provenance,
        )
        c_source = contact_source or cinfo["channel_source"]
        c_trust = contact_trust_tier or cinfo["trust_tier"]
        c_measured: bool | str = cinfo["measured"] if contact_measured is None else contact_measured
        c_region = contact_region_assignment or "geometric_proximity_inferred"
        c_notes = contact_notes or cinfo["notes"]
        contact_extra["region_assignment"] = c_region
        contact_extra["upstream_contact_provenance"] = cinfo["upstream_contact_provenance"]
        if contact_agg is not None:
            c_valid, c_total, c_ratio, c_anoms = _stats_from_mask(
                contact_agg,
                total_frames=inferred_total,
                fps=fps,
                reason="unlabeled_contact_frame",
                max_intervals=max_intervals,
            )
        elif contact_has_label and isinstance(inferred_total, int) and inferred_total >= 0:
            c_valid, c_total = inferred_total, inferred_total
            c_ratio = 1.0 if inferred_total > 0 else None
            c_anoms = []
        else:
            c_total = inferred_total if isinstance(inferred_total, int) and inferred_total >= 0 else None
            c_valid = 0 if c_total is not None else None
            c_ratio = 0.0 if (c_total is not None and c_total > 0) else None
            c_anoms = []
    elif mod == "rgb":
        c_source = contact_source or "unmeasured_rgb_visual_hint"
        c_trust = contact_trust_tier or "unmeasured_visual_hint"
        c_measured = False if contact_measured is None else contact_measured
        c_region = contact_region_assignment or "unmeasured_rgb_visual_hint"
        c_notes = contact_notes or (
            "Contact is unmeasured in monocular RGB; hand/object phase hints are visual cues only."
        )
        contact_extra["region_assignment"] = c_region
        c_total = inferred_total if isinstance(inferred_total, int) and inferred_total >= 0 else None
        c_valid = 0 if c_total is not None else None
        c_ratio = 0.0 if (c_total is not None and c_total > 0) else None
        c_anoms = []
    else:
        c_source = contact_source or "unknown"
        c_trust = contact_trust_tier or "unknown"
        c_measured = "unknown" if contact_measured is None else contact_measured
        c_region = contact_region_assignment or "unknown"
        c_notes = contact_notes or "Contact provenance not recorded."
        contact_extra["region_assignment"] = c_region
        c_valid, c_total, c_ratio, c_anoms = _stats_from_mask(
            contact_agg,
            total_frames=inferred_total,
            fps=fps,
            reason="missing_or_invalid",
            max_intervals=max_intervals,
        )

    contact_ch: dict[str, Any] = {
        "source": c_source,
        "trust_tier": c_trust,
        "measured": c_measured,
        "valid_frame_count": c_valid,
        "total_frame_count": c_total,
        "valid_ratio": c_ratio,
        "anomaly_intervals": c_anoms,
        "notes": c_notes,
        **contact_extra,
    }

    # 4. support_surface
    ss_total = inferred_total if isinstance(inferred_total, int) and inferred_total >= 0 else None
    if mod == "mocap":
        if isinstance(support_surface_source, str) and support_surface_source.strip():
            raw_ss = support_surface_source.strip()
            ss_source = raw_ss if raw_ss.startswith("mocap_support_height_") else f"mocap_support_height_{raw_ss}"
            inferred_ss_measured, inferred_ss_tier = _infer_mocap_support_measured(raw_ss)
            ss_measured: bool | str = inferred_ss_measured if support_surface_measured is None else support_surface_measured
            ss_trust = support_surface_trust_tier or inferred_ss_tier
            ss_valid = ss_total
            ss_ratio = 1.0 if (ss_total is not None and ss_total > 0) else None
            ss_notes = support_surface_notes or (
                f"Mocap support plane height resolved from {raw_ss}; world coordinates shifted to z=0."
            )
        else:
            ss_source = "unknown"
            ss_measured = "unknown" if support_surface_measured is None else support_surface_measured
            ss_trust = support_surface_trust_tier or "unknown"
            ss_valid = None
            ss_ratio = None
            ss_notes = support_surface_notes or "Mocap support surface source not recorded."
    elif mod == "rgb":
        if support_plane_observed is True or (
            isinstance(support_surface_source, str) and support_surface_source == "reviewed_rgb_plane_fit"
        ):
            ss_source = support_surface_source or "reviewed_rgb_plane_fit"
            ss_measured = False if support_surface_measured is None else support_surface_measured
            ss_trust = support_surface_trust_tier or "monocular_rgb_estimated"
            ss_valid = ss_total
            ss_ratio = 1.0 if (ss_total is not None and ss_total > 0) else None
            ss_notes = support_surface_notes or (
                "Support plane estimated from monocular RGB static-point plane consensus."
            )
        elif support_plane_observed is False or (
            isinstance(support_surface_source, str) and support_surface_source == "gravity_camera_prior_only"
        ):
            ss_source = support_surface_source or "gravity_camera_prior_only"
            ss_measured = False if support_surface_measured is None else support_surface_measured
            ss_trust = support_surface_trust_tier or "prior_only"
            ss_valid = 0 if ss_total is not None else None
            ss_ratio = 0.0 if (ss_total is not None and ss_total > 0) else None
            ss_notes = support_surface_notes or (
                "No observed RGB support plane; world vertical gauge relies on camera gravity prior only."
            )
        else:
            ss_source = support_surface_source or "unknown"
            ss_measured = "unknown" if support_surface_measured is None else support_surface_measured
            ss_trust = support_surface_trust_tier or "unknown"
            ss_valid = None
            ss_ratio = None
            ss_notes = support_surface_notes or "Support surface provenance not recorded."
    else:
        ss_source = support_surface_source or "unknown"
        ss_measured = "unknown" if support_surface_measured is None else support_surface_measured
        ss_trust = support_surface_trust_tier or "unknown"
        ss_valid = None
        ss_ratio = None
        ss_notes = support_surface_notes or "Support surface provenance not recorded."

    support_surface_ch: dict[str, Any] = {
        "source": ss_source,
        "trust_tier": ss_trust,
        "measured": ss_measured,
        "valid_frame_count": ss_valid,
        "total_frame_count": ss_total,
        "valid_ratio": ss_ratio,
        "anomaly_intervals": [],
        "notes": ss_notes,
    }
    if isinstance(support_surface_details, Mapping):
        for k, v in support_surface_details.items():
            if k not in support_surface_ch and v is not None:
                support_surface_ch[str(k)] = v

    # 5. video_frames
    vf_extra: dict[str, Any] = {}
    norm_real_rgb_views: list[dict[str, Any]] = []
    if isinstance(real_rgb_views, Sequence) and not isinstance(real_rgb_views, (str, bytes)):
        for view in real_rgb_views:
            if not isinstance(view, Mapping):
                continue
            desc: dict[str, Any] = {}
            for key in (
                "view_id",
                "role",
                "resolution_wh",
                "calibration_ref",
                "workspace_fill_ratio",
                "valid_frame_count",
                "missing_frame_count",
            ):
                if key in view:
                    val = view[key]
                    if key == "resolution_wh" and isinstance(val, (list, tuple)):
                        desc[key] = [int(val[0]), int(val[1])] if len(val) == 2 else list(val)
                    else:
                        desc[key] = val
            for key, val in view.items():
                if str(key) not in desc and val is not None:
                    desc[str(key)] = val
            if desc:
                norm_real_rgb_views.append(desc)

    has_real_rgb_views = bool(norm_real_rgb_views)
    norm_mapping_mode = (
        frame_mapping_mode.strip()
        if isinstance(frame_mapping_mode, str) and frame_mapping_mode.strip()
        else None
    )
    norm_companion: dict[str, Any] | str | None = None
    if isinstance(synthetic_companion_video, Mapping):
        norm_companion = {str(k): v for k, v in synthetic_companion_video.items()}
    elif isinstance(synthetic_companion_video, str) and synthetic_companion_video.strip():
        norm_companion = synthetic_companion_video.strip()

    if mod == "mocap":
        is_real_rgb_with_mocap = (synthetic_render is False) or (
            synthetic_render is None and has_real_rgb_views
        )
        if is_real_rgb_with_mocap:
            vf_source = video_capture_source or "real_capture_rgb_video_with_mocap"
            vf_trust = "direct_observation"
            vf_measured: bool | str = True
            vf_synth: bool | str = False
            vf_extra["synthetic_render"] = False
            if renderer_backend is not None:
                vf_extra["renderer_backend"] = renderer_backend
            if encoder_backend is not None:
                vf_extra["encoder_backend"] = encoder_backend
            if has_real_rgb_views:
                vf_extra["real_rgb_views"] = norm_real_rgb_views
            if norm_mapping_mode is not None:
                vf_extra["frame_mapping_mode"] = norm_mapping_mode
            if norm_companion is not None:
                vf_extra["synthetic_companion_video"] = norm_companion
            vf_notes = video_notes or (
                "Real captured RGB camera video aligned with mocap 3D geometry."
            )
        else:
            vf_source = video_capture_source or "mocap_virtual_rerendered_video"
            vf_trust = "synthetic_visualization"
            vf_measured = False
            vf_synth = True
            vf_extra["synthetic_render"] = vf_synth
            vf_extra["renderer_backend"] = renderer_backend
            if encoder_backend is not None:
                vf_extra["encoder_backend"] = encoder_backend
            vf_extra["virtual_camera_derived_from"] = virtual_camera_derived_from or "workspace_trajectory_bounds"
            vf_notes = video_notes or (
                "Synthetic virtual-camera rerender from mocap poses and meshes, NOT real camera footage."
            )
    elif mod == "rgb":
        vf_source = video_capture_source or "real_capture_rgb_video"
        vf_trust = "direct_observation"
        vf_measured = True
        vf_synth = False if synthetic_render is None else bool(synthetic_render)
        vf_extra["synthetic_render"] = vf_synth
        if encoder_backend is not None:
            vf_extra["encoder_backend"] = encoder_backend
        if has_real_rgb_views:
            vf_extra["real_rgb_views"] = norm_real_rgb_views
        if norm_mapping_mode is not None:
            vf_extra["frame_mapping_mode"] = norm_mapping_mode
        if norm_companion is not None:
            vf_extra["synthetic_companion_video"] = norm_companion
        vf_notes = video_notes or "Real captured RGB camera video frames."
    else:
        vf_source = video_capture_source or "unknown"
        vf_trust = "unknown"
        vf_measured = "unknown"
        vf_synth = "unknown" if synthetic_render is None else bool(synthetic_render)
        vf_extra["synthetic_render"] = vf_synth
        vf_notes = video_notes or "Video capture provenance not recorded."

    if video_agg is not None:
        vf_valid, vf_total, vf_ratio, vf_anoms = _stats_from_mask(
            video_agg,
            total_frames=inferred_total,
            fps=fps,
            reason="missing_video_frame",
            max_intervals=max_intervals,
        )
    elif mod in ("rgb", "mocap") and isinstance(inferred_total, int) and inferred_total >= 0:
        vf_valid, vf_total = inferred_total, inferred_total
        vf_ratio = 1.0 if inferred_total > 0 else None
        vf_anoms = []
    else:
        vf_valid = None
        vf_total = inferred_total if isinstance(inferred_total, int) and inferred_total >= 0 else None
        vf_ratio = None
        vf_anoms = []

    video_frames_ch: dict[str, Any] = {
        "source": vf_source,
        "trust_tier": vf_trust,
        "measured": vf_measured,
        "valid_frame_count": vf_valid,
        "total_frame_count": vf_total,
        "valid_ratio": vf_ratio,
        "anomaly_intervals": vf_anoms,
        "notes": vf_notes,
        **vf_extra,
    }

    return {
        "schema": EVIDENCE_PROVENANCE_SCHEMA,
        "modality": mod,
        "channels": {
            "object_pose": object_pose_ch,
            "hand_keypoints": hand_keypoints_ch,
            "contact": contact_ch,
            "support_surface": support_surface_ch,
            "video_frames": video_frames_ch,
        },
    }


def _compact_channel(ch: Mapping[str, Any] | None, *, preview_limit: int = 3) -> dict[str, Any]:
    if not isinstance(ch, Mapping):
        return {
            "source": "unknown",
            "measured": "unknown",
            "valid_ratio": None,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
    raw_anoms = ch.get("anomaly_intervals")
    anoms = [a for a in raw_anoms if isinstance(a, Mapping)] if isinstance(raw_anoms, list) else []
    preview: list[list[int]] = []
    for item in anoms[: max(0, int(preview_limit))]:
        sf = item.get("start_frame")
        ef = item.get("end_frame")
        if isinstance(sf, int) and not isinstance(sf, bool) and isinstance(ef, int) and not isinstance(ef, bool):
            preview.append([sf, ef])
    vr = ch.get("valid_ratio")
    vr_clean = round(float(vr), 4) if isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr)) else None
    measured = ch.get("measured", "unknown")
    if not isinstance(measured, bool) and measured != "unknown":
        measured = "unknown"
    src = ch.get("source")
    src_str = str(src).strip() if isinstance(src, str) and src.strip() else "unknown"
    return {
        "source": src_str,
        "measured": measured,
        "valid_ratio": vr_clean,
        "anomaly_interval_count": len(anoms),
        "anomaly_intervals_preview": preview,
    }


def _infer_legacy_provenance(
    manifest_doc: Mapping[str, Any] | None,
    request_doc: Mapping[str, Any] | None,
    source_doc: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Infer truthful partial provenance from legacy manifests/requests, marking unrecorded fields 'unknown'."""
    m = manifest_doc if isinstance(manifest_doc, Mapping) else {}
    req = request_doc if isinstance(request_doc, Mapping) else {}
    src = source_doc if isinstance(source_doc, Mapping) else {}
    m_source = m.get("source") if isinstance(m.get("source"), Mapping) else {}
    mocap_prov = m.get("mocap_provenance") if isinstance(m.get("mocap_provenance"), Mapping) else None
    ref_sum = m.get("reference_summary") if isinstance(m.get("reference_summary"), Mapping) else {}

    total_frames = m_source.get("frame_count")
    if not (isinstance(total_frames, int) and not isinstance(total_frames, bool) and total_frames > 0):
        sf = ref_sum.get("source_frames")
        total_frames = sf if (isinstance(sf, int) and not isinstance(sf, bool) and sf > 0) else None

    is_mocap = (
        m.get("input_source_mode") == "optional_mocap_frontend"
        or mocap_prov is not None
        or m_source.get("video_capture_source") == "mocap_virtual_rerendered_video"
        or src.get("video_capture_source") == "mocap_virtual_rerendered_video"
    )
    is_legacy_rgb = (
        not is_mocap
        and (
            m.get("schema") == "video_only_frontend_manifest_v1"
            or m_source.get("video_capture_source") == "real_capture_rgb_video"
            or src.get("video_capture_source") == "real_capture_rgb_video"
        )
    )

    channels: dict[str, dict[str, Any]] = {
        name: _compact_channel(None) for name in CHANNEL_NAMES
    }

    if is_mocap:
        modality = "mocap"
        synth_flag = m_source.get("synthetic_render")
        if synth_flag is None and mocap_prov is not None:
            synth_flag = mocap_prov.get("synthetic_render")
        synthetic_video: bool | str = True if synth_flag is None else bool(synth_flag)
        default_mocap_video_src = (
            "real_capture_rgb_video_with_mocap"
            if synthetic_video is False
            else "mocap_virtual_rerendered_video"
        )
        video_capture_source = (
            m_source.get("video_capture_source")
            or (mocap_prov or {}).get("video_capture_source")
            or default_mocap_video_src
        )

        obj_ratio = None
        obs_counts = ref_sum.get("observed_object_frames")
        if isinstance(obs_counts, list) and obs_counts and total_frames:
            numeric = [c for c in obs_counts if isinstance(c, (int, float)) and not isinstance(c, bool)]
            if numeric:
                obj_ratio = round(min(numeric) / float(total_frames), 4)
        hand_ratio = None
        solved_h = ref_sum.get("solved_hand_frames")
        if isinstance(solved_h, (int, float)) and not isinstance(solved_h, bool) and total_frames:
            hand_ratio = round(float(solved_h) / float(total_frames), 4)

        channels["object_pose"] = {
            "source": "mocap_metric_pose",
            "measured": True,
            "valid_ratio": obj_ratio,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        channels["hand_keypoints"] = {
            "source": "mocap_canonical_keypoints",
            "measured": True,
            "valid_ratio": hand_ratio,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        if mocap_prov is not None:
            up_cp = mocap_prov.get("upstream_contact_provenance")
            contact_rec = mocap_prov.get("mocap_contact_npz")
            if contact_rec is None and "mocap_contact_npz" in mocap_prov:
                channels["contact"] = {
                    "source": "mocap_distance_inferred_25mm",
                    "measured": False,
                    "valid_ratio": 0.0 if total_frames else None,
                    "anomaly_interval_count": 0,
                    "anomaly_intervals_preview": [],
                }
            elif up_cp is not None:
                cinfo = classify_mocap_contact_provenance(
                    has_label=contact_rec is not None,
                    upstream_contact_provenance=str(up_cp),
                )
                channels["contact"] = {
                    "source": cinfo["channel_source"],
                    "measured": cinfo["measured"],
                    "valid_ratio": (1.0 if contact_rec is not None else 0.0) if total_frames else None,
                    "anomaly_interval_count": 0,
                    "anomaly_intervals_preview": [],
                }
            ss_raw = mocap_prov.get("support_plane_source")
            if isinstance(ss_raw, str) and ss_raw.strip():
                ss_measured, _ = _infer_mocap_support_measured(ss_raw.strip())
                channels["support_surface"] = {
                    "source": f"mocap_support_height_{ss_raw.strip()}",
                    "measured": ss_measured,
                    "valid_ratio": 1.0 if total_frames else None,
                    "anomaly_interval_count": 0,
                    "anomaly_intervals_preview": [],
                }
        channels["video_frames"] = {
            "source": str(video_capture_source),
            "measured": (not synthetic_video) if isinstance(synthetic_video, bool) else False,
            "valid_ratio": 1.0 if total_frames else None,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        return {
            "modality": modality,
            "video_capture_source": str(video_capture_source),
            "synthetic_video": synthetic_video,
            "channels": channels,
        }

    if is_legacy_rgb:
        modality = "rgb"
        video_capture_source = m_source.get("video_capture_source") or src.get("video_capture_source") or "real_capture_rgb_video"
        synth_raw = m_source.get("synthetic_render")
        if synth_raw is None:
            synth_raw = src.get("synthetic_render")
        synthetic_video = False if synth_raw is None else bool(synth_raw)

        obj_ratio = None
        obs_counts = ref_sum.get("observed_object_frames")
        if isinstance(obs_counts, list) and obs_counts and total_frames:
            numeric = [c for c in obs_counts if isinstance(c, (int, float)) and not isinstance(c, bool)]
            if numeric:
                obj_ratio = round(min(numeric) / float(total_frames), 4)
        hand_ratio = None
        solved_h = ref_sum.get("solved_hand_frames")
        if isinstance(solved_h, (int, float)) and not isinstance(solved_h, bool) and total_frames:
            hand_ratio = round(float(solved_h) / float(total_frames), 4)

        channels["object_pose"] = {
            "source": "monocular_rgb_joint_fit",
            "measured": False,
            "valid_ratio": obj_ratio,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        channels["hand_keypoints"] = {
            "source": "monocular_rgb_hand_estimator",
            "measured": False,
            "valid_ratio": hand_ratio,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        channels["contact"] = {
            "source": "unmeasured_rgb_visual_hint",
            "measured": False,
            "valid_ratio": 0.0 if total_frames else None,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        # support_surface stays 'unknown' when legacy RGB manifest did not record world_gauge source inline.
        channels["video_frames"] = {
            "source": str(video_capture_source),
            "measured": not synthetic_video,
            "valid_ratio": 1.0 if total_frames else None,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
        return {
            "modality": modality,
            "video_capture_source": str(video_capture_source),
            "synthetic_video": synthetic_video,
            "channels": channels,
        }

    # Truly unknown / minimal legacy input: report only what is explicitly recorded, rest 'unknown'.
    video_capture_source = (
        m_source.get("video_capture_source")
        or src.get("video_capture_source")
        or "unknown"
    )
    synth_val = m_source.get("synthetic_render")
    if synth_val is None:
        synth_val = src.get("synthetic_render")
    synthetic_video = "unknown" if synth_val is None else bool(synth_val)
    if video_capture_source != "unknown":
        channels["video_frames"]["source"] = str(video_capture_source)
        if isinstance(synthetic_video, bool):
            channels["video_frames"]["measured"] = not synthetic_video
    if isinstance(req.get("contact_evidence_by_hand"), Mapping) and req["contact_evidence_by_hand"]:
        channels["contact"] = {
            "source": "unmeasured_rgb_visual_hint",
            "measured": False,
            "valid_ratio": 0.0 if total_frames else None,
            "anomaly_interval_count": 0,
            "anomaly_intervals_preview": [],
        }
    return {
        "modality": "unknown",
        "video_capture_source": str(video_capture_source),
        "synthetic_video": synthetic_video,
        "channels": channels,
    }


def _build_preflight_warnings(
    modality: str,
    synthetic_video: bool | str,
    channels: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    warnings: list[str] = []
    if synthetic_video is True:
        warnings.append(
            "video_frames is a synthetic virtual render from mocap poses/meshes, not real camera footage."
        )
    contact_ch = channels.get("contact") or {}
    c_src = contact_ch.get("source")
    c_meas = contact_ch.get("measured")
    if c_meas is False:
        if c_src == "mocap_distance_inferred_25mm":
            warnings.append("contact is distance-inferred (<=25mm) with geometric region assignment, not measured.")
        elif c_src == "mocap_upstream_proximity_derived":
            warnings.append("contact is upstream proximity-derived with geometric region assignment, not measured.")
        elif c_src == "unmeasured_rgb_visual_hint":
            warnings.append("contact is unmeasured in monocular RGB (visual hints only).")
        else:
            warnings.append("contact is not directly measured.")
    elif c_meas is True and modality == "mocap":
        warnings.append("contact presence is mocap-labeled; anatomical region assignment is geometrically inferred.")

    if modality == "rgb" and (channels.get("object_pose") or {}).get("measured") is False:
        warnings.append("object_pose and hand_keypoints are monocular RGB estimates (unverified metric scale).")

    for name in CHANNEL_NAMES:
        cnt = int((channels.get(name) or {}).get("anomaly_interval_count") or 0)
        if cnt > 0:
            warnings.append(f"{name} has {cnt} invalid/missing frame interval(s).")

    unknown_channels = [
        name for name in CHANNEL_NAMES if (channels.get(name) or {}).get("source") == "unknown"
    ]
    if modality == "unknown" or unknown_channels:
        warnings.append(
            f"Unrecorded provenance ('unknown') for: {', '.join(unknown_channels) if unknown_channels else 'modality'}."
        )
    return warnings


def _serialized_byte_len(obj: Mapping[str, Any]) -> int:
    # Measure standard json.dumps byte size (strict upper bound over compact separators too).
    return len(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _enforce_max_bytes(summary: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    limit = max(256, int(max_bytes))
    if _serialized_byte_len(summary) <= limit:
        return summary

    # 1. Progressively shrink anomaly_intervals_preview.
    for keep in (2, 1, 0):
        for ch in summary["channels"].values():
            if len(ch["anomaly_intervals_preview"]) > keep:
                ch["anomaly_intervals_preview"] = ch["anomaly_intervals_preview"][:keep]
        if _serialized_byte_len(summary) <= limit:
            return summary

    # 2. Shorten individual warning strings, then drop lowest-priority trailing warnings.
    summary["warnings"] = [w[:77] + "..." if len(w) > 80 else w for w in summary["warnings"]]
    if _serialized_byte_len(summary) <= limit:
        return summary

    while summary["warnings"] and _serialized_byte_len(summary) > limit:
        summary["warnings"].pop()
        if _serialized_byte_len(summary) <= limit:
            return summary

    # 3. Truncate unusually long channel source identifiers if still over limit.
    for cap in (40, 24, 14):
        for ch in summary["channels"].values():
            src = ch.get("source")
            if isinstance(src, str) and len(src) > cap:
                ch["source"] = src[: max(4, cap - 3)] + "..."
        vsrc = summary.get("video_capture_source")
        if isinstance(vsrc, str) and len(vsrc) > cap:
            summary["video_capture_source"] = vsrc[: max(4, cap - 3)] + "..."
        if _serialized_byte_len(summary) <= limit:
            return summary

    return summary


def summarize_evidence_preflight(
    manifest_doc: Mapping[str, Any] | None,
    *,
    request_doc: Mapping[str, Any] | None = None,
    source_doc: Mapping[str, Any] | None = None,
    max_bytes: int = 1500,
) -> dict[str, Any]:
    """Build a compact, size-bounded preflight summary for first-turn consumption (RGB, mocap, or legacy)."""
    m = manifest_doc if isinstance(manifest_doc, Mapping) else None
    req = request_doc if isinstance(request_doc, Mapping) else None
    src = source_doc if isinstance(source_doc, Mapping) else None

    # Prefer structured channel_provenance from manifest_doc, or passed-through on request_doc.
    cp: Mapping[str, Any] | None = None
    if m is not None and isinstance(m.get("channel_provenance"), Mapping):
        cand = m["channel_provenance"]
        if cand.get("schema") == EVIDENCE_PROVENANCE_SCHEMA and isinstance(cand.get("channels"), Mapping):
            cp = cand
    if cp is None and req is not None and isinstance(req.get("channel_provenance"), Mapping):
        cand = req["channel_provenance"]
        if cand.get("schema") == EVIDENCE_PROVENANCE_SCHEMA and isinstance(cand.get("channels"), Mapping):
            cp = cand

    if cp is not None:
        raw_channels = cp["channels"]
        modality = cp.get("modality") if cp.get("modality") in ("rgb", "mocap", "unknown") else "unknown"
        vf_raw = raw_channels.get("video_frames") if isinstance(raw_channels.get("video_frames"), Mapping) else {}
        video_capture_source = str(vf_raw.get("source") or "unknown")
        synth_raw = vf_raw.get("synthetic_render")
        synthetic_video: bool | str = synth_raw if isinstance(synth_raw, bool) else "unknown"
        channels = {name: _compact_channel(raw_channels.get(name), preview_limit=3) for name in CHANNEL_NAMES}
        warnings = _build_preflight_warnings(modality, synthetic_video, channels)
        summary = {
            "schema": EVIDENCE_PREFLIGHT_SCHEMA,
            "modality": modality,
            "video_capture_source": video_capture_source,
            "synthetic_video": synthetic_video,
            "channels": channels,
            "warnings": warnings,
        }
        return _enforce_max_bytes(summary, max_bytes)

    # If a precomputed valid evidence_preflight already exists on request_doc (and no manifest_doc overrides it), reuse & re-bound it.
    if m is None and req is not None and isinstance(req.get("evidence_preflight"), Mapping):
        pre = req["evidence_preflight"]
        if pre.get("schema") == EVIDENCE_PREFLIGHT_SCHEMA and isinstance(pre.get("channels"), Mapping):
            channels = {}
            for name in CHANNEL_NAMES:
                row = pre["channels"].get(name)
                if isinstance(row, Mapping):
                    prev = row.get("anomaly_intervals_preview")
                    channels[name] = {
                        "source": str(row.get("source") or "unknown"),
                        "measured": row.get("measured", "unknown") if isinstance(row.get("measured"), bool) else "unknown",
                        "valid_ratio": row.get("valid_ratio"),
                        "anomaly_interval_count": int(row.get("anomaly_interval_count") or 0),
                        "anomaly_intervals_preview": list(prev[:3]) if isinstance(prev, list) else [],
                    }
                else:
                    channels[name] = _compact_channel(None)
            modality = pre.get("modality") if pre.get("modality") in ("rgb", "mocap", "unknown") else "unknown"
            synth = pre.get("synthetic_video") if isinstance(pre.get("synthetic_video"), bool) else "unknown"
            warnings = [str(w) for w in (pre.get("warnings") or ())]
            summary = {
                "schema": EVIDENCE_PREFLIGHT_SCHEMA,
                "modality": modality,
                "video_capture_source": str(pre.get("video_capture_source") or "unknown"),
                "synthetic_video": synth,
                "channels": channels,
                "warnings": warnings,
            }
            return _enforce_max_bytes(summary, max_bytes)

    # Legacy manifest / partial metadata fallback.
    inferred = _infer_legacy_provenance(m, req, src)
    warnings = _build_preflight_warnings(
        inferred["modality"],
        inferred["synthetic_video"],
        inferred["channels"],
    )
    summary = {
        "schema": EVIDENCE_PREFLIGHT_SCHEMA,
        "modality": inferred["modality"],
        "video_capture_source": inferred["video_capture_source"],
        "synthetic_video": inferred["synthetic_video"],
        "channels": inferred["channels"],
        "warnings": warnings,
    }
    return _enforce_max_bytes(summary, max_bytes)
