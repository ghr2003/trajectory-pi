---
title: Demonstration Intent & HandReferenceTrack
summary: Query raw video hand tracks, upstream Stage 3 drift, and HandReferenceTrack array fields.
symbols: ctx.intent, HandReferenceTrack, intent, hand_tracks, pos_world_m, quat_wxyz, joints_rad
aliases: HandTrack, video_anchor, staged_reference, raw_video
requires: any
---
# Demonstration Intent (`ctx.intent`)

Minimal usage:
```python
it = ctx.intent(t0, t1, include_staged_reference=True)
print(it["anchor_source"], it.get("upstream_stage3_vs_raw_video"))
for side, trk in it["hand_tracks"].items():
    print(side, trk.times_s.shape, trk.pos_world_m.shape, trk.quat_wxyz.shape)
```

## ctx.intent Signature
<!-- id: intent | symbols: ctx.intent, intent -->
- `ctx.intent(t0=None, t1=None, *, entities=None, num_samples=None, dt_s=None, include_staged_reference=False) -> dict`
- Returns the raw video demonstration anchor (`times_s`, `window_s`, `anchor_source`, `anchor_sources`, `has_raw_video_track`, `hand_tracks`, `ref_track`, `upstream_stage3_vs_raw_video`) and optionally `staged_reference` when `include_staged_reference=True` (query object tracks via `ctx.kin.object_reference_track(obj_id)`).
- Treat Stage 3 (`ref`) as a prior, never ground truth; compare against Real RGB and `hand_tracks`.

## HandReferenceTrack Fields
<!-- id: HandReferenceTrack | symbols: HandReferenceTrack, pos_world_m, quat_wxyz, joints_rad, times_s, actuator_ids | aliases: HandTrack -->
- `hand_name` (`str`): hand side label.
- `times_s` (`(N,)` float64): sample reference timestamps.
- `pos_world_m` (`(N, 3)` float64): wrist world positions in meters.
- `quat_wxyz` (`(N, 4)` float64): hemisphere-aligned unit wrist quaternions `wxyz`.
- `joints_rad` (`(N, J)` float64 or `None`): reference joint angles in radians.
- `joint_names`, `actuator_names` (`tuple[str, ...]`), `actuator_ids` (`(J,)` int32 or `None`), `source_priority` (`str`), `hand_path_length_m` (`(N,)` float64 or `None`).
