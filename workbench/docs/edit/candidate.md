---
title: Immutable Candidate Editing & ctx.math
summary: Edit trajectories via edit_window, blend_window, translate/rotate/add_joints/set_joints, and spatial helpers on ctx.math.
symbols: Candidate, EditOutcome, cand.edit_window, cand.blend_window, cand.translate, cand.rotate, cand.add_joints, cand.set_joints, cand.as_dense, ctx.math, Pose, quat_slerp_wxyz, quat_hemisphere_align, smoothstep, mj_jac_view, mesh_local_points
aliases: edit, edit_window, blend_window, translate, rotate, add_joints, set_joints, math
requires: any
---
# Candidate Editing & `ctx.math`

All `Candidate` edits are immutable and return a new `Candidate` with zero implicit global smoothing.

Minimal usage:
```python
c0 = ctx.base()  # or row.as_candidate()
out1 = c0.edit_window((t0, t1), ramp_s=0.05, wrist_delta={"right": [0.0, 0.0, 0.005]}, joint_delta={"chain_0": 0.08})
out2 = out1.blend_window("video", (t0, t1), alpha=0.8, scope=["chain_3", "chain_4"])
br = ctx.eval_native([out1, out2], window_s=(t0, t1))  # EditOutcome auto-unwraps to Candidate
```

## Candidate Edit Methods
<!-- id: candidate_edits | symbols: cand.edit_window, cand.blend_window, cand.translate, cand.rotate, cand.add_joints, cand.set_joints, cand.as_dense -->
- `cand.edit_window(t_range, ramp_s=0.05, wrist_delta=None, joint_delta=None) -> EditOutcome`: simultaneous smooth-ramped wrist (`{side: [dx,dy,dz] | [dx,dy,dz,rx,ry,rz] | {pos, rotvec, frame, pivot}}`) and/or joint (`{chain_id_or_actuator: delta_rad}`) edits with hardware-bound clamping and saturation report.
- `cand.blend_window(other, t_range, alpha=1.0, ramp_s=0.05, scope="all") -> EditOutcome`: SLERP-consistent blend toward another `Candidate`/`EditOutcome`/`RolloutResult`, `"base"`, or `"video"` (raw Real-RGB track). `scope`: `"all"`, `"wrists"`, `"joints"`, side name, or chain ID list (e.g. restore idle chains to `"video"` in one call).
- `cand.translate(entity, [dx, dy, dz], *, t_range=(t0, t1), ramp_s=0.05, frame="world", frame_source="ref") -> Candidate`
- `cand.rotate(entity, [rx, ry, rz], *, t_range=(t0, t1), ramp_s=0.05, frame="world", frame_source="ref") -> Candidate`
- `cand.add_joints(target, delta_rad, *, t_range=(t0, t1), ramp_s=0.05) -> Candidate`
- `cand.set_joints(target, values_rad, *, t_range=(t0, t1), ramp_s=0.05) -> Candidate`
- `cand.as_dense(*, provenance=None) -> Candidate` returns a dense `Candidate` copy; read the underlying arrays from read-only `cand.dense_commands` (copy arrays before mutating for `ctx.from_dense(...)`).

## ctx.math Spatial Helpers
<!-- id: math | symbols: ctx.math, Pose, quat_slerp_wxyz, quat_hemisphere_align, smoothstep, mj_jac_view, mesh_local_points -->
- `Pose(pos, rot=None, *, quat=None)` — pass a `(3, 3)` matrix as `rot` or keyword `quat=quat_wxyz` (do **not** pass a 4-vector quaternion as the second positional argument).
- `quat_slerp_wxyz(q0, q1, u)`, `quat_hemisphere_align(quats)`, `smoothstep(x)`.
- `mj_jac_view(model, data, bodies, points=None, *, local_points=False) -> dict[str, dict]` returns `{body_name: {"body_id", "point_world_m", "jacp", "jacr"}}`.
- `mesh_local_points(model, entity, *, include_subtree=True) -> dict` resolves a body name or `body_id` and returns mesh/geom surface points in body-local coordinates.
