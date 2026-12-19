---
title: White-Box Kinematics API (ctx.kin)
summary: Embodiment-agnostic MuJoCo kinematics, surface alignment, co-motion, contact lag, and chain fidelity.
symbols: ctx.kin
aliases: kinematics, ik, jacobian, comotion
requires: any
---
# Kinematics API (`ctx.kin`)

Minimal clearance + preload sweep:
```python
print(ctx.kin.clearance_map(obj_name, side="right", t=t_fail, ref=row))
outs = [ctx.kin.align_and_preload(c0, obj_name, active_chains, (t_a, t_b), preload_n=f) for f in (1.5, 3.0, 5.0)]
br = ctx.eval_native(outs, window_s=(t0, t1), stop_on_failure=True)
```

## clearance_map
<!-- id: clearance_map | symbols: ctx.kin.clearance_map, clearance_map | summary: Read-only per-chain signed clearance, outward normal, contact force, and joint lag snapshot (PrimitiveOutcome). -->
- `ctx.kin.clearance_map(obj_id, side=None, t=None, ref="actual") -> PrimitiveOutcome`
- Evaluates an isolated state (does not mutate `ctx.data`); accepts scalar `t` or a list of times.
- Returns `PrimitiveOutcome(ok, reason, data)` (`reason`: `in_contact`, `penetrating`, `separated`); `print(out)` shows per-chain `clearance_mm`, `normal_force_n`, and `max_joint_lag_deg`.

## align_and_preload
<!-- id: align_and_preload | symbols: ctx.kin.align_and_preload, align_and_preload | summary: Align selected chains onto an object surface and apply exact physical virtual-work force preload (EditOutcome). -->
- `ctx.kin.align_and_preload(cand, obj_id, chain_ids, t_range, preload_n=2.0, *, clearance_m=0.0, track_object=False, anchor_t=None, ramp_s=0.05) -> EditOutcome`
- Default `track_object=False` locks hand roots to `cand` (preserving Real-RGB wrist pose) while solving bounded DLS IK for `chain_ids` onto `obj_id` + `clearance_m * n_obj`. Set `track_object=True` to rigidly co-move active roots and contact anchors along `obj_id`'s reference track (using actual simulated poses when `cand` is a `RolloutResult`).
- Converts `preload_n` (Newtons, inward along `-n_obj`) to exact actuator offsets via `tau = J^T (-preload_n * n_obj)` and real `model.actuator_gainprm` / `actuator_forcerange` / `actuator_ctrlrange`, reporting per-chain residual, estimated achievable force, and saturated joints in `out.brief()` / `print(out)`.
- Returns `EditOutcome(ok, reason, cand, data)`: chains cleanly (`out.edit_window(...)`), and auto-unwraps inside `ctx.eval_native(outs)`. Non-requested chains stay bit-for-bit untouched.

## chains
<!-- id: chains | symbols: ctx.kin.chains, chains | summary: Dynamically discovered actuated chains (chain_id, side, endpoint_body_name, joint_names, actuator_ids). -->
- `ctx.kin.chains -> tuple[dict, ...]`
- Each chain descriptor includes `chain_id`, `side`, `root_body_name`, `endpoint_body_id`, `endpoint_body_name`, `joint_names`, `actuator_ids`.
- Always query `ctx.kin.chains` dynamically; never hardcode robot morphology or joint counts.

## surface_alignment
<!-- id: surface_alignment | symbols: ctx.kin.surface_alignment, surface_alignment | summary: Signed link-to-object distances, nearest surface points, and outward normals in current ctx.data. -->
- Call `ctx.set_state(ref, t)` first so `ctx.data` holds the target pose.
- `ctx.kin.surface_alignment(link_ids, obj_id, *, distmax_m=5.0) -> list[dict]` (also accepts legacy `(model, data, link_ids, obj_id)`).
- Returns per-link `link_name`, `obj_name`, `signed_distance_m`, `point_link_world_m`, `point_obj_world_m`, `link_outward_normal_world`, `obj_outward_normal_world`, `normal_angle_deg`.

## contact_lag
<!-- id: contact_lag | symbols: ctx.kin.contact_lag, contact_lag | summary: Measure per-chain actuator preload lag (q_cmd - q_actual), oscillation, and normal force. -->
- `ctx.kin.contact_lag(row="actual", t=None, *, t_range=None, times_s=None, side=None) -> dict`
- Returns `by_chain` (`max_abs_lag_rad`, `peak_signed_lag_rad`, `lag_osc_pp_rad`, `peak_contact_normal_force_n`, `min_contact_normal_force_n`, `contact_entities`) and `by_object` (`peak_force_to_weight_ratio`).

## follow_object_contacts
<!-- id: follow_object_contacts | symbols: ctx.kin.follow_object_contacts, follow_object_contacts | summary: Rigidly co-move active chains and optional wrist with an object reference track plus normal preload. -->
- `ctx.kin.follow_object_contacts(cand, obj_id, chain_ids, *, t_range, anchor_t=None, normal_preload_m=0.0, ramp_s=0.05, move_wrist=True, move_joints=True, damping=1e-2, max_joint_step_rad=0.25, sample_dt_s=None, return_info=False) -> Candidate`
- Co-moves selected `chain_ids` with `obj_id`'s 6-DoF reference track while pressing `normal_preload_m` inward along `-obj_outward_normal`, leaving idle chains untouched.

## object_reference_track
<!-- id: object_reference_track | symbols: ctx.kin.object_reference_track, object_reference_track | summary: Read published world-frame 6-DoF reference trajectory for an object body. -->
- `ctx.kin.object_reference_track(obj_id, *, t0=None, t1=None) -> dict`
- Returns `entity_id`, `body_id`, `body_name`, `times_s`, `pos_world_m`, `quat_wxyz`.

## arm_reachability
<!-- id: arm_reachability | symbols: ctx.kin.arm_reachability, arm_reachability | summary: Query arm IK reachability and clearance for a target wrist pose (when arm scene is enforced). -->
- `ctx.kin.arm_reachability(side, wrist_pos, wrist_quat, prev_arm_q=None, *, include_wrist_camera=None) -> dict`
- Returns `status`, `same_frame`, `enforced`, `reachable`, `pose_ok`, `clearance_ok`, `needs_reconfigure`, `arm_q`, `min_clearance_m`, `pos_err_m`, `rot_err_rad`, `nearest_reachable_pose`.

## all_chain_fidelity
<!-- id: all_chain_fidelity | symbols: ctx.kin.all_chain_fidelity, all_chain_fidelity | summary: Measure per-chain joint and endpoint drift partitioned into active vs idle chains. -->
- `ctx.kin.all_chain_fidelity(row_or_dense, t0=None, t1=None, *, max_fk_samples=None) -> dict`
- Returns `chains`, `worst_idle_chain`, `worst_active_chain`, `contact_partition_status`, `status`.

## phase_coverage
<!-- id: phase_coverage | symbols: ctx.kin.phase_coverage, phase_coverage | summary: Advisory replay load coverage and 1x miss-budget slack for phase spans touching a native row. -->
- `ctx.kin.phase_coverage(row, *, steps=None, history=True, force_n=None, grace_s=None) -> dict`
- Evaluates frozen contract replay coverage cutoffs over native `STEP_SERIES` without running physics. `steps` counts native controls from the start of `row`; omit for all observed samples.
- Automatically stitches contiguous committed prefixes from head history when `history=True` (use on current head candidates; pass `history=False` for standalone rows). Resolves `force_n` and `grace_s` from the active scene contract policy when omitted.
- Each metric reports `metric`, `groups`, `core_s`, `hits`, `samples`, `fraction`, `cutoff`, `status` (`covered`, `in_progress`, `behind`, `projected_short`, `short`, `unknown`), `longest_miss` `(samples, start_s, end_s)`, `slack_1x`, and `overrun_s`. Check `warnings` and `missing_history`. Advisory only; keep full preflight, replay, and visual review.

## hand_fk
<!-- id: hand_fk | symbols: ctx.kin.hand_fk, hand_fk | summary: Batch command-pose FK of collision geom centers, frames, and analytic Jacobians without mutating ctx.data. -->
- `ctx.kin.hand_fk(side, pos, quat, ctrl, geom_ids=None, *, jac=False) -> dict`
- Evaluates arbitrary command poses `pos[N,3]` (m), `quat[N,4]` (wxyz), `ctrl[N,model.nu]` (rad) (or matching 1D single pose) on a private `MjData` copy; never steps physics or writes `ctx.data`.
- Defaults to all chain collision geoms on `side`. Returns `geom_ids[G]`, `actuator_ids[J]`, `xyz[N,G,3]`, `rot[N,G,3,3]`; with `jac=True`, also `jac[N,G,3,6+J]` wrt world wrist translation, world rotvec about wrist, and actuator targets in `actuator_ids` order.

## hand_gaps
<!-- id: hand_gaps | symbols: ctx.kin.hand_gaps, hand_gaps | summary: Batch command-pose signed gaps, surface witnesses, and local analytic gradients against a free object. -->
- `ctx.kin.hand_gaps(side, pos, quat, ctrl, obj_id, obj_pose, geom_ids=None) -> dict`
- Takes `hand_fk` inputs plus `obj_id` (entity name or body ID) and `obj_pose` `(7,)` or `(N,7)` world `xyz+wxyz`. Pure kinematic on private `MjData` with inconsistent mesh witness recovery.
- Returns `gap[N,G]` (signed meters, negative for overlap), `gradient[N,G,6+J]` (first 3 columns = world separation direction), `point[N,G,3]` (hand witness), `other[N,G,3]` (object witness), `obj_geom[N,G]` (`-1` if unknown), `geom_ids[G]`, `actuator_ids[J]`. Mask `NaN` entries near ties or exact touch.

## scan_hand_gaps
<!-- id: scan_hand_gaps | symbols: ctx.kin.scan_hand_gaps, scan_hand_gaps | summary: Command-pose signed gaps and object-frame contact witnesses along an object reference track. -->
- `ctx.kin.scan_hand_gaps(cand, side, obj_id, times_s, geom_ids=None) -> dict`
- Samples `cand` at the nearest command-start reference times to `times_s`, interpolates `obj_id`'s reference pose track, and calls `hand_gaps`.
- Returns all `hand_gaps` fields plus `t`, `ix`, `obj_pose`, object-frame surface points `local[N,G,3]`, and object-frame separation directions `direction_local[N,G,3]`.

## fit_hand_landmarks
<!-- id: fit_hand_landmarks | symbols: ctx.kin.fit_hand_landmarks, fit_hand_landmarks | summary: Damped Gauss-Newton command-space IK fitting selected collision-geom centers toward world targets. -->
- `ctx.kin.fit_hand_landmarks(cand, side, geom_ids, t_range, goal_world_m, *, weight=1.0, sigma_m=0.001, pos_m=0.004, rot_rad=0.035, joint_rad=0.12, iters=6, smooth_s=0.025, ramp_s=0.1) -> (Candidate, dict)`
- Solves bounded iterative linear least squares around `cand` (accepts `Candidate`, `EditOutcome`, or `RolloutResult`) over reference interval `t_range` without mutating `cand` or `ctx.data`. `weight` accepts scalar, `(G, 1)`, `(N, G)`, or `(N, G, 3)`; regularization scales `pos_m`, `rot_rad`, `joint_rad` accept scalars or per-axis arrays (`0` locks an axis).
- Clips actuator edits to chain limits, optionally applies Gaussian smoothing (`smooth_s` in actual seconds) and quintic edge taper (`ramp_s` in reference seconds; pass `ramp_s=0.0` for single-step or narrow windows), and returns `(edited_cand, info)` with `t`, `initial`, `goal`, `final`, `delta`, `actuator_ids`. Verify edited motion visually and in native eval.

## force_to_ctrl_delta
<!-- id: force_to_ctrl_delta | symbols: ctx.kin.force_to_ctrl_delta, force_to_ctrl_delta | summary: Pure stateless virtual-work mapping from desired hand-on-world forces to exact position-servo delta_ctrl. -->
- `ctx.kin.force_to_ctrl_delta(side, pos, quat, ctrl, body_ids, points_world_m, forces_world_n, *, clip_to_bounds=True) -> dict`
- Maps desired world forces `forces_world_n` (N, applied BY the hand ON the environment/object) at world points `points_world_m` on hand-subtree `body_ids` (int ID, body name, or 1D sequence; duplicates allowed for multi-contact bodies) to exact position-servo control offsets via `tau = sum_k J_k^T f_k` on a private `MjData` (no IK, no physics step, never mutates `ctx.data`).
- Accepts matching 1D single pose or 2D batch `pos[N,3]`, `quat[N,4]`, `ctrl[N,nu]`, with `points_world_m` / `forces_world_n` shaped `(3,)` / `(N,3)` (single body) or `(K,3)` / `(N,K,3)` (sequence of `K` bodies).
- Respects compiled `actuator_dyntype == mjDYN_NONE`, `actuator_gainprm`, `actuator_biasprm`, `actuator_gear`, `actuator_forcerange`, and `actuator_ctrlrange` (evaluating the Jacobian at each servo's exact effective zero-torque equilibrium angle `q_eq = -(kp * u_eff + b0) / (b1 * gear)`, which equals `ctrl` on standard unit-gear `<position>` actuators). Returns `body_ids[K]`, `actuator_ids[J]`, `delta_ctrl[N,J]`, `ctrl_target[N,nu]`, `joint_torque_nm[N,J]`, `clamped_torque_nm[N,J]`, `force_saturated[N,J]`, and `ctrl_saturated[N,J]`.
