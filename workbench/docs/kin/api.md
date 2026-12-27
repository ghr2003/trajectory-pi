---
title: White-Box Kinematics API (ctx.kin)
summary: Embodiment-agnostic MuJoCo kinematics, contact-keyframe IK, exact force preload, trajectory polishing, carry ILC, and chain fidelity.
symbols: ctx.kin
aliases: kinematics, ik, jacobian, polish, trim, preload, contact
requires: any
---
# Kinematics API (`ctx.kin`)

All `ctx.kin` routines are strictly white-box, embodiment-agnostic, read-only on `ctx.data`, and perform zero hidden `mj_step` rollouts.

Fast Turn-1 multi-span contact compilation + force-scale screening (auto-discovers spans, pads, bimanual partners, 6D wrench-balanced internal forces, SE(3)-covariant gravity load, and 6-DoF wrist compliance feedforward; zero hidden rollouts):
```python
spans = ctx.kin.discover_contact_spans()  # inspect entity_id, side, carry, t_span_s, pads, partner_sides, est_normal_force_n
cands = ctx.kin.compile_contact_spans(spans=spans, force_scales=(0.8, 1.0, 1.5))  # shared IK across force scales
br = ctx.eval_native(cands, stop_on_failure=False)
```

Low-level single-span contact-keyframe + ILC + polish pattern (`obj_pose=None` samples `obj_id`'s reference pose at `key['t_s']`; keys accept `chain_id`, unique `region_tag`, or `geom_id` int; gaps in meters, forces in Newtons):
```python
tr = ctx.kin.object_reference_track(obj_name)  # {'times_s','pos_world_m','quat_wxyz','poses_wxyz'}
cids = [c['chain_id'] for c in ctx.kin.chains if c['side'] == side]
k_pre, k0 = ctx.kin.sample_keyframe(c0, side, t_pre), ctx.kin.sample_keyframe(c0, side, t_touch)
fit = ctx.kin.fit_contact_keyframe(side, obj_name, None, k0, gaps={cids[0]: 0.0, cids[1]: 0.0})
loaded = ctx.kin.apply_contact_preload(side, obj_name, None, fit, {cids[0]: 3.0, cids[1]: 3.0})
cand = ctx.kin.interpolate_hand_path(c0, side, [(t_pre, k_pre), (t_touch, fit), (t_load, loaded)], obj_track=tr, end_s=t_release, ramp_out_s=0.15)
row = ctx.eval_native(cand, stop_on_failure=False).best
print(ctx.kin.review_rollout(row, side, (t_pre, t_end), obj_id=obj_name))
trimmed = ctx.kin.trim_carry_pose(row, side, obj_name, (t_load, t_end))  # list[Candidate] -> ctx.eval_native(trimmed)
polished = ctx.kin.polish_trajectory(row, side, (t_pre, t_end))          # list[Candidate] -> ctx.eval_native(polished)
```

## chains
<!-- id: chains | symbols: ctx.kin.chains, chains | summary: Dynamically discovered actuated chains (chain_id, side, endpoint_body_name, joint_names, actuator_ids). -->
- `ctx.kin.chains -> tuple[dict, ...]`
- Always query `ctx.kin.chains` and `ctx.meta["regions"]` dynamically; never hardcode robot morphology, digit names, or joint counts.

## clearance_map
<!-- id: clearance_map | symbols: ctx.kin.clearance_map, clearance_map | summary: Read-only per-chain signed clearance, outward normal, contact force, endpoint geom ID, and joint lag snapshot (PrimitiveOutcome). -->
- `ctx.kin.clearance_map(obj_id, side=None, t=None, ref="actual") -> PrimitiveOutcome`
- Evaluates an isolated state (does not mutate `ctx.data`); accepts scalar `t` or a list of times. Each chain row includes `endpoint_geom_id` (printed as `g=<id>` in the table).

## object_reference_track
<!-- id: object_reference_track | symbols: ctx.kin.object_reference_track, object_reference_track | summary: Read published world-frame 6-DoF reference trajectory for an object body. -->
- `ctx.kin.object_reference_track(obj_id, *, t0=None, t1=None) -> dict`
- Returns `entity_id`, `body_id`, `body_name`, `times_s`, `pos_world_m`, `quat_wxyz`, `poses_wxyz` (`[N, 7]`).

## hand_fk
<!-- id: hand_fk | symbols: ctx.kin.hand_fk, hand_fk | summary: Batch command-pose FK of collision geom centers, frames, and analytic Jacobians without mutating ctx.data. -->
- `ctx.kin.hand_fk(side, pos, quat, ctrl, geom_ids=None, *, jac=False) -> dict`
- Evaluates arbitrary command poses `pos[N,3]` (m), `quat[N,4]` (wxyz), `ctrl[N,model.nu]` (rad) on a private `MjData` copy.

## hand_gaps
<!-- id: hand_gaps | symbols: ctx.kin.hand_gaps, hand_gaps | summary: Batch command-pose signed gaps, surface witnesses, and local analytic gradients against a free object or articulated child link. -->
- `ctx.kin.hand_gaps(side, pos, quat, ctrl, obj_id, obj_pose, geom_ids=None) -> dict`
- Returns `gap[N,G]` (signed meters), `gradient[N,G,6+J]`, `point[N,G,3]` (hand witness), `other[N,G,3]` (object witness), `obj_geom[N,G]`, `geom_ids[G]`, `actuator_ids[J]`. Supports both free bodies and articulated child links (rejects static environment bodies).

## force_to_ctrl_delta
<!-- id: force_to_ctrl_delta | symbols: ctx.kin.force_to_ctrl_delta, force_to_ctrl_delta | summary: Pure stateless virtual-work mapping from desired hand-on-world forces to exact position-servo delta_ctrl. -->
- `ctx.kin.force_to_ctrl_delta(side, pos, quat, ctrl, body_ids, points_world_m, forces_world_n, *, clip_to_bounds=True) -> dict`
- Exact MuJoCo affine position-servo mapping (`kp`, `biasprm`, `actuator_gear`, `forcerange`, `ctrlrange`) returning `delta_ctrl` and `ctrl_target` on private `MjData`.

## sample_keyframe
<!-- id: sample_keyframe | symbols: ctx.kin.sample_keyframe, sample_keyframe | summary: Sample nearest command-start keyframe dict (t_s, pos_m, quat_wxyz, ctrl) for one hand. -->
- `ctx.kin.sample_keyframe(cand, side, t_s) -> dict`
- Returns `{'t_s', 'pos_m', 'quat_wxyz', 'ctrl'}` directly usable by `fit_contact_keyframe`, `apply_contact_preload`, and `interpolate_hand_path`.

## transport_keyframe
<!-- id: transport_keyframe | symbols: ctx.kin.transport_keyframe, transport_keyframe | summary: Rigidly SE(3)-transport a hand keyframe between two world object poses (7D xyz+wxyz, Pose, or pose dict). -->
- `ctx.kin.transport_keyframe(keyframe, from_obj_pose, to_obj_pose) -> dict`
- Preserves finger `ctrl` while applying the rigid object transform from `from_obj_pose` to `to_obj_pose` (each accepts 7D `xyz+wxyz`, `Pose`, or `{'pos_m', 'quat_wxyz'}`).

## seed_surface_keyframe
<!-- id: seed_surface_keyframe | symbols: ctx.kin.seed_surface_keyframe, seed_surface_keyframe | summary: Construct a c0-free surface-aligned hand keyframe from compiled chain FK, anchor point, and target direction. -->
- `ctx.kin.seed_surface_keyframe(side, obj_id, obj_pose, anchor_world_m, approach_dir_world, *, tangent_dir_world=None, standoff_m=0.015, t_s=0.0, ctrl=None) -> dict`
- Zero `c0` dependency: derives neutral `ctrl` from `ctx.model` (`qpos0`/`ctrlrange`), discovers the hand-local endpoint centroid and principal lateral axis via `hand_fk`, aligns them to `approach_dir_world` (and optional `tangent_dir_world`, else world-up-orthogonal), and places the endpoint centroid at `anchor_world_m - standoff_m * unit(approach_dir_world)`. Returned keyframe dict chains directly into `fit_contact_keyframe`, `apply_contact_preload`, `synthesize_contact_span(..., guide_source='geometry')`, `interpolate_hand_path`, and `compile_mechanism_drive(..., init_keyframe=...)`.

## fit_contact_keyframe
<!-- id: fit_contact_keyframe | symbols: ctx.kin.fit_contact_keyframe, fit_contact_keyframe | summary: Bounded damped least-squares contact-keyframe IK with landmarks, signed gaps, material pins, and floor/chain barriers. -->
- `ctx.kin.fit_contact_keyframe(side, obj_id, obj_pose, prior_key, *, goals=None, gaps=None, pins=None, init_key=None, clear_m=0.0015, digit_clear_m=None, floor_z_m=0.0, prior_scale=(0.015, 0.14, 0.24), local_sigma_m=None, goal_sigma_m=0.003, gap_sigma_m=0.0008, pin_sigma_m=0.00025, max_iters=12, snap_limits=True, limit_snap_tol_rad=1e-4, digit_scan_margin_m=0.006, step_limit_scale=0.65, max_step_fraction=0.8, conv_tol=3e-3) -> dict`
- `obj_pose` accepts `None` (auto-samples `obj_id` reference pose at `prior_key['t_s']`), 7D `xyz+wxyz`, `Pose`, or `{'pos_m', 'quat_wxyz'}`. Keys in `goals` / `gaps` / `pins` accept `chain_id`, unique `region_tag`, geom name, or integer `geom_id`. Pass `local_sigma_m` (e.g. `0.012`) to preserve wrist-frame chain-tip shape relative to `prior_key` with exact SE(3) wrist invariance. Returned dict is directly usable as a keyframe and includes `obj_pose`, `converged`, `wrist_delta_mm`, `wrist_delta_deg`, `joint_rms_deg`, and `geom_reports` (`geom_id`, `chain_id`, `rel_obj_mm`, `gap_mm`, `z_min_mm`, `normal_world`). Pass `clear_m=None` to explicitly disable non-contact object clearance inequalities when seed-fitting across thin walls.

## apply_contact_preload
<!-- id: apply_contact_preload | symbols: ctx.kin.apply_contact_preload, apply_contact_preload | summary: Apply inward normal contact preload forces (N) by chain_id, region_tag, or geom ID via exact SSOT force_to_ctrl_delta. -->
- `ctx.kin.apply_contact_preload(side, obj_id, obj_pose, keyframe, normal_forces_n, *, clip_to_bounds=True) -> dict`
- `obj_pose` accepts `None` (reuses `keyframe['obj_pose']` when fitted for the same `obj_id`, or auto-samples `obj_id` reference pose at `keyframe['t_s']`), 7D `xyz+wxyz`, `Pose`, or pose dict; `normal_forces_n` keys accept `chain_id`, unique `region_tag`, geom name, or integer `geom_id` (forces in Newtons). Uses `hand_gaps` witness points/normals + exact `force_to_ctrl_delta` virtual work; returns updated keyframe dict with `obj_pose` and `preload_report` (`joint_torque_nm`, `clamped_torque_nm`, `force_saturated`, `ctrl_saturated`).

## roll_contact_keyframes
<!-- id: roll_contact_keyframes | symbols: ctx.kin.roll_contact_keyframes, roll_contact_keyframes | summary: Multi-step material-point-pinned contact rolling continuation toward a target prior. -->
- `ctx.kin.roll_contact_keyframes(side, obj_id, obj_pose, start_key, target_prior, *, pin_geom_ids, steps=4, gap_m=0.0, **fit_kwargs) -> list[dict]`
- `obj_pose` accepts `None` (reuses same-object `start_key['obj_pose']` or samples `start_key['t_s']`), 7D `xyz+wxyz`, `Pose`, or pose dict; `pin_geom_ids` accepts a 1D array or sequence of `chain_id`, unique `region_tag`, geom name, or integer `geom_id`. Updates witness pins per step so contacting links roll smoothly without sliding or jumping across the surface.

## interpolate_hand_path
<!-- id: interpolate_hand_path | symbols: ctx.kin.interpolate_hand_path, interpolate_hand_path | summary: PCHIP-interpolate ordered keyframes in object or world frame with Gaussian smoothing, C^2 ramps, and bound clamping. -->
- `ctx.kin.interpolate_hand_path(cand, side, keyframes, *, obj_track=None, smooth_s=0.03, ramp_in_s=0.15, end_s=None, ramp_out_s=0.0) -> Candidate`
- `keyframes`: `[(t_s, keyframe), ...]` or `[keyframe_dict_with_t_s, ...]`. `obj_track`: dict from `object_reference_track` or `(times_s, poses_Nx7)`. Holds final keyframe relative to `obj_track` until `end_s`.

## sample_contact_loads
<!-- id: sample_contact_loads | symbols: ctx.kin.sample_contact_loads, sample_contact_loads | summary: Sample actual executed normal forces (N) by dynamic region/chain & geom on private MjData. -->
- `ctx.kin.sample_contact_loads(row, side, obj_id, t_range, *, n_samples=101, force_threshold_n=0.05) -> dict`
- Requires a materialized native `RolloutResult` covering `t_range`; returns `region` and `geom` `{mean_n, fraction, peak_n}`.

## review_rollout
<!-- id: review_rollout | symbols: ctx.kin.review_rollout, review_rollout | summary: Raw-video rollout review reporting wrist error, posture_mm, reset_cost_mm, phase_review hotspots, loads, timing_diagnostics, and onset_backtrace. -->
- `ctx.kin.review_rollout(row, side, t_range, *, obj_id=None, n_samples=61, include_trace=False, force_threshold_n=0.05, onset_fraction=1/3, pre_onset_window_s=0.05) -> dict`
- Returns mean/peak/`peak_t_s` for `wrist_pos_mm`, `wrist_dz_mean_mm`, `wrist_rot_deg`, `joint_rms_deg`, wrist-frame-subtracted `posture_mm`, `tips_world_mm`, per-chain `chain_tip_review`, per-chain counterfactual `reset_cost_mm` (signed world endpoint error change in mm if raw local posture replaced execution at the executed base; positive = worse, rounded at review precision before peak/tie selection), phase-stratified `phase_review` (`pre_contact` / `contact` / `post_release` / `no_contact` with `worst_chain` and `reach_delta_mm`), `timing_diagnostics` (`contact_onset_s`, `contact_end_s`, `ref_obj_motion_onset_s`, `premature_contact_before_ref_motion`, and `passive_joints` milestone timing offsets), plus optional `obj_pos_mm`, `obj_rot_deg`, `obj_tilt_deg`, `chain_mean_load_n`, `load_span_s`, and `onset_backtrace`.

## free_blend
<!-- id: free_blend | symbols: ctx.kin.free_blend, free_blend | summary: Minimum-jerk blend toward raw video strictly on measured unloaded chains and non-shared actuator slots. -->
- `ctx.kin.free_blend(row, side, *, alpha=1.0, chain_ids=None) -> Candidate`
- Requires a complete materialized native `RolloutResult` (not early-stopped) and raw video tracks. Validates the sparse `contact_table` fail-closed and excludes any chain with recorded positive normal load (by geometry or side-local region) as well as any shared actuator slots across sides. Applies a symmetric minimum-jerk quintic pulse peaking at `alpha` in `[0, 1]` at midspan in actual seconds while keeping base pose, loaded chains, shared slots, and window-edge commands unchanged. Optional `chain_ids` narrows eligible chains on `side`.

## polish_trajectory
<!-- id: polish_trajectory | symbols: ctx.kin.polish_trajectory, polish_trajectory | summary: Contact-pinned banded-Cholesky trajectory polish pulling toward raw video tracks from one shared solve. -->
- `ctx.kin.polish_trajectory(row, side, t_range, *, strengths=(0.2, 0.45, 0.8), chains=None, step_s=0.05, smooth_s=0.105, ramp_s=0.35, guard_s=0.0, anchor_m=0.0, hold_end=False, bound_penalty_weight=500.0, guard_pad_s=0.055, inner_iters=4, step_limit_scale=0.56, max_step_fraction=0.62, clear_scan_margin_m=0.012, ...) -> list[Candidate]`
- Pins observed external contacts on private `MjData` and outputs one `Candidate` per strength (`strengths` accepts a single float or 1D sequence of floats). Pass `chains=[chain_id_or_region_tag, ...]` to restrict edits to specific chains while keeping the wrist and other chains fixed.

## trim_carry_pose
<!-- id: trim_carry_pose | symbols: ctx.kin.trim_carry_pose, trim_carry_pose | summary: Bounded 6D object-error ILC carry trimming pivoted about obj_id (optional relative_to two-body alignment). -->
- `ctx.kin.trim_carry_pose(row, side, obj_id, t_range, *, gains=(0.35, 0.65, 0.95), ramp_s=0.22, blur_s=0.095, lead_s=0.02, limit_m=0.024, limit_deg=19.0, pivot_weight=1.0, hold_end=False, sample_dt_s=0.012, relative_to=None) -> list[Candidate]`
- `gains` accepts a single float or 1D sequence of floats. Pass `relative_to=other_id` to trim `obj_id` relative to a second body. Refuses to apply ILC when object orientation error exceeds `max_error_deg` (default `90.0`).

## retime_hand_window
<!-- id: retime_hand_window | symbols: ctx.kin.retime_hand_window, retime_hand_window | summary: Smooth 4-knot single-hand retiming (delay > 0 or advance < 0) with analytical C1 monotone-dwell mode. -->
- `ctx.kin.retime_hand_window(cand, side, times_s, delay_s, *, mode='auto', auto_expand_ramp=False) -> Candidate`
- `times_s=(on, full, fade, off)` with `on < full <= fade < off`; `mode='auto'` uses C2 quintic when strictly monotone (`|delay_s| <= ramp / 1.875`) and switches to analytical C1 monotone dwell up to full ramp width (`|delay_s| <= ramp`). Pass `auto_expand_ramp=True` to safely expand into adjacent headroom when `|delay_s| > ramp`.

## swing_about_object
<!-- id: swing_about_object | symbols: ctx.kin.swing_about_object, swing_about_object | summary: Smooth 4-knot world rotation about an object's reference center plus optional translation. -->
- `ctx.kin.swing_about_object(cand, side, obj_id, times_s, rotvec_deg, *, translate_m=(0.0, 0.0, 0.0)) -> Candidate`
- Useful for clearance arcs and orientation tweaks pivoted around the held object without distorting finger `ctrl`.

## detect_rotation_strokes
<!-- id: detect_rotation_strokes | symbols: ctx.kin.detect_rotation_strokes, detect_rotation_strokes | summary: Segment active axial-rotation bursts and inter-stroke reset windows from object_reference_track. -->
- `ctx.kin.detect_rotation_strokes(obj_id, *, t_range=None, axis_world=None, min_speed_deg_s=30.0, min_arc_deg=8.0, merge_gap_s=0.18, smooth_s=0.032, side=None) -> dict`
- Auto-detects dominant 3D rotation axis when `axis_world=None` (works for any axis and CW/CCW signed `arc_deg`), returning `axis_world`, `net_arc_deg`, `strokes` (`start_s`, `end_s`, `arc_deg`, `reset_window_s`, `reset_kind`), and `interaction_windows_s`.

## plan_axial_gait
<!-- id: plan_axial_gait | symbols: ctx.kin.plan_axial_gait, plan_axial_gait | summary: Multi-stroke pad-space axial-rotation + release/reposition gait Candidate with optional bimanual counter-rotation. -->
- `ctx.kin.plan_axial_gait(cand, side, obj_id, strokes, *, axis_world=None, contact_geoms=None, counter_side=None, counter_angle_gain=0.0, normal_force_n=4.0, tangential_force_n=0.0, open_margin_m=0.004, axial_lift_m=0.0, stroke_axial_relief_m=0.0, unwind_fraction=1.0, stroke_scale=1.0, stroke_overrides=None, lead_s=0.0, compensate_damping=True, exit_window_s=None, pad_schedule=None, self_clear_m=None, self_clear_sigma_m=0.0001, ...) -> Candidate`
- Auto-discovers >=2 active contacting geoms on `side` touching `obj_id` (or accepts explicit `contact_geoms` as `chain_id`/geom IDs), solves damped pad-space IK with active-set joint bounds (and optional one-sided inter-chain `self_clear_m` barrier) on private `MjData`, tracks the SE(3) rigid-body contact centroid (or custom dense `pad_schedule` channels `angle_deg`/`open_m`/`lift_m`/`normal_n`/`tangent_n`/`offset_m` composed before `exit_window_s`), and applies exact SSOT affine-servo radial clamping + tangential preload + analytical `biasprm[2]` damping compensation.

## synthesize_contact_span
<!-- id: synthesize_contact_span | symbols: ctx.kin.synthesize_contact_span, synthesize_contact_span | summary: Build collision-free entry, object-relative loaded carry, and exit Candidate(s) in one call. -->
- `ctx.kin.synthesize_contact_span(cand, side, obj_id, t_span, keyframe, *, normal_forces=None, entry_s=0.30, exit_s=0.30, entry_lift_m=0.010, clear_m=0.005, digit_clear_m=0.0008, lead_s=0.12, smooth_s=0.030, guide_source='video', guide_alpha=1.0, transition_knots=5, ...) -> Candidate | list[Candidate]`
- Shares clearance-projected entry/exit IK across a list of `normal_forces` preload dicts so one call produces a ready-to-evaluate parallel `ctx.eval_native(cands)` batch. Pass `guide_source='geometry'` when `c0`/video tracks have large drift to synthesize monotone geometric entry/exit transitions directly from `keyframe` without pulling toward `video` or `cand`.

## discover_contact_spans
<!-- id: discover_contact_spans | symbols: ctx.kin.discover_contact_spans, discover_contact_spans | summary: Discover contiguous contract spans, matching contact pads, bimanual partners, and physics-derived force estimates. -->
- `ctx.kin.discover_contact_spans(cand=None, *, entities=None, sides=None, near_margin_m=0.018, tip_bias_m=0.002, accel_smooth_s=0.04, safety_factor=2.0, min_carry_force_n=3.0, contact_force_n=1.0, inertial_accel_cap_g=2.0) -> list[dict]`
- Parses `ctx.meta['phase_contract']` dynamically, selects closest collision pads per required `load_groups` plus near-surface chains, detects bimanual overlapping partners, reads mass/gravity/friction directly from `ctx.model`, and estimates per-pad normal force from Newton's 2nd Law + Coulomb friction.

## balance_contact_forces
<!-- id: balance_contact_forces | symbols: ctx.kin.balance_contact_forces, balance_contact_forces | summary: Balance single-hand or bimanual contact forces via dimensionless 6D wrench-matrix nullspace projection + gravity, 6-DoF wrist feedforward, and Coulomb wrench_counterexample diagnostics. -->
- `ctx.kin.balance_contact_forces(obj_id, obj_pose, contacts, *, balance_ratio=0.92, gravity_comp=1.0, external_wrench_world=None, wrench_reg=0.01, wrist_feedforward=True, max_wrist_ff_m=0.03, max_wrist_ff_rad=0.25, clip_to_bounds=True) -> dict`
- `contacts` accepts `{side: (keyframe, normal_forces_n)}` (single or multi-hand) or `(side, keyframe, normal_forces_n)`, where `normal_forces_n` is a scalar (N) across `keyframe['geom_reports']` or a `{chain_id/region_tag/geom_id: N}` dict. Projects unbalanced net wrenches via `I - balance_ratio * G^+ G`, distributes `-gravity_comp * m * g` (or explicit 6D `external_wrench_world`) via `G^+`, delegates joint deltas to `force_to_ctrl_delta`, applies exact 6-DoF `mjTRN_SITE` wrist compliance feedforward when available, rejects constrained/articulated links unless `external_wrench_world` is passed, and automatically attaches a polygonal Coulomb `wrench_counterexample` when infeasible.

## compile_contact_spans
<!-- id: compile_contact_spans | symbols: ctx.kin.compile_contact_spans, compile_contact_spans | summary: Compile all active contract spans into balanced, clearance-projected Candidate(s) sharing IK across force_scales. -->
- `ctx.kin.compile_contact_spans(cand=None, spans=None, *, overrides=None, force_scales=1.0, safety_factor=2.0, min_carry_force_n=3.0, contact_force_n=1.0, inertial_accel_cap_g=2.0, balance_ratio=0.92, gravity_comp=1.0, wrench_reg=0.01, wrist_feedforward=True, max_wrist_ff_m=0.03, max_wrist_ff_rad=0.25, entry_s=0.25, exit_s=0.25, entry_lift_m=0.0, exit_lift_m=0.0, clear_m=0.005, digit_clear_m=0.0006, local_sigma_m=0.018, floor_z_m=0.0, lead_s=0.015, smooth_s=0.025, follow_excursion=0.0, restore_idle=0.0, guard_after_release=False, guard_margin_m=0.006, transition_knots=5, max_iters=14, return_report=False) -> Candidate | list[Candidate] | dict`
- Zero-arg Turn-1 compiler (`cand=None` -> `ctx.base()`, `spans=None` -> `discover_contact_spans()`). Groups overlapping bimanual co-carrying partners into shared 6D wrench solves (with continuous solo-to-bimanual blending during staggered overlaps), applies SE(3)-covariant world gravity compensation and 6-DoF wrist feedforward, protects adjacent same-hand span boundaries automatically, and shares all geometry/transition IK across `force_scales` (e.g. `(0.8, 1.0, 1.5)`). Customize any span via `overrides={span_idx: {'seed_t_s', 'start_s', 'end_s', 'pads', 'normal_force_n', 'offset_world_m', 'entry_s', 'exit_s', 'entry_lift_m', 'exit_lift_m', 'follow_excursion', 'pin_excursion', 'restore_idle', 'guard_after_release', 'guard_margin_m', 'skip', ...}}`.

## arm_reachability
<!-- id: arm_reachability | symbols: ctx.kin.arm_reachability, arm_reachability | summary: Arm IK reachability and joint-limit / wrist-camera margin diagnostics. -->
- `ctx.kin.arm_reachability(side, wrist_pos, wrist_quat, prev_arm_q=None, *, include_wrist_camera=None) -> dict`

## all_chain_fidelity
<!-- id: all_chain_fidelity | symbols: ctx.kin.all_chain_fidelity, all_chain_fidelity | summary: Per-chain active/idle posture drift against raw video tracks. -->
- `ctx.kin.all_chain_fidelity(row_or_dense, t0=None, t1=None, *, max_fk_samples=None) -> dict`

## phase_coverage
<!-- id: phase_coverage | symbols: ctx.kin.phase_coverage, phase_coverage | summary: Advisory per-phase contact load coverage against the active contact plan. -->
- `ctx.kin.phase_coverage(row, *, steps=None, history=True, force_n=None, grace_s=None) -> dict`

## discover_passive_mechanisms
<!-- id: discover_passive_mechanisms | symbols: ctx.kin.discover_passive_mechanisms, discover_passive_mechanisms | summary: Enumerate compiled passive hinge/slide mechanism joints, physical_range, limit_margin, passive dynamics, and child collision geoms. -->
- `ctx.kin.discover_passive_mechanisms() -> list[dict]`
- Use this on articulated or fixed-base assemblies instead of 6D free-floating gravity balancing. Each row exposes `joint_id`, `joint_name`, `physical_range`, `limit_margin`, `stiffness`, `damping`, and `frictionloss`; pass `joint_id` (always blind-safe) or `joint_name` to downstream mechanism primitives.

## passive_joint_reference_track
<!-- id: passive_joint_reference_track | symbols: ctx.kin.passive_joint_reference_track, passive_joint_reference_track | summary: Return authoritative scalar reference_passive_qpos trajectory for a passive joint from scene coupling data. -->
- `ctx.kin.passive_joint_reference_track(joint_or_part, *, t0=None, t1=None) -> dict | None`

## mechanism_generalized_demand
<!-- id: mechanism_generalized_demand | symbols: ctx.kin.mechanism_generalized_demand, mechanism_generalized_demand | summary: Compute exact constraint-free 1-DoF generalized force/torque demand for a passive hinge/slide via private RNE + mj_mulM + mj_passive. -->
- `ctx.kin.mechanism_generalized_demand(joint_or_part, *, q_target=None, qdot=0.0, qddot=0.0, motion_dir=None, base_pose=None) -> dict`

## mechanism_demand_profile
<!-- id: mechanism_demand_profile | symbols: ctx.kin.mechanism_demand_profile, mechanism_demand_profile | summary: Sweep reference passive-joint trajectory through constraint-free RNE to expose demand, gravity-assisted windows, and exact dead-center sign flips. -->
- `ctx.kin.mechanism_demand_profile(joint_or_part, t_span=None, *, n_samples=25, base_pose=None) -> dict`
- Returns `times_s`, `q_ref`, `tau_bias`, `tau_required`, `gravity_assisted`, `sign_flip_times_s` (dead-center crossings where gravity flips from resisting to assisting), `motion_onset_s`, `motion_end_s`, `peak_resist_tau`, and `peak_assist_tau`.

## body_local_surface_frame
<!-- id: body_local_surface_frame | symbols: ctx.kin.body_local_surface_frame, body_local_surface_frame | summary: Inspect compiled collision geometry of any body or articulated part: local AABB, thin-plate thickness, world PCA axes, and opposing surface face centers/normals. -->
- `ctx.kin.body_local_surface_frame(body_or_part, *, t_s=None, q_passive=None, base_pose=None) -> dict`
- Poses a private `MjData` at `t_s` and/or explicit `q_passive`/`base_pose` and returns exact compiled geometry (`extents_local_m`, `thickness_m`, `thin_axis_world`, `principal_axes_world_3x3`, `surface_faces_world['plus_thin'|'minus_thin']`, plus `joint_axis_world`/`joint_anchor_world_m` for passive parts).

## audit_mechanism_rollout
<!-- id: audit_mechanism_rollout | symbols: ctx.kin.audit_mechanism_rollout, audit_mechanism_rollout | summary: Audit a materialized native rollout against passive-joint reference and base stability, pinpointing exact first divergence time and mode. -->
- `ctx.kin.audit_mechanism_rollout(row, joint_or_part, t_span=None, *, n_samples=41, divergence_tol=None, contact_threshold_n=0.05) -> dict`
- Reports `q_err_max_abs`, `q_err_rms`, `q_err_terminal`, `base_drift_max_mm`, `hand_child_contact_n`, and `first_divergence` (`time_s`, `direction: 'lagging'|'overshooting'|'drifting'`, `base_pos_err_mm`, `active_hand_contact_n`).

## solve_mechanism_drive
<!-- id: solve_mechanism_drive | symbols: ctx.kin.solve_mechanism_drive, solve_mechanism_drive | summary: Unilateral 1-DoF Jacobian-projected contact force allocation and verified actuator preload for a passive hinge/slide. -->
- `ctx.kin.solve_mechanism_drive(side, joint_or_part, keyframe, *, target_tau_q=None, target_q_delta=None, q_current=None, qdot=0.0, qddot=0.0, base_pose=None, contact_geoms=None, safety_factor=1.5, min_drive_effort=0.0, assist_mode='brake', wrist_feedforward=True, ...) -> dict`
- Returns `ok=False` with an explicit `counterexample` whenever the contact cone cannot generate the requested generalized force direction, the contact has zero actuation Jacobian without wrist feedforward, or actuators saturate below demand. During gravity-assisted motion, `assist_mode='brake'` requests controlled braking (`tau_dyn`, never slamming); pass `assist_mode='coast'` for unilateral push-side following at `min_drive_effort`.

## solve_base_stabilization
<!-- id: solve_base_stabilization | symbols: ctx.kin.solve_base_stabilization, solve_base_stabilization | summary: Compute minimal downward stabilizing preload and verify actuator-realizable no-slip friction margin for a free assembly base. -->
- `ctx.kin.solve_base_stabilization(hold_side, root_entity, hold_keyframe, applied_wrench_world, *, base_pose=None, passive_qpos=None, support_normal_world=None, support_friction_mu=None, contact_geoms=None, safety_factor=1.5, wrist_feedforward=True, ...) -> dict`

## compile_mechanism_drive
<!-- id: compile_mechanism_drive | symbols: ctx.kin.compile_mechanism_drive, compile_mechanism_drive | summary: Optional multi-knot 1-DoF drive helper sharing contact IK across force_scales (prefer mechanism_demand_profile + body_local_surface_frame + incremental edits when fine-tuning contact faces or dead-center transitions). -->
- `ctx.kin.compile_mechanism_drive(cand=None, *, joint_or_part, drive_side, t_span, hold_side=None, force_scales=(1.0,), assist_mode='brake', n_knots=5, init_keyframe=None, hold_init_keyframe=None, prior_scale=None, return_report=False, ...) -> Candidate | list[Candidate] | dict`
- Pass `init_keyframe` (and optional `hold_init_keyframe` / `prior_scale`) to auto-select contacts and rigidly transport geometric priors across knots instead of sampling drifted `c0`.

## support_balance
<!-- id: support_balance | symbols: ctx.kin.support_balance, support_balance | summary: Quasistatic planar support normal load, sliding friction margin, and overturning moment audit. -->
- `ctx.kin.support_balance(obj_id, *, applied_wrench_world=(0,0,0,0,0,0), applied_point_world_m=None, base_pose=None, passive_qpos=None, support_normal_world=None, support_point_world_m=None, support_friction_mu=None, pivot_axis_world=None, contact_friction_mu=None) -> dict`
