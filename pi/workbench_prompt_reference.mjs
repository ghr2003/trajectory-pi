/**
 * Single Source of Truth (SSOT) for cold-start white-box workbench prompt documentation,
 * shared by both Production Pass-2 (`pi/session.mjs`) and Research Eval Solver (`pi/research.mjs`).
 *
 * Strictly red-line compliant:
 * - Zero hardware/anatomy/task/object hardcoding or forbidden blind vocabulary.
 * - Live-verified exact signatures and return keys matching `workbench/kin_api.py`.
 * - Explicit `ctx.meta['key']` dict-access contract, stateless sandbox rules, and high-frequency pitfalls.
 */

export const WORKBENCH_META_AND_CONVENTIONS = `- **\`ctx.meta\` is a read-only \`mappingproxy\` (dict) — ALWAYS subscript \`ctx.meta['key']\`, NEVER attribute access \`ctx.meta.key\`**. Top-level keys: \`'opening_summary'\`, \`'phase_contract'\`, \`'phase_contract_breakpoints_s'\`, \`'eval_native_params'\`, \`'embodiment_card'\`, \`'hands'\`, \`'objects'\`, \`'body_ids'\`, \`'geom_ids'\`, \`'regions'\`, \`'joint_ids'\`, \`'actuator_ids'\`, \`'kp'\`, \`'ctrlrange'\`, \`'dt_s'\`, \`'nq'\`, \`'nv'\`, \`'nu'\`, \`'task_end_reference_s'\`.
- **\`c0.dense_commands\` is a read-only dict (access via \`['key']\`, not attributes)**: for N controls and H hands, keys are \`'wrist_position_world_m'\` [N,H,3], \`'wrist_quaternion_wxyz'\` [N,H,4], \`'actuator_target'\` [N,nu], \`'actual_time_s'\` [N+1], \`'reference_time_s'\` [N+1], and \`'hand_order'\`.
- **Quaternion & \`Rotation\` convention**: All workbench/MuJoCo quaternions are \`wxyz\`; \`scipy.spatial.transform.Rotation.from_quat\` expects \`xyzw\` (\`np.roll(q, -1, axis=-1)\` -> \`from_quat\`; \`np.roll(rot.as_quat(), 1, axis=-1)\` -> \`wxyz\`). \`Rotation.from_rotvec\` requires shape \`(3,)\` or \`(N, 3)\` (never 1D length-N). Prefer \`ctx.math.quat_slerp_wxyz\`, \`ctx.math.quat_hemisphere_align\`, and \`Pose\`.`;

export const WORKBENCH_KIN_REFERENCE = `- **White-Box Kinematics (\`ctx.kin\` — read-only on \`ctx.data\`, zero hidden rollouts; prefer built-ins over hand-rolled IK/spline loops)**:
  - **Discovery & exact input conventions**:
    - \`ctx.kin.chains\` -> tuple of \`{chain_id, side, root_body_id, endpoint_body_id, geom_ids, region_tags, actuator_ids}\`; \`ctx.kin.is_arm_enforced\` -> bool.
    - \`obj_pose=None\` reuses \`key['obj_pose']\` when fitted for the same \`obj_id\` or auto-samples \`obj_id\`'s reference pose at \`key['t_s']\` (or pass 7D \`xyz+wxyz\` / \`Pose\`).
    - Keys in \`gaps\` (meters, \`0.0\`=surface contact), \`normal_forces_n\` (Newtons inward), \`goals\` (3D world m), and \`pins\` accept any \`chain_id\` on \`side\` (read from \`opening_summary['hand_chains']\`, \`clearance_map\`, or \`ctx.kin.chains\`), unique \`region_tag\`, or collision \`geom_id\` belonging to \`side\`.
  - **Complete exact signatures & return keys**:
    - \`ctx.kin.clearance_map(obj_id, side=None, t=None, ref='actual')\` -> formatted table of per-chain \`chain_id\`, endpoint \`g=<geom_id>\`, signed \`clr\` (mm), \`Fn\` (N), and servo \`lag\` (deg).
    - \`ctx.kin.object_reference_track(obj_id, *, t0=None, t1=None)\` -> \`{'times_s', 'pos_world_m', 'quat_wxyz', 'poses_wxyz'}\`.
    - \`ctx.kin.sample_keyframe(cand, side, t_s)\` -> \`{'t_s', 'pos_m', 'quat_wxyz', 'ctrl'}\` (requires all 3 args: \`cand, side, t_s\`).
    - \`ctx.kin.hand_fk(side, pos, quat, ctrl, geom_ids=None, *, jac=False)\` -> \`{'geom_ids', 'xyz', 'rot', 'actuator_ids'}\` (plus \`'jac'\` when \`jac=True\`).
    - \`ctx.kin.hand_gaps(side, pos, quat, ctrl, obj_id, obj_pose, geom_ids=None)\` -> \`{'geom_ids', 'gap', 'point', 'gradient', 'obj_geom', 'other', 'actuator_ids'}\` (all meters; negative \`gap\` = penetration).
    - \`ctx.kin.force_to_ctrl_delta(side, pos, quat, ctrl, body_ids, points_world_m, forces_world_n, *, clip_to_bounds=True)\` -> \`{'ctrl_target', 'delta_ctrl', 'joint_torque_nm', 'clamped_torque_nm', 'actuator_ids', 'body_ids', 'ctrl_saturated', 'force_saturated'}\`.
    - \`ctx.kin.fit_contact_keyframe(side, obj_id, obj_pose, prior_key, *, goals=None, gaps=None, pins=None, init_key=None, clear_m=0.0015, digit_clear_m=None, floor_z_m=0.0, prior_scale=(0.015, 0.14, 0.24), local_sigma_m=None, goal_sigma_m=0.003, gap_sigma_m=0.0008, pin_sigma_m=0.00025, max_iters=12, ...)\` -> fitted keyframe dict (\`'t_s', 'pos_m', 'quat_wxyz', 'ctrl', 'obj_pose', 'obj_pose_obj_id', 'converged', 'wrist_delta_mm', 'wrist_delta_deg', 'geom_reports'\`).
    - \`ctx.kin.apply_contact_preload(side, obj_id, obj_pose, keyframe, normal_forces_n, *, clip_to_bounds=True)\` -> preloaded keyframe dict.
    - \`ctx.kin.interpolate_hand_path(cand, side, keyframes, *, obj_track=None, smooth_s=0.03, ramp_in_s=0.15, end_s=None, ramp_out_s=0.0)\` -> \`Candidate\`.
    - \`ctx.kin.transport_keyframe(keyframe, from_obj_pose, to_obj_pose)\` -> rigidly transported keyframe dict.
    - \`ctx.kin.roll_contact_keyframes(side, obj_id, obj_pose, start_key, target_prior, *, pin_geom_ids, steps=4, gap_m=0.0, **fit_kwargs)\` -> \`list[keyframe]\`.
    - \`ctx.kin.continue_moving_contact(cand, side, obj_id, targets, *, history_weight=0.35, gap_m=0.0004, preload_n=1.0, **fit_kwargs)\` -> \`list[keyframe]\`.
    - \`ctx.kin.retime_hand_window(cand, side, times_s, delay_s)\` -> \`Candidate\` (\`times_s=(on, full, fade, off)\`).
    - \`ctx.kin.swing_about_object(cand, side, obj_id, times_s, rotvec_deg, *, translate_m=(0.0, 0.0, 0.0))\` -> \`Candidate\`.
    - \`ctx.kin.detect_rotation_strokes(obj_id, *, t_range=None, axis_world=None, min_speed_deg_s=30.0, min_arc_deg=8.0, merge_gap_s=0.18, smooth_s=0.032, side=None)\` -> \`{'axis_world', 'net_arc_deg', 'strokes', 'interaction_windows_s'}\`.
    - \`ctx.kin.plan_axial_gait(cand, side, obj_id, strokes, *, axis_world=None, contact_geoms=None, counter_side=None, counter_angle_gain=0.0, normal_force_n=4.0, tangential_force_n=0.0, open_margin_m=0.004, axial_lift_m=0.0, stroke_axial_relief_m=0.0, unwind_fraction=1.0, stroke_scale=1.0, stroke_overrides=None, lead_s=0.0, compensate_damping=True, exit_window_s=None, pad_schedule=None, self_clear_m=None, self_clear_sigma_m=0.0001, ...)\` -> \`Candidate\`.
    - \`ctx.kin.synthesize_contact_span(cand, side, obj_id, t_span, keyframe, *, normal_forces=None, entry_s=0.30, exit_s=0.30, entry_lift_m=0.010, clear_m=0.005, digit_clear_m=0.0008, lead_s=0.12, smooth_s=0.030, ...)\` -> \`Candidate | list[Candidate]\` (pass list of preload dicts to share transition IK across a parallel \`ctx.eval_native\` sweep).
    - \`ctx.kin.discover_contact_spans(cand=None, *, entities=None, sides=None, near_margin_m=0.018, tip_bias_m=0.002, accel_smooth_s=0.04, safety_factor=2.0, min_carry_force_n=3.0, contact_force_n=1.0, inertial_accel_cap_g=2.0)\` -> \`list[dict]\` (\`'span_idx', 'entity_id', 'body_id', 'kinematic_mode', 'is_whole_free_rigid', 'side', 'carry', 't_span_s', 'active_span_s', 'seed_t_s', 'pads', 'chain_ids', 'partner_sides', 'mass_kg', 'friction_mu', 'accel_p90_m_s2', 'est_normal_force_n', 'min_gap_mm'\`).
    - \`ctx.kin.balance_contact_forces(obj_id, obj_pose, contacts, *, balance_ratio=0.92, gravity_comp=1.0, external_wrench_world=None, wrench_reg=0.01, wrist_feedforward=True, max_wrist_ff_m=0.03, max_wrist_ff_rad=0.25, clip_to_bounds=True)\` -> \`{'obj_id', 'obj_pose', 'mass_kg', 'characteristic_arm_m', 'keyframes', 'per_hand', 'net_raw_wrench', 'net_internal_wrench_residual', 'target_load_wrench', 'achieved_load_wrench', 'wrench_counterexample?'}\` (automatically attaches a Coulomb friction-cone \`wrench_counterexample\` when infeasible; rejects articulated/fixed-base links unless \`external_wrench_world\` is passed).
    - \`ctx.kin.compile_contact_spans(cand=None, spans=None, *, overrides=None, force_scales=1.0, balance_ratio=0.92, gravity_comp=1.0, wrist_feedforward=True, max_wrist_ff_m=0.03, max_wrist_ff_rad=0.25, entry_s=0.25, exit_s=0.25, entry_lift_m=0.0, exit_lift_m=0.0, clear_m=0.005, lead_s=0.015, smooth_s=0.025, follow_excursion=0.0, restore_idle=0.0, guard_after_release=False, return_report=False, ...)\` -> \`Candidate | list[Candidate] | dict\` (compiles all contract spans with shared bimanual 6D wrench balancing, SE(3)-covariant gravity load, 6-DoF wrist feedforward, and shared IK across \`force_scales\`; customize any span via \`overrides={idx: {'seed_t_s', 'start_s', 'end_s', 'pads', 'normal_force_n', 'offset_world_m', 'entry_lift_m', 'exit_lift_m', 'follow_excursion', 'pin_excursion', 'restore_idle', 'guard_after_release', 'skip', ...}}\`).
    - \`ctx.kin.discover_passive_mechanisms()\` -> \`list[{'joint_id', 'joint_name', 'joint_type', 'body_id', 'body_name', 'root_entity_id', 'root_is_free', 'physical_range', 'stiffness', 'damping', 'frictionloss', 'child_collision_geoms'}]\`.
    - \`ctx.kin.passive_joint_reference_track(joint_or_part, *, t0=None, t1=None)\` -> \`{'joint_name', 'times_s', 'qpos', 'source'} | None\`.
    - \`ctx.kin.mechanism_demand_profile(joint_or_part, t_span=None, *, n_samples=25, base_pose=None)\` -> \`{'times_s', 'q_ref', 'tau_bias', 'tau_required', 'gravity_assisted', 'sign_flip_times_s', 'motion_onset_s', 'motion_end_s', 'peak_resist_tau', 'peak_assist_tau'}\` (exact RNE sweep revealing gravity dead-center sign flips and resist vs brake phases; single-state query: \`ctx.kin.mechanism_generalized_demand(joint_or_part, *, q_target=None, qdot=0.0, qddot=0.0, motion_dir=None, base_pose=None)\`).
    - \`ctx.kin.body_local_surface_frame(body_or_part, *, t_s=None, q_passive=None, base_pose=None)\` -> \`{'pos_world_m', 'rot_world_3x3', 'extents_local_m', 'thickness_m', 'thin_axis_world', 'principal_axes_world_3x3', 'surface_faces_world', 'joint_axis_world?'}\` (compiled collision geometry faces & thin-plate normals).
    - \`ctx.kin.audit_mechanism_rollout(row, joint_or_part, t_span=None, *, n_samples=41, divergence_tol=None)\` -> \`{'q_err_max_abs', 'q_err_rms', 'q_err_terminal', 'first_divergence', 'base_drift_max_mm', 'hand_child_contact_n'}\`.
    - \`ctx.kin.solve_mechanism_drive(side, joint_or_part, keyframe, *, target_tau_q=None, target_q_delta=None, assist_mode='brake', ...)\` / \`ctx.kin.solve_base_stabilization(hold_side, root_entity, hold_keyframe, applied_wrench_world, *, safety_factor=1.5, ...)\` / \`ctx.kin.compile_mechanism_drive(cand=None, *, joint_or_part, drive_side, t_span, hold_side=None, force_scales=(1.0,), assist_mode='brake', ...)\` / \`ctx.kin.support_balance(obj_id, *, applied_wrench_world=(0,0,0,0,0,0), ...)\`.
    - \`ctx.kin.trim_carry_pose(row, side, obj_id, t_range, *, gains=(0.35, 0.65, 0.95), ramp_s=0.22, blur_s=0.095, lead_s=0.02, limit_m=0.024, limit_deg=19.0, hold_end=False, relative_to=None, ...)\` -> \`list[Candidate]\` (pass \`relative_to=other_id\` for two-body relative alignment).
    - \`ctx.kin.review_rollout(row, side, t_range, *, obj_id=None, n_samples=61, include_trace=False, force_threshold_n=0.05, onset_fraction=1/3, pre_onset_window_s=0.05)\` -> \`{'wrist_pos_mm', 'wrist_rot_deg', 'posture_mm', 'joint_rms_deg', 'chain_tip_review', 'obj_pos_mm', 'obj_rot_deg', 'obj_tilt_deg', 'chain_mean_load_n', 'onset_backtrace', ...}\`.
    - \`ctx.kin.polish_trajectory(row, side, t_range, *, strengths=(0.2, 0.45, 0.8), chains=None, step_s=0.05, smooth_s=0.105, ramp_s=0.35, hold_end=False, ...)\` -> \`list[Candidate]\`.
    - \`ctx.kin.sample_contact_loads(row, side, obj_id, t_range, *, n_samples=101, force_threshold_n=0.05)\` -> dict.
    - \`ctx.kin.arm_reachability(side, wrist_pos, wrist_quat, prev_arm_q=None, *, include_wrist_camera=None)\` -> dict.
    - \`ctx.kin.all_chain_fidelity(row_or_dense, t0=None, t1=None, *, max_fk_samples=None)\` -> dict.
    - \`ctx.kin.phase_coverage(row, *, steps=None, history=True, force_n=None, grace_s=None)\` -> dict.
  - **1) Fast multi-span compilation & force-scale sweep (recommended Turn-1 starter)**:
    \`\`\`python
    spans = ctx.kin.discover_contact_spans()
    cands = ctx.kin.compile_contact_spans(spans=spans, force_scales=(0.8, 1.0, 1.5))
    br = ctx.eval_native(cands, stop_on_failure=False)
    \`\`\`
  - **2) Low-level single-span contact onset / preload / transport synthesis**:
    \`\`\`python
    tr = ctx.kin.object_reference_track(obj_id)  # {'times_s','pos_world_m','quat_wxyz','poses_wxyz'}
    cids = [c['chain_id'] for c in ctx.kin.chains if c['side'] == side]
    k_pre, k0 = ctx.kin.sample_keyframe(c0, side, t_pre), ctx.kin.sample_keyframe(c0, side, t_touch)
    fit = ctx.kin.fit_contact_keyframe(side, obj_id, None, k0, gaps={cids[0]: 0.0, cids[1]: 0.0})
    loaded = ctx.kin.apply_contact_preload(side, obj_id, None, fit, {cids[0]: 3.0, cids[1]: 3.0})
    c1 = ctx.kin.interpolate_hand_path(c0, side, [(t_pre, k_pre), (t_touch, fit), (t_load, loaded)], obj_track=tr, end_s=t_release, ramp_out_s=0.15)
    \`\`\`
  - **3) Object pose drift during carry or two-body alignment**: \`cands = ctx.kin.trim_carry_pose(row, side, obj_id, (t_load, t_end), relative_to=ref_id_or_None)\` -> pass \`cands\` directly to \`ctx.eval_native(cands)\`.
  - **4) Passive 1-DoF articulated mechanism (hinge/slide) white-box workflow**:
    \`\`\`python
    m0 = ctx.kin.discover_passive_mechanisms()[0]
    prof = ctx.kin.mechanism_demand_profile(m0['joint_id'])        # gravity dead-center sign_flip_times_s & peak tau
    surf = ctx.kin.body_local_surface_frame(m0['joint_id'], t_s=t) # exact thin-plate faces & lever edge
    aud = ctx.kin.audit_mechanism_rollout(row, m0['joint_id'])     # first_divergence (lag/overshoot) + base drift
    \`\`\`
  - **5) Wrist / posture / idle-chain drift vs Real RGB (plus earliest drift onset backtrace)**: \`print(ctx.kin.review_rollout(row, side, (t0, t1), obj_id=obj_id))\`; \`cands = ctx.kin.polish_trajectory(row, side, (t0, t1), chains=None)\` (pass \`chains=idle_cids\` to polish idle chains while preserving contact preload).`;

export const WORKBENCH_PITFALLS = `- **High-frequency pitfalls to avoid**:
  - \`blend_window('video', t_range, ...)\`: \`'video'\` tracks cover wrists and chain joints only (not non-chain actuators); pass \`scope='wrists'\` or \`scope=[c['chain_id'] for c in ctx.kin.chains]\`, not default \`scope='all'\` when extra actuators exist.
  - \`hold_end=True\` in \`polish_trajectory\` / \`trim_carry_pose\` requires \`t_range[1]\` to reach the final command timestamp.
  - \`gaps\` / \`pins\` / \`normal_forces_n\` keys must be \`chain_id\`s or collision \`geom_id\`s belonging to that \`side\` (read directly from \`ctx.meta['opening_summary']['hand_chains']\` or \`ctx.kin.chains\`).
  - Never mutate \`ctx.data\` inside reusable helpers; use \`ctx.kin.hand_fk\` / \`hand_gaps\` or a private \`mujoco.MjData(ctx.model)\`.`;

export const PRODUCTION_SANDBOX_REUSE_GUIDE = `- **Stateless Python sandbox & cross-turn reuse (\`ctx.workspace\`)**:
  - Each \`python\` call runs in a fresh namespace. \`exec\`, \`eval\`, \`globals\`, \`locals\`, \`open\`, dunder attributes (\`__class__\`, \`__mul__\`, etc.), and \`mujoco.rollout\` are strictly forbidden.
  - Data store: \`ctx.workspace.put(key, val)\` / \`ctx.workspace.get(key, default=None)\` / \`ctx.workspace.keys(prefix=None)\` (lists data keys only) / \`ctx.workspace.delete(key)\`.
  - Reusable helpers: define a function and call \`ctx.workspace.save_fn(name, fn_or_src)\` (overwrites cleanly — never use \`exec\`), then call \`fn = ctx.workspace.use(name)\` or \`ctx.workspace.load_fn(name, **overrides)\`; inspect saved source via \`ctx.workspace.source(name)\` and list saved functions via \`list(ctx.workspace.summary()['defs'])\`. Saved functions automatically receive \`ctx, np, math, json, mujoco, Rotation, Pose, world_to_frame, frame_to_world, rigid_carry\` and can call other saved helpers via \`ctx.workspace.use('other')\`.`;

export const RESEARCH_SOLVER_SANDBOX_REUSE_GUIDE = `- **Stateless Python sandbox & cross-turn reuse (\`desk/<module>.py\`)**:
  - Each \`python\` call runs in a fresh namespace. Save reusable helpers to \`desk/<module>.py\` (no leading \`_\`) and import with \`import <module>\` or \`from <module> import name\` (never \`import *\`, \`desk.<module>\`, \`exec\`, \`eval\`, \`globals\`, \`open\`, or private \`_attrs\`).
  - Inside \`desk/<module>.py\`, NEVER mutate \`ctx.data\` (e.g. \`d.qpos[:] = ...\`, \`mj_forward(d)\`) — the AST audit blocks \`ctx.data\` mutation in desk modules; use \`ctx.kin.hand_fk\` / \`hand_gaps\` or a private \`mujoco.MjData(ctx.model)\`.`;

export const TURN1_RECON_GUIDANCE = `- **Single-turn recon**: Read \`acceptance_contract\`, \`physics_card['contact_physics']\`, \`hand_chains\` (including \`chain_geoms\`), \`phases\`, and \`baseline_eval\` directly from the Turn-0 \`Opening Workbench Summary\` (also at \`ctx.meta['opening_summary']\`) instead of spending early turns printing \`ctx.model\` tables. Combine \`ctx.load_batch(baseline_ref)\`, \`object_reference_track\`, \`clearance_map\`, \`ctx.intent\`, and \`ctx.show\` into **one** Turn-1 Python script so your first \`ctx.eval_native\` hypothesis runs by Turn 2–3.`;
