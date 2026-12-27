/**
 * Single Source of Truth (SSOT) for cold-start white-box workbench prompt documentation,
 * shared by both Production Pass-2 (`pi/session.mjs`) and Research Eval Solver (`pi/research.mjs`).
 *
 * Strictly red-line compliant:
 * - Zero hardware/anatomy/task/object hardcoding or forbidden blind vocabulary.
 * - Live-verified exact signatures and return keys matching `workbench/kin_api.py`.
 * - Input-routed static branches (strong mocap prior vs weak monocular RGB prior + optional passive mechanism add-on).
 * - Explicit `ctx.meta['key']` dict-access contract, stateless sandbox rules, and high-frequency pitfalls.
 */

export const WORKBENCH_META_AND_CONVENTIONS = `- **\`ctx.meta\` is a read-only \`mappingproxy\` (dict) — ALWAYS subscript \`ctx.meta['key']\`, NEVER attribute access \`ctx.meta.key\`**. Top-level keys: \`'opening_summary'\`, \`'phase_contract'\`, \`'phase_contract_breakpoints_s'\`, \`'eval_native_params'\`, \`'embodiment_card'\`, \`'hands'\`, \`'objects'\`, \`'body_ids'\`, \`'geom_ids'\`, \`'regions'\`, \`'joint_ids'\`, \`'actuator_ids'\`, \`'kp'\`, \`'ctrlrange'\`, \`'dt_s'\`, \`'nq'\`, \`'nv'\`, \`'nu'\`, \`'task_end_reference_s'\`.
- **\`c0.dense_commands\` is a read-only dict (access via \`['key']\`, not attributes)**: for N controls and H hands, keys are \`'wrist_position_world_m'\` [N,H,3], \`'wrist_quaternion_wxyz'\` [N,H,4], \`'actuator_target'\` [N,nu], \`'actual_time_s'\` [N+1], \`'reference_time_s'\` [N+1], and \`'hand_order'\`.
- **Quaternion & \`Rotation\` convention**: All workbench/MuJoCo quaternions are \`wxyz\`; \`scipy.spatial.transform.Rotation.from_quat\` expects \`xyzw\` (\`np.roll(q, -1, axis=-1)\` -> \`from_quat\`; \`np.roll(rot.as_quat(), 1, axis=-1)\` -> \`wxyz\`). \`Rotation.from_rotvec\` requires shape \`(3,)\` or \`(N, 3)\` (never 1D length-N). Prefer \`ctx.math.quat_slerp_wxyz\`, \`ctx.math.quat_hemisphere_align\`, and \`Pose\`.`;

const KIN_DISCOVERY_CONVENTIONS = `  - **Discovery & exact input conventions**:
    - \`ctx.kin.chains\` -> tuple of \`{chain_id, side, root_body_id, endpoint_body_id, geom_ids, region_tags, actuator_ids}\` (\`cids = [c['chain_id'] for c in ctx.kin.chains if c['side'] == side]\`); \`ctx.kin.is_arm_enforced\` -> bool.
    - \`obj_pose=None\` reuses \`key['obj_pose']\` when fitted for the same \`obj_id\` or auto-samples \`obj_id\`'s reference pose at \`key['t_s']\` (or pass 7D \`xyz+wxyz\` / \`Pose\`).
    - Keys in \`gaps\` (meters, \`0.0\`=surface contact), \`normal_forces_n\` (Newtons inward), \`goals\` (3D world m), and \`pins\` accept any \`chain_id\` on \`side\` (read from \`opening_summary['hand_chains']\`, \`clearance_map\`, or \`ctx.kin.chains\`), unique \`region_tag\`, or collision \`geom_id\` belonging to \`side\`.`;

const KIN_SHARED_CORE_SIGNATURES = `    - \`ctx.kin.clearance_map(obj_id, side=None, t=None, ref='actual')\` -> per-chain \`chain_id\`, \`g=<geom_id>\`, signed \`clr\` (mm), \`Fn\` (N), servo \`lag\` (deg).
    - \`ctx.kin.object_reference_track(obj_id, *, t0=None, t1=None)\` -> \`{'times_s', 'pos_world_m', 'quat_wxyz', 'poses_wxyz'}\`.
    - \`ctx.kin.sample_keyframe(cand, side, t_s)\` -> \`{'t_s', 'pos_m', 'quat_wxyz', 'ctrl'}\` (requires all 3 args: \`cand, side, t_s\`).
    - \`ctx.kin.hand_fk(side, pos, quat, ctrl, geom_ids=None, *, jac=False)\` -> \`{'geom_ids', 'xyz', 'rot', 'actuator_ids'}\` (plus \`'jac'\` when \`jac=True\`).
    - \`ctx.kin.hand_gaps(side, pos, quat, ctrl, obj_id, obj_pose, geom_ids=None)\` -> \`{'geom_ids', 'gap', 'point', 'gradient', 'obj_geom', 'other', 'actuator_ids'}\` (meters; negative \`gap\` = penetration).
    - \`ctx.kin.force_to_ctrl_delta(side, pos, quat, ctrl, body_ids, points_world_m, forces_world_n, *, clip_to_bounds=True)\` -> \`{'ctrl_target', 'delta_ctrl', 'joint_torque_nm', 'clamped_torque_nm', 'actuator_ids', 'body_ids', 'ctrl_saturated', 'force_saturated'}\`.
    - \`ctx.kin.fit_contact_keyframe(side, obj_id, obj_pose, prior_key, *, goals=None, gaps=None, pins=None, init_key=None, clear_m=0.0015, digit_clear_m=None, floor_z_m=0.0, prior_scale=(0.015, 0.14, 0.24), max_iters=12)\` -> fitted keyframe dict (\`'t_s', 'pos_m', 'quat_wxyz', 'ctrl', 'obj_pose', 'converged', 'wrist_delta_mm', 'wrist_delta_deg', 'geom_reports'\`).
    - \`ctx.kin.apply_contact_preload(side, obj_id, obj_pose, keyframe, normal_forces_n, *, clip_to_bounds=True)\` -> preloaded keyframe dict.
    - \`ctx.kin.interpolate_hand_path(cand, side, keyframes, *, obj_track=None, smooth_s=0.03, ramp_in_s=0.15, end_s=None, ramp_out_s=0.0)\` -> \`Candidate\`.
    - \`ctx.kin.transport_keyframe(keyframe, from_obj_pose, to_obj_pose)\` -> rigidly transported keyframe dict.
    - \`ctx.kin.trim_carry_pose(row, side, obj_id, t_range, *, gains=(0.35, 0.65, 0.95), ramp_s=0.22, hold_end=False, relative_to=None)\` -> \`list[Candidate]\`.
    - \`ctx.kin.review_rollout(row, side, t_range, *, obj_id=None, n_samples=61, include_trace=False)\` -> \`{'wrist_pos_mm', 'wrist_rot_deg', 'posture_mm', 'joint_rms_deg', 'chain_tip_review', 'reset_cost_mm', 'obj_pos_mm', 'obj_rot_deg', 'chain_mean_load_n', 'onset_backtrace'}\`.
    - \`ctx.kin.polish_trajectory(row, side, t_range, *, strengths=(0.2, 0.45, 0.8), chains=None, hold_end=False)\` -> \`list[Candidate]\`.
    - \`ctx.kin.retime_hand_window(cand, side, times_s, delay_s)\` / \`ctx.kin.swing_about_object(cand, side, obj_id, times_s, rotvec_deg, *, translate_m=(0.0, 0.0, 0.0))\` -> \`Candidate\`.
    - \`ctx.kin.sample_contact_loads(row, side, obj_id, t_range, *, n_samples=101)\` / \`ctx.kin.arm_reachability(side, wrist_pos, wrist_quat, prev_arm_q=None)\` / \`ctx.kin.all_chain_fidelity(row_or_dense, t0=None, t1=None)\` -> diagnostic dicts.`;

const KIN_STRONG_TIER1_SIGNATURES = `    - \`ctx.kin.discover_contact_spans(cand=None, *, entities=None, sides=None, near_margin_m=0.018)\` -> \`list[dict]\` of inferred interaction spans.
    - \`ctx.kin.compile_contact_spans(cand=None, spans=None, *, overrides=None, force_scales=1.0, balance_ratio=0.92, gravity_comp=1.0, wrist_feedforward=True, entry_s=0.25, exit_s=0.25, clear_m=0.005, smooth_s=0.025, return_report=False)\` -> \`Candidate | list[Candidate] | dict\`.
    - \`ctx.kin.synthesize_contact_span(cand, side, obj_id, t_span, keyframe, *, normal_forces=None, entry_s=0.30, exit_s=0.30, entry_lift_m=0.010, clear_m=0.005, digit_clear_m=0.0008, lead_s=0.12, smooth_s=0.030, guide_source='video', guide_alpha=1.0, transition_knots=5, prior_scale=(0.015, 0.14, 0.24), gap_sigma_m=0.0008, floor_z_m=0.0, max_iters=10)\` -> \`Candidate | list[Candidate]\`.`;

const KIN_WEAK_TIER1_SIGNATURES = `    - \`ctx.kin.body_local_surface_frame(body_or_part, *, t_s=None, q_passive=None, base_pose=None)\` -> local AABB, surface faces, and world PCA axes.
    - \`ctx.kin.seed_surface_keyframe(side, obj_id, obj_pose, anchor_world_m, approach_dir_world, *, tangent_dir_world=None, standoff_m=0.015, t_s=0.0, ctrl=None)\` -> geometry-seeded keyframe dict.
    - \`ctx.kin.synthesize_contact_span(cand, side, obj_id, t_span, keyframe, *, normal_forces=None, entry_s=0.30, exit_s=0.30, entry_lift_m=0.010, clear_m=0.005, digit_clear_m=0.0008, lead_s=0.12, smooth_s=0.030, guide_source='geometry', guide_alpha=1.0, transition_knots=5, prior_scale=(0.08, 0.45, 0.6), gap_sigma_m=0.0008, floor_z_m=0.0, max_iters=10)\` -> \`Candidate | list[Candidate]\`.`;

export const PASSIVE_MECHANISM_ADDON = `  - **Passive 1-DoF Mechanism Add-on (hinge/slide active in this scene)**:
    \`\`\`python
    mech = ctx.kin.discover_passive_mechanisms()[0]
    sf = ctx.kin.body_local_surface_frame(mech['body_name'], t_s=t0)
    kf = ctx.kin.fit_contact_keyframe(side, mech['body_name'], None, prior_kf, gaps={c0_id: 0.0})
    cands = ctx.kin.compile_mechanism_drive(c0, joint_or_part=mech['joint_name'], drive_side=side, t_span=(t0, t1), init_keyframe=kf, force_scales=(1.0, 1.5))
    \`\`\`
    - Tier-2 mechanism catalog (call \`print(ctx.help('kin/<name>'))\` for exact kwargs & return keys): \`ctx.kin.discover_passive_mechanisms\`, \`ctx.kin.passive_joint_reference_track\`, \`ctx.kin.mechanism_demand_profile\`, \`ctx.kin.mechanism_generalized_demand\`, \`ctx.kin.body_local_surface_frame\`, \`ctx.kin.audit_mechanism_rollout\`, \`ctx.kin.solve_mechanism_drive\`, \`ctx.kin.solve_base_stabilization\`, \`ctx.kin.compile_mechanism_drive\`, \`ctx.kin.support_balance\`.`;

const KIN_STRONG_PRIOR_BLOCK = `  - **Strong-Prior Opening Card (3-line contact span synthesis)**:
    \`\`\`python
    kf = ctx.kin.fit_contact_keyframe(side, obj_id, obj_pose, ctx.kin.sample_keyframe(c0, side, t0), gaps={c0_id: 0.0})
    cand = ctx.kin.synthesize_contact_span(c0, side, obj_id, (t0, t1), kf, normal_forces={c0_id: fn})
    br = ctx.eval_native(cand, stop_on_failure=True)
    \`\`\`
  - **Tier-1 Core High-Frequency Signatures (strong mocap prior)**:
${KIN_STRONG_TIER1_SIGNATURES}
${KIN_SHARED_CORE_SIGNATURES}
  - **Tier-2 Specialized Primitives (call \`print(ctx.help('kin/<name>'))\` for exact kwargs & return keys)**:
    - Force balance, axial gait & selective posture: \`ctx.kin.balance_contact_forces\`, \`ctx.kin.roll_contact_keyframes\`, \`ctx.kin.detect_rotation_strokes\`, \`ctx.kin.plan_axial_gait\`, \`ctx.kin.phase_coverage\`, \`ctx.kin.free_blend\`.`;

const KIN_WEAK_PRIOR_BLOCK = `  - **Weak-Prior Opening Card (monocular RGB — seed from geometry + Real RGB anchor)**:
    \`\`\`python
    sf = ctx.kin.body_local_surface_frame(obj_id, t_s=t0)  # + Real RGB anchor
    kf = ctx.kin.seed_surface_keyframe(side, obj_id, obj_pose, anchor_xyz, approach_dir)
    kf = ctx.kin.fit_contact_keyframe(side, obj_id, obj_pose, kf, gaps={c0_id: 0.0}, prior_scale=(0.08, 0.45, 0.6))
    cand = ctx.kin.synthesize_contact_span(c0, side, obj_id, (t0, t1), kf, normal_forces={c0_id: fn}, guide_source='geometry')
    \`\`\`
  - **\`review_rollout\` weak-prior contract**: trust \`obj_pos_mm\`, \`obj_rot_deg\`, \`chain_mean_load_n\`, \`onset_backtrace\`, and Real RGB inspection; do **NOT** chase drift (\`wrist_pos_mm\`, \`wrist_rot_deg\`, \`joint_rms_deg\`) against weak \`'video'\` hand priors.
  - **Weak-prior visual & rolling-commit discipline (Real RGB is sole motion truth)**:
    - Before synthesizing controls, inspect the target span with \`ctx.watch(t0, t1, mode='rgb')\` to see phase transitions, large rotations, and any relative hand-object slide or re-contact (never assume one rigid hold fits an entire multi-phase clip).
    - On multi-phase clips, \`commit\` incrementally at natural \`phase_contract\` boundaries after checking 2–4 key moments of that slice with 3-way \`ctx.show(..., scale='contact_closeup')\` so any later visual revision rewinds only to the previous phase boundary instead of \`0.0 s\`.
    - Once the opening contact-and-motion slice passes native physics and looks clean in \`ctx.show\`, \`commit\` that first slice promptly so the lossless \`midrun_visual_check\` validates placement early instead of grinding full-clip sweeps on \`head_revision=0\`.
    - After visual revision feedback, inspect the flagged interval once with \`ctx.watch(t_bad0, t_bad1, mode='rgb_and_candidate', ref=row)\` to pinpoint divergence before running parameter sweeps.
  - **Tier-1 Core High-Frequency Signatures (weak monocular RGB prior)**:
${KIN_WEAK_TIER1_SIGNATURES}
${KIN_SHARED_CORE_SIGNATURES}
  - **Tier-2 Specialized Primitives (call \`print(ctx.help('kin/<name>'))\` for exact kwargs & return keys)**:
    - Span heuristics (assume accurate \`c0\` hand-object proximity — usually skip on monocular priors): \`ctx.kin.discover_contact_spans\`, \`ctx.kin.compile_contact_spans\`.
    - Force balance, axial gait & selective posture: \`ctx.kin.balance_contact_forces\`, \`ctx.kin.roll_contact_keyframes\`, \`ctx.kin.detect_rotation_strokes\`, \`ctx.kin.plan_axial_gait\`, \`ctx.kin.phase_coverage\`, \`ctx.kin.free_blend\`.`;

export function extractOpeningSummaryFromPrompt(promptText) {
  if (typeof promptText !== 'string' || !promptText.trim()) return null;
  const marker = 'Opening Workbench Summary (';
  const idx = promptText.indexOf(marker);
  if (idx < 0) return null;
  const tail = promptText.slice(idx);
  for (const rawLine of tail.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line.startsWith('{') || !line.endsWith('}')) continue;
    try {
      const parsed = JSON.parse(line);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        if (
          Object.hasOwn(parsed, 'source_trust') ||
          Object.hasOwn(parsed, 'physics_card') ||
          Object.hasOwn(parsed, 'task_clock') ||
          Object.hasOwn(parsed, 'head_revision')
        ) {
          return parsed;
        }
      }
    } catch {
      // ignore non-JSON lines
    }
  }
  return null;
}

export function resolveWorkbenchPromptRouting(input = null) {
  if (typeof input === 'string') {
    const parsedSummary = extractOpeningSummaryFromPrompt(input);
    if (parsedSummary) {
      return { ...resolveWorkbenchPromptRouting(parsedSummary), detected: true };
    }
    const sawHandPrior = /hand_prior\s*=\s*([A-Za-z0-9_.-]+)/i.exec(input);
    const sawPassiveList = /passive_joints\s*=\s*\[([^\]]+)\]/i.exec(input);
    const sawPassiveNone = /passive_joints\s*=\s*none\b/i.test(input);
    const detected = Boolean(sawHandPrior || sawPassiveList || sawPassiveNone);
    const hand3dGtAvailable = sawHandPrior
      ? sawHandPrior[1].trim().toLowerCase() !== 'monocular_weak_prior'
      : true;
    const hasPassiveMechanisms = Boolean(sawPassiveList && sawPassiveList[1].trim().length > 0);
    return { hand3dGtAvailable, hasPassiveMechanisms, detected };
  }

  if (input && typeof input === 'object' && !Array.isArray(input)) {
    if (
      typeof input.hand3dGtAvailable === 'boolean' ||
      typeof input.hasPassiveMechanisms === 'boolean'
    ) {
      return {
        hand3dGtAvailable: input.hand3dGtAvailable !== false,
        hasPassiveMechanisms: Boolean(input.hasPassiveMechanisms),
        detected: true,
      };
    }

    const sourceTrust = input.source_trust && typeof input.source_trust === 'object' ? input.source_trust : null;
    const physicsCard = input.physics_card && typeof input.physics_card === 'object' ? input.physics_card : null;
    const accContract = input.acceptance_contract && typeof input.acceptance_contract === 'object' ? input.acceptance_contract : null;
    const checkupLines = Array.isArray(input.opening_checkup_lines)
      ? input.opening_checkup_lines.filter(ln => typeof ln === 'string').join('\n')
      : '';

    let hand3dGtAvailable = true;
    let detected = false;
    if (sourceTrust) {
      detected = true;
      if (sourceTrust.hand_3d_gt_available === false) {
        hand3dGtAvailable = false;
      } else if (sourceTrust.hand_3d_gt_available === true) {
        hand3dGtAvailable = true;
      } else if (String(sourceTrust.hand_prior || '').trim().toLowerCase() === 'monocular_weak_prior') {
        hand3dGtAvailable = false;
      }
    } else if (/hand_prior\s*=\s*monocular_weak_prior/i.test(checkupLines)) {
      hand3dGtAvailable = false;
      detected = true;
    } else if (/hand_prior\s*=/i.test(checkupLines)) {
      detected = true;
    }

    let hasPassiveMechanisms = false;
    if (physicsCard && Array.isArray(physicsCard.passive_mechanisms) && physicsCard.passive_mechanisms.length > 0) {
      hasPassiveMechanisms = true;
      detected = true;
    } else if (
      accContract &&
      accContract.passive_joint_tolerances &&
      typeof accContract.passive_joint_tolerances === 'object' &&
      Object.keys(accContract.passive_joint_tolerances).length > 0
    ) {
      hasPassiveMechanisms = true;
      detected = true;
    } else if (Array.isArray(input.passive_mechanisms) && input.passive_mechanisms.length > 0) {
      hasPassiveMechanisms = true;
      detected = true;
    } else if (/passive_joints\s*=\s*\[[^\]]+\]/i.test(checkupLines)) {
      hasPassiveMechanisms = true;
      detected = true;
    } else if (physicsCard || accContract || /passive_joints\s*=\s*none\b/i.test(checkupLines)) {
      detected = true;
    }

    return { hand3dGtAvailable, hasPassiveMechanisms, detected };
  }

  return { hand3dGtAvailable: true, hasPassiveMechanisms: false, detected: false };
}

export function buildWorkbenchKinReference({ hand3dGtAvailable = true, hasPassiveMechanisms = false } = {}) {
  const isStrongPrior = hand3dGtAvailable !== false;
  const parts = [
    `- **White-Box Kinematics (\`ctx.kin\` — read-only on \`ctx.data\`, zero hidden rollouts; prefer built-ins over hand-rolled IK/spline loops)**:`,
    KIN_DISCOVERY_CONVENTIONS,
    isStrongPrior ? KIN_STRONG_PRIOR_BLOCK : KIN_WEAK_PRIOR_BLOCK,
  ];
  if (hasPassiveMechanisms === true) {
    parts.push(PASSIVE_MECHANISM_ADDON);
  }
  parts.push(
    isStrongPrior
      ? `  - **Usage principle**: Compose primitives directly from live physics/RGB diagnosis instead of fixed scripts; preserve natural whole-hand and idle-chain fidelity to Real RGB.`
      : `  - **Usage principle**: Anchor placement & whole-hand posture on Real RGB + geometry + physics contact balance rather than chasing Stage-3 hand drift.`,
  );
  return parts.join('\n');
}

export const WORKBENCH_KIN_REFERENCE = buildWorkbenchKinReference({
  hand3dGtAvailable: true,
  hasPassiveMechanisms: true,
});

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
