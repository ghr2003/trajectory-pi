---
title: Commit, Rewind & Finish Prerequisites
summary: Set commit tool candidate_id=row.cid and batch_ref=row.batch_ref after 3-way visual & contact verification.
symbols: commit, rewind, finish
aliases: candidate_id, commit_gate, visual_gate, triad
fix: Set the commit tool's candidate_id to row.cid and batch_ref to row.batch_ref.
requires: pass2_commit
---
# Commit, Rewind & Finish Prerequisites

`commit`, `rewind`, and `finish` are top-level tools outside the Python sandbox.

Minimal pre-commit sequence inside `python`:
```python
rec = ctx.show(row, times_s=[t0, t1], compare=("rgb", "staged", "sim"))
print("commit args:", {"batch_ref": row.batch_ref, "candidate_id": row.cid})  # omit requested_prefix_steps for full qualified horizon
```

## Commit Visual Gate & Actionable Receipts
<!-- id: commit_gate | symbols: commit -->
1. Render a 3-way comparison before committing:
   `ctx.show(row, times_s=[t0, t1], compare=("rgb", "staged", "sim"))` (pass `scale="contact_closeup"` for close contact inspection; optional `contact_plan=...` only when auditing a custom plan).
2. **Control steps (`N`) vs state samples (`N+1`)**: A candidate with `N` control commands (`len(dense_commands['actuator_target']) == N`) produces `N+1` state samples (`actual_time_s`, `reference_time_s`, and `native_steps` include `t=0`). For a full qualified commit, **omit `requested_prefix_steps`** (or pass `checkpoint_id=row.best_checkpoint_id`) together with `batch_ref=row.batch_ref`, `candidate_id=row.cid`, and `expected_head_revision` so `commit` automatically executes all `N` controls through `t_end` (`N+1` states). Pass `requested_prefix_steps` only for an intentional partial prefix `1 <= k <= N` (values `> N` fail closed with `schema_mismatch`).
3. Inspect the `commit` receipt's one-line `actionable_summary` (exact progress vs frozen `task_end_reference_s`, remaining step estimate, and cross-prefix seam smoothness) before proceeding.
4. Verify wrist naturalness, contact placement, joint spikes (`joint_cmd_step_delta_peak`, `joint_qpos_acc_peak`), and all-chain (active + idle) fidelity against Real RGB before `commit`.

## Finish Readiness & Preflight
<!-- id: finish_gate | symbols: finish, rewind -->
1. `finish` runs a fast read-only preflight before triggering independent replay or blind visual verification: short prefixes or unresolved optional goals are rejected immediately with `actionable_summary` and 0 wasted replay/verifier cost.
2. Committed progress must reach the exact frozen `task_end_reference_s` (or `stop_after_reference_s`) with zero pending executions; `ctx.base()` automatically covers fractional final steps when crossing `task_end_reference_s`.
3. Operational goals are optional; if you created active operational goals, each must be triad-verified (`tri_evidence_complete=True`) before `finish`.
4. If an earlier committed prefix drifts, has a seam spike, or fails downstream, call `rewind(before_reference_time_s=..., reason=..., expected_head_revision=...)` only to the earliest offending boundary. If blind review returns `needs_human_review_occlusion` with 0 `BLOCKING` motion defects, inspect adjacent unoccluded real frames rather than blindly rewinding.
