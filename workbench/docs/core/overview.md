---
title: Workbench Overview
summary: Minimal white-box workflow, preloaded sandbox globals, and live attributes.
symbols: WorkbenchContext, ctx, ctx.model, ctx.data, ctx.meta, ctx.math, ctx.kin
aliases: overview, quickstart
requires: any
---
# WorkbenchContext Overview

Minimal runnable pattern:
```python
c0 = ctx.base()
br = ctx.eval_native([c0], stop_on_failure=True)
row = br.best
print(row.cid, row.qualified, row.max_valid_time_s, row.first_failure)
print(ctx.help("core/row"))
```

## Preloaded Sandbox Globals
- Pass-2 production sandbox preloads: `ctx`, `np`, `mujoco`, `math`, `json`, `Rotation`, `Pose`, `diff_contacts`, `normalize_contact_plan`, `compute_contact_plan_digest`.
- Research/eval worker sandbox preloads: `lab`, `files`, `np`, `mujoco`, `math`, `json`, `Rotation`, `Pose` (create `ctx = lab.fork(case_id)`; `diff_contacts` is Pass-2-only).
- Attributes on `ctx`: `model` (read-only `MjModel`), `data` (`MjData`), `meta` (read-only metadata including `opening_summary` with `task_clock`, `objects`, `hand_chains`, `phases`, and cached `baseline_eval`), `workspace` (persistent store), `goal` (subgoal handle), `math` (quaternion/pose/Jacobian helpers), `kin` (white-box kinematics), `diag` (read-only preflight `screen_clearance` & `diagnose_clock_drift`).
- Always use `print(ctx.help(...))` when running multi-statement scripts so the output is captured in both production and research workers.
