---
title: Base, Dense Construction & Native Evaluation
summary: Build candidates with ctx.base / ctx.from_dense and run parallel physics via ctx.eval_native.
symbols: ctx.base, ctx.from_dense, ctx.eval_native, ctx.load_batch, base, from_dense, eval_native, load_batch
aliases: evaluate, rollout, dense, controls
requires: any
---
# Candidate Creation & Native Evaluation

Minimal usage:
```python
c0 = ctx.base()
br = ctx.eval_native([c0, c1], window_s=(t0, t1), stop_on_failure=True)
prev = ctx.load_batch(br.batch_ref)
```

## ctx.base
<!-- id: base | symbols: ctx.base, base -->
- `ctx.base(cid=None, *, tail=None, batch_ref=None, execution_id=None, base_source=None) -> Candidate`
- Loads the current starting window reference (or an existing evaluated candidate by `cid` + `batch_ref`).
- `tail`: optional `'pass1_ref'` or `'hold_last'` policy after the edited window.

## ctx.from_dense
<!-- id: from_dense | symbols: ctx.from_dense, from_dense -->
- `ctx.from_dense(wrist_position_world_m, wrist_quaternion_wxyz, actuator_target, actual_time_s, reference_time_s, *, clip_to_bounds=False, control_valid=None) -> Candidate`
- Required array shapes & dtypes:
  - `wrist_position_world_m`: `(T, n_hands, 3)` `<f4` (world meters)
  - `wrist_quaternion_wxyz`: `(T, n_hands, 4)` `<f4` (unit `wxyz`)
  - `actuator_target`: `(T, nu)` `<f4` (model actuator units)
  - `actual_time_s`: `(T + 1,)` `<f8` (strictly increasing)
  - `reference_time_s`: `(T + 1,)` `<f8` (non-decreasing)

## ctx.eval_native
<!-- id: eval_native | symbols: ctx.eval_native, eval_native -->
- `ctx.eval_native(candidates, window_s=None, stop_on_failure=True, *, max_workers=None, ids=None, label=None, top_k_materialize=8) -> BatchResult`
- `stop_on_failure=True` stops on the first hard failure for speed; pass `False` to inspect post-failure motion.
- Omit `max_workers` by default so the host uses its configured worker pool (positive integers are accepted and capped by host `native_workers`).
- Evaluates batches in parallel with lossless `<f4` prefix state caching. Check `ctx.meta["opening_summary"]["baseline_eval"]` first: if a short-window baseline was already cached for this head, reopen it via `ctx.load_batch(batch_ref)` instead of re-evaluating.
- Bounded parallel sweep & comparison example (run inside one `python` tool call; set `timeout_s` as needed):
```python
base = ctx.base()
side = ctx.meta["opening_summary"]["hand_chains"][0]["side"]
cands = [base] + [
    base.edit_window((t0, t1), ramp_s=0.05, wrist_delta={side: [0.0, 0.0, dz]})
    for dz in (-0.008, -0.004, 0.004, 0.008)
]
br = ctx.eval_native(cands, window_s=(t0, t1), stop_on_failure=True)
for r in ctx.diagnose(br, detail=False)["rows"]:
    print(r["cid"], r["qualified"], r["max_valid_time_s"], r["first_failure"], r["wrist_pos_drift_mm"], r["joint_spikes"])
```

## ctx.load_batch
<!-- id: load_batch | symbols: ctx.load_batch, load_batch -->
- `ctx.load_batch(batch_ref, *, load_features=False) -> BatchResult`
- Reopens a previously evaluated batch from disk without re-simulating (also ideal for supplementing `ctx.show(..., contact_plan="goal:<gid>")` evidence on an already-committed prefix).

## mujoco.rollout
<!-- id: mujoco_rollout | symbols: mujoco.rollout, Rollout | requires: pass2_only | summary: Pass-2-only native C++ multithreaded MuJoCo rollout for fast private trajectory screening before ctx.eval_native. -->
- Available inside Pass-2 `python` scripts via `import mujoco.rollout` (or `mujoco.rollout.Rollout(nthread=...)` / `mujoco.rollout.rollout(...)`).
- Create one private `mujoco.MjData(ctx.model)` per worker thread (up to `mujoco.rollout.max_nthread`; never pass `ctx.data`); use `control_spec = int(mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_MOCAP_POS | mujoco.mjtState.mjSTATE_MOCAP_QUAT)` to screen batches in C++ threads before promoting top candidates to authoritative `ctx.eval_native(...)`.
