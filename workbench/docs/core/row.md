---
title: RolloutResult & BatchResult
summary: Read row.cid (not row.candidate_id), batch_ref, qualified, first_failure, drift, and checkpoints.
symbols: RolloutResult, BatchResult, row.batch_ref, row.qualified, row.first_failure, row.as_candidate, br.best, br.rows, br.qualified, br.by_id
aliases: candidate_id, row.candidate_id, result, batch
fix: Read row.cid on RolloutResult. There is no row.candidate_id.
requires: any
---
# RolloutResult & BatchResult

Each new native batch adds a host `[eval]` line for `br.best`. Loading a saved batch adds no evaluation.
The line reports candidate diagnostics over the observed rollout. Check the selected row and the actual commit slice separately.
- `video_peak` uses the human reference track. `stage3_peak` uses the retargeted reference. Position and orientation can peak at different times.
- `smooth` compares executed (q) and commanded (c) wrist linear acceleration. Inspect `row.smoothness` for time-localized joint peaks.
- `load_share` reports the regional distribution of normal load within each object. `contact_fraction` measures occupancy over time. Inspect `row.contact_telemetry` for all regions. Missing measurements are unknown.

Minimal usage:
```python
br = ctx.eval_native([c0, c1], stop_on_failure=True)
row = br.best
print(row.cid, row.batch_ref, row.qualified, row.max_valid_time_s, row.best_checkpoint_id)
c_next = row.as_candidate()
```

## row.cid
<!-- id: row.cid | symbols: row.cid, cid | aliases: row.candidate_id | fix: Read row.cid on RolloutResult. There is no row.candidate_id. -->
- `row.cid` is the unique candidate string ID inside `row.batch_ref`.
- `RolloutResult` has **no** `.candidate_id` attribute. Pass `candidate_id=row.cid` and `batch_ref=row.batch_ref` when referencing a row in external tools.

## RolloutResult Fields
<!-- id: fields | symbols: row.max_valid_time_s, row.best_checkpoint_id, row.checkpoints, row.metrics, row.drift_by_hand, row.smoothness -->
- Identity & status: `cid`, `batch_ref`, `backend`, `qualified`, `horizon_complete`, `max_valid_time_s`, `native_steps`, `first_failure`, `compiled_digest`, `commit_blocked_reason`.
- Checkpoints: `checkpoints` (tuple of dicts with `checkpoint_id`, `native_step`, `reference_time_s`, `actual_time_s`), `best_checkpoint_id`.
- Drift & forces (read-only, `'unmeasured'` when absent): `wrist_pos_drift_mm`, `wrist_rot_drift_deg`, `joint_drift_deg`, `drift_by_hand`, `wrist_max_force_n`, `palm_table_max_force_n`, `smoothness`, `contact_telemetry`.
- Structured diagnostics: `row.metrics['diagnostics']` or `ctx.diagnose(row)`.
- Conversion: `row.as_candidate()` returns a new immutable `Candidate`.

## BatchResult Fields
<!-- id: batch | symbols: br.batch_ref, br.n_unique, br.best, br.rows, br.qualified, br.by_id -->
- `br.batch_ref` (str), `br.n_unique` (int), `br.rows` (tuple of `RolloutResult`), `br.qualified` (tuple of passing rows), `br.best` (highest-ranked `RolloutResult` or `None`), `br.by_id` (mapping `cid -> RolloutResult`).
- Compact batch summary: `ctx.diagnose(br, detail=False)['rows']`.
