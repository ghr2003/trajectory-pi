---
title: Diagnostics & Contact Plan Diff
summary: Run structured diagnostics via ctx.diagnose (batch, row, window, or timestamp) and verify contact plans with diff_contacts.
symbols: ctx.diagnose, diagnose
aliases: contact_plan, diagnostics, eval_diagnostics
fix: Use ctx.diagnose(row_or_batch, t=...) for telemetry and preloaded diff_contacts(plan, state_source) for contact-plan checks.
requires: any
---
# Diagnostics & Contact Plan Verification

Minimal usage:
```python
summary = ctx.diagnose(br, detail=False)["rows"]
win_diag = ctx.diagnose(row, t=(t0, t1))
cf = ctx.contact_frame(ref=row, t=t_s, include_near=True)
dc = diff_contacts(plan, cf)  # Pass-2 sandbox preloaded global
print(dc["missing"], dc["unexpected_extra"])
```

## ctx.diagnose
<!-- id: diagnose | symbols: ctx.diagnose, diagnose -->
- `ctx.diagnose(row_or_batch, t=None, *, detail=True) -> dict` (`schema='trajectory.eval_diagnostics.v1'`)
- `BatchResult`: returns `best_cid`, `metrics_scope` (`"full_rollout"`, `"window"`, or `"point"`), `diagnostics` (for `br.best`), compact per-row `rows` table (with `field_scopes`, `first_failure`, drift, force, `joint_spikes`, `seam_smoothness`, `worst_idle_chain`, `worst_active_chain`, `slip_speed_m_s`, `in_hand_ang_vel_p95_deg_s`), and `by_cid` when `detail=True`. Use `ctx.diagnose(br, detail=False)` for a fast multi-candidate comparison; when querying a local window `t=(w0, w1)`, window-sliced telemetry is shown directly and non-windowed fields are explicitly labeled via `field_scopes`.
- `RolloutResult` with `t=None`: returns full rollout diagnostics (`first_failure`, `slip_vec`, `arm_reachability_violations`, `all_chain_posture_drift`, `contact_load_summary`, `in_hand_stability`).
- `RolloutResult` with `t=(w0, w1)`: slices step series strictly inside `[w0, w1]` with `window_metrics`, `window_status`, and `window_step_count`.
- `RolloutResult` with scalar `t`: point-in-time contact load, 1-step tangential slip, and posture drift at `t`.

## diff_contacts
<!-- id: diff_contacts | symbols: diff_contacts, normalize_contact_plan, compute_contact_plan_digest | aliases: contact_diff, ctx.contact_diff | fix: Pass a contact_frame dict to preloaded diff_contacts(plan, cf) in Pass-2 (there is no ctx.contact_diff method). -->
- `diff_contacts(plan, contact_frame_or_rows, **kwargs) -> dict` is preloaded as a top-level function in the Pass-2 production sandbox (not a method on `ctx`, and not preloaded in research/eval workers).
- Pass a `contact_frame` dict (`cf = ctx.contact_frame(ref=row, t=t_s, include_near=True)`, which carries authoritative `reference_time_s` and `actual_time_s`) or sequence of contact dicts — do **not** pass a `RolloutResult` directly.
- Supported canonical item fields: `hand_side` (alias `hand`), `hand_region` (alias `region`), `hand_geom`, `entity` (aliases `obj_entity`/`object_id`/`object`, strips `object:` prefix), `obj_geom`/`obj_geoms`, optional `min_force_n`, `gap_m`, `surface_pos_world_m`/`surface_pos_local_m`, `surface_normal_world`/`surface_normal_local`. Conflicting aliases or non-finite/boolean vectors raise `ValueError` naming `items[i].<field>`.
- Functional-region items match zone-level contacts (preserving raw contact point count & total load without inflating score on duplicate items); explicit surface-point items match 1-to-1 within `pos_tol_m`.
- Calling `diff_contacts(plan, cf)` on an evaluated `RolloutResult` (`source_trust='native_sim'`) automatically records trusted contact-diff evidence; `ctx.show(row, ..., compare=('rgb','staged','sim'), contact_plan='goal:<gid>')` does both 3-way visual + sim contact diff in one call.
- Returns `established`, `missing`, `unexpected_extra`, `penetrations`, `self_collisions`, `regimes`, and canonical `contact_plan_digest`.

## ctx.diag
<!-- id: diag | symbols: ctx.diag, ctx.diag.screen_clearance, ctx.diag.diagnose_clock_drift | aliases: screen_clearance, diagnose_clock_drift -->
- Read-only preflight namespace mounted on `ctx.diag` (immutable proxy; zero mutation of `ctx.data`):
  - `ctx.diag.screen_clearance(cand_or_row=None, *, t_s=None, sides=None, entities=None, dist_cutoff_m=0.05, exclude_static_env=False, max_nearest=10) -> dict`: screens hand-vs-scene signed clearances on a private `MjData` respecting MuJoCo `contype/conaffinity`, parent-child exclusions, `<contact><exclude>`, stationary free obstacles, and exact convex witness repair. Returns `min_clearance_mm`, `n_penetrations`, `penetrations`, `nearest_pairs`, `by_hand`.
  - `ctx.diag.diagnose_clock_drift(cand_or_row, *, side=None, obj_id=None, n_samples=61) -> dict`: checks command/rollout `reference_time_s` monotonicity & window coverage, simulation-vs-reference clock drift, and cross-correlation phase lag (`estimated_lag_s`: negative = early, positive = delayed) for hands and passive articulated joints.
