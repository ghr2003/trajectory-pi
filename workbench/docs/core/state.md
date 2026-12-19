---
title: State Queries, Contact Frame & History
summary: Inspect or pose ctx.data, extract world/local contact wrenches, and sample committed history.
symbols: ctx.snapshot_state, ctx.set_state, ctx.contact_frame, ctx.history, snapshot_state, set_state, contact_frame, history
aliases: contacts, wrench, state, qpos
requires: any
---
# State Queries, Contact Frame & History

Minimal usage:
```python
ctx.set_state(row, t_s)
cf = ctx.contact_frame(ref=row, t=t_s, frame="world")
snap = ctx.snapshot_state(row, t=t_s)
hist = ctx.history(times_s=[t0, t1])
```

## ctx.set_state & ctx.snapshot_state
<!-- id: state_ops | symbols: ctx.set_state, ctx.snapshot_state, set_state, snapshot_state -->
- `ctx.set_state(ref="actual", t=None, *, native_step=None, replay=False)` sets `ctx.data` in-place and runs `mj_forward`.
- `ctx.snapshot_state(ref="actual", t=None, *, native_step=None) -> dict` returns writable copies (`integration_state`, `qpos`, `qvel`, `ctrl`, `mocap_pos`, `mocap_quat`, `time_s`).
- `ref` accepts a `RolloutResult`, `Candidate`, state dict, `"actual"`, `"ref"`, or `"start"`.

## ctx.contact_frame
<!-- id: contact_frame | symbols: ctx.contact_frame, contact_frame -->
- `ctx.contact_frame(entity_a=None, entity_b=None, *, ref=None, t=None, frame="world", include_near=False) -> dict`
- Returns `n_contacts` and `contacts` list with contact position, frame, `normal_force_n`, world/local wrenches, and `owner_a`/`owner_b`.
- `frame` accepts `"world"`, any body name, or `"hand:<side>"`.

## ctx.history
<!-- id: history | symbols: ctx.history, history -->
- `ctx.history(times_s=None, *, branch="committed", clock="reference", include_contacts=False, entities=None) -> list[dict]`
- Samples previously committed trajectory states along the reference or actual clock.
