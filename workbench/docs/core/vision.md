---
title: Visual Inspection (show & watch)
summary: Render 3-way Real RGB vs Stage 3 vs Candidate Sim comparisons and contact close-ups.
symbols: ctx.show, ctx.watch, show, watch, ctx.read_rgb, ctx.render_sim, read_rgb, render_sim
aliases: render, closeup, triptych, rgb
requires: any
---
# Visual Inspection (`ctx.show` & `ctx.watch`)

Minimal usage:
```python
rec = ctx.show(row, times_s=[t0, t1], compare=("rgb", "staged", "sim"), scale="manipulation", contact_plan="goal:g1")
rec_cu = ctx.show(row, times_s=[t_contact], compare=("rgb", "staged", "sim"), scale="contact_closeup", contact_plan="goal:g1")
print(rec.artifact_id, rec.contact_diff_summary["sim_passed"], rec.contact_diff_summary["remediation_hint"])
```

## ctx.show
<!-- id: show | symbols: ctx.show, show -->
- `ctx.show(ref=None, times_s=None, views=("rgb", "camera", "top"), *, compare=None, focus="auto", scale="manipulation", contact_plan=None) -> ShowReceipt`
- Prefer `compare=("rgb", "staged", "sim")` to compare Real RGB, Stage 3 prior, and Candidate Sim side-by-side.
- `contact_plan` accepts a canonical plan dict/list **or** `"goal:<goal_id>"` (reuses the plan already registered on that goal — no need to copy hashes!). Passing an evaluated `RolloutResult` `row` with `compare=("rgb", "staged", "sim")` and `contact_plan="goal:<gid>"` produces BOTH the 3-way visual receipt AND candidate-bound `sim` contact-diff evidence in one call (Stage 3 `staged` column differences stay isolated in `staged_diagnostic` and never pollute `sim`).
- Invalid `contact_plan` fields fail fast with exact field paths before rendering.
- `scale`: `"contact_closeup"` (high-detail contact inspection), `"manipulation"` (default workspace framing), or `"wide"`.
- `times_s` accepts a float, sequence of floats, or `"fail"` for failure-centered inspection.
- Returned `ShowReceipt.artifact_id` can be passed to `evidence_visual_refs` in Pass-2 Goal updates; inspect `rec.contact_diff_summary` (`sim_passed`, `n_established`, `n_missing_planned`, `n_unplanned_active`, `remediation_hint`).

## ctx.watch
<!-- id: watch | symbols: ctx.watch, watch -->
- `ctx.watch(t0, t1, *, ref=None, mode="rgb_and_staged", ...) -> ShowReceipt`
- Renders a multi-frame temporal strip across `[t0, t1]`; use `mode="rgb_and_candidate"` with `ref=row` to compare against a candidate rollout.
