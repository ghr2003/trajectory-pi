---
title: Pass-2 Goal Ledger (ctx.goal)
summary: Manage operational subgoals, demonstration intent, contact plans, hypotheses, and finish triad verification.
symbols: ctx.goal, ctx.goal.status, ctx.goal.get, ctx.goal.set_operational_goals, ctx.goal.update_goal, ctx.goal.update_intent, ctx.goal.update_contact_plan, ctx.goal.add_hypothesis, ctx.goal.falsify_hypothesis, ctx.goal.attach_goal, update_intent, update_goal, update_contact_plan
aliases: goal, triad, tri_evidence_complete, operational_goals, solver_hypotheses
fix: Call ctx.goal.<method>(...) directly; prefer keyword goal_id=... in ctx.goal.update_intent(goal_id=..., **kwargs).
requires: pass2_goal
---
# Goal API (`ctx.goal.<method>`)

`ctx.goal.status()` reads committed progress vs frozen `task_end_reference_s` and `ready_for_finish`.
Operational goals are **strictly optional** — physics acceptance (`eval_native` / `FINAL_REVIEW.json`) and blind visual verification (`ctx.show` / `midrun_visual_check` / `online_finish_review`) run automatically without registering `operational_goals` or `contact_plan` forms.

Do **not** pass kwargs to `ctx.goal(...)` directly. Call methods on `ctx.goal`:

If you choose to create active `operational_goals`, each active goal must be triad-verified before `finish`:
```python
ctx.goal.update_contact_plan(plan, goal_id="g1")
rec = ctx.show(row, times_s=[t0, t1], compare=("rgb", "staged", "sim"), contact_plan="goal:g1")
ctx.goal.update_intent(goal_id="g1", source_video_time_range=[t0, t1], expected_interaction_summary="...", evidence_visual_refs=[rec.artifact_id])
ctx.goal.attach_goal("g1", candidate_id=row.cid, compiled_digest=row.compiled_digest, batch_ref=row.batch_ref)
st = ctx.goal.status()
print(st["actionable_summary"])
```
- Evidence timestamps must fall inside the committed goal slice `(lo, hi]` (post-step interior or slice end); a single sample on a shared boundary cannot verify the next slice.
- `ctx.goal.update_contact_plan`, `ctx.show`, and `diff_contacts` share one canonical `compute_contact_plan_digest`; never copy or hand-edit digest strings.
- If a committed slice already passed physics and only lacks `show_3way` or `contact_diff`, reopen the committed batch via `ctx.load_batch(batch_ref)` and run `ctx.show(row, times_s=[...], compare=("rgb", "staged", "sim"), contact_plan="goal:<gid>")` without re-solving.

## Signatures
<!-- id: signatures | symbols: ctx.goal.status, ctx.goal.get, ctx.goal.set_operational_goals, ctx.goal.update_goal, ctx.goal.update_contact_plan, ctx.goal.add_hypothesis, ctx.goal.falsify_hypothesis, ctx.goal.attach_goal -->
- `ctx.goal.status() -> dict` (`head_revision`, `physics_qualified_progress_s`, `stop_target_s`, `operational_goals`, `solver_hypotheses`, `goal_evidence_progress`, `ready_for_finish`)
- `ctx.goal.get(goal_id=None) -> dict | None`
- `ctx.goal.set_operational_goals(goals, *, replace=True)` — each goal dict: `{goal_id, title, status="pending"|"in_progress"|"unresolved"|"superseded", reference_time_range=[t0, t1], contact_plan?, demonstration_intent?, note?}`
- `ctx.goal.update_goal(goal_id, **kwargs)` — kwargs: `status`, `title`, `note`/`notes`, `reference_time_range`, `demonstration_intent`, `evidence_visual_refs`, `contact_plan`, `contact_plan_digest`, `contact_plan_id`
- `ctx.goal.update_intent(goal_id=None, **kwargs)` — kwargs: `source_video_time_range`, `expected_interaction_summary`, `actor_roles`, `uncertainty_notes`, `evidence_visual_refs`
- `ctx.goal.update_contact_plan(contact_plan, *, goal_id=...)`
- `ctx.goal.add_hypothesis(*, hypothesis_id=..., claim=..., goal_id=None, status="active"|"falsified"|"confirmed", evidence_refs=...)`
- `ctx.goal.falsify_hypothesis(hypothesis_id, *, reason=None, evidence_refs=None)`
- `ctx.goal.attach_goal(goal_id, *, candidate_id=None, compiled_digest=None, batch_ref=None, hypothesis_id=None, note=None)`

## update_intent
<!-- id: update_intent | symbols: ctx.goal.update_intent, update_intent | fix: Prefer keyword goal_id=... in ctx.goal.update_intent(goal_id="...", source_video_time_range=[t0, t1], expected_interaction_summary="...", evidence_visual_refs=[rec.artifact_id]). -->
- Signature: `ctx.goal.update_intent(goal_id=None, **kwargs)` (prefer passing keyword `goal_id="g1"` explicitly for clarity).
- `goal_id` may be omitted only when exactly one active non-superseded operational goal exists.
- Pass real `ShowReceipt.artifact_id` values in `evidence_visual_refs`; never fabricate evidence IDs.
