---
title: Research Lab Delivery (lab.submit)
summary: Deliver candidates, workbench patches, desk assets, or negative findings via lab.submit in research/eval sessions.
symbols: lab.submit, lab.open, lab.fork, lab.list_cases, lab.budget_status, lab.attach_image
aliases: candidate_id, commit, submit, deliver
fix: In research/eval sessions, pass row or Candidate directly to lab.submit(row) (there is no Pass-2 commit tool).
requires: research_lab
---
# Research Lab Delivery (`lab.submit`)

Minimal usage (cold-start Solver):
```python
cid = lab.list_cases()[0]
info = lab.open(cid)
ctx = lab.fork(cid)
c0 = ctx.from_dense(**info["draft_controls"])
br = ctx.eval_native([c0], stop_on_failure=False)
lab.submit(br.best)
```

## Delivery Tracks
<!-- id: tracks | symbols: lab.submit -->
- `lab.submit(ref=row_or_cand)` (Solver mode): submits the best verified trajectory for independent replay & judging. Read `row.cid` on `RolloutResult` (there is no `row.candidate_id`).
- Research mode orthogonal tracks (`track=`):
  - `track="method_workbench"`: pass `include=[...]` (desk files) and/or `include_workbench=True` (audited `worktree/workbench/` patch).
  - `track="dev_candidate"`: pass `ref=<Candidate|RolloutResult|dense_dict>` and `case_id=...` for local verification evidence.
  - `track="negative_finding"`: pass `deliver=False`, `summary=...`, `findings=[...]`.
