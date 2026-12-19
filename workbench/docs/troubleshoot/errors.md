---
title: Common Errors & Sandbox Rules
summary: Fast fixes for AttributeError, TypeError, sandbox validation errors, and missing stdout.
symbols: sandbox, ALLOWED_IMPORTS, SAFE_INTROSPECTION_DUNDERS
aliases: __text_signature__, Forbidden attribute access, TypeError, AttributeError, validation_error, print
fix: Use print(ctx.help(...)) instead of dunder introspection; check allowed imports and exact field names below.
requires: any
---
# Common Errors & Sandbox Rules

## Forbidden attribute access (`__text_signature__`, private `_` attrs)
<!-- id: dunder_access | aliases: __text_signature__, Forbidden attribute access, __dict__ | fix: Do not access __text_signature__ or leading-_ attributes; call print(ctx.help("<symbol>")) for exact live signatures. -->
- The AST sandbox allows only read-only `__doc__`, `__name__`, `__qualname__`, `__str__`, `__repr__`, `__len__`.
- Never access `__text_signature__`, `__dict__`, `__class__`, or leading-`_` attributes; use `print(ctx.help("<symbol>"))` or `print(ctx.help("kin/"))`.

## `AttributeError: 'RolloutResult' object has no attribute 'candidate_id'`
<!-- id: row_cid_err | aliases: row.candidate_id | fix: Read row.cid on RolloutResult and pass candidate_id=row.cid to the external commit tool. -->
- `RolloutResult` exposes `row.cid` and `row.batch_ref` (not `row.candidate_id`). See `print(ctx.help("core/row"))`.

## `ctx.goal.update_intent` keyword arguments
<!-- id: update_intent_err | aliases: GoalAccessor.update_intent | fix: Pass goal_id as a keyword argument: ctx.goal.update_intent(goal_id="g1", ...). -->
- Prefer explicit keywords: `ctx.goal.update_intent(goal_id="g1", source_video_time_range=[t0, t1], expected_interaction_summary="...", evidence_visual_refs=[rec.artifact_id])`. See `print(ctx.help("core/goal"))`.

## `ctx.workspace` data keys vs saved functions
<!-- id: workspace_defs_err | aliases: workspace.defs | fix: Use ctx.workspace.keys() for data entries and ctx.workspace.summary()["defs"] for saved functions. -->
- Saved functions from `save_fn`/`define` live in `defs/` and appear under `ctx.workspace.summary()["defs"]`, not `ctx.workspace.keys()`. See `print(ctx.help("core/workspace"))`.

## Sandbox Blocked Calls & Allowed Imports
<!-- id: sandbox_rules | symbols: sandbox, ALLOWED_IMPORTS | fix: Blocked: open/exec/eval/os/sys/subprocess. Allowed: numpy, mujoco, scipy.{spatial,optimize,linalg,interpolate}, math, json, collections, itertools, functools. -->
- Blocked: `open`, `exec`, `eval`, `compile`, `globals`, `locals`, `vars`, `setattr`, `delattr`, `os`, `sys`, `subprocess`, `pathlib`, `inspect`.
- Always print results explicitly (`print(ctx.help(...))`) in multi-statement scripts.
