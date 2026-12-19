---
title: Persistent Workspace (ctx.workspace)
summary: Persist data values (put/get/keys) and reusable AST-audited Python helpers (save_fn/load_fn/summary) across turns.
symbols: ctx.workspace, workspace, workspace.put, workspace.get, workspace.keys, workspace.save_fn, workspace.load_fn, workspace.define, workspace.use, workspace.source, workspace.summary, workspace.meta, workspace.delete
aliases: FlatWorkspace, save_helper, defs, research_offer
fix: Use ctx.workspace.put/get/keys for data entries and ctx.workspace.save_fn/load_fn (listed in ctx.workspace.summary()["defs"]) for reusable functions.
requires: any
---
# Persistent Workspace (`ctx.workspace`)

Minimal usage:
```python
ctx.workspace.put("best_params", {"scale": 1.0, "preload_m": 0.004})
cfg = ctx.workspace.get("best_params")
ctx.workspace.save_fn("make_cand", "def make_cand(c0, s=1.0):\n    return c0\n")
fn = ctx.workspace.load_fn("make_cand")
print("data keys:", ctx.workspace.keys(), "saved fns:", list(ctx.workspace.summary()["defs"]))
```

## Data Entries (`put`, `get`, `keys`, `delete`, `meta`)
<!-- id: data | symbols: workspace.put, workspace.get, workspace.keys, workspace.delete, workspace.meta -->
- `ctx.workspace.put(key, value, *, meta=None)` stores JSON-safe dicts/lists/scalars, NumPy arrays, or `Candidate` objects under a flat key (no `..`, no leading `/`).
- `ctx.workspace.get(key, default=None)` loads a stored value.
- `ctx.workspace.keys(prefix=None) -> list[str]` lists stored **data keys** only (does **not** list saved functions).
- `ctx.workspace.delete(key) -> bool` removes a data entry; `ctx.workspace.meta(key=None)` returns metadata for entries and `defs`.

## Reusable Functions (`save_fn`, `load_fn`, `define`, `use`, `source`, `summary`)
<!-- id: defs | symbols: workspace.save_fn, workspace.load_fn, workspace.define, workspace.use, workspace.source, workspace.summary | aliases: defs -->
- `ctx.workspace.save_fn(name, fn_or_src, *, params=None)` (alias `define`) saves an AST-audited Python helper into `defs/`.
- `ctx.workspace.load_fn(name, **override_params)` (alias `use`) reloads the callable in a later turn; `ctx.workspace.source(name)` reads its saved source text.
- List saved functions via `ctx.workspace.summary()["defs"]` or `ctx.workspace.meta()["defs"]` (there is no `.defs` attribute directly on `ctx.workspace`).

## Read-Only Research Offers
<!-- id: offers | symbols: research_offer | aliases: notes -->
- Optional read-only research deliverables appear under `ctx.workspace.keys("research_offer/")` and `print(ctx.help("notes/"))`.
- They are read-only and unverified until independently validated via `ctx.eval_native`; copy to your own key or `save_fn` if adapting them.
