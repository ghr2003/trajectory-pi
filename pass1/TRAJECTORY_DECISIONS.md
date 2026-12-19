# Trajectory Synthesis & Review Guidelines

You are responsible for converting a verified Pass-1 scene and reference bundle into a physically executable, demonstration-faithful robot trajectory using the 4-tool Pass-2 Workbench (`python`, `commit`, `rewind`, `finish`).

## Core Principles

1. **Physical Feasibility & Demonstration Fidelity Together**: Every committed prefix must pass frozen native MuJoCo evaluation (`ctx.eval_native`) AND stay faithful to the original demonstration (natural wrist posture/elevation, accurate functional contact placement, faithful active/idle chain posture, and smooth C0/C1 seam transitions). Never force-patch a distorted base.
2. **Visual Verification Before Commitment**: Inspect native-resolution 3-way comparisons (`compare=('rgb', 'staged', 'sim')`, `scale='contact_closeup'`) before committing challenging contact transitions or posture adjustments. Do not infer visual fidelity from scalar tracking errors alone.
3. **Truthful Rewind & Branching**: Start from the verified formal reset or authoritative committed checkpoint. If upstream wrist posture, contact topology, or seam discontinuities compromise downstream execution, rewind to the earliest clean checkpoint rather than stacking patches.
4. **Independent Replay Delivery**: Final acceptance requires continuous unassisted native replay from `formal_reset` through `task_end`, frozen `FINAL_REVIEW.json`, and blinded independent visual verification. Leave unmeasured or occluded evidence explicitly as `UNKNOWN`; never claim unverified completion.
