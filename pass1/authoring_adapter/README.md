# Reference authoring

All participating hands are declared in the source hints. Author revisions update one shared camera gauge and apply scale, world transform, then per-entity/per-hand corrections in order. The complete reference uses `reference.hands[side]`; large trajectory payloads are exported as NPZ.

Preparation performs robot retargeting before the single CUDA signed-distance refiner. It then calibrates the initial state once and exports `formal_reset`. A bounded native privileged preview derives five coupling modes and working contacts. Its terminal state never becomes the formal reset.

`review.decision` must be `ready_for_optimizer` when publishing the reviewed source revision. Optional `grasp_roles_by_hand` and structured finger observations preserve known/unknown evidence; no per-finger prose table or warmup receipt is required. Contact declarations bind the exact source clock with explicit `clock_tolerance={time_s,progress}` and current native geometry. Dynamic and articulated target surfaces are allowed.

Use `prepare-authoring` to rebuild a changed scene. The sole geometry refinement tool accepts `reference_refinement.query.v1` with a complete explicit policy; it rebuilds the same unified scene path. Removed warmup, CPU geometry and joint-authoring entry points have no compatibility route.

Source observations remain immutable. Construction, geometry feasibility and privileged preview do not certify unaided task success; that requires Pass-2 continuous final replay.
