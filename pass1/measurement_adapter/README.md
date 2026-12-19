# RGB scene measurement adapter

M06 owns this directory. These tools adapt a **fresh M01 RGB-only bundle** to the existing ordinary native measurements, generic GPU geometry definition, and original reset. They do not estimate a scene, adjust reconstruction quality, or change production measurement, scoring, or physics code. Old enriched episode assets are not inputs. Model scale, mass, and other reconstruction assumptions remain the upstream producer's explicit assumptions; these tools do not require true calibration.

M01 supplies the fresh bundle and compiled task, reference ID, object/target entity IDs, and complete source/target support geometry name lists. The whole-hand contract remains at `reference.provenance.whole_hand_contract` and must bind the fresh compiled model. M01 owns the RGB-only provenance receipt; passing this adapter does not prove input provenance or reconstruction accuracy.

The object must be free. The target may be free or static. Entity IDs default to `object` and `target` for compatibility, but may be passed explicitly. Body names are resolved through the compiled entity records. Support geometry has no fixed count or mandatory plane shape. Actual geometry compatibility is checked by the existing native/search implementations. No cavity or semantic-containment asset is required or synthesized.

## Execution order

The shared runtime in `work/video_guided_retarget_interaction_scoring_v2/src` measures the native position, orientation and velocities of every free entity and each fixed entity included in `reference[].object_targets`. Static reference bodies are included in the observation and device measurement maps. The physics driver retains a separate free-body map for assistance and applied forces.

For a new deployment, select the immutable `static_reference_observation_01` runtime in `backend.runtime_source` and set `backend.source_manifest_sha256` to `9721bf24da20513278f11eab4f3506cf635b18aab339c2ffe703175f2a80ecdb`. Configure `runtime_source` to `${RUNTIME_ROOT}/static_reference_observation_01/source/src`. This runtime can be selected for other scenes with their own bundle and formal preparation. `prepare_backend.py` resolves the parent directory of `src`, checks its `SOURCE_SNAPSHOT.json` and uses the same source for the native binding, evaluation, reset and search export. The bookshelf run's `M07/input/DEPLOYMENT_STATIC_REFERENCE.json` and `M07/preparation_02/PREPARATION.json` record the exercised configuration and inputs.

1. Any coordinator may run `check_input.py` for pure-data interface validation. It records a failure with exit code 2 without modifying the input. It does not load a native runtime.
2. M07 alone runs `export_native_binding.py` in the selected native environment. This constructs the native model without physics integration. M05 consumes the resulting native measurement binding and shape binding to seal the fresh evaluation spec.
3. M07 runs `export_original_reset.py` with that spec and the original fresh bundle. It forbids integration and driver restoration, checks all five assistance audit channels, and exports the evaluation-bound original reset.

All scripts accept `--help` without loading MuJoCo or allocating a GPU. Run them normally, without Python's `-O` option, because the existing exporters retain assertion checks. Keep `input_contract.py` alongside the native exporter. Destination directories and input-check reports must be new; earlier failures remain intact.

### Pure-data and native binding arguments

Both `check_input.py` and `export_native_binding.py` accept:

```
--compiled-task FRESH_COMPILED_TASK_JSON
--reference-id FRESH_REFERENCE_ID
--object-entity MANIPULATED_ENTITY_ID
--target-entity CONTACT_ENVIRONMENT_ENTITY_ID
--source-support-geom SOURCE_GEOM_NAME
--target-support-geom TARGET_GEOM_NAME
--output NEW_OUTPUT_PATH
```

For a `work_surface` task, pass the free tool as `--object-entity` and the named static surface as `--target-entity`. Pass the independent table collision geoms in `--source-support-geom` and the surface collision parts in `--target-support-geom`. The whole-hand contract’s geometric `target` domain names that same surface. Its pose comes from the compiled initial scene. Only the moving tool needs an object reference trajectory. The native support channels use `relations.physical.{source,target}_support_{contact_count,normal_force_n,upward_force_n,gap_m}`. A positive active contact count and a positive normal force provide solver evidence. A signed gap is a separate geometry measurement.

Repeat each support argument for **every** selected geometry. The input checker writes one JSON file; native export writes a new directory. Native export additionally requires:

```
--source FROZEN_IMPLEMENTATION_ROOT
--source-manifest IMPLEMENTATION_MANIFEST_JSON
--source-manifest-sha256 IMPLEMENTATION_MANIFEST_SHA256
--physical-policy-file M05_NUMERIC_PHYSICAL_POLICY_JSON
```

The source manifest verifies executable implementation identity, not RGB provenance. The physical policy is supplied by M05; no task-specific thresholds are introduced here.

### Reset arguments

```
--source FROZEN_IMPLEMENTATION_ROOT
--source-manifest IMPLEMENTATION_MANIFEST_JSON
--source-manifest-sha256 IMPLEMENTATION_MANIFEST_SHA256
--bundle FRESH_BUNDLE_JSON
--compiled-task FRESH_COMPILED_TASK_JSON
--evaluation-spec FRESH_NATIVE_SPEC_JSON
--native-binding-directory FRESH_NATIVE_BINDING_DIRECTORY
--output NEW_RESET_DIRECTORY
```

### Search export arguments

```
--source FROZEN_GENERIC_GEOMETRY_IMPLEMENTATION_ROOT
--source-manifest IMPLEMENTATION_MANIFEST_JSON
--source-manifest-sha256 IMPLEMENTATION_MANIFEST_SHA256
--compiled-task FRESH_COMPILED_TASK_JSON
--native-binding-directory FRESH_NATIVE_BINDING_DIRECTORY
--native-spec FRESH_NATIVE_SPEC_JSON
--base-prediction-options GENERIC_EXECUTION_OPTIONS_JSON
--output NEW_SEARCH_DIRECTORY
```

Search export preserves supplied batch/tile scheduling values, requires native revalidation and no CPU fallback, and replaces only definition path/hash and implementation-manifest hash. It has no episode-specific search settings. The source directory must include the verified `SOURCE_SNAPSHOT.json`, as required by the prior exporter interface.

## Outputs and limits

Native export preserves the existing `MEASUREMENT_PROFILE.json`, `MEASUREMENT_BINDING.json`, `NATIVE_DEFINITION.json`, `SHAPE_BINDING.json`, `RESULT.json`, and `MANIFEST.json` interface. Measurement IDs use `measurement:m06-rgb-ordinary-native:` and a digest of the fresh compiled task identity and profile. Entity role names and reference timing are recorded in the receipt.

Reset export preserves `ORIGINAL_RESET.json` and its identity receipt. Search export preserves `GPU_SEARCH_DEFINITION.json`, `SEARCH_MEASUREMENT_DECLARATION.json`, `SEARCH_PROFILE_PRECHECK.json`, and `PREDICTION_OPTIONS.json`. Search assets are search-only evidence, not formal success evidence.

An upstream reconstruction-quality rejection should be recorded and skipped by the pipeline, without invoking these exporters or tuning thresholds for that episode. Export/interface failures should retain their logs and be reported for minimal engineering repair; they must not be silently presented as a valid scene or a successful experiment. M07 owns actual native/GPU execution and experiment receipts. Existing enriched-episode validation results are not fresh RGB end-to-end evidence.
