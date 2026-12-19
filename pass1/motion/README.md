# Motion evidence

The production frontend uses `motion.registration.mode: "constraints"`. It measures
optical flow at every original-frame interval, adaptively selects inference frames,
and runs bounded overlapping MoSE3 windows. Large translation, non-translational
flow and source contact phases increase sampling density. No source frames or PTS
are deleted from the final reference. Original RGB that already aliases motion
cannot establish the missing motion merely by increasing model sampling.

All sampling, fit, alignment and interpolation settings are explicit deployment
fields. Disabled motion needs an explicit reason; it does not enable an older
seed-only implementation. The deployment supplies `motion.registration` sections
`sampling`, `inference`, `resources`, `alignment`, `fit` and `interpolation`.

Each window has a visible instance query and a Pi3 depth anchor. Static background
correspondences align its reconstructed points into the same bound Pi3 gauge
using Sim(3). Dynamic instance masks are excluded. Lack of nondegenerate alignment
is an explicit error. No manually drawn support polygon or translating camera is
required. The window stores its alignment, original source frames/PTS and retained
query pixel identities.

## Bound products

`trajectory.object_motion_prior.v2` uses `entities[id].windows`, each containing a
checked `arrays` artifact. For K sampled frames and P retained query points:

| NPZ field | Shape | Meaning |
| --- | --- | --- |
| `source_frame_id`, `pts_s` | K | Original decoder IDs and PTS |
| `query_source_frame_id` | scalar | Query frame identity |
| `query_point_ids` | P | Persistent query-grid point IDs within this window |
| `query_uv_original` | P × 2 | Query pixels in original RGB coordinates |
| `tracks_U` | K × P × 3 | Model point trajectories in unscaled bound Pi3 coordinates |
| `track_valid`, `track_confidence` | K × P | Finite support and engineering confidence weights |
| `D_U_from_query` | K × 4 × 4 | Relative spatial SE(3) from query to each sampled frame |
| `fit_valid`, `supported`, `pose_confidence` | K | Fit existence, observed support and engineering weights |
| `support_count`, `residual_over_extent`, `reprojection_error_px`, `status_code` | K | Retained model/fit diagnostics |

A predicted pose can remain finite across an occlusion while `supported` is false.
The points and relative motion are retained; original segmentation observation
flags are never promoted by interpolation or model prediction. Confidence weights
combine model visibility, normalized rigid-fit residual, projection consistency
and missing-mask uncertainty. They are not calibrated probabilities.

The standalone `reconstruct.py motion-prepare` endpoint accepts
`trajectory.motion_prepare_request.v2`, with checked `motion_receipt` and
`components_receipt`, `entities:[{entity_id,body_kind:"rigid",query_source_frame_id,
selection:{kind:"whole_instance"}}]`, explicit `alignment` and `fit` policies.
Alignment uses `method:"background_points_sim3"`, `source_frame_id`,
`exclude_entities`, `max_points`, `max_residual_over_extent`, `min_visibility_logit`,
`min_depth`, and a complete `robust` policy. An optional `polygon_uv` restricts the
background but is not required. `robust` has `iterations`, `mad_multiplier`,
`mad_to_sigma`, `residual_floor`, `min_singular_value` and `min_singular_ratio`.

Select an existing prior through compose using
`motion:{prior_receipt:{path,sha256},mode:"constraints",entities:[IDs],
interpolation:{confidence_decay_s,max_constraint_points_per_frame}}`.
Camera or mask changes invalidate their corresponding evidence. Mesh and hand
edits do not redefine the original tracked point observations.

## Joint fitting

`consume(config,numeric,objects,alpha,output,fingerprints)` updates every object's
`initial_pose_k` on the full frame clock. Its independent absolute orientation
anchor is the mesh's actual `layout_source_frame`. Relative-window edges propagate
SE(3) from that anchor; internal missing intervals use
`T_a exp(u log(T_a^-1 T_b))`, including coupled SE(3) translation. Unanchored segments
retain relative motion with zero absolute-initialization confidence. Endpoint
holds are flagged and weighted zero, rather than relabelled as observations.
Without model evidence, visible translation seeds remain initialization hints;
a lone layout orientation is a low-confidence guess, not an orientation target.

`MOTION_CONSTRAINTS.npz` and the joint input retain these arrays:

- `motion_object/query/time` (E), `motion_D_U` (E × 4 × 4), `motion_pose_weight` (E).
- `motion_point_object/query/time` (L), `motion_point_query_U/target_U` (L × 3),
  `motion_point_weight` (L).
- `motion_confidence_k`, `motion_supported_k`, `motion_interpolated_k`, and
  `motion_interpolation_span_s_k` (T) for each object.

Indices address the prepared full reference clock. U coordinates are before the
joint solver's learned metric scale `alpha`; apply that scale exactly once.
Predicted relative motion is `T_t @ inverse(T_query)` and predicted target points
are that transform applied to `alpha * query_U`. Empty constraint arrays retain
these exact shapes when motion is disabled. The original dense tracks remain in
the prior even when a configured point budget limits residual evaluation.

`motion.geometry.fill_poses(poses,valid,times)` is the shared SE(3) interpolation
implementation, returning dense poses, interpolation span in seconds and an
endpoint-outside flag. No model inference or physical simulation occurs there.
