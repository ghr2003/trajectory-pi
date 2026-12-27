"""Calibrated Sharpa SDK retargeting on the original observation clock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

from pass1.frontend.components import sha
from pass1.geometry.pose_utils import fill_poses


def solver_joint_limits(native):
    """Give NLopt representable bounds inside the native float64 interval."""
    bounds = native.astype(np.float32)
    lower_outside = bounds[:, 0] < native[:, 0]
    upper_outside = bounds[:, 1] > native[:, 1]
    bounds[lower_outside, 0] = np.nextafter(bounds[lower_outside, 0], np.float32(np.inf))
    bounds[upper_outside, 1] = np.nextafter(bounds[upper_outside, 1], np.float32(-np.inf))
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Native joint interval has no representable IK value")
    return bounds.astype(np.float64)


def fill_retarget(reference, camera, confidence, policy):
    """Keep failed observations false while constructing finite bounded controls."""
    from scipy.interpolate import PchipInterpolator

    if set(policy) != {"interpolation_damping_s", "confidence_gap_decay_s"} or any(
        type(value) not in (int, float) or not np.isfinite(value) or value <= 0 for value in policy.values()
    ):
        raise ValueError("Explicit positive retarget interpolation time constants required")
    times = np.asarray(reference["pts_s"], float)
    valid = np.asarray(reference["solved"], bool)
    raw = np.asarray(reference["q"], float)
    limits = np.asarray(reference["joint_limits"], float)
    valid = valid & np.isfinite(raw).all(1) & np.isfinite(reference["root_camera"]).all((1, 2))
    ids = np.flatnonzero(valid)
    if not len(ids):
        raise ValueError("No valid IK anchor for this participating hand")
    rounded = limits.astype(np.float32).astype(np.float64)
    low = np.nextafter(np.minimum(limits[:, 0], rounded[:, 0]), -np.inf)
    high = np.nextafter(np.maximum(limits[:, 1], rounded[:, 1]), np.inf)
    anchors = raw[ids]
    if np.any(anchors < low) or np.any(anchors > high):
        raise ValueError("Raw IK exceeds the native joint interval beyond solver roundoff")
    dense = raw.copy()
    dense[ids] = np.clip(anchors, limits[:, 0], limits[:, 1])
    dense[: ids[0]] = dense[ids[0]]
    dense[ids[-1] + 1 :] = dense[ids[-1]]
    interpolator = PchipInterpolator(times[ids], dense[ids], axis=0) if len(ids) > 1 else None
    for first, last in zip(ids[:-1], ids[1:]):
        if last == first + 1:
            continue
        gap = times[last] - times[first]
        indices = np.arange(first + 1, last)
        fraction = (times[indices] - times[first]) / gap
        blend = (3 * fraction**2 - 2 * fraction**3)[:, None]
        start, end = dense[first], dense[last]
        smooth = start + blend * (end - start)
        damping = np.exp(-gap / policy["interpolation_damping_s"])
        interpolated = damping * interpolator(times[indices]) + (1 - damping) * smooth
        dense[indices] = np.clip(interpolated, np.minimum(start, end), np.maximum(start, end))
    if not np.isfinite(dense).all() or np.any(dense < limits[:, 0]) or np.any(dense > limits[:, 1]):
        raise ValueError("Retarget interpolation violates native joint limits")
    roots, span, outside = fill_poses(reference["root_camera"], valid, times)
    confidence = np.asarray(confidence, float)
    if confidence.shape != times.shape or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Invalid hand observation confidence")
    reference["q_ik_observed"] = raw.copy()
    reference["q"] = dense
    reference["q_video"] = dense.copy()
    reference["root_camera"] = roots
    reference["root_world"] = camera @ roots
    reference["solved"] = valid
    reference["interpolated_mask"] = ~valid
    reference["interpolation_span_s"] = span
    reference["outside_observed_span"] = outside
    reference["confidence"] = np.where(outside, 0.0, confidence * np.exp(-span / policy["confidence_gap_decay_s"]))


def work_center_correspondence(backend, side, q, finger_chains):
    """Compute matching palms and fingertips relative to the SDK palm root."""
    robot = backend.engine.optimizer.robot
    full = np.zeros(len(backend.engine.joint_names))
    full[backend._to_sdk_order] = q
    robot.compute_forward_kinematics(full)
    root = np.asarray(robot.get_link_pose(robot.get_link_index(f"{side}_hand_C_MC")))
    names = [f'{side}_{name}_{"MC" if name == "thumb" else "PP"}' for name in finger_chains]
    names += [f"{side}_{name}_fingertip" for name in finger_chains]
    positions = np.stack(
        [np.asarray(robot.get_link_pose(robot.get_link_index(name)))[:3, 3].copy() for name in names]
    )
    return (positions - root[:3, 3]) @ root[:3, :3]


def smooth_work_center(offsets, valid, times, confidence):
    """Smooth only the translation corrections, inside contiguous observed segments."""
    delta = np.asarray(offsets, float).copy()
    if len(times) == 1:
        return delta
    breaks = np.diff(np.pad(valid.astype(int), (1, 1)))
    sigma = float(np.median(np.diff(times)))
    for start, stop in zip(np.flatnonzero(breaks == 1), np.flatnonzero(breaks == -1)):
        for i in range(start, stop):
            lo = max(start, np.searchsorted(times, times[i] - 3 * sigma))
            hi = min(stop, np.searchsorted(times, times[i] + 3 * sigma, side="right"))
            weights = np.exp(-0.5 * ((times[lo:hi] - times[i]) / sigma) ** 2) * confidence[lo:hi]
            if (mass := weights.sum()) > 0:
                delta[i] = (weights @ offsets[lo:hi]) / mass
    return delta


def calibrated_retarget(normalized, backend, side, indices, fixed_root, confidence):
    """Preserve per-finger proportions and translate by the matched work center."""
    from egodex_sharpa.geometry import align_anatomical_frame
    from egodex_sharpa.mapping import FINGER_CHAINS
    from egodex_sharpa.scaling import apply_scales, estimate_human_lengths, make_scale_factors
    from egodex_sharpa.trajectory_optimizer import TrajectoryOptimizerConfig, optimize_trajectory

    points = np.asarray(normalized["joints_camera"], float)[:, indices]
    local, basis = align_anatomical_frame(points, side, return_basis=True)
    valid = normalized["geometry_valid"] & np.isfinite(local).all((1, 2))
    if not valid.any():
        raise ValueError("No observed anatomy for calibrated SDK retarget")
    landmark_valid = np.broadcast_to(valid[:, None], points.shape[:2])
    robot_palm, robot_fingers = backend.robot_reference_lengths(side)
    human_palm, human_fingers = estimate_human_lengths(local, landmark_valid)
    scales = make_scale_factors(local, landmark_valid, robot_palm, robot_fingers)
    scaled = apply_scales(local, scales)
    q = np.full((len(points), len(backend.joint_names)), np.nan)
    limits = np.asarray(backend.joint_limits)
    backend.reset()
    for i in np.flatnonzero(valid):
        if i > 0 and not valid[i - 1]:
            backend.reset()
        value = backend.retarget(scaled[i])
        if (
            not np.isfinite(value).all()
            or value.shape != q.shape[1:]
            or np.any(value < limits[:, 0] - 1e-7)
            or np.any(value > limits[:, 1] + 1e-7)
        ):
            raise ValueError(f'Native-range SDK IK failed at source frame {normalized["source_frame_id"][i]}')
        q[i] = np.clip(value, limits[:, 0], limits[:, 1])
    config = TrajectoryOptimizerConfig(sweeps=2, maxiter_per_frame=24)
    refined, trajectory = optimize_trajectory(backend, q, scaled, valid, config)
    if refined.shape != q.shape or not np.isfinite(refined[valid]).all():
        raise ValueError("SDK trajectory optimizer changed observation shape or validity")
    vector_errors = np.full((len(points), backend.vector_indices.shape[1]), np.nan)
    initial_vector_errors = vector_errors.copy()
    root = np.full((len(points), 4, 4), np.nan)
    local_shift = np.full((len(points), 3), np.nan)
    work = np.array([chain[0] for chain in FINGER_CHAINS.values()] + [chain[-1] for chain in FINGER_CHAINS.values()])
    robot_local = np.full((len(points), len(work), 3), np.nan)
    for i in np.flatnonzero(valid):
        initial_vector_errors[i] = backend.vector_errors(q[i], scaled[i])
        vector_errors[i] = backend.vector_errors(refined[i], scaled[i])
        robot = work_center_correspondence(backend, side, refined[i], FINGER_CHAINS)
        robot_local[i] = robot @ fixed_root[:3, :3].T + fixed_root[:3, 3]
        local_shift[i] = (local[i, work] - robot_local[i]).mean(0)
        root[i] = np.eye(4)
        root[i, :3, :3] = basis[i]
    smoothed = smooth_work_center(local_shift, valid, normalized["pts_s"], np.asarray(confidence, float))
    camera_shift = np.einsum("tij,tj->ti", basis, smoothed)
    root[valid, :3, 3] = points[valid, 0] + camera_shift[valid]
    points_delta = local[valid][:, work] - robot_local[valid]
    before = np.linalg.norm(points_delta, axis=-1)
    after = np.linalg.norm(points_delta - smoothed[valid, None, :], axis=-1)
    report = dict(
        palm_scale=scales.palm,
        finger_scales=scales.fingers,
        human_reference_lengths_m=dict(palm=human_palm, fingers=human_fingers),
        robot_reference_lengths_m=dict(palm=robot_palm, fingers=robot_fingers),
        work_center="matching observed base joints and fingertips, equal weight across all five digits",
        work_center_shift_median_m=float(np.median(np.linalg.norm(camera_shift[valid], axis=-1))),
        work_center_shift_max_m=float(np.linalg.norm(camera_shift[valid], axis=-1).max()),
        work_point_rmse_before_shift_m=float(np.sqrt(np.mean(before**2))),
        work_point_rmse_after_shift_m=float(np.sqrt(np.mean(after**2))),
        observed_vector_rmse_initial_m=float(np.sqrt(np.mean(initial_vector_errors[valid] ** 2))),
        observed_vector_rmse_refined_m=float(np.sqrt(np.mean(vector_errors[valid] ** 2))),
        trajectory_optimizer=trajectory,
    )
    return (
        dict(
            q=refined,
            solved=valid,
            joint_names=np.asarray(backend.joint_names),
            joint_limits=limits,
            root_camera=root,
            root_world=normalized["T_world_camera"] @ root,
            vector_error_m=vector_errors,
            work_center_offset_camera_m=camera_shift,
            observed_wrist_camera_m=points[:, 0].copy(),
            q_sdk_ik_observed=q,
            source_frame_id=normalized["source_frame_id"],
            pts_s=normalized["pts_s"],
            raw_q_accepted_mask=np.zeros(len(points), bool),
        ),
        report,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--hand-root", required=True)
    p.add_argument("--provider-root", help="Optional legacy CLI flag (unused).")
    p.add_argument("--deployment", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    prepared = Path(args.input)
    run = Path(args.run)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((prepared / "INPUT.json").read_text())
    result = json.loads((run / "RESULT.json").read_text())
    if (
        meta.get("uses_egodex_labels") is not False
        or result.get("uses_egodex_labels") is not False
        or sha(prepared / "INPUT.json") != result["prepared_manifest_sha256"]
        or sha(prepared / "INPUT.npz") != meta["arrays_sha256"]
        or sha(run / "JOINT_SCENE.npz") != result["arrays_sha256"]
    ):
        raise ValueError("RGB-only joint fit binding mismatch")
    with np.load(prepared / "INPUT.npz", allow_pickle=False) as arrays:
        a = {key: arrays[key] for key in ("frame_id", "hands", "hand_sides")}
    with np.load(run / "JOINT_SCENE.npz", allow_pickle=False) as arrays:
        s = {
            key: arrays[key]
            for key in (
                "source_frame_id",
                "pts_s",
                "T_world_camera",
                "hands_correction_camera",
                "hands_valid",
                "hand_sides",
                "hand_confidence",
                "raw_q_accepted_mask",
            )
        }
    if (
        not np.array_equal(a["frame_id"], s["source_frame_id"])
        or np.any(s["raw_q_accepted_mask"])
        or a["hand_sides"].tolist() != s["hand_sides"].tolist()
        or a["hand_sides"].tolist() != meta["hand_sides"]
    ):
        raise ValueError("RGB frame, hand ordering or source provenance changed")
    sys.path.insert(0, str(Path(args.hand_root) / "src"))
    from egodex_sharpa.backend import DexRetargetingBackend
    from pass1.retarget.parallel import resolve_retarget_workers, retarget_hands_parallel
    from scene_adapter.adapter import compile_robot_limits

    primary = meta["hand_side"]
    root = Path(args.hand_root)
    start = time.monotonic()
    sides = meta["hand_sides"]
    hand_bindings = {}
    files = {}
    policy = meta["retarget_policy"]
    workers = resolve_retarget_workers(len(sides))
    hand_configs = {}
    joint_names_by_side = {}
    preloaded_backends = {}
    for side in sides:
        config = root / "configs" / f"egodex_{side}.yml"
        urdf = (
            root
            / "vendor/sharpa-vision-retargeting-sdk-main/sharpa-urdf-usd-xml/wave_01"
            / f"{side}_sharpa_wave"
        )
        hand_configs[side] = (config, urdf)
        backend = DexRetargetingBackend(config, urdf)
        joint_names_by_side[side] = list(backend.joint_names)
        if workers <= 1:
            preloaded_backends[side] = backend
    deployment = json.loads(Path(args.deployment).read_text())
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        native = compile_robot_limits(deployment["retarget_scene"], joint_names_by_side, Path(temporary))

    pass1_root = str(Path(__file__).resolve().parents[1])
    repo_root = str(Path(__file__).resolve().parents[2])
    worker_sys_paths = [str(root / "src"), pass1_root, repo_root]
    tasks = []
    for hi, side in enumerate(sides):
        config, urdf = hand_configs[side]
        limits, limit_model = native[side]
        joints = a["hands"][hi]
        robot = deployment["retarget_scene"]["robots_by_hand"][side]
        indices = np.asarray(robot["canonical_keypoint_indices"], int)
        if indices.shape != (21,) or len(set(indices)) != 21 or np.any(indices < 0) or np.any(indices >= joints.shape[1]):
            raise ValueError(f"Expected 21 ordered canonical RGB hand keypoints: {side}")
        task = dict(
            side=side,
            config_path=str(config),
            urdf_path=str(urdf),
            out_dir=str(out),
            limits=np.asarray(limits, float),
            limit_model=limit_model,
            joints=joints,
            correction=s["hands_correction_camera"][hi],
            valid=s["hands_valid"][hi],
            T_world_camera=s["T_world_camera"],
            source_frame_id=s["source_frame_id"],
            pts_s=s["pts_s"],
            indices=indices,
            fixed_root=np.asarray(robot["T_retarget_robot"], float),
            confidence=s["hand_confidence"][hi],
            policy=policy,
            sys_paths=worker_sys_paths,
        )
        if side in preloaded_backends:
            task["preloaded_backend"] = preloaded_backends[side]
        tasks.append(task)
    results = retarget_hands_parallel(tasks, max_workers=workers)
    frame_count = 0
    for row in results:
        side = row["side"]
        filename = row["filename"]
        files[filename] = row["sha256"]
        hand_bindings[side] = row["binding"]
        frame_count = int(row["frames"])
        if side == primary:
            shutil.copyfile(out / filename, out / "SHARPA_REFERENCE.npz")
    files["SHARPA_REFERENCE.npz"] = sha(out / "SHARPA_REFERENCE.npz")
    binding = dict(
        schema="joint_rgb_sharpa_reference_v1",
        root_input="joint_corrected_hand",
        source_video_sha256=meta["source"]["video_sha256"],
        joint_result_sha256=sha(run / "RESULT.json"),
        files=files,
        hand_sides=sides,
        hands=hand_bindings,
        sdk_code_sha256={
            name: sha(root / "src" / "egodex_sharpa" / (name + ".py"))
            for name in ("backend", "geometry", "mapping", "scaling", "trajectory_optimizer")
        },
        config_sha256=hand_bindings[primary]["config_sha256"],
        urdf_sha256=hand_bindings[primary]["urdf_sha256"],
        solved_frames=hand_bindings[primary]["solved_frames"],
        frames=frame_count,
        wall_seconds=time.monotonic() - start,
        joint_limit_epsilon=0.0,
        root_semantics="SDK anatomical basis and observed palm-and-fingertip work-center alignment",
        metric_scale_verified=False,
        physics_validated=False,
        absolute_highconfidence_q_frames=0,
    )
    payload = json.dumps(binding, indent=2, allow_nan=False)
    (out / "BINDING.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
