"""Build the weak-reference bank in the object's frame.

The retargeter supplies its own robot-compatible root orientation; do not invent
a second anatomical basis here. No simulator state is assigned from this bank.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from pass1.geometry.mesh_io import load_npz, relative_pose, sha256_file as sha


def retarget_side(path, binding, scene, retarget):
    fitted = scene["hand_sides"].tolist() if "hand_sides" in scene else []
    if "hands" not in binding:
        if len(fitted) > 1 or len(binding.get("hand_sides", [])) > 1:
            raise ValueError("Paired registration needs side-specific retarget bindings")
        return None
    sides = binding.get("hand_sides")
    if (
        not isinstance(sides, list)
        or len(sides) not in (1, 2)
        or any(side not in ("left", "right") for side in sides)
        or len(set(sides)) != len(sides)
        or set(sides) != set(binding["hands"])
        or (fitted and sides != fitted)
        or (not fitted and len(sides) > 1)
    ):
        raise ValueError("Bound retarget sides disagree with the fitted hand order")
    files = {side: binding["hands"][side]["reference"] for side in sides}
    if (
        any(
            not isinstance(name, str) or not name or name != Path(name).name or name == "SHARPA_REFERENCE.npz"
            for name in files.values()
        )
        or len(set(files.values())) != len(sides)
    ):
        raise ValueError("Each participating hand needs its own named retarget file")
    if path.name == "SHARPA_REFERENCE.npz":
        side = sides[0]
        primary = path.with_name(files[side])
        if (
            not primary.is_file()
            or binding["files"].get(primary.name) != binding["files"][path.name]
            or sha(primary) != binding["files"][path.name]
        ):
            raise ValueError("Primary hand alias differs from its side-specific retarget")
    else:
        matches = [side for side in sides if files[side] == path.name]
        if len(matches) != 1:
            raise ValueError("Retarget does not identify exactly one participating hand")
        side = matches[0]
    if "joint_names" in retarget:
        names = retarget["joint_names"].tolist()
        if any(name.startswith(("left_", "right_")) and not name.startswith(side + "_") for name in names):
            raise ValueError("Retarget anatomical joint names disagree with its bound hand")
    return side


def build_bank(joint_run, retarget_file, object_id, style_weight=0.1, relation_weight=0.05):
    root = Path(joint_run)
    record = json.loads((root / "RESULT.json").read_text())
    if sha(root / "JOINT_SCENE.npz") != record["arrays_sha256"]:
        raise ValueError("joint result changed")
    if record["uses_egodex_labels"] or record.get("reference_status") != "model_fitted_review_required":
        raise ValueError("not a declared RGB model reference")
    if not 0 <= style_weight <= 1 or not 0 <= relation_weight <= 1:
        raise ValueError("reference weights must be in [0,1]")
    scene = load_npz(root / "JOINT_SCENE.npz")
    ret = load_npz(retarget_file)
    binding_path = Path(retarget_file).with_name("BINDING.json")
    binding = json.loads(binding_path.read_text())
    if (
        binding.get("joint_result_sha256") != sha(root / "RESULT.json")
        or binding.get("files", {}).get(Path(retarget_file).name) != sha(retarget_file)
    ):
        raise ValueError("retarget/result binding mismatch")
    if binding.get("root_input") != "joint_corrected_hand":
        raise ValueError("explicit corrected-root convention required")
    side = retarget_side(Path(retarget_file), binding, scene, ret)
    valid = (
        scene["hand_valid"]
        if side is None or "hand_sides" not in scene
        else scene["hands_valid"][list(scene["hand_sides"]).index(side)]
    )
    if np.any(ret["raw_q_accepted_mask"]):
        raise ValueError("retarget source was promoted to truth")
    roles = list(scene["object_ids"])
    k = roles.index(object_id)
    frames = ret["source_frame_id"]
    n = len(frames)
    if len(set(frames)) != n:
        raise ValueError("duplicate retarget frame ids")
    lookup = {int(fid): i for i, fid in enumerate(scene["source_frame_id"])}
    if len(lookup) != len(scene["source_frame_id"]):
        raise ValueError("duplicate scene frame ids")
    relation = np.repeat(np.eye(4)[None], n, 0)
    usable = np.zeros(n, bool)
    q = ret["q"].copy()
    solved = ret["solved"] & np.isfinite(q).all(1)
    q[~solved] = 0
    for row, fid in enumerate(frames):
        i = lookup.get(int(fid))
        if i is None or not solved[row] or not valid[i] or not scene["object_observed_mask"][k, i]:
            continue
        hand = ret["root_camera"][row].copy()
        obj = scene["T_world_object"][k, i]
        if not np.isfinite(hand).all() or not np.isfinite(obj).all():
            continue
        # The bound retargeter already used corrected camera-space joints.
        # Do not add the hand-root correction a second time.
        world = scene["T_world_camera"][i] @ hand
        relation[row] = relative_pose(obj, world)
        usable[row] = True
    return dict(
        q=q,
        frame=frames,
        local_style_weight=np.where(solved, style_weight, 0.0),
        absolute_q_weight=np.zeros(n),
        object_relative_root=relation,
        relation_weight=np.where(usable, relation_weight, 0.0),
        rotation_weight=np.where(usable, relation_weight, 0.0),
        metadata=dict(
            provider="pass1_retarget_bank_v1",
            object_id=object_id,
            hand_side=side,
            joint_result_sha256=sha(root / "RESULT.json"),
            retarget_sha256=sha(retarget_file),
            joint_names=ret["joint_names"].tolist() if "joint_names" in ret else None,
            relation_frames=int(usable.sum()),
            absolute_q_truth=False,
            metric_scale_verified=False,
            fit_solver_success=record.get("solver_success"),
            fit_status=record.get("status"),
            fit_backend=record.get("backend"),
            phase_semantics="source-frame reference; optimizer retains its own task/event timing",
            pending_relations=record["pending_relations"],
            physics_validated=False,
            confidence_semantics="uncalibrated soft reference weights, not correctness probabilities",
        ),
    )


def write_bank(bank, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "REFERENCE_BANK.npz", **{k: v for k, v in bank.items() if k != "metadata"})
    record = dict(bank["metadata"], arrays_sha256=sha(out / "REFERENCE_BANK.npz"))
    (out / "BINDING.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def load_bank(directory):
    root = Path(directory)
    m = json.loads((root / "BINDING.json").read_text())
    if sha(root / "REFERENCE_BANK.npz") != m["arrays_sha256"]:
        raise ValueError("bank changed")
    return dict(load_npz(root / "REFERENCE_BANK.npz"), metadata=m)
