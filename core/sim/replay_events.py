"""Replay trace/dense evidence extraction and predicate reductions for Core."""
from __future__ import annotations

from collections import OrderedDict
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import zipfile

import numpy as np

from trajectory_protocol.bindings import digest, file_digest
from trajectory_protocol.errors import require
from trajectory_protocol.intervals import native_intervals
from trajectory_protocol.metrics import validate_predicate

_VERIFIED_FILES: OrderedDict[tuple, bool] = OrderedDict()
_VERIFIED_FILES_LOCK = Lock()
_DENSE_BATCH = None
_DENSE_MEMORY_BYTES = 256 * 1024 * 1024
_DENSE_METADATA = (
    "candidates", "entities", "tracked_entities", "coupling_hands",
    "condition_ids", "condition_enforced", "contact_relation_ids",
    "semantic_metric_names", "interval_predicate_digests",
    "interval_fields", "predicate_digests",
)
_UNLOADED = object()


def file_fingerprint(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def checked_evidence(ref):
    path = Path(ref["path"]).resolve()
    require(path.is_file(), "binding_mismatch", "Saved observation is missing", stage="observation", path=str(path))
    before = file_fingerprint(path)
    key = (str(path), ref["sha256"], before)
    with _VERIFIED_FILES_LOCK:
        if key in _VERIFIED_FILES:
            _VERIFIED_FILES.move_to_end(key)
            return path, before
    actual_sha = file_digest(path)
    require(
        actual_sha == ref["sha256"] and file_fingerprint(path) == before,
        "binding_mismatch",
        "Saved observation is missing or changed",
        stage="observation",
        path=str(path),
    )
    with _VERIFIED_FILES_LOCK:
        _VERIFIED_FILES[key] = True
        while len(_VERIFIED_FILES) > 4096:
            _VERIFIED_FILES.popitem(last=False)
    return path, before


def estimated_angular_speed(poses, actual):
    q = np.asarray(poses, dtype=np.float64)[..., 3:]
    next_q, previous_q = q[..., 1:, :, :], q[..., :-1, :, :]
    v, p = next_q[..., 1:], previous_q[..., 1:]
    scalar = (next_q * previous_q).sum(-1)
    vector = previous_q[..., :1] * v - next_q[..., :1] * p - np.cross(v, p)
    angle = 2 * np.arctan2(np.linalg.norm(vector, axis=-1), np.abs(scalar))
    duration = np.diff(actual, axis=-1)[..., None]
    speed = np.full(q.shape[:-1], np.nan)
    np.divide(angle, duration, out=speed[..., 1:, :], where=duration > 0)
    return speed


class _DenseBatch:
    def __init__(self, path, key):
        self.key = key
        self.arrays = {}
        self.temp = None
        try:
            with zipfile.ZipFile(path) as archive:
                members = [m for m in archive.infolist() if m.filename.endswith(".npy")]
                if sum(m.file_size for m in members) <= _DENSE_MEMORY_BYTES:
                    with np.load(path, allow_pickle=False) as source:
                        self.arrays = {name: source[name] for name in source.files}
                else:
                    self.temp = tempfile.TemporaryDirectory(prefix="trajectory-dense-")
                    for index, member in enumerate(members):
                        target = Path(self.temp.name) / (str(index) + ".npy")
                        with archive.open(member) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst, 1024 * 1024)
                        name = member.filename[:-4]
                        require(name not in self.arrays, "binding_mismatch", "Duplicate dense observation member", stage="observation")
                        self.arrays[name] = np.load(target, allow_pickle=False, mmap_mode="r")
            if "actual_times_s" in self.arrays and "estimated_angular_velocity_world_rad_s" not in self.arrays:
                poses = self.arrays["poses_xyz_wxyz"]
                actual = self.arrays["actual_times_s"]
                estimated = np.empty(poses.shape[:-1], dtype=np.float64)
                for begin in range(0, len(poses), 128):
                    batch = slice(begin, begin + 128)
                    estimated[batch] = estimated_angular_speed(poses[batch], actual[batch] if actual.ndim == 2 else actual)
                self.arrays["estimated_angular_velocity_world_rad_s"] = estimated
            for value in self.arrays.values():
                value.setflags(write=False)
        except BaseException:
            self.close()
            raise

    def close(self):
        for value in self.arrays.values():
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()
        self.arrays.clear()
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None


def dense_arrays(ref):
    global _DENSE_BATCH
    path, fingerprint = checked_evidence(ref)
    key = (str(path), ref["sha256"], fingerprint)
    if _DENSE_BATCH is None or _DENSE_BATCH.key != key:
        if _DENSE_BATCH is not None:
            _DENSE_BATCH.close()
            _DENSE_BATCH = None
        batch = _DenseBatch(path, key)
        if file_fingerprint(path) != fingerprint:
            batch.close()
            require(False, "binding_mismatch", "Dense observation changed while loading", stage="observation")
        _DENSE_BATCH = batch
    return _DENSE_BATCH.arrays


def _dense_row(arrays, index):
    count = len(arrays["candidates"])
    limits = arrays.get("valid_steps")
    frames = arrays["reference_times_s"].shape[1] if limits is not None else None
    if limits is not None:
        require(
            limits.shape == (count,) and limits.dtype.kind in "iu" and 1 <= limits[index] < frames,
            "binding_mismatch",
            "Invalid candidate-local dense sample extent",
            stage="observation",
        )
    result = {}
    for name, value in arrays.items():
        if value.ndim > 0 and value.shape[0] == count and name not in _DENSE_METADATA:
            value = value[index]
            if limits is not None and value.ndim and value.shape[0] == frames and name not in ("predicate_reductions", "interval_reductions"):
                value = value[: int(limits[index]) + 1]
        result[name] = value.copy()
    return result


def load_dense(root, row, *, shared_cache=True):
    trace = row.get("object_progress", {}).get("trace")
    if not trace or not trace.get("path"):
        return None
    ref = dict(path=str(Path(root) / trace["path"]), sha256=trace["sha256"])
    index = trace.get("row", 0)
    if shared_cache:
        return _dense_row(dense_arrays(ref), index)
    path, fingerprint = checked_evidence(ref)
    batch = _DenseBatch(path, (str(path), ref["sha256"], fingerprint))
    try:
        require(file_fingerprint(path) == fingerprint, "binding_mismatch", "Dense observation changed while loading", stage="observation")
        return _dense_row(batch.arrays, index)
    finally:
        batch.close()


def relation_id(row):
    return row if isinstance(row, str) else row.get("id", row.get("relation_id"))


def diagnostic_contact_metric(metric):
    return (metric.startswith("coupling:") and metric.endswith(":mode")) or (
        metric.startswith("surface:") and metric.endswith(":load")
    )


def finite_values(values, known):
    numeric = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(numeric)
    clean = numeric.astype(object)
    clean[~finite] = None
    mask = (np.asarray(known, dtype=bool) & finite).tolist() if known is not None else None
    return clean.tolist(), mask


def load_native_trace(root, row, candidate):
    root = Path(root)
    trace_file = root / "branches" / candidate / "trace.jsonl.gz"
    if not trace_file.is_file():
        trace_file = root / "forecast" / "branches" / candidate / "trace.jsonl.gz"
    bound = row.get("native_trace_ref")
    if bound:
        trace_file = Path(bound["path"])
        require(trace_file.is_file(), "binding_mismatch", "Bound native trace is missing")
    if not trace_file.is_file():
        return None, None
    raw_bytes = trace_file.read_bytes()
    trace_sha = hashlib.sha256(raw_bytes).hexdigest()
    if bound:
        require(trace_sha == bound["sha256"], "binding_mismatch", "Native trace changed")
    text = gzip.decompress(raw_bytes).decode("utf-8") if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes.decode("utf-8")
    samples = [json.loads(line) for line in text.splitlines() if line]
    return samples, dict(path=str(trace_file.resolve()), sha256=trace_sha)


def _fused_native_contact_pass(
    scene,
    samples,
    *,
    need_hand_support,
    eval_entities,
    need_penetration,
    eq_entities,
    eq_supports,
    eq_up,
    collision_pairs,
):
    n = len(samples)
    hands = {h["side"] for h in scene.b.hands}
    sorted_hands = sorted(hands)

    hand_support = None
    hand_static = frozenset()
    if need_hand_support and hands:
        excluded = {body for item in scene.b.hands for body in item.get("body_ids", ())}
        for item in getattr(scene.b, "objects", ()):
            if item["id"] in eval_entities:
                excluded.update(item.get("body_ids", ()))
                if "body_id" in item:
                    excluded.add(item["body_id"])
        model = scene.m

        def _is_static_env(body):
            if body in excluded or model.body_weldid[body] != 0:
                return False
            while body:
                if model.body_mocapid[body] >= 0:
                    return False
                body = int(model.body_parentid[body])
            return True

        hand_static = frozenset(gid for gid, body in enumerate(model.geom_bodyid) if _is_static_env(int(body)))
        hand_support = {h: [None] * n for h in sorted_hands}

    pen_vals = [None] * n if need_penetration else None
    pen_known = [False] * n if need_penetration else None

    eq_owner_to_ent = {}
    eq_backed = {}
    eq_valid = {}
    if eq_entities:
        for eid in eq_entities:
            eq_owner_to_ent["object:" + eid] = eid
            eq_owner_to_ent[eid] = eid
            eq_backed[eid] = [False] * n
            eq_valid[eid] = [False] * n
    ux, uy, uz = (float(eq_up[0]), float(eq_up[1]), float(eq_up[2])) if eq_up is not None else (0.0, 0.0, 1.0)

    col_pair_map = {}
    col_vals = {}
    col_known = {}
    for pair_name, ga, gb in collision_pairs:
        gkey = (ga, gb) if ga <= gb else (gb, ga)
        col_pair_map.setdefault(gkey, []).append(pair_name)
        col_vals[pair_name] = [None] * n
        col_known[pair_name] = [False] * n

    isfinite = math.isfinite
    for idx, sample in enumerate(samples):
        contacts = sample["observation"].get("contacts")
        if contacts is None:
            continue
        if hand_support is not None:
            cur_sup = {h: 0.0 for h in sorted_hands}
        if need_penetration:
            max_pen = 0.0
            p_ok = True
        if eq_entities:
            for eid in eq_entities:
                eq_valid[eid][idx] = True
        if col_vals:
            cur_col = {pname: 0.0 for pname in col_vals}
            cur_col_ok = {pname: True for pname in col_vals}

        for c in contacts:
            owners = c.get("owners", ())
            n_own = len(owners)
            if need_penetration and p_ok and hands:
                if any(o in hands for o in owners):
                    sd = c.get("signed_distance_m")
                    if sd is None or not isfinite(sd):
                        p_ok = False
                    else:
                        d = -float(sd)
                        if d > max_pen:
                            max_pen = d
            if not c.get("active_constraint"):
                continue
            geoms = c.get("geom_ids", ())
            if len(geoms) != 2:
                continue
            g0, g1 = int(geoms[0]), int(geoms[1])
            force = c.get("normal_force_n")
            f_ok = force is not None and isfinite(force)

            if hand_support is not None and n_own == 2:
                for i, hand in enumerate(owners):
                    if hand not in hands or cur_sup[hand] is None:
                        continue
                    other = owners[1 - i]
                    other_gid = g1 if i == 0 else g0
                    if (
                        other not in hands
                        and (other or "").removeprefix("object:") not in eval_entities
                        and other_gid in hand_static
                    ):
                        cur_sup[hand] = cur_sup[hand] + max(0.0, float(force)) if f_ok else None

            if eq_entities and n_own == 2:
                for side_i, own_raw, other_gid in ((0, owners[0], g1), (1, owners[1], g0)):
                    eid = eq_owner_to_ent.get(own_raw)
                    if eid is None or other_gid not in eq_supports or not eq_valid[eid][idx]:
                        continue
                    frame = c.get("frame")
                    if (
                        not f_ok
                        or frame is None
                        or len(frame) < 3
                        or not (isfinite(frame[0]) and isfinite(frame[1]) and isfinite(frame[2]))
                    ):
                        eq_valid[eid][idx] = False
                    elif force > 0.0:
                        dot = float(frame[0]) * ux + float(frame[1]) * uy + float(frame[2]) * uz
                        if (dot if side_i == 1 else -dot) > 0.0:
                            eq_backed[eid][idx] = True

            if col_pair_map:
                gkey = (g0, g1) if g0 <= g1 else (g1, g0)
                pnames = col_pair_map.get(gkey)
                if pnames:
                    for pname in pnames:
                        if cur_col_ok[pname]:
                            if force is None:
                                cur_col_ok[pname] = False
                            else:
                                cur_col[pname] += max(0.0, force)

        if hand_support is not None:
            for h in sorted_hands:
                hand_support[h][idx] = cur_sup[h]
        if need_penetration:
            pen_vals[idx] = max_pen if p_ok else None
            pen_known[idx] = p_ok
        if col_vals:
            for pname in col_vals:
                col_known[pname][idx] = cur_col_ok[pname]
                col_vals[pname][idx] = cur_col[pname] if cur_col_ok[pname] else None

    return hand_support, pen_vals, pen_known, eq_backed, eq_valid, col_vals, col_known


def extract(root, row, candidate, scene, evaluation, *, backend, dense=_UNLOADED, native_trace=_UNLOADED, parsed_trace=None):
    """Extract dense + native trace metrics, conditions, and phase interactions."""
    root = Path(root)
    if dense is _UNLOADED:
        dense = load_dense(root, row)
    if parsed_trace is not None and native_trace is _UNLOADED:
        samples = parsed_trace.trace_rows
        evidence_ref = (
            dict(path=str(Path(parsed_trace.trace_path).resolve()), sha256=parsed_trace.trace_sha256)
            if parsed_trace.trace_path and parsed_trace.trace_sha256
            else None
        )
    else:
        samples, evidence_ref = load_native_trace(root, row, candidate) if native_trace is _UNLOADED else native_trace
    use_parsed = (
        parsed_trace is not None
        and samples is not None
        and parsed_trace.n_steps == len(samples)
        and (parsed_trace.trace_rows is samples or native_trace is _UNLOADED)
    )
    native_samples = samples is not None
    if native_samples or (backend == "native" and dense is not None):
        phase = "native_post_step"
        sampling = "every_step"
    else:
        phase = "gpu_post_forward"
        sampling = "specified_steps"
    if not native_samples:
        samples = row.get("samples", [])
    metrics, known, events, units, actual, reference, witness_gaps = {}, {}, {}, {}, [], [], {}
    relations = evaluation.get("contact_relations", [])
    relation_thresholds = {
        relation_id(r): r["min_load_n"]
        for r in relations
        if isinstance(r, dict) and relation_id(r) and "min_load_n" in r
    }
    if dense is not None:
        reference = dense["reference_times_s"].tolist()
        actual_fallback = (
            np.arange(len(reference))
            + row.get("native_start_step", round(samples[0]["observation"]["time_s"] / scene.dt) if samples else 0)
        ) * scene.dt
        actual = dense["actual_times_s"].tolist() if "actual_times_s" in dense else actual_fallback.tolist()
        entities = dense.get("tracked_entities", dense["entities"]).tolist()
        for ei, name in enumerate(entities):
            for field, suffix, unit in (("entity_position_error_m", "position_error", "m"), ("entity_rotation_error_rad", "rotation_error", "rad")):
                metric = f"object:{name}:{suffix}"
                if field in dense:
                    metrics[metric] = dense[field][:, ei].tolist()
                    known[metric] = (np.isfinite(dense[field][:, ei]) & dense["per_entity_known"][:, ei]).tolist()
                    units[metric] = unit
        if "condition_ids" in dense:
            for index, name in enumerate(dense["condition_ids"].tolist()):
                if name.startswith(("coupling:", "surface:", "phase:", "joint:")):
                    column = dense["condition_values"][:, index]
                    metrics[name] = column.tolist()
                    observed = np.isfinite(column) & dense["condition_known"][:, index]
                    if name.startswith("phase:"):
                        observed &= dense["condition_active"][:, index]
                    known[name] = observed.tolist()
                    if name.startswith("coupling:"):
                        units[name] = "1"
                    elif name.startswith("joint:"):
                        jname = name[len("joint:"):].rsplit(":", 1)[0] if ":" in name[len("joint:"):] else ""
                        monitored_map = getattr(getattr(scene, "b", None), "monitored", None) or {}
                        m_obj = getattr(scene, "m", None)
                        if jname in monitored_map and m_obj is not None:
                            import mujoco as _mj
                            jid = int(monitored_map[jname])
                            units[name] = "rad" if int(m_obj.jnt_type[jid]) == int(_mj.mjtJoint.mjJNT_HINGE) else "m"
                        else:
                            units[name] = "rad"
                    else:
                        units[name] = "N"
                if name.startswith("surface:") and name.endswith(":load") and "condition_thresholds" in dense:
                    threshold = dense["condition_thresholds"][:, index]
                    if len(threshold) and np.isfinite(threshold[0]) and np.all(threshold == threshold[0]):
                        relation_thresholds.setdefault(name.split(":")[1], float(threshold[0]))
        if "contact_loads" in dense:
            load_rows = dense["contact_loads"]
            load_ids = dense.get("contact_relation_ids")
            if load_ids is None:
                load_ids = [relation_id(r) for r in relations] if len(relations) == load_rows.shape[1] else []
            for ri, name in enumerate(load_ids):
                if not name:
                    continue
                loads = load_rows[:, ri]
                observed = ((loads[:, 3] == 0) & np.isfinite(loads).all(-1) & (loads >= 0).all(-1)).tolist()
                for channel, suffix in enumerate(("load", "digit_load", "hand_load")):
                    metric = f"surface:{name}:{suffix}"
                    metrics[metric] = loads[:, channel].tolist()
                    known[metric] = observed
                    units[metric] = "N"
        if "contact_witness_gaps_m" in dense:
            for ri, name in enumerate(dense["contact_relation_ids"].tolist()):
                witness_gaps[name] = finite_values(dense["contact_witness_gaps_m"][:, ri], None)[0]
        for metric in metrics:
            if metric.startswith("surface:") and metric.endswith(":load"):
                events[metric.split(":")[1]] = dict(
                    status="requires_explicit_onset_duration",
                    local_step=None,
                    actual_time_s=None,
                    reference_time_s=None,
                )
    if not actual and samples:
        actual = [s["observation"]["time_s"] for s in samples]
        reference = [s["reference_time_s"] for s in samples]

    if native_samples and samples:
        require(len(actual) == len(samples), "insufficient_observation", "Native trace and dense samples differ", stage="observation")
        n_samples = len(samples)
        hands = {hand["side"] for hand in scene.b.hands}
        sorted_hands = sorted(hands)
        eval_entities = set(evaluation.get("entities", ()))
        scene_obj_ids = {o["id"] for o in getattr(scene.b, "objects", ()) if isinstance(o, dict) and "id" in o}

        need_hand_support = False
        if (
            use_parsed
            and parsed_trace._scene_support_ready
            and parsed_trace._hand_support_entities == frozenset(eval_entities)
            and (not hands or all(h in parsed_trace.hand_support_load_by_hand for h in sorted_hands))
        ):
            for hand in sorted_hands:
                arr = parsed_trace.hand_support_load_by_hand[hand]
                metric = f"support:{hand}:normal_load"
                metrics[metric] = arr
                known[metric] = np.isfinite(arr)
                units[metric] = "N"
        elif (
            use_parsed
            and parsed_trace._scene_support_ready
            and callable(getattr(parsed_trace, "support_load_for_entities", None))
            and (not hands or all(h in getattr(parsed_trace, "hand_static_contact_loads_by_hand_tag", {}) for h in sorted_hands))
        ):
            sup_by_hand = parsed_trace.support_load_for_entities(eval_entities)
            for hand in sorted_hands:
                arr = sup_by_hand[hand]
                metric = f"support:{hand}:normal_load"
                metrics[metric] = arr
                known[metric] = np.isfinite(arr)
                units[metric] = "N"
        elif dense is not None and "hand_support_load_n" in dense and hands and eval_entities == scene_obj_ids:
            arr = np.asarray(dense["hand_support_load_n"], dtype=np.float64)
            raw_hnames = dense.get("hand_names")
            hnames = [str(x) for x in raw_hnames.tolist()] if (raw_hnames is not None and np.ndim(raw_hnames) == 1) else sorted_hands
            if arr.ndim == 2 and len(arr) == n_samples and arr.shape[1] == len(hnames) and set(hnames) == hands:
                for hi, hand in enumerate(hnames):
                    col = arr[:, hi]
                    metric = f"support:{hand}:normal_load"
                    metrics[metric] = col
                    known[metric] = np.isfinite(col)
                    units[metric] = "N"
            else:
                need_hand_support = True
        elif hands:
            need_hand_support = True

        need_penetration = False
        if use_parsed and (parsed_trace._scene_support_ready or hands <= set(parsed_trace.hand_root_mat4.keys())):
            pen = parsed_trace.hand_max_penetration_m
            metrics["penetration:observed_hand_contacts:max_depth"] = pen
            known["penetration:observed_hand_contacts:max_depth"] = np.isfinite(pen)
            units["penetration:observed_hand_contacts:max_depth"] = "m"
        else:
            need_penetration = True

        observed_entity_ids = [o["id"] for o in scene.observed_entities]
        model = getattr(scene, "m", None)
        gravity = getattr(getattr(model, "opt", None), "gravity", None)
        eq_policy = getattr(scene, "coupling_contract", {}).get("policy", {}).get("classification", {})
        eq_supports = set(getattr(scene.b, "support_geoms", ()))
        eq_gmag = float(np.linalg.norm(gravity)) if gravity is not None else 0.0
        eq_enabled = bool(
            gravity is not None
            and eq_gmag > 0.0
            and eq_supports
            and {"rest_linear_speed_m_s", "rest_angular_speed_rad_s"} <= eq_policy.keys()
        )
        eq_up = (-np.asarray(gravity, dtype=np.float64) / eq_gmag) if eq_enabled else None
        eq_use_parsed = bool(
            use_parsed
            and eq_enabled
            and parsed_trace._declared_support_geoms == frozenset(eq_supports)
            and all(eid in parsed_trace.entity_support_backed for eid in observed_entity_ids)
        )
        eq_pass_entities = observed_entity_ids if (eq_enabled and not eq_use_parsed) else []

        meas_pairs = evaluation.get("_measurement_pairs", evaluation.get("_avoid_pairs", []))
        collision_pairs = []
        for pair in meas_pairs:
            a = scene.m.geom(int(pair["geom_a"]) if str(pair["geom_a"]).isdigit() else pair["geom_a"]).id
            b = scene.m.geom(int(pair["geom_b"]) if str(pair["geom_b"]).isdigit() else pair["geom_b"]).id
            collision_pairs.append((f"collision:{pair['pair_id']}:normal_load", int(a), int(b)))
        need_collision_pass = bool(collision_pairs and not use_parsed)

        if need_hand_support or need_penetration or eq_pass_entities or need_collision_pass:
            fused_sup, fused_pen, fused_pen_k, fused_eq_b, fused_eq_v, fused_col, fused_col_k = _fused_native_contact_pass(
                scene,
                samples,
                need_hand_support=need_hand_support,
                eval_entities=eval_entities,
                need_penetration=need_penetration,
                eq_entities=eq_pass_entities,
                eq_supports=eq_supports,
                eq_up=eq_up,
                collision_pairs=collision_pairs if need_collision_pass else (),
            )
            if need_hand_support and fused_sup is not None:
                for hand, values in fused_sup.items():
                    metric = f"support:{hand}:normal_load"
                    metrics[metric] = values
                    known[metric] = [v is not None for v in values]
                    units[metric] = "N"
            if need_penetration:
                metrics["penetration:observed_hand_contacts:max_depth"] = fused_pen
                known["penetration:observed_hand_contacts:max_depth"] = fused_pen_k
                units["penetration:observed_hand_contacts:max_depth"] = "m"
        else:
            fused_eq_b = fused_eq_v = fused_col = fused_col_k = {}

        for entity in observed_entity_ids:
            name = f"object:{entity}:angular_velocity_world"
            if use_parsed:
                av = parsed_trace.entity_angular_vel.get(entity)
                if av is not None:
                    av_ok = np.isfinite(av).all(axis=1)
                    av_norm = np.where(av_ok, np.linalg.norm(np.where(av_ok[:, None], av, 0.0), axis=1), np.nan)
                    metrics[name] = av_norm
                    known[name] = av_ok
                    units[name] = "rad/s"
                else:
                    metrics[name] = [None] * n_samples
                    known[name] = [False] * n_samples
                    units[name] = "rad/s"
            else:
                vals, mask = [], []
                for s in samples:
                    v = s["observation"].get("object_states", {}).get(entity, {}).get("angular_velocity_world_rad_s")
                    ok = v is not None and all(math.isfinite(x) for x in v)
                    mask.append(ok)
                    vals.append(float(np.linalg.norm(v)) if ok else None)
                metrics[name] = vals
                known[name] = mask
                units[name] = "rad/s"
            if eq_enabled:
                key = f"object:{entity}:environment_equilibrium"
                if eq_use_parsed:
                    backed = parsed_trace.entity_support_backed[entity]
                    lv = parsed_trace.entity_linear_vel.get(entity)
                    av = parsed_trace.entity_angular_vel.get(entity)
                    if lv is not None and av is not None:
                        obs_ok = np.isfinite(backed) & np.isfinite(lv).all(axis=1) & np.isfinite(av).all(axis=1)
                        lv_n = np.linalg.norm(np.where(obs_ok[:, None], lv, 0.0), axis=1)
                        av_n = np.linalg.norm(np.where(obs_ok[:, None], av, 0.0), axis=1)
                        eq_ok = (backed > 0.5) & (lv_n <= eq_policy["rest_linear_speed_m_s"]) & (av_n <= eq_policy["rest_angular_speed_rad_s"])
                        metrics[key] = np.where(obs_ok, eq_ok.astype(np.float64), np.nan)
                        known[key] = obs_ok
                    else:
                        metrics[key] = [None] * n_samples
                        known[key] = [False] * n_samples
                else:
                    eq_vals, eq_mask = [], []
                    b_list = fused_eq_b[entity]
                    v_list = fused_eq_v[entity]
                    r_lin, r_ang = eq_policy["rest_linear_speed_m_s"], eq_policy["rest_angular_speed_rad_s"]
                    for i_s, s in enumerate(samples):
                        obj = s["observation"].get("object_states", {}).get(entity, {})
                        vel = obj.get("linear_velocity_world_m_s")
                        ang = obj.get("angular_velocity_world_rad_s")
                        obs_i = v_list[i_s] and vel is not None and ang is not None and bool(np.isfinite(vel).all() and np.isfinite(ang).all())
                        if obs_i:
                            backed_i = b_list[i_s] and float(np.linalg.norm(vel)) <= r_lin and float(np.linalg.norm(ang)) <= r_ang
                            eq_vals.append(float(backed_i))
                        else:
                            eq_vals.append(None)
                        eq_mask.append(bool(obs_i))
                    metrics[key] = eq_vals
                    known[key] = eq_mask
                units[key] = "1"

        for hand in scene.b.hands:
            side = hand["side"]
            if use_parsed and side in parsed_trace.hand_wrist_force_n and side in parsed_trace.hand_wrist_torque_nm:
                f_arr = parsed_trace.hand_wrist_force_n[side]
                t_arr = parsed_trace.hand_wrist_torque_nm[side]
                metrics[f"wrist:{side}:force_norm"] = f_arr
                known[f"wrist:{side}:force_norm"] = np.isfinite(f_arr)
                units[f"wrist:{side}:force_norm"] = "N"
                metrics[f"wrist:{side}:torque_norm"] = t_arr
                known[f"wrist:{side}:torque_norm"] = np.isfinite(t_arr)
                units[f"wrist:{side}:torque_norm"] = "N*m"
            else:
                for suffix, field, unit in (("force_norm", "force_norm_n", "N"), ("torque_norm", "torque_norm_nm", "N*m")):
                    name = f"wrist:{side}:{suffix}"
                    rows = [sample["observation"].get("hands", {}).get(side, {}).get("weld_wrench", {}) for sample in samples]
                    values = [r.get(field) for r in rows]
                    metrics[name] = values
                    known[name] = [r.get("status") == "known" and value is not None and math.isfinite(value) for r, value in zip(rows, values)]
                    units[name] = unit
            if (
                use_parsed
                and side in parsed_trace.hand_qpos
                and side in parsed_trace.hand_ctrl
                and parsed_trace.hand_qpos[side].shape[1] == len(hand["joint_names"])
                and parsed_trace.hand_ctrl[side].shape[1] == len(hand["joint_names"])
            ):
                err_mat = np.abs(parsed_trace.hand_qpos[side] - parsed_trace.hand_ctrl[side])
                err_fin = np.isfinite(err_mat)
                for j, joint in enumerate(hand["joint_names"]):
                    name = f"control:{joint}:tracking_error"
                    metrics[name] = err_mat[:, j]
                    known[name] = err_fin[:, j]
                    units[name] = "rad"
            else:
                for j, joint in enumerate(hand["joint_names"]):
                    name = f"control:{joint}:tracking_error"
                    vals, mask = [], []
                    for s in samples:
                        h = s["observation"].get("hands", {}).get(side, {})
                        ok = "q_actual" in h and "q_command" in h
                        v = abs(h["q_actual"][j] - h["q_command"][j]) if ok else None
                        mask.append(ok and math.isfinite(v))
                        vals.append(v if mask[-1] else None)
                    metrics[name] = vals
                    known[name] = mask
                    units[name] = "rad"

        for pair in meas_pairs:
            name = f"clearance:{pair['pair_id']}:min"
            rows = [s["observation"].get("geometry_pair_distances", {}).get(pair["pair_id"], {}) for s in samples]
            values = [r.get("distance_m", r.get("distance")) for r in rows]
            metrics[name] = values
            known[name] = [r.get("known") is True and v is not None and math.isfinite(v) for r, v in zip(rows, values)]
            units[name] = "m"
        for scope in evaluation.get("distance_scopes", []):
            members = ["clearance:" + pid + ":min" for pid in scope["pair_ids"]]
            name = "clearance:" + scope["scope_id"] + ":min"
            if not members or not all(k in metrics for k in members):
                metrics[name] = [None] * len(actual)
                known[name] = [False] * len(actual)
            else:
                known[name] = [all(known[k][i] for k in members) for i in range(len(actual))]
                metrics[name] = [min(metrics[k][i] for k in members) if known[name][i] else None for i in range(len(actual))]
            units[name] = "m"
        for col_name, ga, gb in collision_pairs:
            if use_parsed:
                gkey = (ga, gb) if ga <= gb else (gb, ga)
                garr = parsed_trace.geom_pair_normal_force_n.get(gkey)
                if garr is not None:
                    metrics[col_name] = garr
                    known[col_name] = np.isfinite(garr)
                else:
                    metrics[col_name] = np.where(parsed_trace.contacts_measured, 0.0, np.nan)
                    known[col_name] = parsed_trace.contacts_measured
            else:
                metrics[col_name] = fused_col[col_name]
                known[col_name] = fused_col_k[col_name]
            units[col_name] = "N"

        monitored_joints = getattr(getattr(scene, "b", None), "monitored", None) or {}
        if monitored_joints and samples:
            from core.sim.passive_joints import build_passive_joint_kinematics, extract_passive_joint_state

            m_obj = getattr(scene, "m", None)
            cap_map = getattr(scene, "capture_entities", None) or {}
            c_contract = getattr(scene, "coupling_contract", None) or {}
            c_arrays = getattr(scene, "coupling_arrays", None) or {}
            contract_pnames = list(c_contract.get("passive_joint_names") or ())
            ref_pq_arr = c_arrays.get("reference_passive_qpos")
            ref_t_arr = c_arrays.get("reference_time_s")
            has_ref_pq = (
                bool(contract_pnames)
                and ref_pq_arr is not None
                and ref_t_arr is not None
                and len(reference) == len(samples)
            )
            if has_ref_pq:
                ref_pq_np = np.asarray(ref_pq_arr, dtype=np.float64)
                ref_t_np = np.asarray(ref_t_arr, dtype=np.float64)
                query_t_np = np.asarray(reference, dtype=np.float64)
            else:
                ref_pq_np = None
                ref_t_np = None
                query_t_np = None
            for jname, jid in monitored_joints.items():
                if m_obj is not None:
                    kin = build_passive_joint_kinematics(m_obj, int(jid), cap_map)
                    is_hinge = kin["joint_type"] == "hinge"
                else:
                    kin = {"joint_name": str(jname), "joint_type": "hinge"}
                    is_hinge = True
                pos_unit = "rad" if is_hinge else "m"
                vel_unit = "rad/s" if is_hinge else "m/s"
                p_vals, p_known, v_vals, v_known = [], [], [], []
                prev_q = None
                for s in samples:
                    qv, vv = extract_passive_joint_state(s.get("observation"), kin, prev_q=prev_q)
                    p_ok = math.isfinite(qv)
                    v_ok = math.isfinite(vv)
                    if p_ok:
                        prev_q = qv
                    p_vals.append(qv if p_ok else None)
                    p_known.append(p_ok)
                    v_vals.append(vv if v_ok else None)
                    v_known.append(v_ok)
                metrics[f"joint:{jname}:position"] = p_vals
                known[f"joint:{jname}:position"] = p_known
                units[f"joint:{jname}:position"] = pos_unit
                metrics[f"joint:{jname}:velocity"] = v_vals
                known[f"joint:{jname}:velocity"] = v_known
                units[f"joint:{jname}:velocity"] = vel_unit
                if (
                    f"joint:{jname}:position_error" not in metrics
                    and has_ref_pq
                    and jname in contract_pnames
                    and ref_pq_np is not None
                    and ref_t_np is not None
                    and query_t_np is not None
                ):
                    slot_p = contract_pnames.index(jname)
                    if slot_p < ref_pq_np.shape[1]:
                        ref_q_interp = np.interp(query_t_np, ref_t_np, ref_pq_np[:, slot_p])
                        err_vals, err_known = [], []
                        for p_v, p_ok, r_v in zip(p_vals, p_known, ref_q_interp):
                            if p_ok and p_v is not None and math.isfinite(float(r_v)):
                                err_vals.append(abs(float(p_v) - float(r_v)))
                                err_known.append(True)
                            else:
                                err_vals.append(None)
                                err_known.append(False)
                        metrics[f"joint:{jname}:position_error"] = err_vals
                        known[f"joint:{jname}:position_error"] = err_known
                        units[f"joint:{jname}:position_error"] = pos_unit

    if dense is not None:
        estimated = dense.get("estimated_angular_velocity_world_rad_s")
        if estimated is None:
            estimated = estimated_angular_speed(dense["poses_xyz_wxyz"], actual)
        for ei, name in enumerate(dense["entities"].tolist()):
            metric = f"estimated:{name}:angular_velocity_world"
            metrics[metric] = estimated[:, ei]
            known[metric] = np.isfinite(estimated[:, ei])
            units[metric] = "rad/s"
    if dense is not None and "semantic_metric_names" in dense:
        for index, name in enumerate(dense["semantic_metric_names"].tolist()):
            metrics[name] = dense["semantic_values"][:, index].tolist()
            known[name] = dense["semantic_known"][:, index].tolist()
            units[name] = "m"
    phase_loads = {}
    if dense is not None and "coupling_hands" in dense:
        from library.phase_interactions import REGIONS

        hands_list = dense["coupling_hands"].tolist()
        tracked = dense["tracked_entities"].tolist()
        capture = dense["entities"].tolist()
        region_rows = dense["coupling_regions"].reshape(len(actual), len(hands_list), len(tracked), len(REGIONS))
        measured = dense["coupling_unknown"] == 0
        for hi, hand in enumerate(hands_list):
            for ei, entity in enumerate(tracked):
                digits = {
                    region: finite_values(np.where(measured, region_rows[:, hi, ei, ri], np.nan), None)[0]
                    for ri, region in enumerate(REGIONS)
                }
                whole = dense["coupling_pair"][:, capture.index("hand:" + hand), capture.index(entity)]
                phase_loads[hand + ":" + entity] = dict(
                    hand=hand,
                    entity=entity,
                    digit_loads_n=digits,
                    load_n=finite_values(np.where(measured, whole, np.nan), None)[0],
                )
    qualification = dense.get("qualification_mask").tolist() if dense is not None and "qualification_mask" in dense else [None] * len(actual)
    conditions = []
    if dense is not None and "condition_ids" in dense:
        for ci, name in enumerate(dense["condition_ids"].tolist()):
            enforced = ("condition_enforced" not in dense or bool(dense["condition_enforced"][ci])) and not (
                evaluation.get("enforce_coupling_modes") is False and diagnostic_contact_metric(name)
            )
            conditions.append(
                dict(
                    condition_id=name,
                    condition_enforced=enforced,
                    active=dense["condition_active"][:, ci].tolist() if "condition_active" in dense else [True] * len(actual),
                    ok=dense["condition_ok"][:, ci].tolist(),
                    known=dense["condition_known"][:, ci].tolist(),
                    values=dense["condition_values"][:, ci].tolist() if "condition_values" in dense else [None] * len(actual),
                    thresholds=dense["condition_thresholds"][:, ci].tolist() if "condition_thresholds" in dense else [None] * len(actual),
                )
            )

    for key, values in metrics.items():
        metrics[key], known[key] = finite_values(values, known[key])
    from library.phase_interactions import VALID_ROLES as _PHASE_ROLES

    _phase_role_tokens = tuple(f":{r}:" for r in _PHASE_ROLES)
    for c in conditions:
        if c["condition_id"].startswith("phase:"):
            c["comparison"] = "ge" if any(kind in c["condition_id"] for kind in _phase_role_tokens) else "le"
            c["unit"] = "N"
        c["metric"] = c["condition_id"]
        c.setdefault("comparison", "ge" if c["metric"].startswith("surface:") else "le")
        c.setdefault("unit", units.get(c["metric"]))
        c.setdefault("role", "reference_condition")
        c["values"], c["known"] = finite_values(c["values"], c["known"])
        c["thresholds"], _ = finite_values(c["thresholds"], None)

    intervals = {}
    if dense is not None and backend != "native" and "interval_reductions" in dense:
        intervals = {
            key: dict(zip(dense["interval_fields"].tolist(), dense["interval_reductions"][i].tolist()))
            for i, key in enumerate(dense["interval_predicate_digests"].tolist())
        }
    poses_world = (
        {name: dense["poses_xyz_wxyz"][:, index].tolist() for index, name in enumerate(dense["entities"].tolist())}
        if dense is not None
        else {}
    )
    if evidence_ref is None and dense is not None:
        trace = row["object_progress"]["trace"]
        evidence_ref = dict(path=str((root / trace["path"]).resolve()), sha256=trace["sha256"], row=trace.get("row", 0))
    reduced = {}
    if dense is not None and backend != "native" and "predicate_reductions" in dense:
        reduced = {
            key: dict(
                value=float(r[0]) if r[2] == 1 else None,
                coverage_fraction=float(r[1]),
                status={1: "known", 0: "unknown", -1: "not_observed"}[int(r[2])],
            )
            for key, r in zip(dense["predicate_digests"].tolist(), dense["predicate_reductions"])
        }
    return dict(
        poses_world=poses_world,
        phase_loads=phase_loads,
        predicate_reductions=reduced,
        interval_reductions=intervals,
        relation_thresholds=relation_thresholds,
        actual_time_s=actual,
        reference_time_s=reference,
        metrics=metrics,
        known=known,
        units=units,
        events=events,
        qualification=qualification,
        conditions=conditions,
        sampling=sampling,
        backend=backend,
        observation_phase=phase,
        evidence_ref=evidence_ref,
        contact_witness_gaps_m=witness_gaps,
        enforce_coupling_modes=evaluation.get("enforce_coupling_modes"),
    )


def ordering(before, after):
    if before["status"] != "observed" or after["status"] != "observed":
        return dict(status="unknown", actual_time_s=None, reference_time_s=None)
    return dict(
        status="known",
        actual_time_s=after["actual_time_s"] - before["actual_time_s"],
        reference_time_s=after["reference_time_s"] - before["reference_time_s"],
    )


def observed_onset(data, relation, predicate):
    duration = predicate.get("onset_min_duration_s")
    key = "surface:" + relation + ":load"
    values = data["metrics"].get(key)
    known = data["known"].get(key)
    threshold = data.get("relation_thresholds", {}).get(relation)
    unknown = dict(status="unknown", actual_time_s=None, reference_time_s=None, local_step=None)
    if duration is None or values is None or known is None or threshold is None or len(values) < 2:
        return unknown
    a = predicate["window"]["reference_start_s"]
    b = predicate["window"]["reference_end_s"]
    actual = data["actual_time_s"]
    reference = data["reference_time_s"]
    if reference[0] > a or reference[-1] < b:
        return unknown
    run = 0.0
    begin = None
    complete = True
    for i in range(len(values) - 1):
        dt = actual[i + 1] - actual[i]
        dr = reference[i + 1] - reference[i]
        if dt <= 0 or dr < 0:
            return unknown
        lo = max(0.0, min(1.0, (a - reference[i]) / dr)) if dr else 0.0
        hi = max(0.0, min(1.0, (b - reference[i]) / dr)) if dr else float(a <= reference[i] <= b)
        length = max(0.0, hi - lo) * dt
        if not length:
            run = 0.0
            begin = None
            continue
        ok = known[i] and known[i + 1] and values[i] is not None and values[i + 1] is not None and math.isfinite(values[i]) and math.isfinite(values[i + 1])
        if not ok:
            complete = False
            run = 0.0
            begin = None
            continue
        if values[i] >= threshold:
            if begin is None:
                begin = (i, lo)
            run += length
            if run >= duration:
                idx, frac = begin
                return dict(
                    status="observed",
                    local_step=idx,
                    actual_time_s=actual[idx] + frac * (actual[idx + 1] - actual[idx]),
                    reference_time_s=reference[idx] + frac * (reference[idx + 1] - reference[idx]),
                )
        else:
            run = 0.0
            begin = None
    return dict(unknown, status="not_observed" if complete else "unknown")


def predicate_result(predicate, data, projection, baseline=None):
    del projection
    validate_predicate(predicate)
    metric = predicate["metric"]
    parts = metric.split(":")
    unit = predicate["unit"]
    w = predicate["window"]
    idx = [i for i, r in enumerate(data["reference_time_s"]) if w["reference_start_s"] <= r <= w["reference_end_s"]]
    vals, mask = data["metrics"].get(metric), data["known"].get(metric)
    value, coverage, status, idet = None, 0.0, "unknown", {}
    temporal = predicate["reducer"] in ("integral", "duration", "observed_duration", "longest_contiguous_duration")
    p_digest = digest({k: v for k, v in predicate.items() if k != "baseline"})
    cached = data.get("predicate_reductions", {}).get(p_digest)
    if cached is not None:
        value, coverage, status = cached["value"], cached["coverage_fraction"], cached["status"]
        if temporal:
            idet = data["interval_reductions"][p_digest]
    elif temporal and vals is not None and len(vals) > 1:
        cached_iv = data.get("interval_reductions", {}).get(p_digest)
        idet = cached_iv if cached_iv is not None else native_intervals(predicate, data["actual_time_s"], data["reference_time_s"], vals, mask)
        coverage = idet["coverage_fraction"]
        field = {
            "duration": "satisfied_duration_s",
            "observed_duration": "observed_duration_s",
            "integral": "integral",
            "longest_contiguous_duration": "longest_contiguous_duration",
        }[predicate["reducer"]]
        value = idet[field]
        status = "known" if coverage >= predicate["minimum_coverage"] else "unknown"
    elif temporal:
        pass
    elif parts[0] == "clearance" and vals is None:
        status, value, coverage = "unknown", None, 0.0
    elif parts[0] == "surface" and parts[-1] == "first_supported":
        event = observed_onset(data, parts[1], predicate)
        status = event.get("status", "unknown")
        value = event.get("actual_time_s") if unit == "actual_s" else event.get("reference_time_s")
        coverage = 1.0 if status in ("observed", "not_observed") else 0.0
        status = "known" if status == "observed" else status
    elif parts[0] == "surface" and parts[-1] == "unsupported_duration":
        key = f"surface:{parts[1]}:load"
        svals, smask = data["metrics"].get(key), data["known"].get(key)
        if svals is not None and parts[1] in data.get("relation_thresholds", {}):
            condition = dict(comparison="lt", value=data["relation_thresholds"][parts[1]], unit="N")
            measure = dict(
                predicate,
                schema="trajectory.predicate.v2",
                metric=key,
                metric_unit="N",
                condition=condition,
                time_basis="actual",
                integration_rule="left_hold_v1",
                reducer="duration",
                unit="actual_s",
            )
            measured = predicate_result(measure, data, {})
            status, value, coverage = measured["status"], measured["value"], measured["coverage_fraction"]
    elif parts[0] == "events" and len(parts) == 4:
        res = ordering(observed_onset(data, parts[1], predicate), observed_onset(data, parts[2], predicate))
        status = res["status"]
        value = res.get("actual_time_s") if unit == "actual_s" else res.get("reference_time_s")
        coverage = float(status == "known")
    elif vals is not None and idx:
        valid = [i for i in idx if mask[i] and vals[i] is not None and math.isfinite(vals[i])]
        coverage = len(valid) / len(idx)
        if coverage >= predicate["minimum_coverage"] and valid:
            vs = [vals[i] for i in valid]
            r = predicate["reducer"]
            value = {"min": min, "max": max, "first": lambda x: x[0], "last": lambda x: x[-1]}.get(
                r, lambda x: sum(x) / len(x)
            )(vs)
            status = "known"
    if not data["reference_time_s"] or data["reference_time_s"][0] > w["reference_start_s"] + 1e-9 or data["reference_time_s"][-1] < w["reference_end_s"] - 1e-9:
        coverage = 0.0
    if coverage < predicate["minimum_coverage"]:
        status, value = "unknown", None
    if predicate.get("baseline") == "difference":
        if baseline is None or baseline.get("status") != "known" or status != "known":
            status, value = "unknown", None
        else:
            value -= baseline["value"]
    th = predicate["value"]
    passed = False if status == "not_observed" else None
    if status == "known" and value is not None:
        passed = {"lt": value < th, "le": value <= th, "gt": value > th, "ge": value >= th, "eq": value == th}[
            predicate["comparison"]
        ]
    return dict(
        predicate_digest=p_digest,
        metric=metric,
        status=status,
        value=value,
        unit=unit,
        coverage_fraction=coverage,
        comparison=predicate["comparison"],
        threshold=th,
        passed=passed,
        sampling=data["sampling"],
        backend=data["backend"],
        threshold_source=predicate["threshold_source"],
        **{k: v for k, v in idet.items() if k != "coverage_fraction"},
    )
